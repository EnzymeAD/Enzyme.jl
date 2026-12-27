function registerEnzymeAndPassPipeline!(pb::PassBuilder)
    enzyme_callback = cglobal((:registerEnzymeAndPassPipeline, API.libEnzyme))
    return register_callbacks!(pb, enzyme_callback)
end

LLVM.@function_pass "jl-inst-simplify" JLInstSimplifyPass
LLVM.@module_pass "preserve-nvvm" PreserveNVVMPass
LLVM.@module_pass "preserve-nvvm-end" PreserveNVVMEndPass
LLVM.@module_pass "simple-gvn" SimpleGVNPass
LLVM.@module_pass "enzyme-fixup-julia" FixupJuliaCallingConventionPass
LLVM.@module_pass "enzyme-fixup-julia-sret" FixupJuliaCallingConventionSRetPass
LLVM.@module_pass "enzyme-fixup-batched-julia" FixupBatchedJuliaCallingConventionPass

const RunAttributor = Ref(VERSION < v"1.12")

function enzyme_attributor_pass!(mod::LLVM.Module)
    ccall(
        (:RunAttributorOnModule, API.libEnzyme),
        Cvoid,
        (LLVM.API.LLVMModuleRef,),
        mod,
    )
    return true
end

EnzymeAttributorPass() = ModulePass("enzyme_attributor", enzyme_attributor_pass!)
ReinsertGCMarkerPass() = FunctionPass("reinsert_gcmarker", reinsert_gcmarker_pass!; required = true)
RestoreAllocaType() = FunctionPass("restore_alloca_type", restore_alloca_type!)
SafeAtomicToRegularStorePass() = FunctionPass("safe_atomic_to_regular_store", safe_atomic_to_regular_store!)
Addr13NoAliasPass() = ModulePass("addr13_noalias", addr13NoAlias)
RemoveAlwaysInlineRootsPass() = ModulePass("remove_alwaysinline_roots", remove_alwaysinline_roots!)

function is_acyclic_cfg(f::LLVM.Function)::Bool
    # Iterative 3-color DFS (0 = unvisited, 1 = on stack, 2 = done)
    color = Dict{LLVM.BasicBlock, UInt8}()
    for bb in f.blocks
        get(color, bb, UInt8(0)) == 0 || continue
        stack = Tuple{LLVM.BasicBlock, Int}[(bb, 1)]
        color[bb] = 1
        while !isempty(stack)
            cur, idx = stack[end]
            term = cur.terminator
            succs = term === nothing ? LLVM.BasicBlock[] : collect(LLVM.successors(term))
            if idx <= length(succs)
                stack[end] = (cur, idx + 1)
                nxt = succs[idx]
                c = get(color, nxt, UInt8(0))
                if c == 1
                    return false
                elseif c == 0
                    color[nxt] = 1
                    push!(stack, (nxt, 1))
                end
            else
                color[cur] = 2
                pop!(stack)
            end
        end
    end
    return true
end

function is_safepoint_call(inst::LLVM.Instruction)::Bool
    inst isa LLVM.CallInst || return false
    callee = get_callee(inst)
    return callee isa LLVM.Function && callee.name == "julia.safepoint"
end

"""
    inline_small_void_checks!(mod::LLVM.Module) -> Bool

Mark tiny, acyclic, non-allocating `internal`/`private` `void` functions (such
as math routines whose return value was stripped by `removeDeadArgs!`, leaving
only a domain check like `isinf(x) && throw(...)`) as `alwaysinline` and drop
their redundant prologue `julia.safepoint`. Because the function is acyclic,
performs no allocations, and is inlined into a caller that already has a
prologue safepoint, removing its entry safepoint is GC-safe while allowing the
caller to avoid per-iteration function calls, safepoint fences, and register
spills. Cold `noreturn` throw callees keep their own safepoints.
"""
function inline_small_void_checks!(mod::LLVM.Module)::Bool
    changed = false
    for f in mod.functions
        isempty(f.blocks) && continue
        isempty(f.uses) && continue
        f.linkage in (LLVM.Linkage.Internal, LLVM.Linkage.Private) || continue
        f.function_type.return_type == LLVM.VoidType() || continue
        fattrs = f.function_attributes
        (
            haskey(fattrs, :noinline) || haskey(fattrs, :optnone) ||
                haskey(fattrs, :returns_twice) || haskey(fattrs, :alwaysinline)
        ) && continue

        # Only direct, non-recursive calls without call-site `noinline`
        direct_only = true
        for u in f.uses
            usr = u.user
            if !(
                    usr isa LLVM.CallInst && LLVM.called_operand(usr) == f &&
                        usr.parent.parent != f && !haskey(usr.function_attributes, :noinline)
                )
                direct_only = false
                break
            end
        end
        direct_only || continue

        length(f.blocks) <= 4 || continue
        is_acyclic_cfg(f) || continue

        ninst = 0
        to_erase = LLVM.Instruction[]
        safepoint_loads = LLVM.LoadInst[]
        ok = true
        for bb in f.blocks
            term = bb.terminator
            if !(
                    term isa LLVM.BrInst || term isa LLVM.SwitchInst ||
                        term isa LLVM.RetInst || term isa LLVM.UnreachableInst
                )
                ok = false
                break
            end
            for inst in bb.instructions
                if inst isa LLVM.CallInst
                    callee = get_callee(inst)
                    if callee isa LLVM.Function && LLVM.isintrinsic(callee)
                        nm = callee.name
                        if startswith(nm, "llvm.dbg.") || startswith(nm, "llvm.experimental.noalias") ||
                                startswith(nm, "llvm.lifetime.")
                            continue
                        end
                        if startswith(nm, "llvm.julia.") || !is_readonly(callee)
                            ok = false
                            break
                        end
                    elseif callee isa LLVM.Function && callee.name == "julia.safepoint"
                        push!(to_erase, inst)
                        if length(inst.operands) >= 1 && inst.operands[1] isa LLVM.LoadInst
                            push!(safepoint_loads, inst.operands[1])
                        end
                        continue
                    elseif callee isa LLVM.Function && callee.name == "julia.get_pgcstack"
                        continue
                    elseif (
                            haskey(inst.function_attributes, :noreturn) ||
                                (callee isa LLVM.Function && haskey(callee.function_attributes, :noreturn))
                        ) &&
                            isa(bb.terminator, LLVM.UnreachableInst)
                        # Cold throw path (keeps its own safepoint inside the throw helper)
                    else
                        ok = false
                        break
                    end
                elseif inst isa LLVM.FenceInst
                    p = LLVM.prev(inst)
                    n = LLVM.next(inst)
                    if LLVM.API.LLVMIsAtomicSingleThread(inst) != 0 &&
                            (
                            (p !== nothing && is_safepoint_call(p)) ||
                                (n !== nothing && is_safepoint_call(n))
                        )
                        push!(to_erase, inst)
                        continue
                    end
                    ok = false
                    break
                elseif inst isa LLVM.LoadInst
                    if LLVM.API.LLVMGetVolatile(inst) != 0
                        ok = false
                        break
                    end
                    if LLVM.isatomic(inst)
                        all_sp = true
                        for u in inst.uses
                            if !is_safepoint_call(u.user)
                                all_sp = false
                                break
                            end
                        end
                        if !all_sp
                            ok = false
                            break
                        end
                        continue
                    end
                elseif inst isa LLVM.AllocaInst || inst isa LLVM.StoreInst ||
                        inst isa LLVM.AtomicRMWInst || inst isa LLVM.AtomicCmpXchgInst
                    ok = false
                    break
                end
                ninst += 1
                if ninst > 25
                    ok = false
                    break
                end
            end
            ok || break
        end
        ok || continue

        for inst in to_erase
            erase!(inst)
        end
        for ld in safepoint_loads
            if isempty(ld.uses)
                erase!(ld)
            end
        end
        push!(fattrs, EnumAttribute(:alwaysinline))
        changed = true
    end
    return changed
end

InlineSmallVoidChecksPass() = ModulePass("inline_small_void_checks", inline_small_void_checks!)

"""
    run_alwaysinliner!(mod)

Inline the `alwaysinline` functions of `mod`, after SimplifyCFG on every function.

The `AlwaysInlinerPass` of LLVM 18 computes the `BlockFrequencyInfo` of each callee. Its
`BranchProbabilityInfo` is superlinear in the number of blocks in a loop. An unoptimized
kernel body can have several 100k blocks, which mostly SimplifyCFG removes; without it
the inliner takes minutes per such function.
"""
function run_alwaysinliner!(mod::LLVM.Module)
    @dispose pb = PassBuilder() begin
        register!(pb, RemoveAlwaysInlineRootsPass())
        add!(pb, ModulePassManager()) do mpm
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, SimplifyCFGPass())
            end
            add!(mpm, RemoveAlwaysInlineRootsPass())
            add!(mpm, AlwaysInlinerPass())
        end
        run!(pb, mod)
    end
    return
end

# `mark_loads_dereferenceable!` for the compilation `enzyme_ctx`.
struct MarkLoadsDereferenceable
    enzyme_ctx::Union{EnzymeContext, Nothing}
end
(pass::MarkLoadsDereferenceable)(fn::LLVM.Function) = mark_loads_dereferenceable!(fn, pass.enzyme_ctx)

MarkLoadsDereferenceablePass(enzyme_ctx::Union{EnzymeContext, Nothing}) =
    FunctionPass("enzyme_mark_loads_dereferenceable", MarkLoadsDereferenceable(enzyme_ctx))

# `enzyme_ctx` is the compilation `mod` belongs to, `nothing` outside of one.
function optimize!(mod::LLVM.Module, tm::Union{LLVM.TargetMachine, Nothing}, enzyme_ctx::Union{EnzymeContext, Nothing}, tti = nothing)
    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        registerEnzymeAndPassPipeline!(pb)
        register!(pb, Addr13NoAliasPass())
        register!(pb, RestoreAllocaType())
        register!(pb, RemoveAlwaysInlineRootsPass())
        add!(pb, AAManager()) do aam
            add!(aam, ScopedNoAliasAA())
            add!(aam, TypeBasedAA())
            add!(aam, BasicAA())
        end
        add!(pb, ModulePassManager()) do mpm
            add!(mpm, Addr13NoAliasPass())

            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, PropagateJuliaAddrspacesPass())
                add!(fpm, SimplifyCFGPass())
                add!(fpm, DCEPass())
            end
            add!(mpm, CPUFeaturesPass())
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, SROAPass())
                add!(fpm, MemCpyOptPass())
            end
            add!(mpm, RemoveAlwaysInlineRootsPass())
            add!(mpm, AlwaysInlinerPass())
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, AllocOptPass())
                add!(fpm, RestoreAllocaType())
            end
        end
        run!(pb, mod, tm)
    end

    # Globalopt is separated as it can delete functions, which invalidates the Julia hardcoded pointers to
    # known functions
    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        add!(pb, AAManager()) do aam
            add!(aam, ScopedNoAliasAA())
            add!(aam, TypeBasedAA())
            add!(aam, BasicAA())
        end
        add!(pb, ModulePassManager()) do mpm
            add!(mpm, CPUFeaturesPass()) # why is this duplicated?
            add!(mpm, GlobalOptPass())
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, GVNPass())
            end
        end
        run!(pb, mod, tm)
    end

    function middle_optimize!(second_stage = false)
        # Infer which functions only write on paths that throw before the loop
        # passes below run: with EnzymeAD/Enzyme#3264, Enzyme also states this as
        # LLVM `memory` attributes, which lets LICM hoist loads (e.g. of an array's
        # `Memory` pointer) past calls to such functions instead of Enzyme having
        # to cache them per loop iteration.
        API.EnzymeDetectReadonlyOrThrow(mod)
        return @dispose pb = PassBuilder() begin
            if tti !== nothing
                LLVM.target_transform_info!(pb, tti)
            end
            registerEnzymeAndPassPipeline!(pb)
            register!(pb, RestoreAllocaType())
            register!(pb, MarkLoadsDereferenceablePass(enzyme_ctx))
            add!(pb, AAManager()) do aam
                add!(aam, ScopedNoAliasAA())
                add!(aam, TypeBasedAA())
                add!(aam, BasicAA())
            end
            add!(pb, ModulePassManager()) do mpm
                add!(mpm, CPUFeaturesPass()) # why is this duplicated?

                add!(mpm, FunctionPassManager()) do fpm
                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, SimplifyCFGPass())
                    add!(fpm, SROAPass())
                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, JumpThreadingPass())
                    add!(fpm, CorrelatedValuePropagationPass())
                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, ReassociatePass())
                    add!(fpm, EarlyCSEPass())
                    add!(fpm, AllocOptPass())
                    add!(fpm, RestoreAllocaType())

                    # Loaded pointers to heap objects of a known type are `dereferenceable`
                    # (see `mark_load_dereferenceable!`), so that LICM can hoist loads such as
                    # an array's `Memory` pointer out of loops.
                    add!(fpm, MarkLoadsDereferenceablePass(enzyme_ctx))
                    add!(fpm, LoopPassManager(use_memory_ssa = true)) do lpm
                        add!(lpm, LoopIdiomRecognizePass())
                        add!(lpm, LoopRotatePass())
                        add!(lpm, LowerSIMDLoopPass())
                        add!(lpm, LICMPass())
                        add!(lpm, JuliaLICMPass())
                        add!(lpm, SimpleLoopUnswitchPass())
                    end

                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, LoopPassManager()) do lpm
                        add!(lpm, IndVarSimplifyPass())
                        add!(lpm, LoopDeletionPass())
                    end
                    # todo peeling=false?
                    # Only fully unroll before AD. Runtime unrolling a loop with an
                    # unknown trip count gives it a strided body and a remainder loop,
                    # which the reverse pass inherits and the vectorizer after AD turns
                    # into gathers and scatters.
                    add!(fpm, LoopUnrollPass(opt_level = 2, partial = false, runtime = false)) # what opt level?
                    add!(fpm, AllocOptPass())
                    add!(fpm, RestoreAllocaType())
                    add!(fpm, SROAPass())
                    add!(fpm, GVNPass())

                    # This InstCombine needs to be after GVN
                    # Otherwise it will generate load chains in GPU code...
                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, MemCpyOptPass())
                    add!(fpm, SCCPPass())
                    add!(fpm, InstCombinePass())
                    add!(fpm, JLInstSimplifyPass())
                    add!(fpm, JumpThreadingPass())
                    add!(fpm, DSEPass())
                    add!(fpm, AllocOptPass())
                    add!(fpm, RestoreAllocaType())
                    add!(fpm, SimplifyCFGPass())


                    add!(fpm, LoopPassManager()) do lpm
                        add!(lpm, LoopIdiomRecognizePass())
                        add!(lpm, LoopDeletionPass())
                    end
                    add!(fpm, JumpThreadingPass())
                    add!(fpm, CorrelatedValuePropagationPass())
                    if second_stage

                        add!(fpm, ADCEPass())
                        add!(fpm, InstCombinePass())
                        add!(fpm, JLInstSimplifyPass())

                        # GC passes
                        add!(fpm, GCInvariantVerifierPass(strong = false))
                        add!(fpm, SimplifyCFGPass())
                        add!(fpm, InstCombinePass())
                        add!(fpm, JLInstSimplifyPass())
                    end # second_stage
                end
            end
            run!(pb, mod, tm)
        end
    end # middle_optimize!

    run!(GCInvariantVerifierPass(strong = false), mod)

    middle_optimize!()

    run!(GCInvariantVerifierPass(strong = false), mod)

    middle_optimize!(true)

    run!(GCInvariantVerifierPass(strong = false), mod)

    # Globalopt is separated as it can delete functions, which invalidates the Julia hardcoded pointers to
    # known functions
    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        add!(pb, AAManager()) do aam
            add!(aam, ScopedNoAliasAA())
            add!(aam, TypeBasedAA())
            add!(aam, BasicAA())
        end
        add!(pb, ModulePassManager()) do mpm
            add!(mpm, GlobalOptPass())
            add!(mpm, FunctionPassManager()) do fpm
                add!(fpm, GVNPass())
            end
        end
        run!(pb, mod, tm)
    end

    run!(GCInvariantVerifierPass(strong = false), mod)

    removeDeadArgs!(mod, tm, #=post_gc_fixup=# false)

    run!(GCInvariantVerifierPass(strong = false), mod)

    API.EnzymeDetectReadonlyOrThrow(mod)

    run!(GCInvariantVerifierPass(strong = false), mod)

    nodecayed_phis!(mod)

    return run!(GCInvariantVerifierPass(strong = false), mod)
end

# Julia's `aggressiveSimplifyCFGOptions`
const aggressiveSimplifyCFGOptions = (
    forward_switch_cond = true,
    switch_range_to_icmp = true,
    switch_to_lookup = true,
    hoist_common_insts = true,
)

function addOptimizationPasses!(mpm::LLVM.PassManager)
    add!(mpm, FunctionPassManager()) do fpm
        add!(fpm, ReinsertGCMarkerPass())
    end

    add!(mpm, ConstantMergePass())

    add!(mpm, FunctionPassManager()) do fpm
        add!(fpm, PropagateJuliaAddrspacesPass())

        add!(fpm, SimplifyCFGPass())
        add!(fpm, DCEPass())
        add!(fpm, SROAPass())
    end
    add!(mpm, RemoveAlwaysInlineRootsPass())
    add!(mpm, AlwaysInlinerPass())
    add!(mpm, CGSCCPassManager()) do cgpm
        add!(cgpm, PostOrderFunctionAttrsPass())
    end

    add!(mpm, FunctionPassManager()) do fpm
        # Running `memcpyopt` between this and `sroa` seems to give `sroa` a hard time
        # merging the `alloca` for the unboxed data and the `alloca` created by the `alloc_opt`
        # pass.

        add!(fpm, AllocOptPass())
        add!(fpm, RestoreAllocaType())
        # consider AggressiveInstCombinePass at optlevel > 2

        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, SimplifyCFGPass())
        add!(fpm, SROAPass())
        add!(fpm, InstSimplifyPass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, JumpThreadingPass())
        add!(fpm, CorrelatedValuePropagationPass())

        add!(fpm, ReassociatePass())
        add!(fpm, EarlyCSEPass())

        # Load forwarding above can expose allocations that aren't actually used
        # remove those before optimizing loops.
        add!(fpm, AllocOptPass())
        add!(fpm, RestoreAllocaType())

        add!(fpm, LoopPassManager(use_memory_ssa = true)) do lpm
            add!(lpm, LoopRotatePass())
            # moving IndVarSimplify here prevented removing the loop in perf_sumcartesian(10:-1:1)
            add!(lpm, LoopIdiomRecognizePass())

            # LoopRotate strips metadata from terminator, so run LowerSIMD afterwards
            add!(lpm, LowerSIMDLoopPass()) # Annotate loop marked with "loopinfo" as LLVM parallel loop
            add!(lpm, LICMPass())
            # Runtime-activity checks compare loop-invariant pointers inside loops;
            # hoist them so the loop bodies can vectorize.
            add!(lpm, SimpleLoopUnswitchPass(; nontrivial = true, trivial = true))
            add!(lpm, JuliaLICMPass())
        end
        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, IRCEPass())
        add!(fpm, LoopPassManager()) do lpm
            add!(lpm, LoopInstSimplifyPass())
            add!(lpm, IndVarSimplifyPass())
            add!(lpm, LoopDeletionPass())
            # As in Julia, only unroll loops whose trip count is known and small
            # here, so that no loop remains. Partial and runtime unrolling happen
            # after vectorization, as unrolling first leaves the vectorizer a
            # strided loop that it can only vectorize with gathers and scatters.
            add!(lpm, LoopFullUnrollPass())
        end

        # Run our own SROA on heap objects before LLVM's
        add!(fpm, AllocOptPass())
        add!(fpm, RestoreAllocaType())
        # Re-run SROA after loop-unrolling (useful for small loops that operate,
        # over the structure of an aggregate)
        add!(fpm, SROAPass())
        add!(fpm, InstSimplifyPass())

        add!(fpm, GVNPass())
        add!(fpm, MemCpyOptPass())
        add!(fpm, SCCPPass())

        # Run instcombine after redundancy elimination to exploit opportunities
        # opened up by them.
        # This needs to be InstCombine instead of InstSimplify to allow
        # loops over Union-typed arrays to vectorize.
        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, JumpThreadingPass())
        add!(fpm, DSEPass())
        add!(fpm, SafeAtomicToRegularStorePass())

        # More dead allocation (store) deletion before loop optimization
        # consider removing this:
        add!(fpm, AllocOptPass())
        add!(fpm, RestoreAllocaType())

        # see if all of the constant folding has exposed more loops
        # to simplification and deletion
        # this helps significantly with cleaning up iteration
        add!(fpm, SimplifyCFGPass())
        add!(fpm, LoopPassManager()) do lpm
            add!(lpm, LoopDeletionPass())
        end
        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, ADCEPass())
        add!(fpm, SimplifyCFGPass())
    end

    add!(mpm, InlineSmallVoidChecksPass())
    add!(mpm, RemoveAlwaysInlineRootsPass())
    add!(mpm, AlwaysInlinerPass())
    add!(mpm, GlobalDCEPass())

    return add!(mpm, FunctionPassManager()) do fpm
        add!(fpm, DCEPass())
        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, SimplifyCFGPass())

        # Vectorization, following Julia's `buildVectorPipeline`.
        add!(fpm, InjectTLIMappings())
        add!(fpm, LoopVectorizePass())
        add!(fpm, LoopLoadEliminationPass())
        add!(fpm, InstCombinePass())
        add!(fpm, JLInstSimplifyPass())
        add!(fpm, SimplifyCFGPass(; aggressiveSimplifyCFGOptions...))
        add!(fpm, SLPVectorizerPass())
        add!(fpm, VectorCombinePass())
        add!(fpm, ADCEPass())
        # Unroll vectorized loops, as well as loops that failed to vectorize.
        add!(fpm, LoopUnrollPass(opt_level = 2))
    end
end

if VERSION < v"1.14.0-DEV.61"
    import Libdl
    const RUN_ASAN_PASS = any(contains("libclang_rt.asan"), Libdl.dllist())
end

function addMachinePasses!(mpm::LLVM.PassManager)
    add!(mpm, FunctionPassManager()) do fpm
        if VERSION < v"1.12.0-DEV.1390"
            add!(fpm, CombineMulAddPass())
        end
        add!(fpm, DivRemPairsPass())
        add!(fpm, AnnotationRemarksPass())
    end
    @static if VERSION >= v"1.14.0-DEV.61"
        if Base.JLOptions().target_sanitize_address != 0
            add!(mpm, AddressSanitizerPass())
        end
    else
        if RUN_ASAN_PASS
            add!(mpm, AddressSanitizerPass())
        end
    end
    return add!(mpm, FunctionPassManager()) do fpm
        add!(fpm, DemoteFloat16Pass())
        add!(fpm, GVNPass())
    end
end

# Since julia#55045 (1.14.0-DEV.165), LateLowerGCFrame roots the memory of a return only if
# the call argument has the attribute `julia.return_roots`. Before, it used the `sret`
# attribute of the call.
const RETURN_ROOTS_ATTRIBUTE = VERSION >= v"1.14.0-DEV.165"

"""
    return_roots_count(call, callee, i) -> Int

The number of GC roots that argument `i` of `call` holds for the return value of the call,
or 0 if the argument holds none:

- the count of the attribute `enzymejl_returnRoots`, for a return roots argument.
- the number of pointers of the `sret` type, if all its elements are GC pointers. Julia
  uses such an `sret` memory as the return roots.
"""
function return_roots_count(call::LLVM.CallBase, @nospecialize(callee::LLVM.Value), i::Int)::Int
    sretkind = LLVM.kind(TypeAttribute("sret", LLVM.Int8Type()))
    count = 0
    for attr in collect(call.argument_attributes[i])
        if attr isa StringAttribute && attr.kind == "enzymejl_returnRoots"
            return parse(Int, attr.value)
        elseif attr isa TypeAttribute && attr.kind == sretkind
            tracked = CountTrackedPointers(attr.value)
            if tracked.all && !tracked.derived
                count = Int(tracked.count)
            end
        end
    end
    if callee isa LLVM.Function && i <= length(callee.parameters)
        for attr in collect(callee.parameter_attributes[i])
            if attr isa StringAttribute && attr.kind == "enzymejl_returnRoots"
                return parse(Int, attr.value)
            elseif attr isa TypeAttribute && attr.kind == sretkind
                tracked = CountTrackedPointers(attr.value)
                if tracked.all && !tracked.derived
                    count = Int(tracked.count)
                end
            end
        end
    end
    return count
end

"""
    mark_return_roots!(f::LLVM.Function) -> Bool

Add the attribute `julia.return_roots` to the call arguments of `f` that hold the GC roots
of a return value. Enzyme makes calls to augmented functions, derivative functions and
custom rules. These calls do not have the attribute that Julia codegen gives its calls.
Without the attribute, LateLowerGCFrame does not root the returned pointers before the
caller loads them, and a garbage collection in that interval frees the objects.

LateLowerGCFrame stops the process if it does not find the stack slot of such an argument.
Thus only an argument that is a stack slot gets the attribute.
"""
function mark_return_roots!(f::LLVM.Function)
    changed = false
    for bb in f.blocks, inst in bb.instructions
        isa(inst, LLVM.CallBase) || continue
        callee = LLVM.called_operand(inst)
        isa(callee, LLVM.Function) && LLVM.isintrinsic(callee) && continue
        for (i, arg) in enumerate(collect(LLVM.arguments(inst)))
            isa(LLVM.value_type(arg), LLVM.PointerType) || continue
            haskey(inst.argument_attributes[i], "julia.return_roots") && continue
            n = return_roots_count(inst, callee, i)
            n == 0 && continue
            # LateLowerGCFrame roots the first `n` pointers of the stack slot. Thus the
            # argument must point to the start of the stack slot.
            base, offset = get_base_and_offset(arg; offsetAllowed = true, inttoptr = false)
            (isa(base, LLVM.AllocaInst) && offset == 0) || continue
            push!(inst.argument_attributes[i], StringAttribute("julia.return_roots", string(n)))
            changed = true
        end
    end
    return changed
end

MarkReturnRootsPass() = FunctionPass("mark_return_roots", mark_return_roots!)

function add_safepoint_memory_effects!(obj::Union{LLVM.Function, LLVM.CallBase})::Bool
    old = LLVM.MemoryEffects(obj.memory_effects)
    old[:inaccessiblemem] == :readwrite && return false
    eff = if LLVM.version() >= v"16"
        old | LLVM.MemoryEffects(inaccessiblemem = :readwrite)
    elseif old[:other] != :none
        LLVM.MemoryEffects(:readwrite)
    elseif old[:argmem] != :none
        LLVM.MemoryEffects(argmem = :readwrite, inaccessiblemem = :readwrite)
    else
        LLVM.MemoryEffects(inaccessiblemem = :readwrite)
    end
    obj.memory_effects = eff
    return true
end

"""
    preserve_safepoint_effects!(mod::LLVM.Module) -> Bool

Ensure every defined function in `mod` that can reach `julia.safepoint` (and every
direct call to one) has memory effects that allow reading and writing `inaccessiblemem`.

During AD and optimization, Enzyme marks pure Julia callees (including math routines
and functions whose only side effect is `julia.safepoint`) `readonly` / `readnone` so
LICM, DCE, and caching analyses can optimize across them. Julia's `LateLowerGCFrame`,
however, treats any `onlyReadsMemory()` or `onlyAccessesArgPointees()` (`readonly` /
`readnone` / `argmemonly`) callee or call site as a non-safepoint and omits GC roots
across it. Running this pass immediately before `LateLowerGCFrame` restores
`inaccessiblemem: readwrite` on functions that can reach `julia.safepoint` (preserving
read-only / argmem-only effects on user memory on LLVM 16+).
"""
function preserve_safepoint_effects!(mod::LLVM.Module)::Bool
    haskey(mod.functions, "julia.safepoint") || return false
    todo = LLVM.Function[mod.functions["julia.safepoint"]]
    done = Set{LLVM.Function}()
    changed = false
    while !isempty(todo)
        cur = pop!(todo)
        cur in done && continue
        push!(done, cur)

        changed |= add_safepoint_memory_effects!(cur)

        work = LLVM.Value[cur]
        while !isempty(work)
            v = pop!(work)
            for u in v.uses
                usr = u.user
                if usr isa LLVM.CallBase && LLVM.called_operand(usr) == v
                    changed |= add_safepoint_memory_effects!(usr)
                    caller = usr.parent.parent
                    caller in done || push!(todo, caller)
                elseif usr isa LLVM.ConstantExpr &&
                        (usr.opcode == LLVM.Opcode.BitCast || usr.opcode == LLVM.Opcode.AddrSpaceCast)
                    push!(work, usr)
                end
            end
        end
    end
    return changed
end

PreserveSafepointEffectsPass() = ModulePass("preserve_safepoint_effects", preserve_safepoint_effects!)

function addJuliaLegalizationPasses!(mpm::LLVM.PassManager, lower_intrinsics::Bool = true)
    return if lower_intrinsics
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, ReinsertGCMarkerPass())
            if VERSION < v"1.13.0-DEV.36"
                add!(fpm, LowerExcHandlersPass())
            end
            # TODO: strong=false?
            add!(fpm, GCInvariantVerifierPass())
        end
        add!(mpm, VerifierPass())
        add!(mpm, RemoveNIPass())
        add!(mpm, PreserveSafepointEffectsPass())
        add!(mpm, FunctionPassManager()) do fpm
            if RETURN_ROOTS_ATTRIBUTE
                add!(fpm, MarkReturnRootsPass())
            end
            add!(fpm, LateLowerGCPass())
            if VERSION >= v"1.11.0-DEV.208"
                add!(fpm, FinalLowerGCPass())
            end
            if VERSION >= v"1.13.0-DEV.321"
                # after LateLowerGCPass so that all IPO is valid
                add!(fpm, ExpandAtomicModifyPass())
            end
        end
        if VERSION < v"1.11.0-DEV.208"
            add!(mpm, FinalLowerGCPass())
        end
        # We need these two passes and the instcombine below
        # after GC lowering to let LLVM do some constant propagation on the tags.
        # and remove some unnecessary write barrier checks.
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, GVNPass())
            add!(fpm, SCCPPass())
            # Remove dead use of ptls
            add!(fpm, DCEPass())
        end
        add!(mpm, LowerPTLSPass())
        # Clean up write barrier and ptls lowering
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, InstCombinePass())
            add!(fpm, JLInstSimplifyPass())
            add!(fpm, SimplifyCFGPass(; aggressiveSimplifyCFGOptions...))
        end
    else
        add!(mpm, RemoveNIPass())
    end
end

const DumpPreCallConv = Ref(false)
const DumpPostCallConv = Ref(false)

function fixup_callconv!(mod::LLVM.Module, tm::Union{LLVM.TargetMachine, Nothing}, tti = nothing)
    addr13NoAlias(mod)

    removeDeadArgs!(mod, tm, #=post_gc_fixup=# false)

    memcpy_sret_split!(mod)
    # if we did the move_sret_tofrom_roots, we will have loaded out of the sret, then stored into the rooted.
    # we should forward the value we actually stored [fixing the sret to therefore be writeonly and also ensuring
    # we can find the root store from the jlvaluet]
    # Instcombine breaks apart struct stores into individual components
    run!(InstCombinePass(), mod)
    # GVN actually forwards
    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        registerEnzymeAndPassPipeline!(pb)
        add!(pb, SimpleGVNPass())
        run!(pb, mod, tm)
    end

    if DumpPreCallConv[]
        API.EnzymeDumpModuleRef(mod.ref)
    end

    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        registerEnzymeAndPassPipeline!(pb)
        add!(pb, "enzyme-fixup-batched-julia")
        if VERSION < v"1.12"
            add!(pb, "enzyme-fixup-julia-sret")
        else
            add!(pb, "enzyme-fixup-julia")
        end
        run!(pb, mod, tm)
    end
    if DumpPostCallConv[]
        API.EnzymeDumpModuleRef(mod.ref)
    end
    for g in collect(mod.globals)
        if startswith(g.name, "ccall")
            hasuse = false
            for u in g.uses
                hasuse = true
                break
            end
            if !hasuse
                eraseInst(mod, g)
            end
        end
    end
    # Since LLVM 22, `enzyme-fixup-julia` turns the lifetime markers of the sret and
    # return-roots allocas it replaces into calls of the placeholders
    # `llvm.enzyme.lifetime_start/end`, because the replacement is not an alloca
    # (EnzymeAD/Enzyme#3904). Enzyme lowers these only while it preprocesses a function for
    # differentiation, which is over by now, and no symbol of that name exists to link
    # against. A marker on the replacement would be invalid, so drop them.
    for name in ("llvm.enzyme.lifetime_start", "llvm.enzyme.lifetime_end")
        haskey(mod.functions, name) || continue
        fn = mod.functions[name]
        for u in collect(fn.uses)
            ci = u.user
            if ci isa LLVM.CallInst && LLVM.called_operand(ci) == fn
                erase!(ci)
            end
        end
        isempty(fn.uses) && eraseInst(mod, fn)
    end
    # Since LLVM 22, lifetime intrinsics must refer directly to an alloca (or
    # poison). Argument promotion above may leave them on other pointers.
    if LLVM.version() >= v"22"
        for name in ("llvm.lifetime.start.p0", "llvm.lifetime.end.p0")
            haskey(mod.functions, name) || continue
            for u in collect(mod.functions[name].uses)
                ci = u.user
                ci isa LLVM.CallInst || continue
                ptr = last(collect(ci.arguments))
                if !(ptr isa LLVM.AllocaInst || ptr isa LLVM.PoisonValue)
                    erase!(ci)
                end
            end
        end
    end
    verifier_msg = verification_error(mod)
    if verifier_msg !== nothing
        throw(
            LLVM.LLVMException(
                "broken gc calling conv fix\n" *
                    verifier_msg *
                    "\n" *
                    string(mod),
            ),
        )
    end
    return
end

function post_optimize!(mod::LLVM.Module, tm::Union{LLVM.TargetMachine, Nothing}, machine::Bool = true; callconv::Bool = true, tti = nothing)
    modern_write_barriers!(mod)
    define_ntuple_type!(mod)
    if callconv
        fixup_callconv!(mod, tm, tti)
    end

    for f in mod.functions
        if isempty(f.blocks)
            continue
        end
        # Before additional dead arg removal, get rid of the body of functions
        # that we will retain the original calling convention for.
        if startswith(f.name, "ejlstr\$") || startswith(f.name, "ejlptr\$")
            Base.empty!(f)
        end

        if haskey(f.function_attributes, "enzyme_preserve_primal")
            delete!(f.function_attributes, "enzyme_preserve_primal")
        end
    end

    removeDeadArgs!(mod, tm, #=post_gc_fixup=# true)

    @dispose pb = PassBuilder() begin
        if tti !== nothing
            LLVM.target_transform_info!(pb, tti)
        end
        registerEnzymeAndPassPipeline!(pb)
        register!(pb, ReinsertGCMarkerPass())
        register!(pb, SafeAtomicToRegularStorePass())
        register!(pb, RestoreAllocaType())
        register!(pb, MarkReturnRootsPass())
        register!(pb, PreserveSafepointEffectsPass())
        register!(pb, RemoveAlwaysInlineRootsPass())
        register!(pb, InlineSmallVoidChecksPass())
        add!(pb, AAManager()) do aam
            add!(aam, ScopedNoAliasAA())
            add!(aam, TypeBasedAA())
            add!(aam, BasicAA())
        end
        add!(pb, ModulePassManager()) do mpm
            addOptimizationPasses!(mpm)
            if machine
                # TODO enable validate_return_roots
                # validate_return_roots!(mod)
                addJuliaLegalizationPasses!(mpm, true)
                addMachinePasses!(mpm)
            end
        end
        run!(pb, mod, tm)
    end
    for f in mod.functions
        if isempty(f.blocks)
            continue
        end
        if !haskey(f.function_attributes, "frame-pointer")
            push!(f.function_attributes, StringAttribute("frame-pointer", "all"))
        end
    end
    # @safe_show "post_mod", mod
    # flush(stdout)
    # flush(stderr)
    return
end
