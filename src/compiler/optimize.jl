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

    return add!(mpm, FunctionPassManager()) do fpm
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

function gc_pointer_offsets!(
        out::Vector{Int},
        @nospecialize(Ty::DataType),
        base_off::Int = 0,
        limit::Int = 64,
    )::Vector{Int}
    length(out) > limit && return out
    if !isconcretetype(Ty) || Base.datatype_pointerfree(Ty) || Ty === Core.SimpleVector
        return out
    end
    @static if VERSION >= v"1.11"
        if Ty <: GenericMemory
            return out
        end
    end
    nfields = fieldcount(Ty)
    nfields == 0 && return out
    desc = Base.DataTypeFieldDesc(Ty)
    for i in 1:nfields
        off = base_off + Int(fieldoffset(Ty, i))
        if desc[i].isptr
            push!(out, off)
            length(out) > limit && return out
        else
            ft = fieldtype(Ty, i)
            if ft isa DataType && isconcretetype(ft) && !Base.datatype_pointerfree(ft)
                gc_pointer_offsets!(out, ft, off, limit)
                length(out) > limit && return out
            end
        end
    end
    return out
end

function record_written_value!(
        written::Vector{Tuple{Int, Int}},
        @nospecialize(val::LLVM.Value),
        off::Int,
        dl::LLVM.DataLayout,
        depth::Int = 0,
    )::Bool
    depth > 16 && return false
    if isa(val, LLVM.UndefValue) ||
            isa(val, LLVM.PoisonValue) ||
            isa(val, LLVM.FreezeInst) ||
            isa(val, LLVM.ShuffleVectorInst)
        return false
    elseif isa(val, LLVM.BitCastInst)
        return record_written_value!(written, val.operands[1], off, dl, depth + 1)
    elseif isa(val, LLVM.SelectInst)
        a = val.operands[2]
        b = val.operands[3]
        if isa(a, LLVM.UndefValue) || isa(a, LLVM.PoisonValue) ||
                isa(b, LLVM.UndefValue) || isa(b, LLVM.PoisonValue)
            return false
        end
    elseif isa(val, LLVM.ConstantAggregateZero)
        sz = Int(LLVM.storage_size(dl, val.value_type))
        push!(written, (off, off + sz))
        return true
    elseif isa(val, LLVM.ConstantStruct)
        ty = val.value_type::LLVM.StructType
        all_def = true
        for (i, op) in enumerate(LLVM.operands(val))
            foff = off + Int(LLVM.offsetof(dl, ty, i))
            all_def &= record_written_value!(written, op, foff, dl, depth + 1)
        end
        return all_def
    elseif isa(val, LLVM.ConstantArray) || isa(val, LLVM.ConstantVector)
        elem_sz = Int(LLVM.storage_size(dl, val.value_type.element_type))
        all_def = true
        for (i, op) in enumerate(LLVM.operands(val))
            all_def &= record_written_value!(written, op, off + (i - 1) * elem_sz, dl, depth + 1)
        end
        return all_def
    elseif isa(val, LLVM.InsertValueInst)
        ty = val.value_type
        sub_off = 0
        n = Int(LLVM.API.LLVMGetNumIndices(val))
        idx_ptr = LLVM.API.LLVMGetIndices(val)
        for k in 1:n
            idx = Int(unsafe_load(idx_ptr, k))
            if isa(ty, LLVM.StructType)
                sub_off += Int(LLVM.offsetof(dl, ty, idx + 1))
                ty = ty.elements[idx + 1]
            elseif isa(ty, LLVM.ArrayType)
                et = ty.element_type
                sub_off += idx * Int(LLVM.storage_size(dl, et))
                ty = et
            else
                return false
            end
        end
        sub_def = record_written_value!(written, val.operands[2], off + sub_off, dl, depth + 1)
        sub_def || return false
        return record_written_value!(written, val.operands[1], off, dl, depth + 1)
    elseif isa(val, LLVM.InsertElementInst)
        idx_val = val.operands[3]
        if isa(idx_val, LLVM.ConstantInt) && isa(val.value_type, LLVM.VectorType)
            elem_sz = Int(LLVM.storage_size(dl, val.value_type.element_type))
            sub_def = record_written_value!(
                written, val.operands[2], off + convert(Int, idx_val) * elem_sz, dl, depth + 1,
            )
            sub_def || return false
            return record_written_value!(written, val.operands[1], off, dl, depth + 1)
        end
        return false
    end
    sz = Int(LLVM.storage_size(dl, val.value_type))
    push!(written, (off, off + sz))
    return true
end

function is_non_safepoint_call(inst::LLVM.CallBase)::Bool
    callee = LLVM.called_operand(inst)
    isa(callee, LLVM.Function) || return false
    nm = callee.name
    if LLVM.isintrinsic(callee) && !startswith(nm, "llvm.experimental.gc")
        return true
    end
    return nm == "julia.pointer_from_objref" ||
        nm == "julia.typeof" ||
        nm == "julia.gc_loaded" ||
        nm == "julia.get_pgcstack" ||
        nm == "julia.gc_preserve_begin" ||
        nm == "julia.gc_preserve_end" ||
        nm == "julia.write_barrier"
end

function collect_pre_safepoint_writes(
        inst::LLVM.CallInst,
        dl::LLVM.DataLayout,
    )::Tuple{Vector{Tuple{Int, Int}}, Bool}
    written = Tuple{Int, Int}[]
    full_zeroed = false
    alloc_sz = inst.operands[2]
    cur_ref = LLVM.API.LLVMGetNextInstruction(inst)
    while cur_ref != C_NULL
        cur = LLVM.Instruction(cur_ref)
        if isa(cur, LLVM.StoreInst)
            base, off = get_base_and_offset(cur.operands[2]; offsetAllowed = true, inttoptr = false)
            if base == inst
                record_written_value!(written, cur.operands[1], off, dl)
            end
        elseif isa(cur, LLVM.CallBase)
            callee = LLVM.called_operand(cur)
            if isa(callee, LLVM.Function)
                nm = callee.name
                if startswith(nm, "llvm.memset.")
                    val = cur.operands[2]
                    len = cur.operands[3]
                    if isa(val, LLVM.ConstantInt) && convert(Int, val) == 0
                        base, off = get_base_and_offset(cur.operands[1]; offsetAllowed = true, inttoptr = false)
                        if base == inst
                            if off == 0 && len == alloc_sz
                                full_zeroed = true
                            end
                            if isa(len, LLVM.ConstantInt)
                                push!(written, (off, off + convert(Int, len)))
                            end
                        end
                    end
                elseif startswith(nm, "llvm.memcpy.")
                    len = cur.operands[3]
                    if isa(len, LLVM.ConstantInt)
                        base, off = get_base_and_offset(cur.operands[1]; offsetAllowed = true, inttoptr = false)
                        if base == inst
                            push!(written, (off, off + convert(Int, len)))
                        end
                    end
                end
            end
            is_non_safepoint_call(cur) || break
        end
        LLVM.isterminator(cur) && break
        cur_ref = LLVM.API.LLVMGetNextInstruction(cur)
    end
    return written, full_zeroed
end

function is_range_covered(written::Vector{Tuple{Int, Int}}, off::Int, sz::Int)::Bool
    for (lo, hi) in written
        if lo <= off && off + sz <= hi
            return true
        end
    end
    return false
end

function emit_atomic_null_ptr_store!(
        B::LLVM.IRBuilder,
        p8::LLVM.Value,
        off::Int,
        T_int8::LLVM.LLVMType,
        T_intptr::LLVM.LLVMType,
        T_prjlvalue::LLVM.LLVMType,
        ptr_size::Int,
    )
    gep = off == 0 ? p8 : inbounds_gep!(B, T_int8, p8, LLVM.Value[LLVM.ConstantInt(T_intptr, off)])
    slot = bitcast!(B, gep, LLVM.PointerType(T_prjlvalue, Derived))
    st = store!(B, LLVM.null(T_prjlvalue), slot)
    st.alignment = ptr_size
    st.ordering = LLVM.AtomicOrdering.Release
    st.syncscope = LLVM.SyncScope("singlethread")
    return st
end

function emit_volatile_zero_memset!(
        B::LLVM.IRBuilder,
        p8::LLVM.Value,
        len::LLVM.Value,
        T_int8::LLVM.LLVMType,
        align::Int,
    )
    ms = LLVM.memset!(B, p8, LLVM.ConstantInt(T_int8, 0), len, align)
    ms.operands[4] = LLVM.ConstantInt(LLVM.Int1Type(), 1)
    return ms
end

"""
    initialize_gc_alloc_ptrs!(f::LLVM.Function) -> Bool

Ensure every `julia.gc_alloc_obj` (and `jl_gc_alloc_typed` / `ijl_gc_alloc_typed`) in `f`
that lacks Julia 1.13.4+'s `julia.gc_alloc_ptr_offsets` zeroing bundle has all of its
GC-tracked pointer fields (and `svec->length` for `Core.SimpleVector`) initialized before
the first safepoint or block terminator.

LLVM optimizations (such as DSE eliminating non-atomic `memset` on rematerialized shadow
allocations in `DEM_ReverseModeGradient` before the primal allocation, `isNoNeed` erasing
stores to kept primal allocations under runtime activity, or the Attributor dropping unread
field stores) can leave a live `julia.gc_alloc_obj` with uninitialized pool memory in its
GC pointer slots across a subsequent safepoint. Running this immediately before
`LateLowerGCPass` (mirroring julia#60924) zeroes only the pointer slots that are not
already written before the first safepoint, imposing zero overhead on normal initialized
allocations.
"""
function initialize_gc_alloc_ptrs!(f::LLVM.Function)::Bool
    isempty(f.blocks) && return false

    allocs = LLVM.CallInst[]
    for bb in f.blocks, inst in bb.instructions
        isa(inst, LLVM.CallInst) || continue
        isempty(inst.uses) && continue
        callee = LLVM.called_operand(inst)
        isa(callee, LLVM.Function) || continue
        nm = callee.name
        if nm == "julia.gc_alloc_obj" || nm == "jl_gc_alloc_typed" || nm == "ijl_gc_alloc_typed"
            push!(allocs, inst)
        end
    end
    isempty(allocs) && return false

    dl = f.parent.datalayout
    enzyme_ctx = isassigned(ENZYME_CONTEXT) ? ENZYME_CONTEXT[] : nothing
    ptr_size = sizeof(Ptr{Cvoid})
    int_size = sizeof(Int)
    changed = false

    T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_int8 = LLVM.Int8Type()
    T_intptr = convert(LLVM.LLVMType, Int)

    @dispose B = IRBuilder() begin
        for inst in allocs
            has_bundle = has_gc_zeroing_bundle(inst)
            legal, Ty = absint(inst.operands[3], enzyme_ctx, false, false, #=typetag=# true)
            (legal && Ty isa DataType) || continue

            if Ty === Core.SimpleVector
                written, full_zeroed = collect_pre_safepoint_writes(inst, dl)
                full_zeroed && continue
                alloc_sz_val = inst.operands[2]
                need_len = !is_range_covered(written, 0, int_size) &&
                    (!isa(alloc_sz_val, LLVM.ConstantInt) || convert(Int, alloc_sz_val) >= int_size)
                data_offs = Int[]
                use_memset = false
                if !has_bundle
                    if isa(alloc_sz_val, LLVM.ConstantInt)
                        alloc_sz = convert(Int, alloc_sz_val)
                        for off in int_size:ptr_size:(alloc_sz - ptr_size)
                            if !is_range_covered(written, off, ptr_size)
                                push!(data_offs, off)
                                if length(data_offs) > 64
                                    use_memset = true
                                    break
                                end
                            end
                        end
                    else
                        use_memset = true
                    end
                end
                (use_memset || need_len || !isempty(data_offs)) || continue

                position!(B, LLVM.after(inst))
                p8 = addrspacecast!(B, inst, LLVM.PointerType(T_int8, Derived))
                if use_memset
                    emit_volatile_zero_memset!(B, p8, alloc_sz_val, T_int8, ptr_size)
                else
                    if need_len
                        len_ptr = bitcast!(B, p8, LLVM.PointerType(T_intptr, Derived))
                        st = store!(B, LLVM.ConstantInt(T_intptr, 0), len_ptr)
                        st.alignment = int_size
                        st.ordering = LLVM.AtomicOrdering.Release
                        st.syncscope = LLVM.SyncScope("singlethread")
                    end
                    for off in data_offs
                        emit_atomic_null_ptr_store!(B, p8, off, T_int8, T_intptr, T_prjlvalue, ptr_size)
                    end
                end
                changed = true
                continue
            end

            has_bundle && continue
            offs = gc_pointer_offsets!(Int[], Ty, 0, 64)
            isempty(offs) && continue

            written, full_zeroed = collect_pre_safepoint_writes(inst, dl)
            full_zeroed && continue

            if length(offs) > 64
                alloc_sz_val = inst.operands[2]
                if isa(alloc_sz_val, LLVM.ConstantInt) && is_range_covered(written, 0, convert(Int, alloc_sz_val))
                    continue
                end
                position!(B, LLVM.after(inst))
                p8 = addrspacecast!(B, inst, LLVM.PointerType(T_int8, Derived))
                emit_volatile_zero_memset!(B, p8, alloc_sz_val, T_int8, ptr_size)
                changed = true
                continue
            end

            uncovered = Int[]
            for off in offs
                if !is_range_covered(written, off, ptr_size)
                    push!(uncovered, off)
                end
            end
            isempty(uncovered) && continue

            position!(B, LLVM.after(inst))
            p8 = addrspacecast!(B, inst, LLVM.PointerType(T_int8, Derived))
            for off in uncovered
                emit_atomic_null_ptr_store!(B, p8, off, T_int8, T_intptr, T_prjlvalue, ptr_size)
            end
            changed = true
        end
    end
    return changed
end

InitializeGCAllocPtrsPass() = FunctionPass("initialize_gc_alloc_ptrs", initialize_gc_alloc_ptrs!; required = true)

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
            add!(fpm, InitializeGCAllocPtrsPass())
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
        register!(pb, InitializeGCAllocPtrsPass())
        register!(pb, PreserveSafepointEffectsPass())
        register!(pb, RemoveAlwaysInlineRootsPass())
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
