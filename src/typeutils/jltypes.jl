iszeroinit(Base.@nospecialize t) = (Base.@_total_meta; isa(t, DataType) && (t.flags & 0x0004) == 0x0004)

@static if VERSION >= v"1.11"
    const datatype_layoutsize = Base.datatype_layoutsize
else
    function datatype_layoutsize(dt::Base.DataType)
        Base.@_foldable_meta
        dt.layout == C_NULL && throw(Base.UndefRefError())
        size = unsafe_load(convert(Ptr{Base.DataTypeLayout}, dt.layout)).size
        return size % Int
    end
end

"""
    all_fields_initialized(T) -> Bool

Return `true` when every field of the concrete `DataType` `T` (including fields
of any inline non-primitive field types) is guaranteed to be initialized on any
constructed instance of `T`, so tracked pointer fields cannot be `#undef` (null).
"""
function all_fields_initialized(@nospecialize(T::Type))::Bool
    T isa DataType && Base.isconcretetype(T) || return false
    Base.issingletontype(T) && return true
    @static if VERSION >= v"1.11"
        T <: GenericMemory && return false
    end
    fieldcount(T) > 0 || return false
    T.name.n_uninitialized == 0 || return false
    for i in 1:fieldcount(T)
        ft = fieldtype(T, i)
        if Base.allocatedinline(ft) && !Base.isprimitivetype(ft)
            all_fields_initialized(ft) || return false
        end
    end
    return true
end

function load_is_nonnull_field(inst::LLVM.LoadInst, enzyme_ctx::Union{EnzymeContext, Nothing})::Bool
    larg, _ = get_base_and_offset(inst.operands[1])
    if isa(larg, LLVM.Argument)
        fn = larg.parent
        for (idx, param) in enumerate(fn.parameters)
            param == larg || continue
            for attr in collect(fn.parameter_attributes[idx])
                if attr isa LLVM.StringAttribute && attr.kind == "enzymejl_rooted_typ"
                    ptr = reinterpret(Ptr{Cvoid}, parse(UInt, attr.value))
                    RT = Base.unsafe_pointer_to_objref(ptr)
                    return RT isa DataType && !Base.issingletontype(RT) && all_fields_initialized(RT)
                end
            end
            break
        end
    elseif !(
            (isa(larg, LLVM.LoadInst) || isa(larg, LLVM.ExtractValueInst)) &&
                larg.value_type isa LLVM.PointerType && larg.value_type.addrspace == Tracked
        )
        return false
    end
    legal, parent_typ, pbyref = abs_typeof(larg, enzyme_ctx)
    legal || return false
    (pbyref === GPUCompiler.MUT_REF || pbyref === GPUCompiler.BITS_REF) || return false
    parent_typ isa DataType && !Base.issingletontype(parent_typ) || return false
    (!Base.ismutabletype(parent_typ) || (VERSION >= v"1.11" && parent_typ <: Array)) || return false
    return all_fields_initialized(parent_typ)
end

function extractvalue_is_nonnull_field(
        inst::LLVM.ExtractValueInst,
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::Bool
    agg = inst.operands[1]
    if isa(agg, LLVM.ExtractValueInst)
        extractvalue_is_nonnull_field(agg, enzyme_ctx) || return false
    elseif isa(agg, LLVM.LoadInst)
        load_is_nonnull_field(agg, enzyme_ctx) || return false
    elseif !isa(agg, LLVM.Argument)
        return false
    end
    legal, parent_typ, pbyref = abs_typeof(agg, enzyme_ctx)
    legal || return false
    pbyref === GPUCompiler.BITS_VALUE || return false
    parent_typ isa DataType && !Base.issingletontype(parent_typ) || return false
    !Base.ismutabletype(parent_typ) || return false
    return all_fields_initialized(parent_typ)
end

function has_deref_assume_in_bb(inst::LLVM.ExtractValueInst, bb::LLVM.BasicBlock)::Bool
    assume_intr = LLVM.Intrinsic("llvm.assume")
    for u in inst.users
        isa(u, LLVM.CallInst) || continue
        u.parent == bb || continue
        cf = u.called_function
        cf !== nothing && cf.intrinsic == assume_intr || continue
        for b in u.operand_bundles
            if b.tag == "dereferenceable"
                return true
            end
        end
    end
    return false
end

function collect_load_blocks(root::LLVM.Value)::Set{LLVM.BasicBlock}
    bbs = Set{LLVM.BasicBlock}()
    visited = Set{LLVM.Value}()
    wl = LLVM.Value[root]
    while !isempty(wl)
        v = pop!(wl)
        v in visited && continue
        push!(visited, v)
        for u in v.users
            if isa(u, LLVM.LoadInst)
                push!(bbs, u.parent)
            elseif isa(u, LLVM.AddrSpaceCastInst) || isa(u, LLVM.BitCastInst) || isa(u, LLVM.GetElementPtrInst)
                push!(wl, u)
            end
        end
    end
    return bbs
end

function find_loop_preheaders(fn::LLVM.Function)
    entry = fn.entry
    preds = Dict{LLVM.BasicBlock, Vector{LLVM.BasicBlock}}()
    state = Dict{LLVM.BasicBlock, UInt8}()
    backedges = Tuple{LLVM.BasicBlock, LLVM.BasicBlock}[]
    stack = Tuple{LLVM.BasicBlock, Int, Vector{LLVM.BasicBlock}}[]
    state[entry] = 0x01
    preds[entry] = LLVM.BasicBlock[]
    entry_succs = entry.terminator === nothing ? LLVM.BasicBlock[] : collect(LLVM.BasicBlock, entry.successors)
    push!(stack, (entry, 1, entry_succs))
    while !isempty(stack)
        bb, idx, succs = stack[end]
        if idx <= length(succs)
            stack[end] = (bb, idx + 1, succs)
            s = succs[idx]
            push!(get!(Vector{LLVM.BasicBlock}, preds, s), bb)
            st = get(state, s, 0x00)
            if st == 0x00
                state[s] = 0x01
                s_succs = s.terminator === nothing ? LLVM.BasicBlock[] : collect(LLVM.BasicBlock, s.successors)
                push!(stack, (s, 1, s_succs))
            elseif st == 0x01
                push!(backedges, (bb, s))
            end
        else
            state[bb] = 0x02
            pop!(stack)
        end
    end

    loops = Dict{LLVM.BasicBlock, Set{LLVM.BasicBlock}}()
    for (latch, header) in backedges
        body = get!(Set{LLVM.BasicBlock}, loops, header)
        push!(body, header)
        if !(latch in body)
            push!(body, latch)
            wl = LLVM.BasicBlock[latch]
            while !isempty(wl)
                cur = pop!(wl)
                for p in get(preds, cur, LLVM.BasicBlock[])
                    if !(p in body)
                        push!(body, p)
                        push!(wl, p)
                    end
                end
            end
        end
    end

    result = Tuple{Set{LLVM.BasicBlock}, Vector{LLVM.BasicBlock}}[]
    for (header, body) in loops
        preheaders = LLVM.BasicBlock[]
        seen_p = Set{LLVM.BasicBlock}()
        for p in get(preds, header, LLVM.BasicBlock[])
            (p in body || p in seen_p) && continue
            term = p.terminator
            (isa(term, LLVM.BrInst) || isa(term, LLVM.SwitchInst)) || continue
            push!(seen_p, p)
            push!(preheaders, p)
        end
        if !isempty(preheaders)
            push!(result, (body, preheaders))
        end
    end
    return result
end

"""
    emit_deref_assume!(bb::LLVM.BasicBlock, inst::LLVM.ExtractValueInst, size::Int, align::Int)

Emit an `llvm.assume` with `nonnull`, `dereferenceable`, and `align` operand
bundles right before `bb.terminator` for a tracked heap-object pointer `inst`
extracted in the entry block from a fully initialized immutable aggregate (e.g.,
a by-value closure parameter after `lower_convention` inlines its wrapper).
Unlike `LLVM.LoadInst`, `extractvalue` cannot carry `!dereferenceable` metadata,
and LLVM's `willNotFreeBetween` only propagates `"dereferenceable"` assume
bundles when there are no intervening fences/safepoints/backedges, so placing
the assumption at loop preheaders lets LICM speculate loads (such as an array's
`Memory` pointer) past bounds checks.
"""
function emit_deref_assume!(bb::LLVM.BasicBlock, inst::LLVM.ExtractValueInst, size::Int, align::Int)::Bool
    has_deref_assume_in_bb(inst, bb) && return false
    term = bb.terminator
    term === nothing && return false
    mod = bb.parent.parent
    assume_fn = LLVM.Function(mod, LLVM.Intrinsic("llvm.assume"))
    bundles = LLVM.OperandBundle[
        LLVM.OperandBundle("nonnull", LLVM.Value[inst]),
        LLVM.OperandBundle("dereferenceable", LLVM.Value[inst, LLVM.ConstantInt(Int64(size))]),
    ]
    if align > 1
        push!(bundles, LLVM.OperandBundle("align", LLVM.Value[inst, LLVM.ConstantInt(Int64(align))]))
    end
    @dispose B = IRBuilder() begin
        position!(B, LLVM.before(term))
        call!(B, assume_fn.function_type, assume_fn, LLVM.Value[LLVM.ConstantInt(LLVM.Int1Type(), 1)], bundles)
    end
    return true
end

"""
    mark_load_dereferenceable!(inst::LLVM.LoadInst, @nospecialize(source_typ), byref, enzyme_ctx = nothing)

Julia only marks a loaded pointer to a heap object as `dereferenceable` when
it comes from a mutable struct's field; a field of an immutable struct (or a
split-roots parameter on Julia 1.12+, or a load recreated by GVN PRE) gets no
such metadata. Enzyme's `abs_typeof` knows the exact Julia type of the loaded
value, so if `inst` loads a tracked pointer to an object of the concrete type
`source_typ` (`byref == MUT_REF`), mark it `dereferenceable` (plus `nonnull`)
when the source field is guaranteed initialized, or `dereferenceable_or_null`
otherwise. With both `nonnull` and `dereferenceable`, LLVM may speculate loads
through the pointer, letting LICM hoist e.g. an array's `Memory` pointer out of
loops where Enzyme otherwise has to cache it per iteration.
"""
function mark_load_dereferenceable!(
        inst::LLVM.LoadInst,
        @nospecialize(source_typ),
        byref,
        enzyme_ctx::Union{EnzymeContext, Nothing} = nothing,
    )::Bool
    byref === GPUCompiler.MUT_REF || return false
    ty = inst.value_type
    (isa(ty, LLVM.PointerType) && ty.addrspace == Tracked) || return false
    (source_typ isa DataType && isconcretetype(source_typ) && !Base.issingletontype(source_typ)) || return false
    source_typ.layout == C_NULL && return false
    size = datatype_layoutsize(source_typ)
    size > 0 || return false
    align = Base.datatype_alignment(source_typ)
    md = inst.metadata
    is_nonnull = haskey(md, "nonnull") || load_is_nonnull_field(inst, enzyme_ctx)
    changed = false
    if align > 1 && !haskey(md, "align")
        md["align"] = MDNode(LLVM.Metadata[LLVM.Metadata(LLVM.ConstantInt(Int64(align)))])
        changed = true
    end
    if is_nonnull
        if !haskey(md, "nonnull")
            md["nonnull"] = MDNode(LLVM.Metadata[])
            changed = true
        end
        if !haskey(md, "dereferenceable")
            if haskey(md, "dereferenceable_or_null")
                delete!(md, "dereferenceable_or_null")
            end
            md["dereferenceable"] = MDNode(LLVM.Metadata[LLVM.Metadata(LLVM.ConstantInt(Int64(size)))])
            changed = true
        end
    elseif !haskey(md, "dereferenceable") && !haskey(md, "dereferenceable_or_null")
        md["dereferenceable_or_null"] = MDNode(LLVM.Metadata[LLVM.Metadata(LLVM.ConstantInt(Int64(size)))])
        changed = true
    end
    return changed
end

"""
    mark_loads_dereferenceable!(fn::LLVM.Function, enzyme_ctx)::Bool

Apply `mark_load_dereferenceable!` to every load of a tracked pointer in `fn`
whose Julia type `abs_typeof` can determine, and emit preheader `llvm.assume`
dereferenceability bundles (via `emit_deref_assume!`) for tracked heap pointers
extracted by value in the entry block and loaded inside loops. Runs as a pass
right before the loop passes of the early pipeline, since earlier passes
recreate loads without their metadata or SROA-forward them to `extractvalue`.
"""
function mark_loads_dereferenceable!(fn::LLVM.Function, enzyme_ctx::Union{EnzymeContext, Nothing})
    isempty(fn.blocks) && return false
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    entry_bb = fn.entry
    changed = false
    ev_candidates = Tuple{LLVM.ExtractValueInst, Int, Int, Set{LLVM.BasicBlock}}[]
    for bb in fn.blocks, inst in bb.instructions
        if isa(inst, LLVM.LoadInst)
            inst.value_type == T_prjlvalue || continue
            (haskey(inst.metadata, "dereferenceable") && haskey(inst.metadata, "nonnull") && haskey(inst.metadata, "align")) && continue
            legal, source_typ, byref = abs_typeof(inst, enzyme_ctx)
            legal || continue
            changed |= mark_load_dereferenceable!(inst, source_typ, byref, enzyme_ctx)
        elseif isa(inst, LLVM.ExtractValueInst) && bb == entry_bb
            inst.value_type == T_prjlvalue || continue
            isempty(inst.uses) && continue
            legal, source_typ, byref = abs_typeof(inst, enzyme_ctx)
            legal && byref === GPUCompiler.MUT_REF || continue
            (source_typ isa DataType && isconcretetype(source_typ) && !Base.issingletontype(source_typ)) || continue
            source_typ.layout == C_NULL && continue
            size = datatype_layoutsize(source_typ)
            size > 0 || continue
            extractvalue_is_nonnull_field(inst, enzyme_ctx) || continue
            load_bbs = collect_load_blocks(inst)
            isempty(load_bbs) && continue
            push!(ev_candidates, (inst, size, Base.datatype_alignment(source_typ), load_bbs))
        end
    end
    if !isempty(ev_candidates)
        loops = find_loop_preheaders(fn)
        if !isempty(loops)
            for (inst, size, align, load_bbs) in ev_candidates
                target_bbs = Set{LLVM.BasicBlock}()
                for (body, preheaders) in loops
                    in_loop = false
                    for lb in load_bbs
                        if lb in body
                            in_loop = true
                            break
                        end
                    end
                    if in_loop
                        for p in preheaders
                            push!(target_bbs, p)
                        end
                    end
                end
                for p in target_bbs
                    changed |= emit_deref_assume!(p, inst, size, align)
                end
            end
        end
    end
    return changed
end

# On 1.12+, there was a change to the calling convention where
# an additional argument would be added for the roots, this will
# return the number of roots in the corresponding convention, or
# 0 if it does not apply https://github.com/JuliaLang/julia/pull/55767/files#diff-62cfb2606c6a323a7f26a3eddfa0bf2b819fa33e094561fee09daeb328e3a1e7
function inline_roots_type(@nospecialize(LT::LLVM.LLVMType))::Int
    @static if VERSION <= v"1.12-"
        return 0
    else
        if !(LT isa LLVM.ArrayType || LT isa LLVM.StructType)
            return 0
        end
        tracked = CountTrackedPointers(LT)
        if tracked.count > 0 && !tracked.all
            return Int(tracked.count)
        end
        return 0
    end
end

function inline_roots_type(@nospecialize(T::Type))::Int
    @static if VERSION <= v"1.12-"
        return 0
    else
        if T === Union{}
            return 0
        end
        if GPUCompiler.deserves_argbox(T)
            return 0
        end
        if Base.isabstracttype(T)
            return 0
        end
        if isghostty(T) || Core.Compiler.isconstType(T)
            return 0
        end
        LT = convert(LLVM.LLVMType, T)
        return inline_roots_type(LT)
    end
end

function non_rooted_types(@nospecialize(typ::DataType))
    lRT = convert(LLVMType, typ)
    tracked = CountTrackedPointers(lRT)
    @assert !tracked.derived
    @assert !tracked.all
    @assert tracked.count != 0

    inners = Type[]

    todo = DataType[typ]
    while length(todo) != 0
        cur = popfirst!(todo)

        desc = Base.DataTypeFieldDesc(cur)

        next = DataType[]
        for i in 1:fieldcount(cur)
            styp = typed_fieldtype(cur, i)
            if isghostty(styp)
                push!(inners, styp)
                continue
            end
            if desc[i].isptr
                continue
            end
            if styp isa Union
                push!(inners, styp)
                continue
            end
            if !(styp isa DataType)
                throw(AssertionError(lazy"Non inner datatype: styp=$styp cur=$cur, typ=$typ lRT=$(string(lRT))"))
            end

            if fieldcount(styp) == 0
                push!(inners, styp)
            else
                push!(next, styp)
            end
        end

        for styp in reverse(next)
            pushfirst!(todo, styp)
        end
    end
    return inners
end

function equivalent_rooted_type(@nospecialize(typ::DataType))
    lRT = convert(LLVMType, typ)
    tracked = CountTrackedPointers(lRT)
    @assert !tracked.derived
    @assert !tracked.all
    @assert tracked.count != 0

    inners = Type[]

    todo = Tuple{Type, Bool}[(typ, false)]
    while length(todo) != 0
        cur, final = popfirst!(todo)
        if final
            push!(inners, cur)
            continue
        end

        desc = Base.DataTypeFieldDesc(cur)

        next = Tuple{Type, Bool}[]
        for i in 1:fieldcount(cur)
            styp = typed_fieldtype(cur, i)
            if isghostty(styp)
                continue
            end
            if desc[i].isptr
                push!(next, (styp, true))
                continue
            end
            if styp isa Union
                continue
            end
            if !(styp isa DataType)
                throw(AssertionError(lazy"Non inner datatype: styp=$styp cur=$cur, typ=$typ lRT=$(string(lRT))"))
            end
            push!(next, (styp, false))
        end

        for styp in reverse(next)
            pushfirst!(todo, styp)
        end
    end

    @assert length(inners) == tracked.count

    res = NamedTuple{Enzyme.ntuple_val(Symbol, Val(Int(tracked.count))), Tuple{inners...}}
    res2 = AnyArray(Int(tracked.count))

    @assert convert(LLVMType, res2) == convert(LLVMType, res)
    return res
end

function tuple_non_rooted_types(@nospecialize(typ::DataType))
    return Tuple(non_rooted_types(typ))
end

function tuple_rooted_types(@nospecialize(typ::DataType))
    eq = equivalent_rooted_type(typ)
    if eq <: NamedTuple && length(eq.parameters) >= 2
        return Tuple(eq.parameters[2].parameters)
    end
    return ()
end

struct RemovedParam end

struct ClassifiedCodegen
    typ::LLVM.LLVMType
    i::Int
end

struct ClassifiedArg
    cc::Union{GPUCompiler.ArgumentCC, DataType}
    typ::Type
    arg_i::Int
    codegen::Union{Nothing, ClassifiedCodegen}
    rooted_typ::Union{Nothing, Type}
    rooted_arg_i::Union{Nothing, Int}
    rooted_cc::Union{Nothing, GPUCompiler.ArgumentCC, DataType}
    arg_jl_i::Int
end

function handle_param(
        args::Vector{ClassifiedArg},
        codegen_types::LLVM.FunctionTypeParameterSet,
        @nospecialize(source_typ::Type),
        @nospecialize(rooted_typ::Union{Nothing, Type}),
        source_i::Int,
        orig_i::Int,
        arg_jl_i::Int,
        codegen_i::Int,
        last_cc::Union{Nothing, GPUCompiler.ArgumentCC, DataType},
        parmsRemoved::Vector{UInt64},
        @nospecialize(source_sig::Type),
    )::Tuple{Int, Int, Union{GPUCompiler.ArgumentCC, DataType}}
    if isghostty(source_typ) || Core.Compiler.isconstType(source_typ)
        push!(
            args,
            ClassifiedArg(
                GPUCompiler.GHOST,
                source_typ,
                source_i,
                nothing,
                rooted_typ,
                rooted_typ === nothing ? nothing : (source_i - 1),
                rooted_typ === nothing ? nothing : last_cc,
                arg_jl_i,
            ),
        )
        last_cc = GPUCompiler.GHOST
        return (orig_i, codegen_i, last_cc)
    end

    if in(orig_i - 1, parmsRemoved)
        push!(
            args,
            ClassifiedArg(
                RemovedParam,
                source_typ,
                source_i,
                nothing,
                rooted_typ,
                rooted_typ === nothing ? nothing : (source_i - 1),
                rooted_typ === nothing ? nothing : last_cc,
                arg_jl_i,
            ),
        )
        orig_i += 1
        last_cc = RemovedParam
        return (orig_i, codegen_i, last_cc)
    end

    if codegen_i > length(codegen_types)
        throw(AssertionError(lazy"codegen_i=$codegen_i > length(codegen_types)=$(length(codegen_types)) orig_i=$orig_i, last_cc=$last_cc source_typ=$source_typ rooted_typ=$rooted_typ arg_jl_i=$arg_jl_i parmsRemoved=$parmsRemoved"))
    end

    codegen_typ = codegen_types[codegen_i]

    if codegen_typ isa LLVM.PointerType
        llvm_source_typ = convert(LLVMType, source_typ; allow_boxed = true)
        # pointers are used for multiple kinds of arguments
        # - literal pointer values
        if source_typ <: Ptr || source_typ <: Core.LLVMPtr
            @assert llvm_source_typ == codegen_typ
            push!(
                args,
                ClassifiedArg(
                    GPUCompiler.BITS_VALUE,
                    source_typ,
                    source_i,
                    ClassifiedCodegen(codegen_typ, codegen_i),
                    rooted_typ,
                    rooted_typ === nothing ? nothing : (source_i - 1),
                    rooted_typ === nothing ? nothing : last_cc,
                    arg_jl_i,
                ),
            )
            # - boxed values
            #   XXX: use `deserves_retbox` instead?
            last_cc = GPUCompiler.BITS_VALUE
        elseif llvm_source_typ isa LLVM.PointerType
            if llvm_source_typ != codegen_typ
                throw(AssertionError(lazy"Mismatch codegen type llvm_source_typ=$(string(llvm_source_typ)) codegen_typ=$(string(codegen_typ)) source_i=$source_i source_sig=$source_sig, source_typ=$source_typ, codegen_i=$codegen_i, codegen_types=$(string(codegen_types))"))
            end
            push!(
                args,
                ClassifiedArg(
                    GPUCompiler.MUT_REF,
                    source_typ,
                    source_i,
                    ClassifiedCodegen(codegen_typ, codegen_i),
                    rooted_typ,
                    rooted_typ === nothing ? nothing : (source_i - 1),
                    rooted_typ === nothing ? nothing : last_cc,
                    arg_jl_i,
                ),
            )
            # - references to aggregates
            last_cc = GPUCompiler.MUT_REF
        else
            @assert llvm_source_typ != codegen_typ
            push!(
                args,
                ClassifiedArg(
                    GPUCompiler.BITS_REF,
                    source_typ,
                    source_i,
                    ClassifiedCodegen(codegen_typ, codegen_i),
                    rooted_typ,
                    rooted_typ === nothing ? nothing : (source_i - 1),
                    rooted_typ === nothing ? nothing : last_cc,
                    arg_jl_i,
                ),
            )
            last_cc = GPUCompiler.BITS_REF
        end
    else
        push!(
            args,
            ClassifiedArg(
                GPUCompiler.BITS_VALUE,
                source_typ,
                source_i,
                ClassifiedCodegen(codegen_typ, codegen_i),
                rooted_typ,
                rooted_typ === nothing ? nothing : (source_i - 1),
                rooted_typ === nothing ? nothing : last_cc,
                arg_jl_i,
            ),
        )
        last_cc = GPUCompiler.BITS_VALUE
    end

    codegen_i += 1
    orig_i += 1

    return (orig_i, codegen_i, last_cc)
end

# Modified from GPUCompiler classify_arguments
function classify_arguments(
        @nospecialize(source_sig::Type),
        codegen_ft::LLVM.FunctionType,
        has_sret::Bool,
        has_returnroots::Bool,
        has_swiftself::Bool,
        parmsRemoved::Vector{UInt64},
        mi::Union{Core.MethodInstance, Nothing},
        world::UInt,
    )
    codegen_types = codegen_ft.parameters

    args = ClassifiedArg[]
    codegen_i = 1
    orig_i = 1
    if has_sret
        if !in(orig_i - 1, parmsRemoved)
            codegen_i += 1
        end
        orig_i += 1
    end
    if has_returnroots
        if !in(orig_i - 1, parmsRemoved)
            codegen_i += 1
        end
        orig_i += 1
    end
    if has_swiftself
        if !in(orig_i - 1, parmsRemoved)
            codegen_i += 1
        end
        orig_i += 1
    end

    last_cc::Union{Nothing, GPUCompiler.ArgumentCC, DataType} = nothing
    source_i = 0
    params = (Base.unwrap_unionall(source_sig)::DataType).parameters::Core.SimpleVector
    for (arg_jl_i, raw_typ) in enumerate(params)
        source_typ = raw_typ::Type
        source_i += 1
        rooted_typ = nothing
        orig_i, codegen_i, last_cc = handle_param(args, codegen_types, source_typ, rooted_typ, source_i, orig_i, arg_jl_i, codegen_i, last_cc, parmsRemoved, source_sig)

        roots = inline_roots_type(source_typ)
        if roots != 0
            byref = true
            if last_cc === RemovedParam
                # TODO(wmoses,vchuravy) if a parameter is removed, it is not possible to know if it was byref or not, we will assume it is byref for now.
                # Note that getting this wrong can result in segfaults, invalid IR, or worse.
                GPUCompiler.@safe_warn "TODO: Removed parameter with rooting cannot be known without calling convention. This is a bug which requires a fix in Julia (1.12+) itself"
            elseif last_cc === GPUCompiler.BITS_VALUE
                byref = false
            end
            if byref
                source_i += 1
                rooted_typ = source_typ
                source_typ = equivalent_rooted_type(source_typ)::DataType
                orig_i, codegen_i, last_cc = handle_param(args, codegen_types, source_typ, rooted_typ, source_i, orig_i, arg_jl_i, codegen_i, last_cc, parmsRemoved, source_sig)
            end
        end
    end

    if codegen_i != length(codegen_types) + 1
        ft_str = string(codegen_ft)
        expect_len = codegen_i - 1
        msg = lazy"""expectLen != length(parameters(f))
        $ft_str
        expectLen=$expect_len
        has_swiftself=$has_swiftself
        has_sret=$has_sret
        has_returnroots=$has_returnroots
        source_sig=$source_sig
        parmsRemoved=$parmsRemoved
        """
        if mi === nothing
            throw(AssertionError(msg))
        end
        throw(CallingConventionMismatchError{LazyString}(msg, mi, world))
    end

    return args
end

# Whether Julia's `for_each_uniontype_small` treats the union member `ty` as
# `typeof(Union{})`. Since julia#55508 (1.12) the abstract `Type{Union{}}` takes a selector
# index. Since julia#61915 (1.14) `typeof(Union{})` itself takes this path also. In both
# cases the union does not count as all-unboxed. Julia 1.10 and 1.11 have no such case.
@inline function is_typeofbottom_typealias(@nospecialize(ty))::Bool
    @static if VERSION >= v"1.14-"
        return ty === Core.TypeofBottom || ty === Type{Union{}}
    elseif VERSION >= v"1.12-"
        return ty === Type{Union{}}
    else
        return false
    end
end

# https://github.com/JuliaLang/julia/blob/64378db18b512677fc6d3b012e6d1f02077af191/src/cgutils.cpp#L823
# returns if all unboxed
function for_each_uniontype_small(@nospecialize(f), @nospecialize(ty::Type), counter::Base.RefValue{Int} = Ref(0))
    if counter[] > 127
        return false
    end
    if ty isa Union
        allunbox = for_each_uniontype_small(f, ty.a, counter)
        allunbox &= for_each_uniontype_small(f, ty.b, counter)
        return allunbox
    end
    if is_typeofbottom_typealias(ty)
        # Julia gives this member an index, but the union is not all-unboxed.
        counter[] += 1
        f(Core.TypeofBottom)
        return false
    end
    # https://github.com/JuliaLang/julia/blob/170d6439445c86e640214620dad3423d2bb42337/src/codegen.cpp#L1233
    if is_union_member_unboxed(ty)
        counter[] += 1
        f(ty)
        return true
    end
    return false
end

# Since julia#55045 (1.14.0-DEV.165) a split union also holds members with GC pointers
# unboxed (`!deserves_unionbox`, i.e. `deserves_stack`): a singleton, or a concrete
# immutable type that Julia allocates inline. Their pointers are kept as roots next to
# the union bytes. Before, only pointer-free members were held unboxed.
const UNION_INLINE_ROOTS = VERSION >= v"1.14.0-DEV.165"

# Since julia#64927 (1.15.0-DEV.846, backported to 1.14.0-beta2) the pointer of a split
# union return is non-null if and only if the value is boxed. The selector is the index of
# the type for a boxed value also, or 0 if the type has no index. Before, the selector of
# a boxed value had the box bit `0x80`, and the pointer of an unboxed value had no meaning.
const UNION_BOX_IS_NONNULL = v"1.14.0-beta2" <= VERSION < v"1.15-" || VERSION >= v"1.15.0-DEV.846"

"""
    union_box_selector(k::Integer) -> UInt8

The selector of a boxed value of a split union return. `k` is the 1-based index of the
type of the value in the union, or 0 if the type has no index.
"""
union_box_selector(k::Integer) = UNION_BOX_IS_NONNULL ? UInt8(k) : (0x80 | UInt8(k))

"""
    union_return_isboxed!(B, res) -> LLVM.Value

Return an `i1` that is true if `res`, a `{ptr, i8}` split union return, holds a boxed
value.
"""
function union_return_isboxed!(B::LLVM.IRBuilder, res::LLVM.Value)::LLVM.Value
    if UNION_BOX_IS_NONNULL
        box = extract_value!(B, res, 0)
        return icmp!(B, LLVM.IntPredicate.NE, box, LLVM.null(LLVM.value_type(box)))
    end
    sel = extract_value!(B, res, 1)
    bit = LLVM.ConstantInt(LLVM.value_type(sel), 0x80)
    return icmp!(B, LLVM.IntPredicate.EQ, and!(B, sel, bit), bit)
end

"""
    union_unboxed_selector!(B, res) -> LLVM.Value

Return the selector of `res`, a `{ptr, i8}` split union return, for a comparison with the
1-based indices of the unboxed members. If the value is boxed, the result is not equal to
an index.
"""
function union_unboxed_selector!(B::LLVM.IRBuilder, res::LLVM.Value)::LLVM.Value
    sel = extract_value!(B, res, 1)
    UNION_BOX_IS_NONNULL || return sel
    return select!(B, union_return_isboxed!(B, res), LLVM.ConstantInt(LLVM.value_type(sel), 0), sel)
end

# A split union holds a member unboxed if Julia does not box it (`deserves_unionbox` in
# `codegen.cpp`, the same test as `deserves_argbox`). Before julia#55045 the member also
# had to be free of GC pointers.
@inline function is_union_member_unboxed(@nospecialize(ty))::Bool
    @static if UNION_INLINE_ROOTS
        return ty isa Type && !deserves_argbox(ty)
    else
        return Base.isconcretetype(ty) && !ismutabletype(ty) && Base.datatype_pointerfree(ty)
    end
end

# The number of GC pointers in the inline layout of `T` (`jl_datatype_layout(T)->npointers`).
@inline function datatype_npointers(@nospecialize(T::DataType))::Int
    T.layout == C_NULL && return 0
    return Int(unsafe_load(Ptr{Base.DataTypeLayout}(T.layout)).npointers)
end

"""
    uniontype_small_members(UT) -> (members::Vector{Any}, allunbox::Bool)

Return the members of the union `UT` that a split union holds unboxed, in
`for_each_uniontype_small` order, and `true` if these are all members of `UT`.
"""
function uniontype_small_members(@nospecialize(UT::Type))::Tuple{Vector{Any}, Bool}
    members = Any[]
    allunbox = for_each_uniontype_small(Base.Fix1(push!, members), UT)
    return members, allunbox
end

"""
    union_alloca_info(UT) -> (nbytes, align, roots, allunbox)

Return the data that `union_alloca_type` in Julia's `cgutils.cpp` computes for
a split union `UT`:

- `nbytes`: the size of the union buffer.
- `align`: the alignment of the union buffer.
- `roots`: the number of GC roots.
- `allunbox`: `true` if all members are held unboxed.

A member that only consists of GC pointers lives entirely in the roots, and adds
no bytes. If all members with data are such members, the buffer has one pointer
for each root, as for a `Union` return in `get_specsig_function`.
"""
function union_alloca_info(@nospecialize(UT::Type))::Tuple{Int, Int, Int, Bool}
    nbytes = 0
    align = 0
    roots = 0
    members, allunbox = uniontype_small_members(UT)
    for jlrettype in members
        if !(Base.issingletontype(jlrettype) && isa(jlrettype, DataType))
            dt = jlrettype::DataType
            nb1 = Core.sizeof(dt)::Int
            n_roots = UNION_INLINE_ROOTS ? datatype_npointers(dt) : 0
            if nb1 != n_roots * sizeof(Ptr{Cvoid})
                nbytes = max(nbytes, nb1)
                align = max(align, Int(Base.datatype_alignment(dt)))
            end
            roots = max(roots, n_roots)
        end
    end
    if nbytes == 0 && roots > 0
        nbytes = roots * sizeof(Ptr{Cvoid})
        align = sizeof(Ptr{Cvoid})
    end
    return nbytes, align, roots, allunbox
end

# From https://github.com/JuliaLang/julia/blob/038d31463f0ef744c8308bdbe87339b9c3f0b890/src/cgutils.cpp#L3108
# The size of the union buffer of a `Union` return (`union_bytes` in `get_specsig_function`).
# A struct field of an isbits union stores the same number of bytes of data, then one
# selector byte: the 0-based index of the component in `Base.uniontypes`.
union_alloca_type(@nospecialize(UT::Type)) = union_alloca_info(UT)[1]


# From https://github.com/JuliaLang/julia/blob/e6bf81f39a202eedc7bd4f310c1ab60b5b86c251/src/codegen.cpp#L6447
function is_sret(@nospecialize(jlrettype::Type))
    if jlrettype === Union{}
        # jlrettype == (jl_value_t*)jl_bottom_type
        return false
    elseif Base.isstructtype(jlrettype) &&
            Base.issingletontype(jlrettype) &&
            isa(jlrettype, DataType)
        # jl_is_structtype(jlrettype) && jl_is_datatype_singleton((jl_datatype_t*)jlrettype)
        return false
    elseif jlrettype isa Union # jl_is_uniontype(jlrettype)
        if union_alloca_type(jlrettype) > 0
            # sret, also a regular return here
            return true
        end
        return false
    elseif !GPUCompiler.deserves_retbox(jlrettype)
        rt = convert(LLVMType, jlrettype)
        if !isa(rt, LLVM.VoidType) && GPUCompiler.deserves_sret(jlrettype, rt)
            return true
        end
    end
    return false
end
function is_sret_union(@nospecialize(jlrettype::Type))
    if jlrettype === Union{}
        # jlrettype == (jl_value_t*)jl_bottom_type
        return false
    elseif Base.isstructtype(jlrettype) &&
            Base.issingletontype(jlrettype) &&
            isa(jlrettype, DataType)
        # jl_is_structtype(jlrettype) && jl_is_datatype_singleton((jl_datatype_t*)jlrettype)
        return false
    elseif jlrettype isa Union # jl_is_uniontype(jlrettype)
        if union_alloca_type(jlrettype) > 0
            # sret, also a regular return here
            return true
        end
    end
    return false
end

"""
    is_boxed_inline_union(T) -> Bool

Whether `T` is a union that Julia returns as a box but holds inline in a struct, with a
selector byte. Since Julia 1.12 this is a union of singletons with `Type{Union{}}` or
`typeof(Union{})` as a member, for example `Union{Nothing, Type{Union{}}}`. The box of
such a return cannot be stored as is in a field of type `T`.
"""
function is_boxed_inline_union(@nospecialize(T::Type))::Bool
    T isa Union || return false
    Base.isbitsunion(T) || return false
    return get_return_info(T)[1] === Any
end

# https://github.com/JuliaLang/julia/blob/0a696a3842750fcedca8832bc0aabe9096c7658f/src/codegen.cpp#L6812
function get_return_info(
        @nospecialize(jlrettype::Type),
    )::Tuple{Union{Nothing, Type}, Union{Nothing, Type}, Union{Nothing, Type}}
    sret = nothing
    returnRoots = nothing
    rt = nothing
    if jlrettype === Union{}
        rt = Nothing
    elseif Base.isstructtype(jlrettype) &&
            Base.issingletontype(jlrettype) &&
            isa(jlrettype, DataType)
        rt = Nothing
    elseif jlrettype isa Union
        nbytes, _, roots, allunbox = union_alloca_info(jlrettype)
        if nbytes != 0
            rt = NamedTuple{(Symbol("1"), Symbol("2")), Tuple{Any, UInt8}}
            # Pointer to?, Ptr{NTuple{UInt8, allunbox}
            sret = Ptr{jlrettype}
            # Since julia#55045 the roots of a member that holds GC pointers are
            # returned through a return-roots parameter after the union buffer.
            if roots != 0
                returnRoots = Ptr{AnyArray(roots)}
            end
        elseif allunbox
            rt = UInt8
        else
            rt = Any
        end
    elseif jlrettype <: Tuple && (!isa(jlrettype, DataType) || in(Any, jlrettype.parameters))
        # A tuple that is not fully concrete (a UnionAll such as
        # `Tuple{Vararg{Any, N}} where N`, or one with an `Any` element) is
        # returned boxed.
        rt = Any
    elseif !GPUCompiler.deserves_retbox(jlrettype)
        lRT = convert(LLVMType, jlrettype)
        if !isa(lRT, LLVM.VoidType) && GPUCompiler.deserves_sret(jlrettype, lRT)
            sret = Ptr{jlrettype}
            tracked = CountTrackedPointers(lRT)
            @assert !tracked.derived
            if tracked.count != 0 && !tracked.all
                returnRoots = Ptr{AnyArray(Int(tracked.count))}
            end
        else
            rt = jlrettype
        end
    else
        # retbox
        rt = Ptr{jlrettype}
    end

    return (rt, sret, returnRoots)
end

return_roots_count(@nospecialize(rt::Type))::Int = length(eltype(rt).parameters[1])::Int

# Julia 1.14 (julia#62001): only `Core.TypeEgal{T}` is a ghost in specsig; `Type{T}` is boxed.
import EnzymeCore: TypeEgal

# From https://github.com/JuliaLang/julia/blob/81813164963f38dcd779d65ecd222fad8d7ed437/src/cgutils.cpp#L570
@inline function isghostty(@nospecialize(ty))
    if ty === Union{}
        return true
    end
    if Base.isconcretetype(ty) && !ismutabletype(ty)
        if Core.sizeof(ty) == 0
            return true
        end
        # TODO consider struct_to_llvm ?
    end
    return false
end

struct Tape{TapeTy, ShadowTy, ResT}
    internal_tape::TapeTy
    shadow_return::ShadowTy
end


@inline any_jltypes(::Type{Nothing}) = false
@inline any_jltypes(::Type{T}) where {T <: AbstractFloat} = false
@inline any_jltypes(::Type{T}) where {T <: Integer} = false
@inline any_jltypes(::Type{T}) where {T <: Enum} = false
@inline any_jltypes(::Type{Complex{T}}) where {T} = any_jltypes(T)
@inline any_jltypes(::Type{Tuple{}}) = false
@inline any_jltypes(::Type{NTuple{Size, T}}) where {Size, T} = any_jltypes(T)
@inline any_jltypes(::Type{Core.LLVMPtr{T, Addr}}) where {T, Addr} = 10 <= Addr <= 12
@inline any_jltypes(::Type{Any}) = true
@inline any_jltypes(::Type{NamedTuple{A, B}}) where {A, B} =
    any(any_jltypes(b) for b in B.parameters)
@inline any_jltypes(::Type{T}) where {T <: Tuple} = any(any_jltypes(b) for b in T.parameters)

const WideIntWidths = [256, 512, 1024, 2048]

let
    for n in WideIntWidths
        let T = Symbol(:UInt, n)
            eval(
                quote
                    primitive type $T <: Unsigned $n end
                end
            )
        end
    end
end

function jl_set_typeof(v::Ptr{Cvoid}, @nospecialize(T::Type))
    tag = reinterpret(Ptr{Any}, reinterpret(UInt, v) - 8)
    Base.unsafe_store!(tag, T) # set tag
    return nothing
end

@generated function splatnew(::Type{T}, args::TT) where {T, TT <: Tuple}
    return quote
        Base.@_inline_meta
        $(Expr(:splatnew, :T, :args))
    end
end

@inline remove_innerty(::Type{<:Const}) = Const
@inline remove_innerty(::Type{<:Active}) = Active
@inline remove_innerty(::Type{<:Duplicated}) = Duplicated
@inline remove_innerty(::Type{<:DuplicatedNoNeed}) = DuplicatedNoNeed
@inline remove_innerty(::Type{<:BatchDuplicated}) = Duplicated
@inline remove_innerty(::Type{<:BatchDuplicatedNoNeed}) = DuplicatedNoNeed
@inline remove_innerty(::Type{<:MixedDuplicated}) = MixedDuplicated
@inline remove_innerty(::Type{<:BatchMixedDuplicated}) = MixedDuplicated

@inline function is_memory_instance(@nospecialize(obj))
    @static if VERSION < v"1.11"
        return false
    else
        if obj isa Memory
            return obj === typeof(obj).instance
        end
        return false
    end
end
