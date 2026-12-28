# The shadow to store, in forward mode, in place of the inactive value `x`: `x` with the
# differentiable data it stores inline zeroed. What `x` refers to is not copied: a reference
# (and a value without fields, like a pointer) is its own shadow, which is how runtime
# activity marks the memory it refers to as inactive. Without runtime activity that memory
# would be read as its own derivative, hence the error.
function fwd_inactive_field(x::T, rta::Bool) where {T}
    state = active_reg_nothrow(T)
    if state == AnyState
        return x
    elseif state == ActiveState
        return Enzyme.make_zero(x)
    elseif !rta
        throw(
            EnzymeRuntimeActivityError{String, Nothing, Nothing}(
                "Error cannot store inactive but differentiable variable " * string(x) * " into active tuple",
                nothing,
                nothing,
            ),
        )
    elseif ismutabletype(T) || fieldcount(T) == 0
        return x
    end
    # An immutable struct or tuple: once a field is undefined, so are those after it.
    nf = fieldcount(T)
    flds = Vector{Any}(undef, nf)
    for i in 1:nf
        if !isdefined(x, i)
            nf = i - 1
            break
        end
        fld = getfield(x, i)
        flds[i] = Base.allocatedinline(fieldtype(T, i)) ? fwd_inactive_field(fld, true) : fld
    end
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, flds, nf)::T
end

# Whether `fwd_inactive_field(x, rta)` is known to be `x` itself for the value `x` of `v`,
# from its type. Unless all its values are inactive, only a concrete type tells what they
# store, where a field of an isbits `Union` type is stored inline (`UnionSret`).
function fwd_inactive_field_isidentity(v::LLVM.Value, rta::Bool, enzyme_ctx::EnzymeContext, world::UInt)
    found, T = abs_typeof(v, enzyme_ctx, true)
    found || return false
    state = active_reg(T, world; UnionSret = true)
    return state == AnyState || (rta && state == DupState && Base.isconcretetype(T))
end

@generated function create_shadow_ret(::Val{atup}, ::Val{aref}, primarg::PT, batchshadowarg::BSA, ::Val{RuntimeActivity}) where {atup, aref, PT, BSA, RuntimeActivity}
    if aref == AnyState
        return quote
            Base.@_inline_meta
            primarg
        end
    else
        if !atup
            if (aref == DupState || aref == MixedState) &&
                    if RuntimeActivity
                    return quote
                        Base.@_inline_meta
                        primarg
                    end
                else
                    return quote
                        Base.@_inline_meta
                        throw(
                            EnzymeRuntimeActivityError{String, Nothing, Nothing}(
                                "Error cannot store inactive but differentiable variable " * string(primarg) * " into active tuple",
                                nothing,
                                nothing
                            )
                        )
                    end
                end
            end
        end
        if aref == DupState

            if batchshadowarg === Nothing && primarg !== Nothing
                # in this case the arg is inactive [as we passed nothing for the shadow].
                # However, we still have to return a duplicated value, as it is required by type.
                if RuntimeActivity
                    return quote
                        Base.@_inline_meta
                        primarg
                    end
                else
                    return quote
                        Base.@_inline_meta
                        throw(
                            EnzymeRuntimeActivityError{String, Nothing, Nothing}(
                                "Error cannot store inactive but differentiable variable " * string(primarg) * " into active tuple",
                                nothing,
                                nothing
                            )
                        )
                    end
                end
            else
                return quote
                    Base.@_inline_meta
                    batchshadowarg
                end
            end
        else
            if batchshadowarg === Nothing && primarg !== Nothing
                # in this case the arg is inactive [as we passed nothing for the shadow].
                # However, we still have to return a duplicated value, as it is required by type.
                if aref == ActiveState
                    return quote
                        Enzyme.make_zero(primarg)
                    end
                else
                    return quote
                        Base.@_inline_meta
                        throw(
                            EnzymeRuntimeActivityError{String, Nothing, Nothing}(
                                "Error cannot store inactive but differentiable variable " * string(primarg) * " into active tuple",
                                nothing,
                                nothing
                            )
                        )
                    end
                end
            else
                return quote
                    Base.@_inline_meta
                    batchshadowarg[]
                end
            end
        end
    end

    if atup && aref != AnyState
        @assert PT !== DataType
        if aref == ActiveState
            return quote
                Base.@_inline_meta
                Active(primarg)
            end
        elseif aref == MixedState
            if Width == 1
                return quote
                    Base.@_inline_meta
                    MixedDuplicated(primarg, shadowarg)
                end
            else
                return quote
                    Base.@_inline_meta
                    BatchMixedDuplicated(primarg, shadowarg)
                end
            end
        else
            if Width == 1
                return quote
                    Base.@_inline_meta
                    Duplicated(primarg, shadowarg)
                end
            else
                return quote
                    Base.@_inline_meta
                    BatchDuplicated(primarg, shadowarg)
                end
            end
        end
    else
        return quote
            Base.@_inline_meta
            Const(primarg)
        end
    end
end

function body_construct_augfwd(
        N,
        RuntimeActivity,
        Width,
        primtypes,
        active_refs,
        primargs,
        batchshadowargs,
        tuple,
        @nospecialize(NewType::Union{Nothing, Type})
    )
    shadow_rets = Vector{Expr}[]
    results = Expr[
        quote
            $(active_refs...)
        end,
    ]
    @assert length(primtypes) == N
    @assert length(primargs) == N
    @assert length(batchshadowargs) == N
    for i in 1:N
        @assert length(batchshadowargs[i]) == Width
        shadow_rets_i = Expr[]
        aref = Symbol("active_ref_$i")
        for w in 1:Width
            sref = Symbol("sub_shadow_" * string(i) * "_" * string(w))
            expr = Expr(:call, create_shadow_ret, :(Val(ActivityTup[$i])), :(Val($aref)), primargs[i], batchshadowargs[i][w], Val(RuntimeActivity))
            push!(shadow_rets_i, expr)
        end
        push!(shadow_rets, shadow_rets_i)
    end

    ref_syms = Expr[]
    res_syms = Symbol[]
    for w in 1:Width
        sres = Symbol("result_$w")
        combined = Expr[]
        for i in 1:N
            push!(combined, shadow_rets[i][w])
        end
        if tuple
            push!(results, Expr(:(=), sres, Expr(:tuple, combined...)))
        else
            push!(results, Expr(:(=), sres, Expr(:new, :NewType, combined...)))
        end
        push!(ref_syms, Expr(:call, Ref, sres))
        push!(res_syms, sres)
    end

    # Mutable structs are DupState overall: their shadow must be a plain shadow
    # object, not a MixedState-style RefValue, to match what downstream consumers
    # derive from active_reg_nothrow of the result type.
    wrapcond = :any_mixed
    if !tuple && ismutabletype(NewType)
        wrapcond = false
    end

    if Width == 1
        push!(
            results,
            quote
                if $wrapcond
                    $(ref_syms[1])
                else
                    $(res_syms[1])
                end
            end
        )
    else
        push!(
            results, quote
                if $wrapcond
                    ReturnType(($(ref_syms...),))
                else
                    ReturnType(($(res_syms...),))
                end
            end
        )
    end

    return Expr(:block, results...)
end


function body_construct_rev(
        N,
        Width,
        primtypes,
        active_refs,
        primargs,
        batchshadowargs,
        dfns,
        tuple,
        @nospecialize(NewType::Union{Nothing, Type})
    )
    outs = Vector{Expr}(undef, N * Width)
    for i in 1:N
        for w in 1:Width
            tsym = Symbol("tval_$w")
            expr = if tuple
                :($tsym[$i])
            else
                :(getfield($tsym, $i))
            end
            shad = batchshadowargs[i][w]
            prim = primargs[i]

            out = :(
                # Inactive argument, don't need to update anything
                if !($shad === nothing && $prim !== nothing)
                    if $(Symbol("active_ref_$i")) == MixedState ||
                            $(Symbol("active_ref_$i")) == ActiveState
                        if $shad isa Base.RefValue
                            $shad[] = recursive_add($shad[], $expr, identity, guaranteed_nonactive)
                        else
                            throw(EnzymeNonScalarReturnException($shad, ""))
                        end
                    end
                end
            )
            @inbounds outs[(i - 1) * Width + w] = out
        end
    end

    tapes = Vector{Expr}(undef, Width)
    @inbounds tapes[1] = if !tuple && ismutabletype(NewType)
        :(tval_1 = tape)
    else
        :(tval_1 = tape[])
    end
    for w in 2:Width
        sym = Symbol("tval_$w")
        df = dfns[w]
        @inbounds tapes[w] = if !tuple && ismutabletype(NewType)
            :($sym = $df)
        else
            :($sym = $df[])
        end
    end

    return quote
        $(active_refs...)

        if any_mixed
            $(tapes...)
            $(outs...)
        end
        return nothing
    end
end


function body_runtime_tuple_rev(N, Width, primtypes, active_refs, primargs, batchshadowargs, dfns)
    return body_construct_rev(N, Width, primtypes, active_refs, primargs, batchshadowargs, dfns, true, nothing)
end

function body_runtime_newstruct_rev(
        N,
        Width,
        primtypes,
        active_refs,
        primargs,
        batchshadowargs,
        dfns,
        @nospecialize(NewType::Union{Nothing, Type})
    )
    return body_construct_rev(N, Width, primtypes, active_refs, primargs, batchshadowargs, dfns, false, NewType)
end


function body_runtime_tuple_augfwd(
        N,
        RuntimeActivity::Bool,
        Width,
        primtypes,
        active_refs,
        primargs,
        batchshadowargs,
    )
    return body_construct_augfwd(N, RuntimeActivity, Width, primtypes, active_refs, primargs, batchshadowargs, true, nothing)
end

@generated function runtime_tuple_augfwd(
        activity::Type{Val{ActivityTup}},
        rta::Val{RuntimeActivity},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        RT::Val{ReturnType},
        allargs...,
    )::ReturnType where {ActivityTup, MB, RuntimeActivity, Width, ReturnType}
    N = div(length(allargs), Width + 1)
    primargs, _, primtypes, _, _, wrapped, batchshadowargs, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs; func = false, mixed_or_active = true)
    return body_runtime_tuple_augfwd(
        N,
        RuntimeActivity,
        Width,
        primtypes,
        active_refs,
        primargs,
        batchshadowargs,
    )
end


function func_runtime_tuple_rev(N, Width)
    primargs, _, primtypes, allargs, typeargs, wrapped, batchshadowargs, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width; mixed_or_active = true)
    body =
        body_runtime_tuple_rev(N, Width, primtypes, active_refs, primargs, batchshadowargs, dfns)

    return quote
        function runtime_tuple_rev(
                activity::Type{Val{ActivityTup}},
                width::Val{$Width},
                ModifiedBetween::Val{MB},
                tape::TapeType,
                $(allargs...),
            ) where {ActivityTup, MB, TapeType, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_tuple_rev(
        activity::Type{Val{ActivityTup}},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        tape::TapeType,
        allargs...,
    ) where {ActivityTup, MB, Width, TapeType}
    N = div(length(allargs), Width + 1)
    primargs, _, primtypes, _, _, wrapped, batchshadowargs, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs; mixed_or_active = true)
    return body_runtime_tuple_rev(
        N,
        Width,
        primtypes,
        active_refs,
        primargs,
        batchshadowargs,
        dfns
    )
end


function body_runtime_newstruct_augfwd(
        N,
        RuntimeActivity,
        Width,
        primtypes,
        active_refs,
        primargs,
        batchshadowargs,
        @nospecialize(NewType::Type)
    )
    return body_construct_augfwd(
        N,
        RuntimeActivity,
        Width,
        primtypes,
        active_refs,
        primargs,
        batchshadowargs,
        false,
        NewType
    )
end

@generated function runtime_newstruct_augfwd(
        activity::Type{Val{ActivityTup}},
        rta::Val{RuntimeActivity},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        ::Type{NewType},
        RT::Val{ReturnType},
        allargs...,
    )::ReturnType where {ActivityTup, MB, RuntimeActivity, Width, ReturnType, NewType}
    N = div(length(allargs), Width + 1)
    primargs, _, primtypes, _, _, wrapped, batchshadowargs, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs; mixed_or_active = true)
    return body_runtime_newstruct_augfwd(
        N,
        RuntimeActivity,
        Width,
        primtypes,
        active_refs,
        primargs,
        batchshadowargs,
        NewType
    )
end

@generated function runtime_newstruct_rev(
        activity::Type{Val{ActivityTup}},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        ::Type{NewStruct},
        tape::TapeType,
        allargs...,
    ) where {ActivityTup, MB, Width, NewStruct, TapeType}
    N = div(length(allargs), Width + 1)
    primargs, _, primtypes, _, _, wrapped, batchshadowargs, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs; mixed_or_active = true)
    return body_runtime_newstruct_rev(
        N,
        Width,
        primtypes,
        active_refs,
        primargs,
        batchshadowargs,
        dfns,
        NewStruct
    )
end

set_fn_max_args(runtime_newstruct_augfwd)
set_fn_max_args(runtime_newstruct_rev)
set_fn_max_args(runtime_tuple_augfwd)
set_fn_max_args(runtime_tuple_rev)


# returns if legal and completed
function newstruct_common(run, offset, B, orig, gutils, normalR, shadowR, enzyme_ctx::EnzymeContext)
    width = get_width(gutils)

    world = enzyme_world()

    @assert is_constant_value(gutils, orig.operands[offset])
    ops = @view orig.arguments[(offset + 1):end]
    icvs = [is_constant_value(gutils, v) for v in ops]
    abs_partial = [abs_typeof(v, enzyme_ctx, true) for v in ops]
    abs = [abs_typeof(v, enzyme_ctx) for v in ops]
    legalRT, structRT = abs_typeof(orig, enzyme_ctx)

    @assert length(icvs) == length(abs)
    for (icv, (found_partial, typ_partial, byref_partial), (found, typ, byref), idx) in
        zip(icvs, abs_partial, abs, 1:length(ops))
        # Constants not handled unless known inactive from type
        if icv
            if !found_partial
                return false
            end
            if !get_runtime_activity(gutils)
                if !guaranteed_const_nongen(typ_partial, world)
                    return false
                end
            else
                # In the special case of runtime activity if the argument is constant,
                # we still support that, storing the constant value into the struct, so
                # long as the struct element we are storing itself contains no direct
                # active data [aka is pure duplicated, or const], since we will then
                # still preserve the primal === shadow pointer relationships for anything
                # stored.
                if !guaranteed_nonactive(typ_partial, world; AbstractIsMixed = true)
                    bypass = false
                    if legalRT
                        desc = Base.DataTypeFieldDesc(structRT)
                        if desc[idx].isptr
                            bypass = true
                        end
                    end
                    if !bypass
                        return false
                    end
                end
            end
        else
            # if any active [e.g. ActiveState / MixedState] data could exist
            # err
            if !found_partial
                return false
            end
            if !guaranteed_nonactive(typ_partial, world; AbstractIsMixed = true)
                return false
            end
        end
    end

    if !run
        return true
    end

    shadowsin = LLVM.Value[invert_pointer(gutils, o, B) for o in @view orig.arguments[offset:end]]
    if width == 1
        if offset != 1
            pushfirst!(shadowsin, orig.operands[1])
        end

        shadowres = LLVM.call!(B, orig.called_type, orig.called_operand, shadowsin)
        shadowres.callconv = orig.callconv
    else
        shadowres =
            UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            args = LLVM.Value[extract_value!(B, s, idx - 1) for s in shadowsin]
            if offset != 1
                pushfirst!(args, orig.operands[1])
            end
            tmp = LLVM.call!(B, orig.called_type, orig.called_operand, args)
            tmp.callconv = orig.callconv
            shadowres = insert_value!(B, shadowres, tmp, idx - 1)
        end
    end
    unsafe_store!(shadowR, shadowres.ref)
    return true
end

function common_newstruct_cabi_fwd(B, orig, gutils, shadowR)
    width = get_width(gutils)
    head = new_from_original(gutils, orig.arguments[1])
    args_const = is_constant_value(gutils, orig.arguments[2])
    na = new_from_original(gutils, orig.arguments[3])

    shadow_args = args_const ? new_from_original(gutils, orig.arguments[2]) :
        invert_pointer(gutils, orig.arguments[2], B)
    valTys = API.CValueType[
        API.VT_Primal,
        args_const ? API.VT_Primal : API.VT_Shadow,
        API.VT_Primal,
    ]

    shadowres = width == 1 ? nothing :
        UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
    for idx in 1:width
        a2 = (args_const || width == 1) ? shadow_args : extract_value!(B, shadow_args, idx - 1)
        tmp = call_samefunc_with_inverted_bundles!(
            B, gutils, orig, LLVM.Value[head, a2, na], valTys, false,
        )
        tmp.callconv = orig.callconv
        shadowres = width == 1 ? tmp : insert_value!(B, shadowres, tmp, idx - 1)
    end
    unsafe_store!(shadowR, shadowres.ref)
    return false
end

# Whether what `orig` constructs is known to be immutable.
function newstruct_isimmutable(is_tuple::Bool, orig::LLVM.CallInst, offset::Int, enzyme_ctx::EnzymeContext)
    is_tuple && return true
    legal, T = absint(orig.arguments[offset], enzyme_ctx, true, false, true) #=partial, istracked, typetag=#
    (legal && T isa Type) || return false
    T = Base.unwrap_unionall(T)
    return T isa DataType && !Base.isabstracttype(T) && !ismutabletype(T)
end

# The function `(primal, inactive, head, primals..., shadows...)` that returns the shadow of
# what `orig` constructs under runtime activity (see `newstruct_rta_fwd!`): the `primal` if
# `inactive`, and otherwise what `orig` constructs from the `shadows`, where the shadow of
# operand `k` first goes through `fwd_inactive_field` if it is its primal and `tozero[k]`.
function newstruct_rta_fwd_function(orig::LLVM.CallInst, offset::Int, tozero::Vector{Bool})
    T_ops = LLVM.LLVMType[op.value_type for op in @view orig.arguments[(offset + 1):end]]
    n = length(T_ops)
    FT = LLVM.FunctionType(
        orig.value_type,
        LLVM.LLVMType[orig.value_type, LLVM.Int1Type(), orig.arguments[offset].value_type, T_ops..., T_ops...],
    )
    fn = LLVM.Function(orig.parent.parent.parent, "julia.enzyme.newstruct_fwd", FT)
    fn.linkage = LLVM.Linkage.Internal
    push!(fn.function_attributes, EnumAttribute(:alwaysinline))
    params = collect(fn.parameters)
    primal, inactive, head = params[1], params[2], params[3]
    primals, shadows = params[4:(3 + n)], params[(4 + n):(3 + 2 * n)]

    builder = IRBuilder()
    position!(builder, LLVM.at_end(BasicBlock(fn, "entry")))
    inactive_bb = BasicBlock(fn, "inactive")
    active_bb = BasicBlock(fn, "active")
    br!(builder, inactive, inactive_bb, active_bb)
    position!(builder, LLVM.at_end(inactive_bb))
    ret!(builder, primal)

    position!(builder, LLVM.at_end(active_bb))
    args = LLVM.Value[]
    if offset != 1
        push!(args, orig.operands[1])
    end
    push!(args, head)
    for k in 1:n
        shadow = shadows[k]
        if tozero[k]
            from_bb = builder.insert_block
            zero_bb = BasicBlock(fn, "zero")
            next_bb = BasicBlock(fn, "next")
            br!(builder, icmp!(builder, LLVM.IntPredicate.EQ, primals[k], shadow), zero_bb, next_bb)
            position!(builder, LLVM.at_end(zero_bb))
            zeroed = emit_apply_generic!(
                builder, LLVM.Value[unsafe_to_llvm(builder, fwd_inactive_field), primals[k], unsafe_to_llvm(builder, true)],
            )
            br!(builder, next_bb)
            position!(builder, LLVM.at_end(next_bb))
            shadow = phi!(builder, T_ops[k])
            append!(LLVM.incoming(shadow), [(shadows[k], from_bb), (zeroed, zero_bb)])
        end
        push!(args, shadow)
    end
    res = LLVM.call!(builder, orig.called_type, orig.called_operand, args)
    res.callconv = orig.callconv
    ret!(builder, res)
    return fn
end

# The shadow of what `orig` constructs under runtime activity, where an operand is inactive
# if its shadow is its primal, as that of a constant operand is.
# - If what is constructed is known to be immutable and every operand is inactive in every
#   lane, the shadow is the primal: this marks the result as inactive in turn, and nothing
#   is zeroed or allocated. All the lanes or none, since not every user of a batch of
#   shadows tells its lanes apart.
# - Otherwise the shadow is constructed from the shadows of the operands, where that of an
#   inactive operand is what `fwd_inactive_field` makes of it.
# Which of the two it is, is only known when the code runs, and a rule cannot branch within
# the block it emits into: the choice is made in a function of its own, which is inlined.
function newstruct_rta_fwd!(B, orig, gutils, is_tuple::Bool, offset, head, primals, icvs)
    enzyme_ctx = enzyme_context()
    world = enzyme_world()
    width = get_width(gutils)
    ops = @view orig.arguments[(offset + 1):end]

    # The shadow of each operand in each lane, which for a constant operand is its primal.
    lanes = [LLVM.Value[] for _ in 1:width]
    for (k, op) in enumerate(ops)
        shadow = icvs[k] ? primals[k] : invert_pointer(gutils, op, B)
        for idx in 1:width
            push!(lanes[idx], icvs[k] || width == 1 ? shadow : extract_value!(B, shadow, idx - 1))
        end
    end

    immutable = newstruct_isimmutable(is_tuple, orig, offset, enzyme_ctx)
    inactive = LLVM.ConstantInt(LLVM.Int1Type(), immutable)
    if immutable
        for lane in lanes, k in eachindex(primals)
            if !icvs[k]
                inactive = and!(B, inactive, icmp!(B, LLVM.IntPredicate.EQ, primals[k], lane[k]))
            end
        end
    end

    tozero = Bool[!fwd_inactive_field_isidentity(op, true, enzyme_ctx, world) for op in ops]
    fn = newstruct_rta_fwd_function(orig, offset, tozero)
    primal = new_from_original(gutils, orig)
    shadowres = width == 1 ? nothing :
        UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
    for idx in 1:width
        tmp = LLVM.call!(B, fn.function_type, fn, LLVM.Value[primal, inactive, head, primals..., lanes[idx]...])
        debug_from_orig!(gutils, tmp, orig)
        # `B` inserts above the primal, which the call takes: move the primal above the first one.
        idx == 1 && API.moveBefore(primal, tmp, B)
        shadowres = width == 1 ? tmp : insert_value!(B, shadowres, tmp, idx - 1)
    end
    return shadowres
end

function common_newstruct_fwd(is_tuple::Bool, is_structt::Bool, offset, B, orig, gutils, normalR, shadowR)
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return true
    end

    # C-ABI `ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, args_ptr, na)` /
    # `ccall(:jl_f_tuple, ...)` pass a raw `Ptr{Any}` and `UInt32` instead of boxed fields.
    if !is_structt && offset == 1 && orig.callconv != 37
        return common_newstruct_cabi_fwd(B, orig, gutils, shadowR)
    end

    enzyme_ctx = enzyme_context()
    world = enzyme_world()
    width = get_width(gutils)
    rta = get_runtime_activity(gutils)

    head = new_from_original(gutils, orig.arguments[offset])
    ops = @view orig.arguments[(offset + 1):end]
    icvs = Bool[is_constant_value(gutils, v) for v in ops]
    primals = LLVM.Value[new_from_original(gutils, o) for o in ops]

    if rta
        shadowres = newstruct_rta_fwd!(B, orig, gutils, is_tuple, offset, head, primals, icvs)
        unsafe_store!(shadowR, shadowres.ref)
        return false
    end

    # Without runtime activity, the shadow of each operand. That of a constant operand is the
    # same in every lane: its primal, with the differentiable data it stores inline zeroed
    # (`fwd_inactive_field`).
    shadows = LLVM.Value[]
    for (k, op) in enumerate(ops)
        if !icvs[k]
            push!(shadows, invert_pointer(gutils, op, B))
        elseif fwd_inactive_field_isidentity(op, false, enzyme_ctx, world)
            push!(shadows, primals[k])
        else
            zeroed = emit_apply_generic!(
                B, LLVM.Value[unsafe_to_llvm(B, fwd_inactive_field), primals[k], unsafe_to_llvm(B, false)],
            )
            debug_from_orig!(gutils, zeroed, orig)
            push!(shadows, zeroed)
        end
    end

    shadowres = width == 1 ? nothing :
        UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
    for idx in 1:width
        args = LLVM.Value[]
        if offset != 1
            push!(args, orig.operands[1])
        end
        push!(args, head)
        for k in eachindex(ops)
            push!(args, icvs[k] || width == 1 ? shadows[k] : extract_value!(B, shadows[k], idx - 1))
        end
        tmp = LLVM.call!(B, orig.called_type, orig.called_operand, args)
        tmp.callconv = orig.callconv
        shadowres = width == 1 ? tmp : insert_value!(B, shadowres, tmp, idx - 1)
    end

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

function common_newstructv_fwd(offset, B, orig, gutils, normalR, shadowR)
    return common_newstruct_fwd(false, false, offset, B, orig, gutils, normalR, shadowR)
end

function common_newstructv_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)::Bool
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    if !newstruct_common(true, offset, B, orig, gutils, normalR, shadowR, enzyme_ctx) #=run=#
        normal =
            (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) :
            nothing
        shadow =
            (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) :
            nothing

        T_jlvalue = LLVM.StructType(LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)


        width = get_width(gutils)

        sret = generic_setup(
            orig,
            runtime_newstruct_augfwd,
            width == 1 ? Any : AnyArray(Int(width)),
            gutils,
            offset,
            B,
            false, enzyme_ctx;
            firstconst = true,
            endcast = false,
            firstconst_after_tape = true,
            runtime_activity = true,
            strong_zero = false
        ) #=start=#

        if width == 1
            shadow = sret
        else
            AT = LLVM.ArrayType(T_prjlvalue, Int(width))
            llty = convert(LLVMType, AnyArray(Int(width)))
            cal = sret
            cal = LLVM.addrspacecast!(B, cal, LLVM.PointerType(T_jlvalue, Derived))
            cal = LLVM.pointercast!(B, cal, LLVM.PointerType(llty, Derived))
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    cal,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i - 1)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)

        unsafe_store!(tapeR, sret.ref)
        return false
    end

    return false
end

function common_newstructv_rev(offset, B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig)
        return true
    end
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )
    needsPrimal = needsPrimalP[] != 0
    needsShadow = needsShadowP[] != 0

    if !needsShadow
        return
    end

    if !newstruct_common(false, offset, B, orig, gutils, nothing, nothing, enzyme_ctx) #=shadowR=#
        @assert tape !== C_NULL
        width = get_width(gutils)
        generic_setup(
            orig,
            runtime_newstruct_rev,
            Nothing,
            gutils,
            offset,
            B,
            true, enzyme_ctx;
            firstconst = true,
            tape,
            firstconst_after_tape = true,
            runtime_activity = false,
            strong_zero = false
        ) #=start=#
    end

    return nothing
end

function common_f_tuple_fwd(offset, B, orig, gutils, normalR, shadowR)
    return common_newstruct_fwd(true, false, offset, B, orig, gutils, normalR, shadowR)
end

function common_f_tuple_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)::Bool
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return true
    end

    if !newstruct_common(true, offset, B, orig, gutils, normalR, shadowR, enzyme_ctx) #=run=#
        normal =
            (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) :
            nothing
        shadow =
            (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) :
            nothing

        T_jlvalue = LLVM.StructType(LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)


        width = get_width(gutils)

        sret = generic_setup(
            orig,
            runtime_tuple_augfwd,
            width == 1 ? Any : AnyArray(Int(width)),
            gutils,
            offset + 1,
            B,
            false, enzyme_ctx;
            endcast = false,
            runtime_activity = true,
            strong_zero = false
        ) #=start=#

        if width == 1
            shadow = sret
        else
            AT = LLVM.ArrayType(T_prjlvalue, Int(width))
            llty = convert(LLVMType, AnyArray(Int(width)))
            cal = sret
            cal = LLVM.addrspacecast!(B, cal, LLVM.PointerType(T_jlvalue, Derived))
            cal = LLVM.pointercast!(B, cal, LLVM.PointerType(llty, Derived))
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    cal,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i - 1)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)

        unsafe_store!(tapeR, sret.ref)

    end
    return false
end

function common_f_tuple_rev(offset, B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )
    needsPrimal = needsPrimalP[] != 0
    needsShadow = needsShadowP[] != 0

    if !needsShadow
        return
    end

    if is_constant_value(gutils, orig)
        return true
    end

    if !newstruct_common(false, offset, B, orig, gutils, nothing, nothing, enzyme_ctx) #=shadowR=#
        @assert tape !== C_NULL
        width = get_width(gutils)
        tape2 = if width != 1
            res = LLVM.Value[]

            T_jlvalue = LLVM.StructType(LLVMType[])
            T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

            AT = LLVM.ArrayType(T_prjlvalue, Int(width))
            llty = convert(LLVMType, AnyArray(Int(width)))
            cal = tape
            cal = LLVM.addrspacecast!(B, cal, LLVM.PointerType(T_jlvalue, Derived))
            cal = LLVM.pointercast!(B, cal, LLVM.PointerType(llty, Derived))
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))

            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    cal,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i - 1)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                push!(res, ld)
            end
            res
        else
            tape
        end
        generic_setup(
            orig,
            runtime_tuple_rev,
            Nothing,
            gutils,
            offset + 1,
            B,
            true, enzyme_ctx;
            tape = tape2,
            runtime_activity = false,
            strong_zero = false
        ) #=start=#
    end
    return nothing
end


@register_fwd function f_tuple_fwd(B, orig, gutils, normalR, shadowR)
    common_f_tuple_fwd(1, B, orig, gutils, normalR, shadowR)
end

@register_aug function f_tuple_augfwd(B, orig, gutils, normalR, shadowR, tapeR)::Bool
    common_f_tuple_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function f_tuple_rev(B, orig, gutils, tape)
    common_f_tuple_rev(1, B, orig, gutils, tape)
    return nothing
end

@register_fwd function new_structv_fwd(B, orig, gutils, normalR, shadowR)
    common_newstructv_fwd(1, B, orig, gutils, normalR, shadowR)
end

@register_aug function new_structv_augfwd(B, orig, gutils, normalR, shadowR, tapeR)::Bool
    common_newstructv_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function new_structv_rev(B, orig, gutils, tape)
    common_newstructv_rev(1, B, orig, gutils, tape)
    return nothing
end

@register_fwd function new_structt_fwd(B, orig, gutils, normalR, shadowR)
    return common_newstruct_fwd(false, true, 1, B, orig, gutils, normalR, shadowR)
end

@register_aug function new_structt_augfwd(B, orig, gutils, normalR, shadowR, tapeR)::Bool
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    width = get_width(gutils)

    @assert is_constant_value(gutils, orig.operands[1])
    if is_constant_value(gutils, orig.operands[2])
        emit_error(
            B,
            orig,
            "Enzyme: Not yet implemented, mixed activity for jl_new_struct_t" *
                string(orig),
        )
    end

    shadowsin = invert_pointer(gutils, orig.operands[2], B)
    if width == 1
        vals = [new_from_original(gutils, orig.operands[1]), val_from_byref_if_mixed(B, gutils, orig.operands[2], shadowsin, enzyme_ctx)]
        shadowres = LLVM.call!(B, orig.called_type, orig.called_operand, vals)
        shadowres.callconv = orig.callconv
        shadowres = byref_from_val_if_mixed(B, shadowres, enzyme_ctx)
    else
        shadowres =
            UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            vals = [
                new_from_original(gutils, orig.operands[1]),
                val_from_byref_if_mixed(B, gutils, orig.operands[2], extract_value!(B, shadowsin, idx - 1), enzyme_ctx),
            ]
            tmp = LLVM.call!(B, orig.called_type, orig.called_operand, vals)
            tmp.callconv = orig.callconv
            tmp = byref_from_val_if_mixed(B, tmp, enzyme_ctx)
            shadowres = insert_value!(B, shadowres, tmp, idx - 1)
        end
    end
    unsafe_store!(shadowR, shadowres.ref)

    legal, TT, _ = abs_typeof(orig, enzyme_ctx)
    if !legal
        unsafe_store!(tapeR, shadowres.ref)
    else
        @assert legal
        world = enzyme_world()
        if !guaranteed_nonactive(TT, world)
            unsafe_store!(tapeR, shadowres.ref)
        end
    end

    return false
end

@generated function recursive_tuple(::Val{num}, lhs, rhs) where {num}
    exprs = Expr[]
    for i in 1:num
        push!(
            exprs, quote
                recursive_add(lhs[$i], getfield(rhs, $i), identity, guaranteed_nonactive)
            end
        )
    end
    return quote
        Base.@_inline_meta
        ($(exprs...),)
    end
end

@generated function runtime_newstructt_rev(::Val{Width}, origres::Type{OR}, revres0::RR0, revarg0::RA0, args::Vararg{Any, N}) where {Width, OR, RR0, RA0, N}
    exprs = Expr[]
    for i in 1:Width
        dres = if i == 1
            :revres0
        else
            :(args[$(2 * (i - 2) + 1)])
        end
        darg = if i == 1
            :revarg0
        else
            :(args[$(2 * (i - 2) + 1 + 1)])
        end
        if OR == Nothing
            push!(
                exprs, quote
                    @assert $dres isa Base.RefValue
                    if $darg isa Base.RefValue
                        tmparg = $darg[]
                        tmpres = $dres[]
                        $darg[] = recursive_tuple(Val(length(tmparg)), tmparg, tmpres)
                    else
                        error(
                            "Enzyme Mutability Error: Cannot accumulate in place to immutable value " *
                                string($darg),
                        )
                    end
                end
            )
        elseif OR <: Base.RefValue
        else
            push!(
                exprs, quote
                    if $dres isa Base.RefValue
                        if $darg isa Base.RefValue
                            tmparg = $darg[]
                            tmpres = $dres[]
                            $darg[] = recursive_tuple(Val(length(tmparg)), tmparg, tmpres)
                        else
                            error(
                                "Enzyme Mutability Error: Cannot accumulate in place to immutable value " *
                                    string($darg),
                            )
                        end
                    end
                end
            )
        end
    end
    expr = quote
        Base.@_inline_meta
        $(exprs...)
        return nothing
    end
    return expr
end

@register_rev function new_structt_rev(B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig)
        return true
    end
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )
    needsPrimal = needsPrimalP[] != 0
    needsShadow = needsShadowP[] != 0

    if !needsShadow
        return
    end

    width = get_width(gutils)

    legal, TT, _ = abs_typeof(orig, enzyme_ctx)
    torun = false
    if legal
        @assert legal
        world = enzyme_world()
        torun = !guaranteed_nonactive(TT, world)
    else
        torun = true
    end

    if torun
        vals = LLVM.Value[
            unsafe_to_llvm(B, runtime_newstructt_rev),
            unsafe_to_llvm(B, Val(Int(width))),
        ]

        if legal
            push!(vals, unsafe_to_llvm(B, Nothing))
        else
            push!(vals, lookup_value(gutils, new_from_original(gutils, orig.operands[1]), B))
        end

        shadowsin = lookup_value(gutils, invert_pointer(gutils, orig.operands[2], B), B)
        if width == 1
            push!(vals, tape)
            push!(vals, shadowsin)
        else
            for i in 1:width
                push!(vals, extract_value!(B, tape, i - 1))
                push!(vals, extract_value!(B, shadowsin, i - 1))
            end
        end
        emit_apply_generic!(B, vals)
    end

    return nothing
end

function common_jl_getfield_fwd(offset, B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    ops = @view orig.operands[offset:end]
    width = get_width(gutils)
    if !is_constant_value(gutils, ops[2])
        shadowin = invert_pointer(gutils, ops[2], B)
        if width == 1
            args = LLVM.Value[new_from_original(gutils, ops[1]), shadowin]
            for a in @view orig.arguments[(offset + 2):end]
                push!(args, new_from_original(gutils, a))
            end
            if offset != 1
                pushfirst!(args, first(orig.operands))
            end
            shadowres = LLVM.call!(B, orig.called_type, orig.called_operand, args)
            shadowres.callconv = orig.callconv
            if get_runtime_activity(gutils)
                is_inactive = icmp!(B, LLVM.IntPredicate.EQ, shadowin, new_from_original(gutils, ops[2]))
                newval = new_from_original(gutils, orig)
                shadowres = select!(B, is_inactive, newval, shadowres)
                API.moveBefore(newval, shadowres, B)
            end
        else
            shadowres =
                UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
            for idx in 1:width
                shadowin_idx = extract_value!(B, shadowin, idx - 1)
                args = LLVM.Value[
                    new_from_original(gutils, ops[1]),
                    shadowin_idx,
                ]
                for a in @view orig.arguments[(offset + 2):end]
                    push!(args, new_from_original(gutils, a))
                end
                if offset != 1
                    pushfirst!(args, first(orig.operands))
                end
                tmp = LLVM.call!(B, orig.called_type, orig.called_operand, args)
                tmp.callconv = orig.callconv

                if get_runtime_activity(gutils)
                    is_inactive = icmp!(B, LLVM.IntPredicate.EQ, shadowin_idx, new_from_original(gutils, ops[2]))
                    newval = new_from_original(gutils, orig)
                    tmp = select!(B, is_inactive, newval, tmp)
                    if idx == 1
                        API.moveBefore(newval, tmp, B)
                    end
                end

                shadowres = insert_value!(B, shadowres, tmp, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    else

        if !get_runtime_activity(gutils)
            estr = "Mismatched activity for: " * string(orig) * " const input " * string(ops[2]) * ", differentiable return"
            shadowres = julia_error(estr, orig.ref, API.ET_MixedActivityError, gutils.ref, orig.ref, B.ref, enzyme_ctx)
            if shadowres != C_NULL
                unsafe_store!(shadowR, shadowres)
                return true
            end
        end

        normal = new_from_original(gutils, orig)

        if width == 1
            shadowres = normal
        else
            shadowres = UndefValue(
                LLVM.LLVMType(API.EnzymeGetShadowType(width, normal.value_type)),
            )
            position!(B, LLVM.after(normal))
            for idx in 1:width
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@generated function ntuple_ref_zero(::Val{N}, ::Type{RT}, res) where {N, RT}
    expr = Vector{Expr}(undef, N)
    fill!(expr, :(Ref{$RT}(make_zero(res))))
    return quote
        Base.@_inline_meta
        ($(expr...),)
    end
end

@generated function ntuple_ref_lookup(::Val{N}, ::Type{RT}, dptrs, symname) where {N, RT}
    expr = Vector{Expr}(undef, N)
    for i in 1:N
        @inbounds expr[i] = quote
            begin
                dv = dptrs[$i]
                Ref{RT}(getfield(dv isa Base.RefValue ? dv[] : dv, symname))
            end
        end
    end
    return quote
        Base.@_inline_meta
        ($(expr...),)
    end
end

@generated function ntuple_lookup(::Val{N}, ptrs, symname) where {N}
    expr = Vector{Expr}(undef, N)
    for i in 1:N
        @inbounds expr[i] = quote
            begin
                dv = ptrs[$i]
                getfield(dv isa Base.RefValue ? dv[] : dv, symname)
            end
        end
    end
    return quote
        Base.@_inline_meta
        ($(expr...),)
    end
end

function rt_jl_getfield_aug(
        ::Val{NT},
        dptr::T,
        ::Type{Val{symname}},
        ::Val{isconst},
        dptrs::Vararg{T, Nargs},
    ) where {NT, T, Nargs, symname, isconst}
    res = if dptr isa Base.RefValue
        Base.getfield(dptr[], symname)
    else
        Base.getfield(dptr, symname)
    end
    RT = Core.Typeof(res)

    actreg = active_reg_nothrow(RT)
    return if actreg == ActiveState || (isconst && actreg == MixedState)
        if length(dptrs) == 0
            return Ref{RT}(make_zero(res))
        else
            return NT(ntuple_ref_zero(Val(1 + length(dptrs)), RT, res))
        end
    elseif actreg == MixedState
        if length(dptrs) == 0
            return Ref{RT}(res)
        else
            fval = NT(
                (
                    Ref{RT}(res),
                    ntuple_ref_lookup(Val(length(dptrs)), RT, dptrs, symname)...,
                )
            )
            return fval
        end
    elseif isconst
        if length(dptrs) == 0
            return make_zero(res)
        else
            fval = NT((res, ntuple_ref_zero(Val(length(dptrs)), RT, res)...))
            return fval
        end
    else
        if length(dptrs) == 0
            return res
        else
            fval = NT((res, ntuple_lookup(Val(length(dptrs)), dptrs, symname)...))
            return fval
        end
    end
end

function idx_jl_getfield_aug(
        ::Val{NT},
        dptr::T,
        ::Type{Val{symname}},
        ::Val{isconst},
        dptrs::Vararg{T, Nargs},
    ) where {NT, T, Nargs, symname, isconst}
    res = if dptr isa Base.RefValue
        Base.getfield(dptr[], symname + 1)
    else
        Base.getfield(dptr, symname + 1)
    end
    RT = Core.Typeof(res)
    actreg = active_reg_nothrow(RT)
    return if actreg == ActiveState || (isconst && actreg == MixedState)
        if length(dptrs) == 0
            return Ref{RT}(make_zero(res))::Any
        else
            return NT(ntuple_ref_zero(Val(1 + length(dptrs)), RT, res))
        end
    elseif actreg == MixedState
        if length(dptrs) == 0
            return Ref{RT}(res)
        else
            fval = NT(
                (
                    Ref{RT}(res),
                    ntuple_ref_lookup(Val(length(dptrs)), RT, dptrs, symname + 1)...,
                )
            )
            return fval
        end
    elseif isconst
        if length(dptrs) == 0
            return make_zero(res)::Any
        else
            fval = NT((res, ntuple_ref_zero(Val(length(dptrs)), RT, res)...))
            return fval
        end
    else
        if length(dptrs) == 0
            return res::Any
        else
            fval = NT((res, ntuple_lookup(Val(length(dptrs)), dptrs, symname + 1)...))
            return fval
        end
    end
end

@generated function recursive_field_add(
        ::Type{dRT},
        vload,
        ::Val{symname},
        dret,
    ) where {dRT, symname}
    N = fieldcount(dRT)
    exprs = Vector{Expr}(undef, N)
    for i in 1:N
        @inbounds exprs[i] = if fieldname(dRT, i) == symname
            :(recursive_add(getfield(vload, $i), dret, identity, guaranteed_nonactive))
        else
            :(getfield(vload, $i))
        end
    end
    res = Expr(:splatnew, dRT, :(($(exprs...)),))
    return quote
        Base.@_inline_meta
        $res
    end
end

function rt_jl_getfield_rev(
        dptr::T,
        dret,
        ::Type{Val{symname}},
        ::Val{isconst},
        dptrs::Vararg{T, Nargs},
    ) where {T, Nargs, symname, isconst}
    cur = if dptr isa Base.RefValue
        getfield(dptr[], symname)
    else
        getfield(dptr, symname)
    end

    RT = Core.Typeof(cur)

    actreg = active_reg_nothrow(RT)
    if (actreg == ActiveState || actreg == MixedState) && !isconst
        if length(dptrs) == 0
            if dptr isa Base.RefValue
                vload = dptr[]
                dRT = Core.Typeof(vload)
                dptr[] = recursive_field_add(dRT, vload, Val(symname), dret[])
            else
                setfield!(
                    dptr,
                    symname,
                    recursive_add(cur, dret[], identity, guaranteed_nonactive),
                )
            end
        else
            if dptr isa Base.RefValue
                vload = dptr[]
                dRT = Core.Typeof(vload)
                dptr[] = recursive_field_add(dRT, vload, Val(symname), dret[1][])
            else
                setfield!(dptr, symname, recursive_add(cur, dret[1][]))
            end
            for i in 1:length(dptrs)
                if dptrs[i] isa Base.RefValue
                    vload = dptrs[i][]
                    dRT = Core.Typeof(vload)
                    dptrs[i][] = recursive_field_add(dRT, vload, Val(symname), dret[1 + i][])
                else
                    curi = if dptr isa Base.RefValue
                        Base.getfield(dptrs[i][], symname)
                    else
                        Base.getfield(dptrs[i], symname)
                    end
                    setfield!(
                        dptrs[i],
                        symname,
                        recursive_add(curi, dret[1 + i][], identity, guaranteed_nonactive),
                    )
                end
            end
        end
    end
    return nothing
end

@generated function recursive_index_add(
        ::Type{dRT},
        vload,
        ::Val{symname},
        dret,
    ) where {dRT, symname}
    N = fieldcount(dRT)
    exprs = Vector{Expr}(undef, N)
    for i in 1:N
        @inbounds exprs[i] = if i == symname
            :(recursive_add(getfield(vload, $i), dret, identity, guaranteed_nonactive))
        else
            :(getfield(vload, $i))
        end
    end
    res = Expr(:splatnew, dRT, :(($(exprs...)),))
    return quote
        Base.@_inline_meta
        $res
    end
end

function idx_jl_getfield_rev(
        dptr::T,
        dret,
        ::Type{Val{symname}},
        ::Val{isconst},
        dptrs::Vararg{T, Nargs},
    ) where {T, Nargs, symname, isconst}
    cur = if dptr isa Base.RefValue
        Base.getfield(dptr[], symname + 1)
    else
        Base.getfield(dptr, symname + 1)
    end

    RT = Core.Typeof(cur)

    actreg = active_reg_nothrow(RT)
    if (actreg == ActiveState || actreg == MixedState) && !isconst
        if length(dptrs) == 0
            if dptr isa Base.RefValue
                vload = dptr[]
                dRT = Core.Typeof(vload)
                dptr[] = recursive_index_add(dRT, vload, Val(symname + 1), dret[])
            else
                setfield!(
                    dptr,
                    symname + 1,
                    recursive_add(cur, dret[], identity, guaranteed_nonactive),
                )
            end
        else
            if dptr isa Base.RefValue
                vload = dptr[]
                dRT = Core.Typeof(vload)
                dptr[] = recursive_index_add(dRT, vload, Val(symname + 1), dret[1][])
            else
                setfield!(
                    dptr,
                    symname + 1,
                    recursive_add(cur, dret[1][], identity, guaranteed_nonactive),
                )
            end
            for i in 1:length(dptrs)
                if dptrs[i] isa Base.RefValue
                    vload = dptrs[i][]
                    dRT = Core.Typeof(vload)
                    dptrs[i][] =
                        recursive_index_add(dRT, vload, Val(symname + 1), dret[1 + i][])
                else
                    curi = if dptr isa Base.RefValue
                        Base.getfield(dptrs[i][], symname + 1)
                    else
                        Base.getfield(dptrs[i], symname + 1)
                    end
                    setfield!(
                        dptrs[i],
                        symname + 1,
                        recursive_add(curi, dret[1 + i][], identity, guaranteed_nonactive),
                    )
                end
            end
        end
    end
    return nothing
end

# Whether a value of type `T` is never `ActiveState` or `MixedState`.
function field_definitely_nonactive(@nospecialize(T::Type), world::UInt)::Bool
    if T isa Union
        return field_definitely_nonactive(T.a, world) && field_definitely_nonactive(T.b, world)
    end
    # The reverse of a `getfield` asks `active_reg_nothrow` of the type of the
    # value it read, which is concrete. A value of an abstract type may be active.
    if !Base.isconcretetype(T)
        return false
    end
    rt = active_reg(T, world)
    return rt == AnyState || rt == DupState
end

# Whether the reverse of the `getfield` call `orig` may add to the shadow of
# `obj`: `rt_jl_getfield_rev` and `idx_jl_getfield_rev` only do so if `obj` is
# active, and the value of its `field` is `ActiveState` or `MixedState`. `field`
# is the 0-based index of the field if `is_nthfield`, and its name or 1-based
# index otherwise.
function getfield_needs_rev(
        gutils::GradientUtils,
        orig::LLVM.CallInst,
        @nospecialize(obj::LLVM.Value),
        @nospecialize(field::LLVM.Value),
        is_nthfield::Bool,
        enzyme_ctx::EnzymeContext,
    )::Bool
    if is_constant_value(gutils, orig) || is_constant_value(gutils, obj)
        return false
    end
    found, OT, _ = abs_typeof(obj, enzyme_ctx, true)
    if !found
        return true
    end
    # The field, if it is constant
    name = nothing
    if is_nthfield
        if field isa LLVM.ConstantInt
            name = convert(Int, field) + 1
        end
    else
        legal, val = absint(field, enzyme_ctx)
        if legal
            name = unbind(val)
        end
    end
    world = enzyme_world()
    return any(Base.uniontypes(OT)) do T
        # `getfield` of a `Module` reads a global.
        if !Base.isconcretetype(T) || T === Module
            return true
        end
        idx = name isa Symbol ? Base.fieldindex(T, name, false) : name
        if idx isa Int
            # Reading a field which does not exist throws.
            return 1 <= idx <= fieldcount(T) && !field_definitely_nonactive(fieldtype(T, idx), world)
        end
        return !all(i -> field_definitely_nonactive(fieldtype(T, i), world), 1:fieldcount(T))
    end
end

# Whether the reverse rule of the `getfield` call `orig` emits its call to
# `rt_jl_getfield_rev` or `idx_jl_getfield_rev`.
function getfield_emits_rev(
        gutils::GradientUtils,
        orig::LLVM.CallInst,
        @nospecialize(obj::LLVM.Value),
        @nospecialize(field::LLVM.Value),
        is_nthfield::Bool,
        enzyme_ctx::EnzymeContext,
    )::Bool
    if !getfield_needs_rev(gutils, orig, obj, field, is_nthfield, enzyme_ctx)
        return false
    end
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )
    return needsShadowP[] != 0
end

# DifferentialUseAnalysis takes a `getfield` call for an inactive instruction,
# whose operands the reverse pass does not use. Tell it what the reverse rule
# reads.
function getfield_diffuse(
        orig::LLVM.CallInst,
        gutils::GradientUtils,
        @nospecialize(val::LLVM.Value),
        isshadow::Bool,
        mode::API.CDerivativeMode,
        @nospecialize(obj::LLVM.Value),
        @nospecialize(field::LLVM.Value),
        is_nthfield::Bool,
    )
    if mode != API.DEM_ReverseModeGradient && mode != API.DEM_ReverseModeCombined
        return (false, true)
    end
    # It reads the shadow of the object and the primal of the field,
    if val == (isshadow ? obj : field) &&
            getfield_emits_rev(gutils, orig, obj, field, is_nthfield, enzyme_context())
        return (true, false)
    end
    # and nothing else. The reverse pass of split mode does not compute the
    # shadow of the result from them either: it takes it from the tape.
    if mode == API.DEM_ReverseModeGradient
        return (false, false)
    end
    return (false, true)
end

function common_jl_getfield_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)::Bool
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    ops = @view orig.operands[offset:end]
    width = get_width(gutils)

    mod = orig.parent.parent.parent

    T_int8 = LLVM.Int8Type()
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    if !is_constant_value(gutils, ops[2])
        inp = invert_pointer(gutils, ops[2], B)
        if width == 1
            inps = [inp]
        else
            inps = LLVM.Value[]
            for w in 1:width
                push!(inps, extract_value!(B, inp, w - 1))
            end
        end
    else
        inps = [new_from_original(gutils, ops[2])]
    end

    AA = Val(AnyArray(Int(width)))
    vals = LLVM.Value[unsafe_to_llvm(B, AA)]
    push!(vals, inps[1])

    sym = new_from_original(gutils, ops[3])
    sym = emit_apply_type!(B, Base.Val, LLVM.Value[sym], enzyme_ctx)
    push!(vals, sym)

    push!(vals, unsafe_to_llvm(B, Val(is_constant_value(gutils, ops[2]))))

    for v in inps[2:end]
        push!(vals, v)
    end

    pushfirst!(vals, unsafe_to_llvm(B, rt_jl_getfield_aug))

    cal = emit_apply_generic!(B, vals)

    debug_from_orig!(gutils, cal, orig)

    if width == 1
        shadowres = cal
    else
        AT = LLVM.ArrayType(T_prjlvalue, Int(width))

        forgep = cal
        if !is_constant_value(gutils, ops[2])
            forgep = LLVM.addrspacecast!(B, forgep, LLVM.PointerType(T_jlvalue, Derived))
            forgep = LLVM.pointercast!(B, forgep, LLVM.PointerType(AT, Derived))
        end

        ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
        shadow = LLVM.UndefValue(ST)
        for i in 1:width
            if !is_constant_value(gutils, ops[2])
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    forgep,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i - 1)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
            else
                ld = forgep
            end
            shadow = insert_value!(B, shadow, ld, i - 1)
        end
        shadowres = shadow
    end

    unsafe_store!(shadowR, shadowres.ref)
    if getfield_needs_rev(gutils, orig, ops[2], ops[3], false, enzyme_ctx)
        unsafe_store!(tapeR, cal.ref)
    end
    return false
end

function common_jl_getfield_rev(offset, B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig)
        return
    end
    ops = @view orig.operands[offset:end]
    if !getfield_emits_rev(gutils, orig, ops[2], ops[3], false, enzyme_ctx)
        return
    end

    width = get_width(gutils)

    mod = orig.parent.parent.parent

    inp = invert_pointer(gutils, ops[2], B)
    inp = lookup_value(gutils, inp, B)
    if width == 1
        inps = [inp]
    else
        inps = LLVM.Value[]
        for w in 1:width
            push!(inps, extract_value!(B, inp, w - 1))
        end
    end

    vals = LLVM.Value[]
    push!(vals, inps[1])

    push!(vals, tape)

    sym = new_from_original(gutils, ops[3])
    sym = lookup_value(gutils, sym, B)
    sym = emit_apply_type!(B, Base.Val, LLVM.Value[sym], enzyme_ctx)
    push!(vals, sym)

    push!(vals, unsafe_to_llvm(B, Val(false)))

    for v in inps[2:end]
        push!(vals, v)
    end

    pushfirst!(vals, unsafe_to_llvm(B, rt_jl_getfield_rev))

    cal = emit_apply_generic!(B, vals)

    debug_from_orig!(gutils, cal, orig)
    return nothing
end

function common_jl_getfield_diffuse(
        offset,
        orig::LLVM.CallInst,
        gutils::GradientUtils,
        @nospecialize(val::LLVM.Value),
        isshadow::Bool,
        mode::API.CDerivativeMode,
    )
    ops = @view orig.arguments[offset:end]
    # `getfield` throws without an object and a field.
    if length(ops) < 3
        return (false, true)
    end
    return getfield_diffuse(orig, gutils, val, isshadow, mode, ops[2], ops[3], false)
end

@register_fwd function jl_nthfield_fwd(B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end
    width = get_width(gutils)
    if !is_constant_value(gutils, orig.operands[1]) || !get_runtime_activity(gutils)
        shadowin = if !is_constant_value(gutils, orig.operands[1])
            invert_pointer(gutils, orig.operands[1], B)
        else
            estr = "Mismatched activity for: " * string(orig) * " const input " * string(orig.operands[1]) * ", differentiable return"
            eres = julia_error(estr, orig.ref, API.ET_MixedActivityError, gutils.ref, orig.operands[1].ref, B.ref, enzyme_ctx)
            if eres != C_NULL
                LLVM.Value(eres)
            else
                invert_pointer(gutils, orig.operands[1], B)
            end
        end

        args = LLVM.Value[
            shadowin
            new_from_original(gutils, orig.operands[2])
        ]

        valTys = API.CValueType[
            API.VT_Shadow,
            API.VT_Primal,
        ]

        shadowres = batch_call_same_with_inverted_arg_if_active!(B, gutils, orig, args, valTys, false, "nthfield"; force_run = is_constant_value(gutils, orig.operands[1]))::LLVM.Value

        unsafe_store!(shadowR, shadowres.ref)
    else
        normal = new_from_original(gutils, orig)
        if width == 1
            shadowres = normal
        else
            shadowres = UndefValue(
                LLVM.LLVMType(API.EnzymeGetShadowType(width, normal.value_type)),
            )
            position!(B, LLVM.after(normal))
            for idx in 1:width
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end
@register_aug function jl_nthfield_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    width = get_width(gutils)

    mod = orig.parent.parent.parent

    T_int8 = LLVM.Int8Type()
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    if !is_constant_value(gutils, orig.operands[1])
        inp = invert_pointer(gutils, orig.operands[1], B)
        if width == 1
            inps = [inp]
        else
            inps = LLVM.Value[]
            for w in 1:width
                push!(inps, extract_value!(B, inp, w - 1))
            end
        end
    else
        inps = [new_from_original(gutils, orig.operands[1])]
    end

    AA = Val(AnyArray(Int(width)))
    vals = LLVM.Value[unsafe_to_llvm(B, AA)]
    push!(vals, inps[1])

    sym = new_from_original(gutils, orig.operands[2])
    sym = (sizeof(Int) == sizeof(Int64) ? emit_box_int64! : emit_box_int32!)(B, sym)
    sym = emit_apply_type!(B, Base.Val, LLVM.Value[sym], enzyme_ctx)
    push!(vals, sym)

    # TODO properly handle runtime activity here
    push!(vals, unsafe_to_llvm(B, Val(is_constant_value(gutils, orig.operands[1]))))

    for v in inps[2:end]
        push!(vals, v)
    end

    pushfirst!(vals, unsafe_to_llvm(B, idx_jl_getfield_aug))

    cal = emit_apply_generic!(B, vals)

    debug_from_orig!(gutils, cal, orig)

    if width == 1
        shadowres = cal
    else
        AT = LLVM.ArrayType(T_prjlvalue, Int(width))
        forgep = cal
        if !is_constant_value(gutils, orig.operands[1])
            forgep = LLVM.addrspacecast!(B, forgep, LLVM.PointerType(T_jlvalue, Derived))
            forgep = LLVM.pointercast!(B, forgep, LLVM.PointerType(AT, Derived))
        end

        ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
        shadow = LLVM.UndefValue(ST)
        for i in 1:width
            if !is_constant_value(gutils, orig.operands[1])
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    forgep,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i - 1)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
            else
                ld = forgep
            end
            shadow = insert_value!(B, shadow, ld, i - 1)
        end
        shadowres = shadow
    end

    unsafe_store!(shadowR, shadowres.ref)
    if getfield_needs_rev(gutils, orig, orig.operands[1], orig.operands[2], true, enzyme_ctx)
        unsafe_store!(tapeR, cal.ref)
    end
    return false
end
@register_rev function jl_nthfield_rev(B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig)
        return
    end
    if !getfield_emits_rev(gutils, orig, orig.operands[1], orig.operands[2], true, enzyme_ctx)
        return
    end

    width = get_width(gutils)

    mod = orig.parent.parent.parent

    inp = invert_pointer(gutils, orig.operands[1], B)
    inp = lookup_value(gutils, inp, B)
    if width == 1
        inps = [inp]
    else
        inps = LLVM.Value[]
        for w in 1:width
            push!(inps, extract_value!(B, inp, w - 1))
        end
    end

    vals = LLVM.Value[]
    push!(vals, inps[1])

    push!(vals, tape)

    sym = new_from_original(gutils, orig.operands[2])
    sym = lookup_value(gutils, sym, B)
    sym = (sizeof(Int) == sizeof(Int64) ? emit_box_int64! : emit_box_int32!)(B, sym)
    sym = emit_apply_type!(B, Base.Val, LLVM.Value[sym], enzyme_ctx)
    push!(vals, sym)

    push!(vals, unsafe_to_llvm(B, Val(false)))

    for v in inps[2:end]
        push!(vals, v)
    end

    pushfirst!(vals, unsafe_to_llvm(B, idx_jl_getfield_rev))

    cal = emit_apply_generic!(B, vals)

    debug_from_orig!(gutils, cal, orig)
    return nothing
end

@register_diffuse function jl_nthfield_diffuse(orig::LLVM.CallInst, gutils::GradientUtils, @nospecialize(val::LLVM.Value), isshadow::Bool, mode::API.CDerivativeMode)
    return getfield_diffuse(orig, gutils, val, isshadow, mode, orig.operands[1], orig.operands[2], true)
end

@register_fwd function jl_getfield_fwd(B, orig, gutils, normalR, shadowR)
    common_jl_getfield_fwd(1, B, orig, gutils, normalR, shadowR)
end
@register_aug function jl_getfield_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    common_jl_getfield_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end
@register_rev function jl_getfield_rev(B, orig, gutils, tape)
    common_jl_getfield_rev(1, B, orig, gutils, tape)
end
@register_diffuse function jl_getfield_diffuse(orig::LLVM.CallInst, gutils::GradientUtils, @nospecialize(val::LLVM.Value), isshadow::Bool, mode::API.CDerivativeMode)
    return common_jl_getfield_diffuse(1, orig, gutils, val, isshadow, mode)
end

function common_setfield_fwd(offset, B, orig, gutils, normalR, shadowR)
    origops = @view orig.operands[offset:end]
    width = get_width(gutils)

    if !is_constant_value(gutils, origops[4])
        shadowout = invert_pointer(gutils, origops[4], B)

        shadowin = if !is_constant_value(gutils, origops[2])
            invert_pointer(gutils, origops[2], B)
        else
            new_from_original(gutils, origops[2])
        end

        args = LLVM.Value[
            new_from_original(gutils, origops[1]),
            shadowin,
            new_from_original(gutils, origops[3]),
            shadowout,
        ]
        valTys = API.CValueType[
            API.VT_Primal,
            API.VT_Shadow,
            API.VT_Primal,
            API.VT_Shadow,
        ]
        if offset != 1
            pushfirst!(args, first(orig.operands))
            pushfirst!(valTys, API.VT_Primal)
        end

        batch_call_same_with_inverted_arg_if_active!(
            B,
            gutils,
            orig,
            args,
            valTys,
            false,
            "setfield";
            cmpidx = 4 + (offset - 1),
            need_result = false
        ) #=lookup=#
    end

    if shadowR != C_NULL && !is_constant_value(gutils, orig)
        shadowres = if !is_constant_value(gutils, origops[4])
            invert_pointer(gutils, origops[4], B)
        elseif !get_runtime_activity(gutils)
            enzyme_ctx = enzyme_context()
            estr =
                "Mismatched activity for: " *
                string(orig) *
                " const stored value " *
                string(origops[4]) *
                ", differentiable return"
            eres = julia_error(
                estr,
                orig.ref,
                API.ET_MixedActivityError,
                gutils.ref,
                origops[4].ref,
                B.ref,
                enzyme_ctx,
            )
            if eres != C_NULL
                LLVM.Value(eres)
            else
                invert_pointer(gutils, origops[4], B)
            end
        else
            normal = new_from_original(gutils, orig)
            if width == 1
                normal
            else
                res = UndefValue(
                    LLVM.LLVMType(API.EnzymeGetShadowType(width, value_type(normal))),
                )
                position!(B, LLVM.Instruction(LLVM.API.LLVMGetNextInstruction(normal)))
                for idx in 1:width
                    res = insert_value!(B, res, normal, idx - 1)
                end
                res
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end


function rt_jl_setfield_aug(dptr::T, idx, ::Val{isconst}, val, dval) where {T, isconst}
    RT = Core.Typeof(val)

    state = active_reg_nothrow(RT)

    return if state == ActiveState
        # The shadow field is the adjoint slot for the stored value and is
        # only consumed (and re-zeroed) in the reverse pass. It may already
        # hold a seed the caller placed there, so it must not be cleared here.
        # It only has to be given a zero of the right type when the field is
        # untyped and currently holds a value of another type (or nothing yet).
        if !isdefined(dptr, idx) || Core.Typeof(getfield(dptr, idx)) != RT
            setfield!(dptr, idx, make_zero(val))
        end
    elseif state == MixedState
        throw(
            AssertionError("$RT has mixed internal activity types. See https://enzyme.mit.edu/julia/stable/faq/#Mixed-activity for more information"),
        )
    else
        setfield!(dptr, idx, isconst ? val : dval)
    end
end

function rt_jl_setfield_rev(dptr::T, idx, ::Val{isconst}, val, dval) where {T, isconst}
    RT = Core.Typeof(val)
    state = active_reg_nothrow(RT)
    return if state == ActiveState
        if !isconst
            dval[] = recursive_add(dval[], getfield(dptr, idx), identity, guaranteed_nonactive)
        end
        # The store overwrote the field, so no adjoint flows past it to an
        # earlier store: clear the slot whether or not the value was active.
        setfield!(dptr, idx, make_zero(val))
    end
end

function common_setfield_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    origops = @view orig.operands[offset:end]
    width = get_width(gutils)

    if !is_constant_value(gutils, origops[2])
        shadowstruct = invert_pointer(gutils, origops[2], B)

        shadowval = if !is_constant_value(gutils, origops[4])
            invert_pointer(gutils, origops[4], B)
        else
            nothing
        end

        mod = orig.parent.parent.parent

        for idx in 1:width
            vals = LLVM.Value[
                (width == 1) ? shadowstruct : extract_value!(B, shadowstruct, idx - 1),
                new_from_original(gutils, origops[3]),
                unsafe_to_llvm(B, Val(is_constant_value(gutils, origops[4]))),
                new_from_original(gutils, origops[4]),
                is_constant_value(gutils, origops[4]) ? unsafe_to_llvm(B, nothing) :
                    ((width == 1) ? shadowval : extract_value!(B, shadowval, idx - 1)),
            ]

            # TODO handle runtime activity
            pushfirst!(vals, unsafe_to_llvm(B, rt_jl_setfield_aug))

            cal = emit_apply_generic!(B, vals)

            debug_from_orig!(gutils, cal, orig)
        end
    end

    if unsafe_load(shadowR) != C_NULL
        shadowres = if !is_constant_value(gutils, origops[4])
            invert_pointer(gutils, origops[4], B)
        else
            normal = new_from_original(gutils, orig)
            if width == 1
                normal
            else
                res = UndefValue(
                    LLVM.LLVMType(API.EnzymeGetShadowType(width, value_type(normal))),
                )
                position!(B, LLVM.Instruction(LLVM.API.LLVMGetNextInstruction(normal)))
                for idx in 1:width
                    res = insert_value!(B, res, normal, idx - 1)
                end
                res
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end

    return false
end

function common_setfield_rev(offset, B, orig, gutils, tape)
    origops = @view orig.operands[offset:end]
    if !is_constant_value(gutils, origops[2])
        width = get_width(gutils)

        # Look the batched shadows up before extracting a member: an
        # extractvalue emitted into the reverse builder has no primal
        # counterpart, and lookup_value only accepts values of the primal.
        shadowstruct = lookup_value(gutils, invert_pointer(gutils, origops[2], B), B)

        shadowval = if !is_constant_value(gutils, origops[4])
            lookup_value(gutils, invert_pointer(gutils, origops[4], B), B)
        else
            nothing
        end

        symval = lookup_value(gutils, new_from_original(gutils, origops[3]), B)
        primalval = lookup_value(gutils, new_from_original(gutils, origops[4]), B)

        mod = orig.parent.parent.parent

        # TODO handle runtime activity
        for idx in 1:width
            vals = LLVM.Value[
                (width == 1) ? shadowstruct : extract_value!(B, shadowstruct, idx - 1),
                symval,
                unsafe_to_llvm(B, Val(is_constant_value(gutils, origops[4]))),
                primalval,
                is_constant_value(gutils, origops[4]) ? unsafe_to_llvm(B, nothing) :
                    ((width == 1) ? shadowval : extract_value!(B, shadowval, idx - 1)),
            ]

            pushfirst!(vals, unsafe_to_llvm(B, rt_jl_setfield_rev))

            cal = emit_apply_generic!(B, vals)

            debug_from_orig!(gutils, cal, orig)
        end
    end
    return nothing
end


@register_fwd function setfield_fwd(B, orig, gutils, normalR, shadowR)
    common_setfield_fwd(1, B, orig, gutils, normalR, shadowR)
end

@register_aug function setfield_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    common_setfield_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function setfield_rev(B, orig, gutils, tape)
    common_setfield_rev(1, B, orig, gutils, tape)
end

function error_if_differentiable(::Type{T}) where {T}
    areg = active_reg_nothrow(T)
    if areg != AnyState
        throw(AssertionError("Found unhandled differentiable variable in jl_f_svec_ref $T"))
    end
    return nothing
end

function common_f_svec_ref_fwd(offset, B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    width = get_width(gutils)

    origmi, origh, origkey = @view orig.arguments[offset:end]

    shadowh = invert_pointer(gutils, origh, B)

    newvals = API.CValueType[API.VT_Primal, API.VT_Shadow, API.VT_Primal]

    if offset != 1
        pushfirst!(newvals, API.VT_Primal)
    end

    mi = new_from_original(gutils, origmi)

    mod = orig.parent.parent.parent

    shadowres = if width == 1
        newops = LLVM.Value[mi, shadowh, new_from_original(gutils, origkey)]
        if offset != 1
            pushfirst!(newops, orig.operands[1])
        end
        cal = call_samefunc_with_inverted_bundles!(B, gutils, orig, newops, newvals, false) #=lookup=#
        cal.callconv = orig.callconv

        if is_constant_value(gutils, origh)
            emit_apply_generic!(
                B,
                LLVM.Value[
                    unsafe_to_llvm(B, error_if_differentiable),
                    emit_jltypeof!(B, cal, enzyme_ctx),
                ],
            )
        end
        cal
    else
        ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
        shadow = LLVM.UndefValue(ST)
        for j in 1:width
            newops = LLVM.Value[
                mi,
                extract_value!(B, shadowh, j - 1),
                new_from_original(gutils, origkey),
            ]
            if offset != 1
                pushfirst!(newops, orig.operands[1])
            end
            cal = call_samefunc_with_inverted_bundles!(
                B,
                gutils,
                orig,
                newops,
                newvals,
                false,
            ) #=lookup=#
            cal.callconv = orig.callconv
            if is_constant_value(gutils, origh)
                emit_apply_generic!(
                    B,
                    LLVM.Value[
                        unsafe_to_llvm(B, error_if_differentiable),
                        emit_jltypeof!(B, cal, enzyme_ctx),
                    ],
                )
            end
            shadow = insert_value!(B, shadow, cal, j - 1)
        end
        shadow
    end

    unsafe_store!(shadowR, shadowres.ref)

    return false
end

function common_f_svec_ref_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    width = get_width(gutils)

    origmi, origh, origkey = @view orig.arguments[offset:end]

    shadowh = invert_pointer(gutils, origh, B)

    newvals = API.CValueType[API.VT_Primal, API.VT_Shadow, API.VT_Primal]

    if offset != 1
        pushfirst!(newvals, API.VT_Primal)
    end

    errfn = if is_constant_value(gutils, origh)
        error_if_differentiable
    else
        error_if_active
    end

    mi = new_from_original(gutils, origmi)

    mod = orig.parent.parent.parent

    shadowres = if width == 1
        newops = LLVM.Value[mi, shadowh, new_from_original(gutils, origkey)]
        if offset != 1
            pushfirst!(newops, orig.operands[1])
        end
        cal = call_samefunc_with_inverted_bundles!(B, gutils, orig, newops, newvals, false) #=lookup=#
        cal.callconv = orig.callconv


        emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, errfn), emit_jltypeof!(B, cal, enzyme_ctx)])
        cal
    else
        ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
        shadow = LLVM.UndefValue(ST)
        for j in 1:width
            newops = LLVM.Value[
                mi,
                extract_value!(B, shadowh, j - 1),
                new_from_original(gutils, origkey),
            ]
            if offset != 1
                pushfirst!(newops, orig.operands[1])
            end
            cal = call_samefunc_with_inverted_bundles!(
                B,
                gutils,
                orig,
                newops,
                newvals,
                false,
            ) #=lookup=#
            cal.callconv = orig.callconv
            emit_apply_generic!(
                B,
                LLVM.Value[unsafe_to_llvm(B, errfn), emit_jltypeof!(B, cal, enzyme_ctx)],
            )
            shadow = insert_value!(B, shadow, cal, j - 1)
        end
        shadow
    end

    unsafe_store!(shadowR, shadowres.ref)

    return false
end

function common_f_svec_ref_rev(offset, B, orig, gutils, tape)
    return nothing
end

function common_finalizer_fwd(offset, B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(B, orig, "Enzyme: unhandled forward for jl_f_finalizer")
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

function common_finalizer_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(B, orig, "Enzyme: unhandled augmented forward for jl_f_finalizer")
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

function common_finalizer_rev(offset, B, orig, gutils, tape)
    return nothing
end

@register_fwd function f_svec_ref_fwd(B, orig, gutils, normalR, shadowR)
    common_f_svec_ref_fwd(1, B, orig, gutils, normalR, shadowR)
    return nothing
end

@register_aug function f_svec_ref_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    common_f_svec_ref_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
    return nothing
end

@register_rev function f_svec_ref_rev(B, orig, gutils, tape)
    common_f_svec_ref_rev(1, B, orig, gutils, tape)
    return nothing
end
