# Note all of these forward mode definitions do not support runtime activity as
# they do not keep the primal if shadow(x.y) == primal(x.y)
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:Const},
        x::Annotation,
    )
    if EnzymeRules.needs_primal(config)
        return func.val(x.val)
    else
        return nothing
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.deepcopy)},
        ::Type{<:DuplicatedNoNeed},
        x::Duplicated,
    )
    return deepcopy(x.dval)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.deepcopy)},
        ::Type{<:BatchDuplicatedNoNeed},
        x::BatchDuplicated{T, N},
    ) where {T, N}
    return ntuple(Val(N)) do i
        deepcopy(x.dval[i])
    end
end

# Deepcopy preserving the primal if runtime inactive
@inline function deepcopy_rtact(
        copied::RT,
        primal::RT,
        seen::Union{IdDict, Nothing},
        shadow::RT,
    )::RT where {RT}
    rt = Enzyme.Compiler.active_reg_nothrow(RT)
    return if rt == Enzyme.Compiler.ActiveState || rt == Enzyme.Compiler.AnyState
        if seen === nothing
            return Base.deepcopy(shadow)
        else
            return Base.deepcopy_internal(shadow, seen)
        end
    else
        if seen !== nothing && haskey(seen, shadow)
            return seen[shadow]
        end
        if primal === shadow
            if seen !== nothing
                seen[shadow] = copied
            end
            return copied
        end

        if RT <: Array
            newa = similar(primal, size(shadow))
            if seen === nothing
                seen = IdDict()
            end
            seen[shadow] = newa
            for i in eachindex(shadow)
                @inbounds newa[i] = deepcopy_rtact(copied[i], primal[i], seen, shadow[i])
            end
            return newa
        elseif RT <: Tuple
            return ntuple(Val(length(shadow))) do i
                deepcopy_rtact(copied[i], primal[i], seen, shadow[i])
            end
        end

        nf = nfields(shadow)
        if nf == 0 || isbitstype(RT)
            return shadow
        end

        if ismutabletype(RT)
            new_shadow = ccall(:jl_new_struct_uninit, Any, (Any,), RT)::RT
            if seen === nothing
                seen = IdDict()
            end
            seen[shadow] = new_shadow
            for i in 1:nf
                if isdefined(shadow, i)
                    if isdefined(primal, i) && isdefined(copied, i)
                        xi = deepcopy_rtact(getfield(copied, i), getfield(primal, i), seen, getfield(shadow, i))
                        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), new_shadow, i - 1, xi)
                    end
                end
            end
            return new_shadow
        else
            flds = Vector{Any}(undef, nf)
            for i in 1:nf
                if isdefined(shadow, i)
                    if isdefined(primal, i) && isdefined(copied, i)
                        xi = deepcopy_rtact(getfield(copied, i), getfield(primal, i), seen, getfield(shadow, i))
                        flds[i] = xi
                    else
                        nf = i - 1
                        break
                    end
                else
                    nf = i - 1
                    break
                end
            end
            new_shadow = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), RT, flds, nf)::RT
            if seen === nothing
                seen = IdDict()
            end
            seen[shadow] = new_shadow
            return new_shadow
        end
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        RT::Type{<:Duplicated},
        x::Duplicated,
    )
    primal = func.val(x.val)
    return EnzymeRules.forward_rule_return_type(config, RT)(primal, deepcopy_rtact(primal, x.val, nothing, x.dval))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        RT::Type{<:BatchDuplicated},
        x::BatchDuplicated{T, N},
    ) where {T, N}
    primal = func.val(x.val)
    return EnzymeRules.forward_rule_return_type(config, RT)(
        primal, ntuple(Val(N)) do i
            deepcopy_rtact(primal, x.val, nothing, x.dval[i])
        end
    )
end

# A `Const` argument carries no shadow, but a `Duplicated` result may still be
# requested (e.g. via runtime-activity widening), so deepcopy the primal and
# pair it with a freshly zeroed shadow.
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:DuplicatedNoNeed},
        x::Const,
    )
    return Enzyme.make_zero(func.val(x.val))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:BatchDuplicatedNoNeed},
        x::Const,
    )
    primal = func.val(x.val)
    return ntuple(Val(EnzymeRules.width(config))) do _
        Enzyme.make_zero(primal)
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:Duplicated},
        x::Const,
    )
    primal = func.val(x.val)
    return Duplicated(primal, Enzyme.make_zero(primal))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{<:BatchDuplicated},
        x::Const,
    )
    primal = func.val(x.val)
    return BatchDuplicated(
        primal, ntuple(Val(EnzymeRules.width(config))) do _
            Enzyme.make_zero(primal)
        end
    )
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{RT},
        x::Annotation{Ty},
    ) where {RT, Ty}
    primal = if EnzymeRules.needs_primal(config)
        func.val(x.val)
    else
        nothing
    end

    source = if EnzymeRules.needs_primal(config)
        primal
    else
        x.val
    end

    shadow = if EnzymeRules.needs_shadow(config)
        @assert !(x isa Active)
        if EnzymeRules.width(config) == 1
            Enzyme.make_zero(
                source,
                Val(!EnzymeRules.needs_primal(config)),                #=copy_if_inactive=#
            )
        else
            ntuple(Val(EnzymeRules.width(config))) do _
                Base.@_inline_meta
                Enzyme.make_zero(
                    source,
                    Val(!EnzymeRules.needs_primal(config)),                    #=copy_if_inactive=#
                )
            end
        end
    else
        nothing
    end

    return EnzymeRules.augmented_rule_return_type(config, RT)(primal, shadow, shadow)
end


const _AccumulateDenseArray = VERSION >= v"1.11-" ? Union{Array, Memory} : Array

Base.@assume_effects :foldable function _atomic_inline_supported(@nospecialize(T::Type))::Bool
    Enzyme.Compiler.atomic_accumulate_supported(T) && return true
    T <: AbstractFloat && return false
    Base.isconcretetype(T) && Base.allocatedinline(T) || return false
    desc = Base.DataTypeFieldDesc(T)
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        if desc[i].isptr
            # Concrete mutable objects (excluding mutable AbstractFloat like BigFloat
            # on Julia <1.12) are accumulated in place and never need a pointer
            # write-back; String, Symbol, and Module are guaranteed constant.
            Base.isconcretetype(FT) && (
                (ismutabletype(FT) && !(FT <: AbstractFloat)) ||
                    FT === String || FT === Symbol || FT === Module
            ) || return false
        else
            _atomic_inline_supported(FT) || return false
        end
    end
    return true
end

@generated function _accumulate_inline!(
        p_into::Ptr{T},
        p_from::Ptr{T},
        primal_val::T,
        seen::IdDict,
        ::Val{rtact},
    ) where {T, rtact}
    if Enzyme.Compiler.atomic_accumulate_supported(T)
        return quote
            Base.@_inline_meta
            Enzyme.Compiler.atomic_accumulate!(p_into, p_from, identity, Val(true))
            return nothing
        end
    end
    desc = Base.DataTypeFieldDesc(T)
    exprs = Expr[]
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        off = fieldoffset(T, i)
        if desc[i].isptr
            if !(FT === String || FT === Symbol || FT === Module)
                push!(
                    exprs,
                    quote
                        ptr_into = unsafe_load(Ptr{Ptr{Cvoid}}(p_into + $off))
                        ptr_from = unsafe_load(Ptr{Ptr{Cvoid}}(p_from + $off))
                        if ptr_into != C_NULL && ptr_from != C_NULL
                            accumulate_into(
                                unsafe_pointer_to_objref(ptr_into)::$FT,
                                seen,
                                unsafe_pointer_to_objref(ptr_from)::$FT,
                                getfield(primal_val, $i),
                                Val($rtact),
                                Val(true),
                            )
                        elseif ptr_into != C_NULL || ptr_from != C_NULL
                            throw(AssertionError("Unimplemented accumulate_into for type $T"))
                        end
                    end,
                )
            end
        else
            push!(
                exprs,
                :(
                    _accumulate_inline!(
                        Ptr{$FT}(p_into + $off),
                        Ptr{$FT}(p_from + $off),
                        getfield(primal_val, $i),
                        seen,
                        Val($rtact),
                    )
                ),
            )
        end
    end
    return quote
        if Enzyme.Compiler.guaranteed_const($T)
            return nothing
        end
        $(exprs...)
        return nothing
    end
end

@generated function _accumulate_mutable_fields!(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
        ::Val{atomic},
    ) where {RT, rtact, atomic}
    nf = fieldcount(RT)
    nf == 0 && return :(return nothing)
    desc = Base.DataTypeFieldDesc(RT)
    exprs = Expr[]
    for i in 1:nf
        FT = fieldtype(RT, i)
        off = fieldoffset(RT, i)
        body = if atomic && !desc[i].isptr && _atomic_inline_supported(FT)
            update = if Enzyme.Compiler.atomic_accumulate_supported(FT)
                :(
                    Enzyme.Compiler.atomic_accumulate!(
                        Ptr{$FT}(pointer_from_objref(into) + $off),
                        Ptr{$FT}(pointer_from_objref(from) + $off),
                        identity,
                        Val(true),
                    )
                )
            else
                :(
                    _accumulate_inline!(
                        Ptr{$FT}(pointer_from_objref(into) + $off),
                        Ptr{$FT}(pointer_from_objref(from) + $off),
                        getfield(primal, $i),
                        seen,
                        Val($rtact),
                    )
                )
            end
            :(GC.@preserve into from $update)
        else
            set_into = Base.isconst(RT, i) ?
                :(ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), into, $(i - 1), tup[1])) :
                :(setfield!(into, $i, tup[1]))
            set_from = Base.isconst(RT, i) ?
                :(ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), from, $(i - 1), tup[2])) :
                :(setfield!(from, $i, tup[2]))
            quote
                xi_into = getfield(into, $i)
                xi_from = getfield(from, $i)
                xi_primal = getfield(primal, $i)
                tup = accumulate_into(xi_into, seen, xi_from, xi_primal, Val($rtact), Val($atomic))
                tup[1] !== xi_into && $set_into
                tup[2] !== xi_from && $set_from
            end
        end
        push!(
            exprs,
            quote
                isdeffrom = isdefined(from, $i)
                isdefinto = isdefined(into, $i)
                if isdeffrom && isdefinto
                    $body
                elseif isdeffrom || isdefinto
                    throw(AssertionError("Unimplemented accumulate_into for type $RT"))
                end
            end,
        )
    end
    return quote
        $(exprs...)
        return nothing
    end
end

@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
        ::Val{atomic} = Val(false),
    )::Tuple{RT, RT} where {RT <: _AccumulateDenseArray, rtact, atomic}
    if Enzyme.Compiler.guaranteed_const(RT)
        return (into, from)
    end
    if rtact && into === primal
        return (into, from)
    end
    if !haskey(seen, into)
        seen[into] = (into, from)
        T = eltype(RT)
        if atomic && Enzyme.Compiler.atomic_accumulate_supported(T)
            indices = eachindex(from)
            checkbounds(into, indices)
            stride = Base.aligned_sizeof(T)
            GC.@preserve into from begin
                p_into = pointer(into)
                p_from = pointer(from)
                for i in indices
                    off = (i - 1) * stride
                    Enzyme.Compiler.atomic_accumulate!(
                        p_into + off,
                        p_from + off,
                        identity,
                        Val(true),
                    )
                end
            end
        elseif atomic && _atomic_inline_supported(T)
            indices = eachindex(from)
            checkbounds(into, indices)
            checkbounds(primal, indices)
            stride = Base.aligned_sizeof(T)
            GC.@preserve into from begin
                p_into = pointer(into)
                p_from = pointer(from)
                for i in indices
                    isdefinto = isassigned(into, i)
                    isdeffrom = isassigned(from, i)
                    if isdefinto && isdeffrom
                        off = (i - 1) * stride
                        _accumulate_inline!(
                            p_into + off,
                            p_from + off,
                            @inbounds(primal[i]),
                            seen,
                            Val(rtact),
                        )
                    elseif !isdefinto && !isdeffrom
                        continue
                    else
                        throw(AssertionError("Unimplemented accumulate_into for array elements at index $i of type $RT"))
                    end
                end
            end
        else
            for i in eachindex(from)
                isdefinto = isassigned(into, i)
                isdeffrom = isassigned(from, i)
                if isdefinto && isdeffrom
                    xi_into = @inbounds into[i]
                    xi_from = @inbounds from[i]
                    tup = accumulate_into(xi_into, seen, xi_from, primal[i], Val(rtact), Val(atomic))
                    if tup[1] !== xi_into
                        @inbounds into[i] = tup[1]
                    end
                    if tup[2] !== xi_from
                        @inbounds from[i] = tup[2]
                    end
                elseif !isdefinto && !isdeffrom
                    continue
                else
                    throw(AssertionError("Unimplemented accumulate_into for array elements at index $i of type $RT"))
                end
            end
        end
    end
    return seen[into]
end

@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
        ::Val{atomic} = Val(false),
    )::Tuple{RT, RT} where {RT <: AbstractFloat, rtact, atomic}
    return (into + from, RT(0))
end

@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
        ::Val{atomic} = Val(false),
    )::Tuple{RT, RT} where {RT <: Complex{<:AbstractFloat}, rtact, atomic}
    return (into + from, zero(RT))
end

@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
        ::Val{atomic} = Val(false),
    )::Tuple{RT, RT} where {RT <: Tuple, rtact, atomic}
    if Enzyme.Compiler.guaranteed_const(RT)
        return (into, from)
    end
    res = ntuple(Val(length(into))) do i
        Base.@_inline_meta
        @inline accumulate_into(into[i], seen, from[i], primal[i], Val(rtact), Val(atomic))
    end
    new_into = map(first, res)
    new_from = map(Base.Fix2(Base.getindex, 2), res)
    return (new_into, new_from)
end

@inline function accumulate_into(
        into::RT,
        seen::IdDict,
        from::RT,
        primal::RT,
        ::Val{rtact},
        ::Val{atomic} = Val(false),
    )::Tuple{RT, RT} where {RT, rtact, atomic}
    if Enzyme.Compiler.guaranteed_const(RT)
        return (into, from)
    end
    if rtact && into === primal
        return (into, from)
    end
    if ismutable(into)
        if !haskey(seen, into)
            seen[into] = (into, from)
            _accumulate_mutable_fields!(into, seen, from, primal, Val(rtact), Val(atomic))
        end
        return seen[into]
    else
        nf = fieldcount(RT)
        if nf == 0
            return (into, from)
        end
        flds_into = Vector{Any}(undef, nf)
        flds_from = Vector{Any}(undef, nf)
        nf_def = nf
        for i in 1:nf
            isdeffrom = isdefined(from, i)
            isdefinto = isdefined(into, i)
            if isdeffrom && isdefinto
                xi_into = getfield(into, i)
                xi_from = getfield(from, i)
                xi_primal = getfield(primal, i)
                tup = accumulate_into(xi_into, seen, xi_from, xi_primal, Val(rtact), Val(atomic))
                flds_into[i] = tup[1]
                flds_from[i] = tup[2]
            elseif !isdeffrom && !isdefinto
                nf_def = i - 1
                break
            else
                throw(AssertionError("Unimplemented accumulate_into for type $RT"))
            end
        end
        new_into = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), RT, flds_into, nf_def)::RT
        new_from = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), RT, flds_from, nf_def)::RT
        return (new_into, new_from)
    end
end

@inline function _reverse_deepcopy!(config, x, shadow, rtact::Val, atomic::Val)
    if EnzymeRules.width(config) == 1
        accumulate_into(x.dval, IdDict(), shadow, x.val, rtact, atomic)
    else
        for i in 1:EnzymeRules.width(config)
            accumulate_into(x.dval[i], IdDict(), shadow[i], x.val, rtact, atomic)
        end
    end
    return nothing
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        ::Type{RT},
        shadow,
        x::Annotation{Ty},
    ) where {RT, Ty}
    if x isa Active
        @assert !EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            return (Enzyme.make_zero(x.val),)
        else
            return (
                ntuple(Val(EnzymeRules.width(config))) do _
                    Base.@_inline_meta
                    Enzyme.make_zero(x.val)
                end,
            )
        end
    end
    rtact = EnzymeRules.runtime_activity(config)
    if EnzymeRules.needs_shadow(config) && !(x isa Const)
        if Base.Threads.nthreads() > 1
            _reverse_deepcopy!(config, x, shadow, Val(rtact), Val(true))
        else
            _reverse_deepcopy!(config, x, shadow, Val(rtact), Val(false))
        end
    end

    return (nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        dret::Active,
        shadow,
        x::Annotation,
    )
    return (x isa Active ? dret.val : nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.deepcopy)},
        dret::NTuple{N, Active},
        shadow,
        x::Annotation,
    ) where {N}
    if x isa Active
        return (
            ntuple(Val(N)) do i
                Base.@_inline_meta
                dret[i].val
            end,
        )
    else
        return (nothing,)
    end
end


@inline function pmap_fwd(
        idx,
        tapes::Vector,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    return @inbounds tapes[idx] = thunk(f, Const(idx), fargs...)[1]
end

@inline function pmap_fwd(
        idx,
        tapes::Ptr,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    return unsafe_store!(tapes, thunk(f, Const(idx), fargs...)[1], idx)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Enzyme.pmap)},
        ::Type{Const{Nothing}},
        body::BodyTy,
        count,
        args::Vararg{Annotation, N},
    ) where {BodyTy, N}

    config2 = ReverseModeSplit{
        false,
        false,
        EnzymeRules.runtime_activity(config),
        EnzymeRules.strong_zero(config),
        EnzymeRules.width(config),
        EnzymeRules.overwritten(config)[2:end],
        InlineABI,
        false,
        false,
        false,
    }()
    fwd_thunk, rev_thunk =
        autodiff_thunk(config2, BodyTy, Const, typeof(count), map(typeof, args)...)

    TapeType = EnzymeRules.tape_type(fwd_thunk)

    tapes = if Enzyme.Compiler.any_jltypes(TapeType)
        Vector{TapeType}(undef, count.val)
    else
        Base.unsafe_convert(Ptr{TapeType}, Libc.malloc(sizeof(TapeType) * count.val))
    end

    Enzyme.pmap(pmap_fwd, count.val, tapes, fwd_thunk, body, args...)
    return EnzymeRules.AugmentedReturn(nothing, nothing, tapes)
end

@inline function pmap_rev(
        idx,
        tapes::Vector,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    return thunk(f, Const(idx), fargs..., @inbounds tapes[idx])
end

@inline function pmap_rev(
        idx,
        tapes::Ptr,
        thunk::ThunkTy,
        f::F,
        fargs::Vararg{Annotation, N},
    ) where {ThunkTy, F, N}
    return thunk(f, Const(idx), fargs..., unsafe_load(tapes, idx))
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Enzyme.pmap)},
        ::Type{Const{Nothing}},
        tapes,
        body::BodyTy,
        count,
        args::Vararg{Annotation, N},
    ) where {BodyTy, N}

    config2 = ReverseModeSplit{
        false,
        false,
        EnzymeRules.runtime_activity(config),
        EnzymeRules.strong_zero(config),
        EnzymeRules.width(config),
        EnzymeRules.overwritten(config)[2:end],
        InlineABI,
        false,
        false,
        false,
    }()
    fwd_thunk, rev_thunk =
        autodiff_thunk(config2, BodyTy, Const, typeof(count), map(typeof, args)...)

    Enzyme.pmap(pmap_rev, count.val, tapes, rev_thunk, body, args...)

    TapeType = EnzymeRules.tape_type(fwd_thunk)

    if !Enzyme.Compiler.any_jltypes(TapeType)
        Libc.free(tapes)
    end

    return ntuple(Returns(nothing), Val(2 + length(args)))
end

if isdefined(Base, :hvcat_fill!)
    # Force a rule around hvcat_fill as it is type unstable if the tuple is not of the same type (e.g., int, float, int, float)
    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig,
            func::Const{typeof(Base.hvcat_fill!)},
            ::Type{RT},
            out::Annotation{AT},
            inp::Annotation{BT},
        ) where {RT, AT <: Array, BT <: Tuple}
        primal = if EnzymeRules.needs_primal(config)
            out.val
        else
            nothing
        end
        shadow = if EnzymeRules.needs_shadow(config)
            out.dval
        else
            nothing
        end
        func.val(out.val, inp.val)
        return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
    end

    function EnzymeRules.reverse(
            config::EnzymeRules.RevConfig,
            func::Const{typeof(Base.hvcat_fill!)},
            ::Type{RT},
            _,
            out::Annotation{AT},
            inp::Annotation{BT},
        ) where {RT, AT <: Array, BT <: Tuple}
        nr, nc = size(out.val, 1), size(out.val, 2)
        for b in 1:EnzymeRules.width(config)
            da = if EnzymeRules.width(config) == 1
                out.dval
            else
                out.dval[b]
            end
            i = 1
            j = 1
            if (typeof(inp) <: Active)
                dinp = ntuple(Val(length(inp.val))) do k
                    Base.@_inline_meta
                    res = da[i, j]
                    da[i, j] = 0
                    j += 1
                    if j == nc + 1
                        i += 1
                        j = 1
                    end
                    T = BT.parameters[k]
                    if T <: AbstractFloat
                        T(res)
                    else
                        T(0)
                    end
                end
                return (nothing, dinp)::Tuple{Nothing, BT}
            end
        end
        return (nothing, nothing)
    end
end

function EnzymeRules.forward(config, ::Const{typeof(Base.finalizer)}, _, f::Const, o)
    f = f.val
    Base.finalizer(f, o.val)
    if EnzymeRules.width(config) == 1
        Base.finalizer(f, o.dval)
    else
        foreach(o.dval) do dv
            Base.finalizer(f, dv)
        end
    end

    if EnzymeRules.needs_primal(config)
        return o
    else
        return nothing
    end
end

function EnzymeRules.augmented_primal(config, ::Const{typeof(Base.finalizer)}, _, f::Const, o)
    @assert !(o isa Active)
    f = f.val
    Base.finalizer(f, o.val)
    if EnzymeRules.width(config) == 1
        Base.finalizer(f, o.dval)
    else
        foreach(o.dval) do dv
            Base.finalizer(f, dv)
        end
    end

    primal = EnzymeRules.needs_primal(config) ? o.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? o.dval : nothing

    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(config, ::Const{typeof(Base.finalizer)}, dret, tape, f::Const, o)
    # No-op
    return (nothing, nothing)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(EnzymeCore.make_zero)},
        RT,
        prev::Annotation{T},
    ) where {T}
    primal = if EnzymeRules.needs_primal(config)
        func.val(prev.val)
    else
        nothing
    end

    if EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            shadow = EnzymeCore.make_zero(prev.val)
            if EnzymeRules.needs_primal(config)
                return EnzymeRules.forward_rule_return_type(config, RT)(primal, shadow)
            else
                return shadow
            end
        else
            shadows = ntuple(Val(EnzymeRules.width(config))) do _
                EnzymeCore.make_zero(prev.val)
            end
            if EnzymeRules.needs_primal(config)
                return EnzymeRules.forward_rule_return_type(config, RT)(primal, shadows)
            else
                return shadows
            end
        end
    else
        return primal
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(EnzymeCore.make_zero)},
        ::Type{RT},
        prev::Annotation{T},
    ) where {RT, T}
    primal = if EnzymeRules.needs_primal(config)
        func.val(prev.val)
    else
        nothing
    end

    shadow = if EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            EnzymeCore.make_zero(prev.val)
        else
            ntuple(Val(EnzymeRules.width(config))) do _
                EnzymeCore.make_zero(prev.val)
            end
        end
    else
        nothing
    end

    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(EnzymeCore.make_zero)},
        ::Type{RT},
        tape,
        prev::Annotation{T},
    ) where {RT, T}
    return (nothing,)
end

# Locks
#
# Taking or releasing a lock carries no derivative information, but the
# region it protects is replayed in the reverse sweep, so the reverse pass must
# hold the same lock over the same region.  The adjoint of `lock` is therefore
# `unlock` and the adjoint of `unlock` is `lock`; `trylock` releases in the
# reverse pass exactly when it acquired in the forward pass.  The shadow lock
# is never touched.
#
# The closure-taking `lock(f, l)` / `trylock(f, l)` methods are deliberately
# not matched, since `f` may be active; they reach these rules through the
# inner single-argument calls.

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.lock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return nothing
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.unlock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return nothing
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(Base.trylock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    acquired = func.val(l.val)
    return EnzymeRules.needs_primal(config) ? acquired : nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.lock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.lock)},
        ::Type{<:Const},
        ::Nothing,
        l::Annotation{<:Base.AbstractLock},
    )
    Base.unlock(l.val)
    return (nothing,)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.unlock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    func.val(l.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.unlock)},
        ::Type{<:Const},
        ::Nothing,
        l::Annotation{<:Base.AbstractLock},
    )
    Base.lock(l.val)
    return (nothing,)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(Base.trylock)},
        ::Type{<:Const},
        l::Annotation{<:Base.AbstractLock},
    )
    acquired = func.val(l.val)
    primal = EnzymeRules.needs_primal(config) ? acquired : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, acquired)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.trylock)},
        ::Type{<:Const},
        tape::Bool,
        l::Annotation{<:Base.AbstractLock},
    )
    if tape
        Base.unlock(l.val)
    end
    return (nothing,)
end

# Base.sync_end
#
# In forward mode, `newtask_fwd` runs primal and all shadow lanes in a single
# task (`shadow(t) === t`), so running `Base.sync_end(c.val)` suffices.
#
# In reverse mode, `newtask_augfwd` produces a primal task `ftask` and a shared
# reverse task `rtask`, which `put!` pushes into `c` and its shadow channel(s).
# Running `Base.sync_end(c.val)` in the augmented primal drains `c.val` while
# leaving each shadow channel's `data` buffer intact (so preceding `put!`/`push!`
# reverse passes such as `jl_array_grow_end_rev` on Julia 1.10 also see the
# expected length).  The reverse pass enqueues each unstarted shadow `Task` in
# reverse order via `Base.enq_work`.

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        c::Annotation{Channel{Any}},
    )
    Base.sync_end(c.val)
    return nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        c::Annotation{Channel{Any}},
    )
    Base.sync_end(c.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        ::Nothing,
        c::Const{Channel{Any}},
    )
    return (nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.sync_end)},
        ::Type{<:Const},
        ::Nothing,
        c::Annotation{Channel{Any}},
    )
    if EnzymeRules.width(config) == 1
        dc = c.dval
        if !(EnzymeRules.runtime_activity(config) && dc === c.val)
            for i in length(dc.data):-1:1
                rt = dc.data[i]
                if rt isa Task && !istaskstarted(rt)
                    Base.enq_work(rt)
                end
            end
        end
    else
        seen = Task[]
        for b in 1:EnzymeRules.width(config)
            dc = c.dval[b]
            if EnzymeRules.runtime_activity(config) && dc === c.val
                continue
            end
            for i in length(dc.data):-1:1
                rt = dc.data[i]
                if rt isa Task && !istaskstarted(rt) && !any(t -> t === rt, seen)
                    push!(seen, rt)
                    Base.enq_work(rt)
                end
            end
        end
    end
    return (nothing,)
end
