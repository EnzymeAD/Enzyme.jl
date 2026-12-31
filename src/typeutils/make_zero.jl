@inline function EnzymeCore.make_zero(x::FT)::FT where {FT <: AbstractFloat}
    return Base.zero(x)
end
@inline function EnzymeCore.make_zero(x::Complex{FT})::Complex{FT} where {FT <: AbstractFloat}
    return Base.zero(x)
end
@inline function EnzymeCore.make_zero(
        x::Array{FT, N},
    )::Array{FT, N} where {FT <: AbstractFloat, N}
    return Base.zero(x)
end
@inline function EnzymeCore.make_zero(
        x::Array{Complex{FT}, N},
    )::Array{Complex{FT}, N} where {FT <: AbstractFloat, N}
    return Base.zero(x)
end

@static if VERSION < v"1.11-"
else
    @inline function EnzymeCore.make_zero(
            x::GenericMemory{kind, FT},
        )::GenericMemory{kind, FT} where {FT <: AbstractFloat, kind}
        return Base.zero(x)
    end
    @inline function EnzymeCore.make_zero(
            x::GenericMemory{kind, Complex{FT}},
        )::GenericMemory{kind, Complex{FT}} where {FT <: AbstractFloat, kind}
        return Base.zero(x)
    end
end


@inline function EnzymeCore.make_zero(
        ::Type{Array{Union{}, N}},
        seen::IdDict,
        prev::Array{Union{}, N},
        ::Val{copy_if_inactive} = Val(false),
    )::Array{Union{}, N} where {copy_if_inactive, N}
    if haskey(seen, prev)
        return seen[prev]
    end
    newa = copy(prev)
    seen[prev] = newa
    return newa
end

@inline function EnzymeCore.make_zero(
        ::Type{Array{FT, N}},
        seen::IdDict,
        prev::Array{FT, N},
        ::Val{copy_if_inactive} = Val(false),
    )::Array{FT, N} where {copy_if_inactive, FT <: AbstractFloat, N}
    if haskey(seen, prev)
        return seen[prev]
    end
    newa = Base.zero(prev)
    seen[prev] = newa
    return newa
end
@inline function EnzymeCore.make_zero(
        ::Type{Array{Complex{FT}, N}},
        seen::IdDict,
        prev::Array{Complex{FT}, N},
        ::Val{copy_if_inactive} = Val(false),
    )::Array{Complex{FT}, N} where {copy_if_inactive, FT <: AbstractFloat, N}
    if haskey(seen, prev)
        return seen[prev]
    end
    newa = Base.zero(prev)
    seen[prev] = newa
    return newa
end

@static if VERSION < v"1.11-"
else
    @inline function EnzymeCore.make_zero(
            ::Type{GenericMemory{kind, FT}},
            seen::IdDict,
            prev::GenericMemory{kind, FT},
            ::Val{copy_if_inactive} = Val(false),
        )::GenericMemory{kind, FT} where {copy_if_inactive, FT <: AbstractFloat, kind}
        if haskey(seen, prev)
            return seen[prev]
        end
        newa = Base.zero(prev)
        seen[prev] = newa
        return newa
    end
    @inline function EnzymeCore.make_zero(
            ::Type{GenericMemory{kind, Complex{FT}}},
            seen::IdDict,
            prev::GenericMemory{kind, Complex{FT}},
            ::Val{copy_if_inactive} = Val(false),
        )::GenericMemory{kind, Complex{FT}} where {copy_if_inactive, FT <: AbstractFloat, kind}
        if haskey(seen, prev)
            return seen[prev]
        end
        newa = Base.zero(prev)
        seen[prev] = newa
        return newa
    end
end

@inline function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    )::RT where {copy_if_inactive, RT <: AbstractFloat}
    return RT(0)
end

@inline function EnzymeCore.make_zero(
        ::Type{Complex{RT}},
        seen::IdDict,
        prev::Complex{RT},
        ::Val{copy_if_inactive} = Val(false),
    )::Complex{RT} where {copy_if_inactive, RT <: AbstractFloat}
    return Complex{RT}(0)
end

@inline function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    )::RT where {copy_if_inactive, RT <: Array}
    if haskey(seen, prev)
        return seen[prev]
    end
    if guaranteed_const(RT)
        return copy_if_inactive ? Base.deepcopy_internal(prev, seen) : prev
    end
    newa = RT(undef, size(prev))
    seen[prev] = newa
    for I in eachindex(prev)
        if isassigned(prev, I)
            pv = prev[I]
            innerty = Core.Typeof(pv)
            @inbounds newa[I] =
                EnzymeCore.make_zero(innerty, seen, pv, Val(copy_if_inactive))
        end
    end
    return newa
end

@static if VERSION < v"1.11-"
else
    @inline function EnzymeCore.make_zero(
            ::Type{RT},
            seen::IdDict,
            prev::RT,
            ::Val{copy_if_inactive} = Val(false),
        )::RT where {copy_if_inactive, RT <: GenericMemory}
        if haskey(seen, prev)
            return seen[prev]
        end
        if guaranteed_const(RT)
            return copy_if_inactive ? Base.deepcopy_internal(prev, seen) : prev
        end
        newa = RT(undef, size(prev))
        seen[prev] = newa
        for I in eachindex(prev)
            if isassigned(prev, I)
                pv = prev[I]
                innerty = Core.Typeof(pv)
                @inbounds newa[I] =
                    EnzymeCore.make_zero(innerty, seen, pv, Val(copy_if_inactive))
            end
        end
        return newa
    end
end

@static if VERSION < v"1.11-"
else
    # A `MemoryRef` must point into the shadow of its `Memory`. The generic struct method
    # would zero the `Memory` but copy the `ptr_or_offset` field, leaving the shadow
    # `MemoryRef` pointing into the primal data.
    @inline function EnzymeCore.make_zero(
            ::Type{RT},
            seen::IdDict,
            prev::RT,
            ::Val{copy_if_inactive} = Val(false),
        )::RT where {copy_if_inactive, RT <: GenericMemoryRef}
        if haskey(seen, prev)
            return seen[prev]
        end
        if guaranteed_const(RT)
            return copy_if_inactive ? Base.deepcopy_internal(prev, seen) : prev
        end
        mem = prev.mem
        newmem = EnzymeCore.make_zero(Core.Typeof(mem), seen, mem, Val(copy_if_inactive))
        # `memoryrefoffset` is 1-based; no bounds check, so that refs into empty
        # memories (e.g. of an empty `Vector`) are supported as well
        newref = Base.memoryref(newmem)
        offset = Base.memoryrefoffset(prev)
        if offset != 1
            newref = @inbounds Base.memoryref(newref, offset)
        end
        seen[prev] = newref
        return newref
    end
end

@inline function EnzymeCore.make_zero(
        ::Type{NamedTuple{A, RT}},
        seen::IdDict,
        prev::NamedTuple{A, RT},
        ::Val{copy_if_inactive} = Val(false),
    )::NamedTuple{A, RT} where {copy_if_inactive, A, RT}
    prevtup = RT(prev)
    TT = Core.Typeof(prevtup)  # RT can be abstract
    return NamedTuple{A, RT}(EnzymeCore.make_zero(TT, seen, prevtup, Val(copy_if_inactive)))
end

@inline function EnzymeCore.make_zero(
        ::Type{Core.Box},
        seen::IdDict,
        prev::Core.Box,
        ::Val{copy_if_inactive} = Val(false),
    ) where {copy_if_inactive}
    if haskey(seen, prev)
        return seen[prev]
    end
    prev2 = prev.contents
    res = Core.Box()
    seen[prev] = res
    res.contents = EnzymeCore.make_zero(Core.Typeof(prev2), seen, prev2, Val(copy_if_inactive))
    return res
end

@inline function EnzymeCore.make_zero(
        ::Type{Core.SimpleVector},
        seen::IdDict,
        prev::Core.SimpleVector,
        ::Val{copy_if_inactive} = Val(false),
    )::Core.SimpleVector where {copy_if_inactive}
    if haskey(seen, prev)
        return seen[prev]
    end
    data = Vector{Any}(undef, length(prev))
    for i in eachindex(prev)
        v = prev[i]
        @inbounds data[i] = EnzymeCore.make_zero(Core.Typeof(v), seen, v, Val(copy_if_inactive))
    end
    newa = Core.svec(data...)
    seen[prev] = newa
    return newa
end

@inline function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    )::RT where {copy_if_inactive, RT <: Dict}
    if haskey(seen, prev)
        return seen[prev]
    end
    res = empty(prev)
    seen[prev] = res
    for (k, v) in prev
        new_v = EnzymeCore.make_zero(Core.Typeof(v), seen, v, Val(copy_if_inactive))
        res[k] = new_v
    end
    return res
end

# Generator helper: build an immutable `T` from per-field expressions. Fields past
# `nf - n_uninitialized` may be undefined, and once one is, so are all later ones.
function new_immutable_expr(T::DataType, fieldexprs::Vector{Any}, record_seen::Bool)
    nf = fieldcount(T)
    ninit = nf - T.name.n_uninitialized
    vars = [Symbol(:z_, i) for i in 1:nf]
    exprs = Any[]
    for i in 1:(nf + 1)
        if i > ninit
            newexpr = Expr(:new, T, vars[1:(i - 1)]...)
            ret = record_seen ? :(y = $newexpr; seen[prev] = y; return y) : :(return $newexpr)
            if i > nf
                push!(exprs, ret)
            else
                push!(
                    exprs, :(
                        if !isdefined(prev, $i)
                            $ret
                        end
                    )
                )
            end
        end
        if i <= nf
            push!(exprs, :($(vars[i]) = $(fieldexprs[i])::$(fieldtype(T, i))))
        end
    end
    return Expr(:block, exprs...)
end

function _make_zero_field_val_expr(
        @nospecialize(FT),
        state::ActivityState,
        copy_if_inactive::Bool,
        i::Int,
    )
    if state == AnyState
        if copy_if_inactive &&
                !(
                Base.isconcretetype(FT) &&
                    (Base.isbitstype(FT) || FT === String || FT === Symbol || FT === Module)
            )
            return :(Base.deepcopy_internal(getfield(prev, $i), seen))
        end
        return :(getfield(prev, $i))
    elseif Base.isconcretetype(FT) && !(FT <: Type)
        return :(EnzymeCore.make_zero($FT, seen, getfield(prev, $i), Val($copy_if_inactive)))
    else
        return :(
            let xi = getfield(prev, $i)
                EnzymeCore.make_zero(Core.Typeof(xi), seen, xi, Val($copy_if_inactive))
            end
        )
    end
end

function make_zero_4arg_generator(
        world::UInt,
        source::Union{Method, LineNumberNode},
        copy_if_inactive,
        RT,
        self,
        _ty,
        _seen,
        _prev,
        _val,
    )
    @nospecialize copy_if_inactive RT self _ty _seen _prev _val
    deps = Base.IdSet{Any}()
    res = activity_result(RT, world, 0x00)
    union!(deps, res.deps)

    body = if res.state == AnyState
        if copy_if_inactive &&
                !(
                Base.isconcretetype(RT) &&
                    (Base.isbitstype(RT) || RT === String || RT === Symbol || RT === Module)
            )
            quote
                Base.@_inline_meta
                return Base.deepcopy_internal(prev, seen)::$RT
            end
        else
            quote
                Base.@_inline_meta
                return prev
            end
        end
    elseif !Base.isconcretetype(RT)
        quote
            Base.@_inline_meta
            haskey(seen, prev) && return seen[prev]::$RT
            @assert !Base.isabstracttype($RT)
            @assert Base.isconcretetype($RT)
            return prev
        end
    else
        nf = fieldcount(RT)
        if ismutabletype(RT)
            exprs = Any[]
            for i in 1:nf
                FT = fieldtype(RT, i)
                ft_res = activity_result(FT, world, 0x00)
                union!(deps, ft_res.deps)
                val_expr = _make_zero_field_val_expr(FT, ft_res.state, copy_if_inactive, i)
                field_expr = quote
                    let zi = $val_expr
                        $(setfield_expr(RT, :y, i, :zi))
                    end
                end
                if !Base.isbitstype(FT)
                    field_expr = :(
                        if isdefined(prev, $i)
                            $field_expr
                        end
                    )
                end
                push!(exprs, field_expr)
            end
            quote
                Base.@_inline_meta
                haskey(seen, prev) && return seen[prev]::$RT
                y = ccall(:jl_new_struct_uninit, Any, (Any,), $RT)::$RT
                seen[prev] = y
                $(exprs...)
                return y
            end
        elseif nf == 0
            quote
                Base.@_inline_meta
                return prev
            end
        elseif RT <: Tuple
            fieldexprs = Any[]
            for i in 1:nf
                FT = fieldtype(RT, i)
                ft_res = activity_result(FT, world, 0x00)
                union!(deps, ft_res.deps)
                push!(fieldexprs, _make_zero_field_val_expr(FT, ft_res.state, copy_if_inactive, i))
            end
            quote
                Base.@_inline_meta
                return Core.tuple($(fieldexprs...))
            end
        else
            # isbits values hold no references, so there is no aliasing to preserve via `seen`
            record_seen = !Base.isbitstype(RT)
            fieldexprs = Any[]
            for i in 1:nf
                FT = fieldtype(RT, i)
                ft_res = activity_result(FT, world, 0x00)
                union!(deps, ft_res.deps)
                push!(fieldexprs, _make_zero_field_val_expr(FT, ft_res.state, copy_if_inactive, i))
            end
            if record_seen
                quote
                    Base.@_inline_meta
                    haskey(seen, prev) && return seen[prev]::$RT
                    $(new_immutable_expr(RT, fieldexprs, true))
                end
            else
                quote
                    Base.@_inline_meta
                    $(new_immutable_expr(RT, fieldexprs, false))
                end
            end
        end
    end

    return _finish_make_zero_codeinfo(
        Core.svec(Symbol("#self#"), :_ty, :seen, :prev, :_val),
        world,
        source,
        body,
        deps,
    )
end

@inline function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
    )::RT where {RT}
    return EnzymeCore.make_zero(RT, seen, prev, Val(false))
end

@eval function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive},
    )::RT where {copy_if_inactive, RT}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, make_zero_4arg_generator))
end

function make_zero_immutable!(prev::T, seen::S)::T where {T <: AbstractFloat, S}
    return zero(T)
end

function make_zero_immutable!(
        prev::Complex{T},
        seen::S,
    )::Complex{T} where {T <: AbstractFloat, S}
    return zero(Complex{T})
end

function make_zero_immutable_generator(
        world::UInt,
        source::Union{Method, LineNumberNode},
        T,
        S,
        self,
        _prev,
        _seen,
    )
    @nospecialize T S self _prev _seen
    deps = Base.IdSet{Any}()
    res = activity_result(T, world, 0x00)
    union!(deps, res.deps)

    no_seen = S === Nothing
    body = if res.state == AnyState
        quote
            Base.@_inline_meta
            return prev
        end
    elseif ismutabletype(T) || !Base.isconcretetype(T)
        quote
            Base.@_inline_meta
            @assert !ismutabletype($T)
            @assert !Base.isabstracttype($T)
            @assert Base.isconcretetype($T)
            return prev
        end
    else
        nf = fieldcount(T)
        if nf == 0
            # primitive types and singletons have nothing to zero; `new(T)` would be uninitialized
            quote
                Base.@_inline_meta
                return prev
            end
        else
            call = no_seen ? :(_make_zero_no_seen!(EnzymeCore.make_zero!, xi)) : :(EnzymeCore.make_zero!(xi, seen))
            fieldexprs = Any[]
            for i in 1:nf
                FT = fieldtype(T, i)
                ft_res = activity_result(FT, world, 0x00)
                union!(deps, ft_res.deps)
                if ft_res.state == AnyState
                    push!(fieldexprs, :(getfield(prev, $i)))
                elseif Base.isconcretetype(FT) && !(FT <: Type)
                    if !ismutabletype(FT)
                        push!(fieldexprs, :(make_zero_immutable!(getfield(prev, $i), seen)))
                    else
                        push!(
                            fieldexprs, :(
                                let xi = getfield(prev, $i)
                                    $call
                                    xi
                                end
                            )
                        )
                    end
                else
                    push!(
                        fieldexprs, :(
                            let xi = getfield(prev, $i), ST = Core.Typeof(xi)
                                if guaranteed_const(ST)
                                    xi
                                elseif !ismutabletype(ST)
                                    make_zero_immutable!(xi, seen)
                                else
                                    $call
                                    xi
                                end
                            end
                        )
                    )
                end
            end
            if T <: Tuple
                quote
                    Base.@_inline_meta
                    return Core.tuple($(fieldexprs...))
                end
            else
                quote
                    Base.@_inline_meta
                    $(new_immutable_expr(T, fieldexprs, false))
                end
            end
        end
    end

    return _finish_make_zero_codeinfo(
        Core.svec(Symbol("#self#"), :prev, :seen),
        world,
        source,
        body,
        deps,
    )
end

@eval function make_zero_immutable!(prev::T, seen::S)::T where {T, S}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, make_zero_immutable_generator))
end

macro register_make_zero_inplace(sym)
    return quote
        @inline function $sym(
                prev::Base.RefValue{T},
                seen::ST,
            )::Nothing where {T <: AbstractFloat, ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            prev[] = zero(T)
            return nothing
        end

        @inline function $sym(
                prev::Base.RefValue{Complex{T}},
                seen::ST,
            )::Nothing where {T <: AbstractFloat, ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            prev[] = zero(Complex{T})
            return nothing
        end
        @inline function $sym(
                prev::Array{T, N},
                seen::ST,
            )::Nothing where {T <: AbstractFloat, N, ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            fill!(prev, zero(T))
            return nothing
        end

        @inline function $sym(
                prev::Array{Complex{T}, N},
                seen::ST,
            )::Nothing where {T <: AbstractFloat, N, ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            fill!(prev, zero(Complex{T}))
            return nothing
        end

        @static if VERSION < v"1.11-"
        else
            @inline function $sym(
                    prev::GenericMemory{kind, T},
                    seen::ST,
                )::Nothing where {T <: AbstractFloat, kind, ST}
                if !isnothing(seen)
                    if prev in seen
                        return nothing
                    end
                    push!(seen, prev)
                end
                fill!(prev, zero(T))
                return nothing
            end

            @inline function $sym(
                    prev::GenericMemory{kind, Complex{T}},
                    seen::ST,
                )::Nothing where {T <: AbstractFloat, kind, ST}
                if !isnothing(seen)
                    if prev in seen
                        return nothing
                    end
                    push!(seen, prev)
                end
                fill!(prev, zero(Complex{T}))
                return nothing
            end
        end

        @inline function $sym(
                prev::Base.RefValue{T};
                deduplicate::Union{Val{true}, Val{false}} = Val(true),
            )::Nothing where {T <: AbstractFloat}
            $sym(prev, nothing)
            return nothing
        end

        @inline function $sym(
                prev::Base.RefValue{Complex{T}};
                deduplicate::Union{Val{true}, Val{false}} = Val(true),
            )::Nothing where {T <: AbstractFloat}
            $sym(prev, nothing)
            return nothing
        end

        @inline function $sym(
                prev::Array{T, N};
                deduplicate::Union{Val{true}, Val{false}} = Val(true),
            )::Nothing where {T <: AbstractFloat, N}
            $sym(prev, nothing)
            return nothing
        end

        @inline function $sym(
                prev::Array{Complex{T}, N};
                deduplicate::Union{Val{true}, Val{false}} = Val(true),
            )::Nothing where {T <: AbstractFloat, N}
            $sym(prev, nothing)
            return nothing
        end

        @static if VERSION < v"1.11-"
        else
            @inline function $sym(
                    prev::GenericMemory{kind, T};
                    deduplicate::Union{Val{true}, Val{false}} = Val(true),
                )::Nothing where {T <: AbstractFloat, kind}
                $sym(prev, nothing)
                return nothing
            end

            @inline function $sym(
                    prev::GenericMemory{kind, Complex{T}};
                    deduplicate::Union{Val{true}, Val{false}} = Val(true),
                )::Nothing where {T <: AbstractFloat, kind}
                $sym(prev, nothing)
                return nothing
            end
        end

        @inline function $sym(prev::Array{T, N}, seen::ST)::Nothing where {T, N, ST}
            if guaranteed_const(T)
                return nothing
            end
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            for I in eachindex(prev)
                if isassigned(prev, I)
                    pv = prev[I]
                    SBT = Core.Typeof(pv)
                    if guaranteed_const(SBT)
                        continue
                    elseif !ismutabletype(SBT)
                        @inbounds prev[I] = make_zero_immutable!(pv, seen)
                    else
                        isnothing(seen) ? _make_zero_no_seen!($sym, pv) : $sym(pv, seen)
                    end
                end
            end
            return nothing
        end

        @static if VERSION < v"1.11-"
        else
            @inline function $sym(prev::GenericMemory{kind, T}, seen::ST)::Nothing where {T, kind, ST}
                if guaranteed_const(T)
                    return nothing
                end
                if !isnothing(seen)
                    if prev in seen
                        return nothing
                    end
                    push!(seen, prev)
                end
                for I in eachindex(prev)
                    if isassigned(prev, I)
                        pv = prev[I]
                        SBT = Core.Typeof(pv)
                        if guaranteed_const(SBT)
                            continue
                        elseif !ismutabletype(SBT)
                            @inbounds prev[I] = make_zero_immutable!(pv, seen)
                        else
                            isnothing(seen) ? _make_zero_no_seen!($sym, pv) : $sym(pv, seen)
                        end
                    end
                end
                return nothing
            end
        end

        @inline function $sym(
                prev::Base.RefValue{T},
                seen::ST,
            )::Nothing where {T, ST}
            if guaranteed_const(T)
                return nothing
            end
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            pv = prev[]
            SBT = Core.Typeof(pv)
            if guaranteed_const(SBT)
                return nothing
            elseif !ismutabletype(SBT)
                prev[] = make_zero_immutable!(pv, seen)
            else
                isnothing(seen) ? _make_zero_no_seen!($sym, pv) : $sym(pv, seen)
            end
            return nothing
        end

        @inline function $sym(prev::Core.Box, seen::ST)::Nothing where {ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            pv = prev.contents
            SBT = Core.Typeof(pv)
            if guaranteed_const(SBT)
                return nothing
            elseif !ismutabletype(SBT)
                prev.contents = make_zero_immutable!(pv, seen)
            else
                isnothing(seen) ? _make_zero_no_seen!($sym, pv) : $sym(pv, seen)
            end
            return nothing
        end

        @inline function $sym(prev::Dict, seen::ST)::Nothing where {ST}
            if !isnothing(seen)
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
            end
            for (k, v) in prev
                SBT = Core.Typeof(v)
                if guaranteed_const(SBT)
                    continue
                elseif !ismutabletype(SBT)
                    prev[k] = make_zero_immutable!(v, seen)
                else
                    isnothing(seen) ? _make_zero_no_seen!($sym, v) : $sym(v, seen)
                end
            end
            return nothing
        end
    end
end

@register_make_zero_inplace(Enzyme.make_zero!)
@register_make_zero_inplace(Enzyme.remake_zero!)

# Conservatively determine at compile time (in `world`) whether a value of type
# `T` could contain a reference cycle or two references to the same active
# mutable object. Inactive (`AnyState`) subtrees are skipped, recording their
# activity dependencies in `deps` so the caller attaches the proper backedges.
function _can_alias_mutable(
        @nospecialize(T),
        world::UInt,
        deps::Base.IdSet{Any},
        has_mut::Base.IdSet{Any} = Base.IdSet{Any}(),
        no_mut::Base.IdSet{Any} = Base.IdSet{Any}(),
    )::Bool
    T === Union{} && return false
    if T isa Union
        return _can_alias_mutable(T.a, world, deps, has_mut, no_mut) ||
            _can_alias_mutable(T.b, world, deps, has_mut, no_mut)
    end
    res = activity_result(T, world, 0x00)
    union!(deps, res.deps)
    res.state == AnyState && return false
    Base.isconcretetype(T) || return true
    Base.isbitstype(T) && return false
    T === Core.SimpleVector && return true
    T in no_mut && return false
    T in has_mut && return true
    push!(has_mut, T)
    n_before = length(has_mut)
    if T <: Array
        return _can_alias_mutable(T.parameters[1], world, deps, has_mut, no_mut) ||
            length(has_mut) > n_before
    end
    @static if VERSION >= v"1.11-"
        if T <: GenericMemory
            return _can_alias_mutable(T.parameters[2], world, deps, has_mut, no_mut) ||
                length(has_mut) > n_before
        end
    end
    if T <: Dict
        return _can_alias_mutable(T.parameters[2], world, deps, has_mut, no_mut) ||
            length(has_mut) > n_before
    end
    for i in 1:fieldcount(T)
        _can_alias_mutable(fieldtype(T, i), world, deps, has_mut, no_mut) && return true
    end
    if !ismutabletype(T) && length(has_mut) == n_before
        delete!(has_mut, T)
        push!(no_mut, T)
    end
    return false
end

# Conservatively determine at compile time (in `world`) whether a value of type
# `T` could contain a reference cycle through active objects, by looking for a
# cycle among the types `make_zero!` recurses into (`visiting` holds the types on
# the current path, `acyclic` the ones already cleared). Unlike
# `_can_alias_mutable`, this is false for a type that merely holds the same
# mutable type twice, e.g. `Tuple{Vector{Float64}, Vector{Float64}}`.
function _can_cycle_mutable(
        @nospecialize(T),
        world::UInt,
        deps::Base.IdSet{Any},
        visiting::Base.IdSet{Any} = Base.IdSet{Any}(),
        acyclic::Base.IdSet{Any} = Base.IdSet{Any}(),
    )::Bool
    T === Union{} && return false
    if T isa Union
        return _can_cycle_mutable(T.a, world, deps, visiting, acyclic) ||
            _can_cycle_mutable(T.b, world, deps, visiting, acyclic)
    end
    res = activity_result(T, world, 0x00)
    union!(deps, res.deps)
    res.state == AnyState && return false
    Base.isconcretetype(T) || return true
    Base.isbitstype(T) && return false
    T === Core.SimpleVector && return true
    T in visiting && return true
    T in acyclic && return false
    push!(visiting, T)
    if T <: Array
        _can_cycle_mutable(T.parameters[1], world, deps, visiting, acyclic) && return true
    elseif T <: Dict || @static(VERSION >= v"1.11-" ? T <: GenericMemory : false)
        _can_cycle_mutable(T.parameters[2], world, deps, visiting, acyclic) && return true
    else
        for i in 1:fieldcount(T)
            _can_cycle_mutable(fieldtype(T, i), world, deps, visiting, acyclic) && return true
        end
    end
    delete!(visiting, T)
    push!(acyclic, T)
    return false
end

@noinline function _throw_immutable_make_zero(@nospecialize(xi))
    throw(
        ArgumentError(
            string(
                "cannot set ",
                xi,
                " to zero in-place, as it contains differentiable values in immutable positions\n",
                "If the argument is known to have all immutable positions already zero (e.g. was the result of Enzyme.make_zero), Enzyme.remake_zero! will skip this error check.",
            )
        )
    )
end

# Generator helper: set field `i` of mutable `obj::T`, including `const` fields.
function setfield_expr(T::DataType, obj::Symbol, i::Int, val::Symbol)
    if Base.isconst(T, i)
        return :(ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), $obj, $(i - 1), $val))
    end
    return :(setfield!($obj, $i, $val))
end

function _finish_make_zero_codeinfo(
        slotnames::Core.SimpleVector,
        world::UInt,
        source::Union{Method, LineNumberNode},
        @nospecialize(body),
        deps::Base.IdSet{Any},
        @nospecialize(method_sig = nothing),
    )
    stub = Core.GeneratedFunctionStub(identity, slotnames, Core.svec())
    ci = Enzyme.lower_generated_body(@__MODULE__, stub, world, source, body)
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))
    edges = add_activity_edges!(Any[], deps, world, min_world, max_world)
    # `body` was chosen from the set of methods that match `method_sig`.
    if method_sig !== nothing
        add_method_set_edge!(edges, method_sig, world, min_world, max_world)
    end
    # Lowering may have given the code edges of its own (to the bindings it refers to, since
    # Julia 1.12); keep them.
    if isdefined(ci, :edges) && ci.edges !== nothing
        for edge in ci.edges
            push!(edges, edge)
        end
    end
    ci.edges = edges
    bound_worlds!(ci, min_world, max_world)
    return ci
end

# Generator of the generic 1-arg `fn(prev::T)`, with or without the `deduplicate` keyword,
# for `fn` either `make_zero!` or `remake_zero!`. The keyword reaches the generic method
# even for a type with a 1-arg method of its own, such as the one that
# `fn(prev::T, seen::IdSet{Any} = IdSet())` defines, so that method is called if there is
# one. Otherwise forward to the 2-arg method, with an `IdSet` if a value of type `T` needs
# one: to zero every mutable value once if `deduplicate`, otherwise only to terminate on a
# reference cycle.
function _make_zero_1arg_generator(
        world::UInt,
        source::Union{Method, LineNumberNode},
        slotnames::Core.SimpleVector,
        @nospecialize(F),
        @nospecialize(T),
        deduplicate::Bool,
    )
    sig = Tuple{F, T}
    lo = Ref{UInt}(typemin(UInt))
    hi = Ref{UInt}(typemax(UInt))
    matches = Base._methods_by_ftype(sig, nothing, -1, world, false, lo, hi, Ptr{Int32}(C_NULL))
    generic = matches isa Vector && length(matches) == 1 &&
        (matches[1]::Core.MethodMatch).method.sig == Tuple{F, Any}
    fn = F.instance
    remake = fn === EnzymeCore.remake_zero!
    deps = Base.IdSet{Any}()
    res = activity_result(T, world, 0x00)
    union!(deps, res.deps)
    body = if !generic
        quote
            Base.@_inline_meta
            return $fn(prev)
        end
    elseif res.state == AnyState ||
            (remake && res.state == ActiveState && Base.isconcretetype(T) && !ismutabletype(T))
        quote
            Base.@_inline_meta
            return nothing
        end
    elseif deduplicate ? _can_alias_mutable(T, world, deps) : _can_cycle_mutable(T, world, deps)
        quote
            Base.@_inline_meta
            return $fn(prev, Base.IdSet())
        end
    else
        quote
            Base.@_inline_meta
            return $fn(prev, nothing)
        end
    end
    return _finish_make_zero_codeinfo(slotnames, world, source, body, deps, sig)
end

# Generator helper shared by the generic 2-arg `make_zero!` and `remake_zero!` methods.
function _make_zero_2arg_generator(
        world::UInt,
        source::Union{Method, LineNumberNode},
        @nospecialize(T),
        @nospecialize(S),
        remake::Bool,
    )
    deps = Base.IdSet{Any}()
    res = activity_result(T, world, 0x00)
    union!(deps, res.deps)
    no_seen = S === Nothing

    body = if res.state == AnyState ||
            (remake && res.state == ActiveState && Base.isconcretetype(T) && !ismutabletype(T))
        quote
            Base.@_inline_meta
            return nothing
        end
    elseif !Base.isconcretetype(T)
        quote
            Base.@_inline_meta
            @assert !Base.isabstracttype($T)
            @assert Base.isconcretetype($T)
            return nothing
        end
    else
        nf = fieldcount(T)
        if nf == 0
            quote
                Base.@_inline_meta
                return nothing
            end
        else
            is_parent_mut = ismutabletype(T)
            dup_call = no_seen ? :(_make_zero_no_seen!(EnzymeCore.make_zero!, xi)) :
                :(EnzymeCore.make_zero!(xi, seen))
            remake_call = no_seen ? :(_make_zero_no_seen!(EnzymeCore.remake_zero!, xi)) :
                :(EnzymeCore.remake_zero!(xi, seen))
            exprs = Any[]
            for i in 1:nf
                FT = fieldtype(T, i)
                ft_res = activity_result(FT, world, 0x00)
                union!(deps, ft_res.deps)
                ft_res.state == AnyState && continue

                concrete_ft = Base.isconcretetype(FT) && !(FT <: Type)
                always_def = T <: Tuple || Base.isbitstype(FT)

                if concrete_ft
                    field_body = if is_parent_mut && !ismutabletype(FT)
                        quote
                            yi = make_zero_immutable!(xi, seen)
                            $(setfield_expr(T, :prev, i, :yi))
                        end
                    elseif ft_res.state == DupState
                        dup_call
                    elseif !remake
                        :(_throw_immutable_make_zero(xi))
                    elseif ft_res.state == MixedState
                        remake_call
                    else
                        # ActiveState in remake_zero! on an immutable parent: nothing to zero
                        continue
                    end
                    field_expr = quote
                        let xi = getfield(prev, $i)
                            $field_body
                        end
                    end
                else
                    field_body = if is_parent_mut
                        quote
                            if !guaranteed_const(SBT)
                                if !ismutabletype(SBT)
                                    yi = make_zero_immutable!(xi, seen)
                                    $(setfield_expr(T, :prev, i, :yi))
                                else
                                    $dup_call
                                end
                            end
                        end
                    elseif remake
                        quote
                            if !guaranteed_const(SBT)
                                if guaranteed_nonactive(SBT)
                                    $dup_call
                                else
                                    $remake_call
                                end
                            end
                        end
                    else
                        quote
                            if !guaranteed_const(SBT)
                                if guaranteed_nonactive(SBT)
                                    $dup_call
                                else
                                    _throw_immutable_make_zero(xi)
                                end
                            end
                        end
                    end
                    field_expr = quote
                        let xi = getfield(prev, $i), SBT = Core.Typeof(xi)
                            $field_body
                        end
                    end
                end
                if !always_def
                    field_expr = :(
                        if isdefined(prev, $i)
                            $field_expr
                        end
                    )
                end
                push!(exprs, field_expr)
            end
            # Only a mutable value is tracked in `seen`: a reference cycle has to pass
            # through one, and looking an immutable value up in an `IdSet{Any}` boxes it
            # and hashes everything it contains.
            if no_seen || !is_parent_mut
                quote
                    Base.@_inline_meta
                    $(exprs...)
                    return nothing
                end
            else
                quote
                    Base.@_inline_meta
                    prev in seen && return nothing
                    push!(seen, prev)
                    $(exprs...)
                    return nothing
                end
            end
        end
    end

    return _finish_make_zero_codeinfo(
        Core.svec(Symbol("#self#"), :prev, :seen),
        world,
        source,
        body,
        deps,
    )
end

function make_zero_inplace_generator(world::UInt, source::Union{Method, LineNumberNode}, F, T, D, self, fn, prev, dedup)
    @nospecialize
    slotnames = Core.svec(Symbol("#self#"), :_fn, :prev, :_dedup)
    return _make_zero_1arg_generator(world, source, slotnames, F, T, D::Bool)
end

function make_zero_no_seen_generator(world::UInt, source::Union{Method, LineNumberNode}, F, T, self, fn, prev)
    @nospecialize
    slotnames = Core.svec(Symbol("#self#"), :_fn, :prev)
    return _make_zero_1arg_generator(world, source, slotnames, F, T, false)
end

function make_zero_2arg_generator(world::UInt, source::Union{Method, LineNumberNode}, T, S, self, prev, seen)
    @nospecialize
    return _make_zero_2arg_generator(world, source, T, S, false)
end

function remake_zero_2arg_generator(world::UInt, source::Union{Method, LineNumberNode}, T, S, self, prev, seen)
    @nospecialize
    return _make_zero_2arg_generator(world, source, T, S, true)
end

# The generic 1-arg `fn(prev; deduplicate)`.
@eval function _make_zero_inplace!(fn::F, prev::T, ::Val{D})::Nothing where {F, T, D}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, make_zero_inplace_generator))
end

# `_make_zero_inplace!(fn, prev, Val(false))`, which a method called with `seen === nothing`
# recurses with in place of `fn(prev)`: a value reached without an `IdSet` gets one only if
# it can contain a reference cycle, so the recursion terminates also when a caller passes
# `seen = nothing` for a cyclic value. It is a function of its own because a `Val` argument
# inside the recursion keeps Julia 1.10 from inlining it.
@eval function _make_zero_no_seen!(fn::F, prev::T)::Nothing where {F, T}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, make_zero_no_seen_generator))
end

@inline function EnzymeCore.make_zero!(
        prev::T;
        deduplicate::Union{Val{true}, Val{false}} = Val(true),
    )::Nothing where {T}
    return _make_zero_inplace!(EnzymeCore.make_zero!, prev, deduplicate)
end

@inline function EnzymeCore.remake_zero!(
        prev::T;
        deduplicate::Union{Val{true}, Val{false}} = Val(true),
    )::Nothing where {T}
    return _make_zero_inplace!(EnzymeCore.remake_zero!, prev, deduplicate)
end

@eval function EnzymeCore.make_zero!(prev::T, seen::S)::Nothing where {T, S}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, make_zero_2arg_generator))
end

@eval function EnzymeCore.remake_zero!(prev::T, seen::S)::Nothing where {T, S}
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, remake_zero_2arg_generator))
end
