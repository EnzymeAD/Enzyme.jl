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
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    )::RT where {copy_if_inactive, RT <: Tuple}
    return ntuple(length(prev)) do i
        Base.@_inline_meta
        EnzymeCore.make_zero(RT.parameters[i], seen, prev[i], Val(copy_if_inactive))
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

# Generator helper: set field `i` of mutable `obj::T`, including `const` fields.
function setfield_expr(T::DataType, obj::Symbol, i::Int, val::Symbol)
    if Base.isconst(T, i)
        return :(ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), $obj, $(i - 1), $val))
    end
    return :(setfield!($obj, $i, $val))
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
                push!(exprs, :(isdefined(prev, $i) || ($ret)))
            end
        end
        if i <= nf
            push!(exprs, :($(vars[i]) = $(fieldexprs[i])::$(fieldtype(T, i))))
        end
    end
    return Expr(:block, exprs...)
end

@generated function EnzymeCore.make_zero(
        ::Type{RT},
        seen::IdDict,
        prev::RT,
        ::Val{copy_if_inactive} = Val(false),
    ) where {copy_if_inactive, RT}
    inactive = quote
        Base.@_inline_meta
        if guaranteed_const(RT)
            return $(copy_if_inactive ? :(Base.deepcopy_internal(prev, seen)::RT) : :prev)
        end
    end
    lookup = :(haskey(seen, prev) && return seen[prev]::RT)
    if Base.isabstracttype(RT) || !Base.isconcretetype(RT)
        return quote
            $inactive
            $lookup
            @assert !Base.isabstracttype(RT)
            @assert Base.isconcretetype(RT)
        end
    end
    nf = fieldcount(RT)
    if ismutabletype(RT)
        exprs = Any[]
        for i in 1:nf
            push!(
                exprs, quote
                    if isdefined(prev, $i)
                        let xi = getfield(prev, $i)
                            zi = EnzymeCore.make_zero(Core.Typeof(xi), seen, xi, Val($copy_if_inactive))
                            $(setfield_expr(RT, :y, i, :zi))
                        end
                    end
                end
            )
        end
        return quote
            $inactive
            $lookup
            y = ccall(:jl_new_struct_uninit, Any, (Any,), RT)::RT
            seen[prev] = y
            $(exprs...)
            return y
        end
    end
    # isbits values hold no references, so there is no aliasing to preserve via `seen`
    record_seen = !isbitstype(RT)
    if nf == 0
        return quote
            $inactive
            return prev
        end
    end
    fieldexprs = Any[
        :(
            let xi = getfield(prev, $i)
                EnzymeCore.make_zero(Core.Typeof(xi), seen, xi, Val($copy_if_inactive))
            end
        ) for i in 1:nf
    ]
    return quote
        $inactive
        $(record_seen ? lookup : nothing)
        $(new_immutable_expr(RT, fieldexprs, record_seen))
    end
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

function make_zero_immutable!(prev::T, seen::S)::T where {T <: Tuple, S}
    if guaranteed_const(T)
        return prev  # unreachable from make_zero!
    end
    return ntuple(Val(length(T.parameters))) do i
        Base.@_inline_meta
        p = prev[i]
        SBT = Core.Typeof(p)
        if guaranteed_const(SBT)
            p  # covered by several tests even if not shown in coverage
        elseif !ismutabletype(SBT)
            make_zero_immutable!(p, seen)
        else
            EnzymeCore.make_zero!(p, seen)
            p
        end
    end
end

function make_zero_immutable!(prev::NamedTuple{a, b}, seen::S)::NamedTuple{a, b} where {a, b, S}
    if guaranteed_const(NamedTuple{a, b})
        return prev  # unreachable from make_zero!
    end
    return NamedTuple{a, b}(
        ntuple(Val(length(b.parameters))) do i
            Base.@_inline_meta
            p = prev[a[i]]
            SBT = Core.Typeof(p)
            if guaranteed_const(SBT)
                p  # covered by several tests even if not shown in coverage
            elseif !ismutabletype(SBT)
                make_zero_immutable!(p, seen)
            else
                EnzymeCore.make_zero!(p, seen)
                p
            end
        end
    )
end


@generated function make_zero_immutable!(prev::T, seen::S) where {T, S}
    inactive = :(guaranteed_const(T) && return prev)  # unreachable from make_zero!
    if ismutabletype(T) || Base.isabstracttype(T) || !Base.isconcretetype(T)
        return quote
            $inactive
            @assert !ismutabletype(T)
            @assert !Base.isabstracttype(T)
            @assert Base.isconcretetype(T)
        end
    end
    # primitive types and singletons have nothing to zero; `new(T)` would be uninitialized
    if fieldcount(T) == 0
        return :(return prev)
    end
    fieldexprs = Any[
        :(
            let xi = getfield(prev, $i), ST = Core.Typeof(xi)
                if guaranteed_const(ST)
                    xi
                elseif !ismutabletype(ST)
                    make_zero_immutable!(xi, seen)
                else
                    EnzymeCore.make_zero!(xi, seen)
                    xi
                end
            end
        ) for i in 1:fieldcount(T)
    ]
    return quote
        $inactive
        $(new_immutable_expr(T, fieldexprs, false))
    end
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
                prev::Base.RefValue{T},
            )::Nothing where {T <: AbstractFloat}
            $sym(prev, nothing)
            return nothing
        end

        @inline function $sym(
                prev::Base.RefValue{Complex{T}},
            )::Nothing where {T <: AbstractFloat}
            $sym(prev, nothing)
            return nothing
        end

        @inline function $sym(prev::Array{T, N})::Nothing where {T <: AbstractFloat, N}
            $sym(prev, nothing)
            return nothing
        end

        @inline function $sym(
                prev::Array{Complex{T}, N},
            )::Nothing where {T <: AbstractFloat, N}
            $sym(prev, nothing)
            return nothing
        end

        @static if VERSION < v"1.11-"
        else
            @inline function $sym(
                    prev::GenericMemory{kind, T}
                )::Nothing where {T <: AbstractFloat, kind}
                $sym(prev, nothing)
                return nothing
            end

            @inline function $sym(
                    prev::GenericMemory{kind, Complex{T}}
                )::Nothing where {T <: AbstractFloat, kind}
                $sym(prev, nothing)
                return nothing
            end
        end

        @inline function $sym(prev::Array{T, N}, seen::ST)::Nothing where {T, N, ST}
            if guaranteed_const(T)
                return nothing
            end
            if prev in seen
                return nothing
            end
            push!(seen, prev)
            for I in eachindex(prev)
                if isassigned(prev, I)
                    pv = prev[I]
                    SBT = Core.Typeof(pv)
                    if guaranteed_const(SBT)
                        continue
                    elseif !ismutabletype(SBT)
                        @inbounds prev[I] = make_zero_immutable!(pv, seen)
                    else
                        $sym(pv, seen)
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
                if prev in seen
                    return nothing
                end
                push!(seen, prev)
                for I in eachindex(prev)
                    if isassigned(prev, I)
                        pv = prev[I]
                        SBT = Core.Typeof(pv)
                        if guaranteed_const(SBT)
                            continue
                        elseif !ismutabletype(SBT)
                            @inbounds prev[I] = make_zero_immutable!(pv, seen)
                        else
                            $sym(pv, seen)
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
            if prev in seen
                return nothing
            end
            push!(seen, prev)
            pv = prev[]
            SBT = Core.Typeof(pv)
            if guaranteed_const(SBT)
                return nothing
            elseif !ismutabletype(SBT)
                prev[] = make_zero_immutable!(pv, seen)
            else
                $sym(pv, seen)
            end
            return nothing
        end

        @inline function $sym(prev::Core.Box, seen::ST)::Nothing where {ST}
            if prev in seen
                return nothing
            end
            push!(seen, prev)
            pv = prev.contents
            SBT = Core.Typeof(pv)
            if guaranteed_const(SBT)
                return nothing
            elseif !ismutabletype(SBT)
                prev.contents = make_zero_immutable!(pv, seen)
            else
                $sym(pv, seen)
            end
            return nothing
        end

        @inline function $sym(prev::Dict, seen::ST)::Nothing where {ST}
            if prev in seen
                return nothing
            end
            push!(seen, prev)
            for (k, v) in prev
                SBT = Core.Typeof(v)
                if guaranteed_const(SBT)
                    continue
                elseif !ismutabletype(SBT)
                    prev[k] = make_zero_immutable!(v, seen)
                else
                    $sym(v, seen)
                end
            end
            return nothing
        end

        @inline $sym(prev) = $sym(prev, Base.IdSet())
    end
end

@register_make_zero_inplace(Enzyme.make_zero!)
@register_make_zero_inplace(Enzyme.remake_zero!)

# Generator helper shared by the generic `make_zero!` and `remake_zero!` methods.
function make_zero_inplace_expr(T, remake::Bool)
    pre = quote
        Base.@_inline_meta
        guaranteed_const(T) && return nothing
        prev in seen && return nothing
    end
    if Base.isabstracttype(T) || !Base.isconcretetype(T)
        return quote
            $pre
            @assert !Base.isabstracttype(T)
            @assert Base.isconcretetype(T)
        end
    end
    nf = fieldcount(T)
    if nf == 0
        return quote
            $pre
            return nothing
        end
    end
    mixed = if remake
        :(activitystate == MixedState && EnzymeCore.remake_zero!(xi, seen))
    else
        quote
            msg = string(
                "cannot set ", xi, " to zero in-place, as it contains differentiable values in immutable positions\n",
                "If the argument is known to have all immutable positions already zero (e.g. was the result of Enzyme.make_zero), Enzyme.remake_zero! will skip this error check."
            )
            throw(ArgumentError(msg))
        end
    end
    exprs = Any[]
    for i in 1:nf
        branches = :(
            if activitystate == DupState
                EnzymeCore.make_zero!(xi, seen)
            else
                $mixed
            end
        )
        if ismutabletype(T)
            branches = :(
                if !ismutabletype(SBT)
                    yi = make_zero_immutable!(xi, seen)
                    $(setfield_expr(T, :prev, i, :yi))
                else
                    $branches
                end
            )
        end
        push!(
            exprs, quote
                if isdefined(prev, $i)
                    let xi = getfield(prev, $i), SBT = Core.Typeof(xi)
                        activitystate = active_reg_nothrow(SBT)
                        if activitystate != AnyState  # !guaranteed_const
                            $branches
                        end
                    end
                end
            end
        )
    end
    return quote
        $pre
        push!(seen, prev)
        $(exprs...)
        return nothing
    end
end

@generated function EnzymeCore.make_zero!(prev::T, seen::S) where {T, S}
    return make_zero_inplace_expr(T, false)
end

@generated function EnzymeCore.remake_zero!(prev::T, seen::S) where {T, S}
    return make_zero_inplace_expr(T, true)
end
