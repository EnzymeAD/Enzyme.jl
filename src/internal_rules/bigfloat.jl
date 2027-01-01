function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        Ty::Const{EnzymeCore.TypeEgal{BigFloat}},
        RT::Type{<:Union{DuplicatedNoNeed, Duplicated, BatchDuplicated, BatchDuplicatedNoNeed}};
        kwargs...,
    )

    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            return remove_innerty(RT)(Ty.val(; kwargs...), Ty.val(; kwargs...))
        else
            tup = ntuple(Val(EnzymeRules.width(config))) do i
                Base.@_inline_meta
                Ty.val(; kwargs...)
            end
            return remove_innerty(RT)(Ty.val(; kwargs...), tup)
        end
    elseif EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            return Ty.val(; kwargs...)
        else
            return ntuple(Val(EnzymeRules.width(config))) do i
                Base.@_inline_meta
                Ty.val(; kwargs...)
            end
        end
    elseif EnzymeRules.needs_primal(config)
        return Ty.val(; kwargs...)
    else
        return nothing
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        Ty::Const{EnzymeCore.TypeEgal{BigFloat}},
        RT::Type{<:Union{DuplicatedNoNeed, Duplicated, BatchDuplicated, BatchDuplicatedNoNeed}};
        kwargs...,
    )
    primal = if EnzymeRules.needs_primal(config)
        Ty.val(; kwargs...)
    else
        nothing
    end
    shadow = if RT <: Const
        shadow = nothing
    else
        if EnzymeRules.width(config) == 1
            Ty.val(; kwargs...)
        else
            ntuple(Val(EnzymeRules.width(config))) do i
                Base.@_inline_meta
                Ty.val(; kwargs...)
            end
        end
    end
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        Ty::Const{EnzymeCore.TypeEgal{BigFloat}},
        RT::Type{<:Union{DuplicatedNoNeed, Duplicated, BatchDuplicated, BatchDuplicatedNoNeed}},
        tape;
        kwargs...,
    )
    return ()
end

# `BigFloat(x::Integer)` lowers to `mpfr_set_si` / `mpfr_set_ui` (for `Clong` / `Culong`)
# or `mpfr_set_z` (via `BigInt`), for which there is no derivative, so any active use
# of an integer-constructed BigFloat otherwise fails. Note `Clong === Int32` on Windows,
# so `BigFloat(::Int64)` takes the `BigInt` path there.
_bigfloat_rounding_val(r::Const{Base.MPFR.MPFRRoundingMode}) = r.val

# Callable struct constructing `BigFloat(x, rs...; kwargs...)`; each call allocates a
# fresh BigFloat, so batched shadows built with `ntuple` don't alias one another.
struct BigFloatIntCtor{T <: Integer, R <: Tuple, K}
    x::T
    rs::R
    kwargs::K
end
@inline (f::BigFloatIntCtor)(_...) = BigFloat(f.x, f.rs...; f.kwargs...)

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        Ty::Const{EnzymeCore.TypeEgal{BigFloat}},
        RT::Type{<:Union{DuplicatedNoNeed, Duplicated, BatchDuplicated, BatchDuplicatedNoNeed}},
        x::Const{Ti},
        rs::Const{Base.MPFR.MPFRRoundingMode}...;
        kwargs...,
    ) where {Ti <: Integer}
    rvals = map(_bigfloat_rounding_val, rs)
    primal = BigFloatIntCtor(x.val, rvals, kwargs)
    shadow = BigFloatIntCtor(zero(Ti), rvals, kwargs)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            return remove_innerty(RT)(primal(), shadow())
        else
            return BatchDuplicated(primal(), ntuple(shadow, Val(EnzymeRules.width(config))))
        end
    elseif EnzymeRules.needs_shadow(config)
        if EnzymeRules.width(config) == 1
            return shadow()
        else
            return ntuple(shadow, Val(EnzymeRules.width(config)))
        end
    elseif EnzymeRules.needs_primal(config)
        return primal()
    else
        return nothing
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        Ty::Const{EnzymeCore.TypeEgal{BigFloat}},
        RT::Type{<:Union{DuplicatedNoNeed, Duplicated, BatchDuplicated, BatchDuplicatedNoNeed}},
        x::Const{Ti},
        rs::Const{Base.MPFR.MPFRRoundingMode}...;
        kwargs...,
    ) where {Ti <: Integer}
    rvals = map(_bigfloat_rounding_val, rs)
    primal = if EnzymeRules.needs_primal(config)
        BigFloatIntCtor(x.val, rvals, kwargs)()
    else
        nothing
    end
    shadow = if RT <: Const
        nothing
    elseif EnzymeRules.width(config) == 1
        BigFloatIntCtor(zero(Ti), rvals, kwargs)()
    else
        ntuple(BigFloatIntCtor(zero(Ti), rvals, kwargs), Val(EnzymeRules.width(config)))
    end
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        Ty::Const{EnzymeCore.TypeEgal{BigFloat}},
        RT::Type{<:Union{DuplicatedNoNeed, Duplicated, BatchDuplicated, BatchDuplicatedNoNeed}},
        tape,
        x::Const{<:Integer},
        rs::Const{Base.MPFR.MPFRRoundingMode}...;
        kwargs...,
    )
    # the integer argument carries no derivative
    return ntuple(Returns(nothing), Val(1 + length(rs)))
end

# `tryparse(BigFloat, s)` (also called by `parse(BigFloat, s)` and `BigFloat(::AbstractString)`)
# lowers to `mpfr_set_str`, which has no derivative. The parsed result is independent of any
# active inputs, so its shadow is a freshly allocated zero `BigFloat` of matching precision
# (or `nothing` when parsing fails).
@inline _zero_bigfloat(prec::Int, _...) = BigFloat(0; precision = prec)

@inline function _bigfloat_tryparse_shadow(primal::Union{Nothing, BigFloat}, ::Val{W}) where {W}
    if primal === nothing
        return W == 1 ? nothing : ntuple(Returns(nothing), Val(W))
    end
    prec = precision(primal)
    return W == 1 ? _zero_bigfloat(prec) : ntuple(Base.Fix1(_zero_bigfloat, prec), Val(W))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.tryparse)},
        RT::Type{<:Union{Const, DuplicatedNoNeed, Duplicated, BatchDuplicated, BatchDuplicatedNoNeed}},
        ::Const{EnzymeCore.TypeEgal{BigFloat}},
        s::Const{<:AbstractString};
        kwargs...,
    )
    primal = Base.tryparse(BigFloat, s.val; kwargs...)
    if !EnzymeRules.needs_shadow(config)
        return EnzymeRules.needs_primal(config) ? primal : nothing
    end
    shadow = _bigfloat_tryparse_shadow(primal, Val(EnzymeRules.width(config)))
    if EnzymeRules.needs_primal(config)
        return EnzymeRules.forward_rule_return_type(config, RT)(primal, shadow)
    end
    return shadow
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.tryparse)},
        RT::Type{<:Union{Const, DuplicatedNoNeed, Duplicated, BatchDuplicated, BatchDuplicatedNoNeed}},
        ::Const{EnzymeCore.TypeEgal{BigFloat}},
        s::Const{<:AbstractString};
        kwargs...,
    )
    primal = Base.tryparse(BigFloat, s.val; kwargs...)
    p_ret = EnzymeRules.needs_primal(config) ? primal : nothing
    s_ret = EnzymeRules.needs_shadow(config) ?
        _bigfloat_tryparse_shadow(primal, Val(EnzymeRules.width(config))) : nothing
    return EnzymeRules.augmented_rule_return_type(config, RT)(p_ret, s_ret, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.tryparse)},
        ::Type{<:Union{Const, DuplicatedNoNeed, Duplicated, BatchDuplicated, BatchDuplicatedNoNeed}},
        tape,
        ::Const{EnzymeCore.TypeEgal{BigFloat}},
        s::Const{<:AbstractString};
        kwargs...,
    )
    return (nothing, nothing)
end

# Conversions `Float16`/`Float32`/`Float64(::BigFloat[, rounding])` call
# `mpfr_get_flt` / `mpfr_get_d` (on Julia 1.10) or pure-Julia bit manipulation
# (on Julia 1.11+, which loses derivatives or fails type analysis).
const _BigFloatRoundingArg = Union{Base.MPFR.MPFRRoundingMode, RoundingMode}

@inline function _mpfr_add_ieee!(dst::BigFloat, val::Base.IEEEFloat)
    ccall(
        (:mpfr_add_d, Base.MPFR.libmpfr),
        Int32,
        (Ref{BigFloat}, Ref{BigFloat}, Cdouble, Base.MPFR.MPFRRoundingMode),
        dst,
        dst,
        Float64(val),
        Base.MPFR.rounding_raw(BigFloat),
    )
    return nothing
end

EnzymeRules.has_readonly_rule(::Type{<:Base.IEEEFloat}, ::BigFloat, ::_BigFloatRoundingArg...) = true
EnzymeRules.has_attribute_preserving_rule(::Type{<:Base.IEEEFloat}, ::BigFloat, ::_BigFloatRoundingArg...) = true

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{<:Type{T}},
        RT::Type{<:Union{Const, DuplicatedNoNeed, Duplicated, BatchDuplicated, BatchDuplicatedNoNeed}},
        x::Annotation{BigFloat},
        rs::Const{<:_BigFloatRoundingArg}...,
    ) where {T <: Base.IEEEFloat}
    rvals = map(Base.Fix2(getfield, :val), rs)
    primal = EnzymeRules.needs_primal(config) ? T(x.val, rvals...) : nothing
    if !EnzymeRules.needs_shadow(config)
        return primal
    end
    W = EnzymeRules.width(config)
    rtact = EnzymeRules.runtime_activity(config)
    shadow = if x isa Const
        W == 1 ? zero(T) : ntuple(Returns(zero(T)), Val(W))
    elseif W == 1
        (rtact && x.dval === x.val) ? zero(T) : T(x.dval)
    else
        ntuple(Val(W)) do b
            Base.@_inline_meta
            dv = x.dval[b]
            (rtact && dv === x.val) ? zero(T) : T(dv)
        end
    end
    if EnzymeRules.needs_primal(config)
        return EnzymeRules.forward_rule_return_type(config, RT)(primal, shadow)
    end
    return shadow
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{<:Type{T}},
        RT::Type{<:Union{Const, Active}},
        x::Annotation{BigFloat},
        rs::Const{<:_BigFloatRoundingArg}...,
    ) where {T <: Base.IEEEFloat}
    rvals = map(Base.Fix2(getfield, :val), rs)
    primal = EnzymeRules.needs_primal(config) ? T(x.val, rvals...) : nothing
    return EnzymeRules.augmented_rule_return_type(config, RT)(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{<:Type{T}},
        dret::Union{Active, NTuple{<:Any, Active}, Type{<:Const}},
        tape,
        x::Annotation{BigFloat},
        rs::Const{<:_BigFloatRoundingArg}...,
    ) where {T <: Base.IEEEFloat}
    if !(dret isa Type) && !(x isa Const)
        rtact = EnzymeRules.runtime_activity(config)
        W = EnzymeRules.width(config)
        if W == 1
            if !(rtact && x.dval === x.val)
                _mpfr_add_ieee!(x.dval, dret.val)
            end
        else
            for b in 1:W
                dv = x.dval[b]
                if !(rtact && dv === x.val)
                    _mpfr_add_ieee!(dv, dret[b].val)
                end
            end
        end
    end
    return ntuple(Returns(nothing), Val(1 + length(rs)))
end

EnzymeRules.@easy_rule(+(a::BigFloat, b::Number), (1, 1))
EnzymeRules.@easy_rule(+(a::Number, b::BigFloat), (1, 1))
EnzymeRules.@easy_rule(+(a::BigFloat, b::BigFloat), (1, 1))
EnzymeRules.@easy_rule(-(a::BigFloat, b::Number), (1, -1))
EnzymeRules.@easy_rule(-(a::Number, b::BigFloat), (1, -1))
EnzymeRules.@easy_rule(-(a::BigFloat, b::BigFloat), (1, -1))
EnzymeRules.@easy_rule(-(a::BigFloat), (-1,))
EnzymeRules.@easy_rule(*(a::BigFloat, b::BigFloat), (b, a))
EnzymeRules.@easy_rule(*(a::BigFloat, b::Number), (b, a))
EnzymeRules.@easy_rule(*(a::Number, b::BigFloat), (b, a))
EnzymeRules.@easy_rule(/(a::BigFloat, b::Number), (one(a) / b, -(a / b^2)))
EnzymeRules.@easy_rule(/(a::Number, b::BigFloat), (one(a) / b, -(a / b^2)))
EnzymeRules.@easy_rule(/(a::BigFloat, b::BigFloat), (one(a) / b, -(a / b^2)))
EnzymeRules.@easy_rule(Base.inv(a::BigFloat), (-(one(a) / a^2),))
EnzymeRules.@easy_rule(Base.sin(a::BigFloat), (cos(a),))
EnzymeRules.@easy_rule(Base.cos(a::BigFloat), (-sin(a),))
EnzymeRules.@easy_rule(Base.tan(a::BigFloat), (one(a) + Ω^2,))
EnzymeRules.@easy_rule(Base.zero(a::Type{BigFloat}), (0,))
