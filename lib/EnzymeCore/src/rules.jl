module EnzymeRules

import EnzymeCore
import EnzymeCore:
    Annotation,
    Const,
    Duplicated,
    DuplicatedNoNeed,
    BatchDuplicated,
    BatchDuplicatedNoNeed,
    Active,
    MixedDuplicated,
    BatchMixedDuplicated,
    Mode
export RevConfig, RevConfigWidth
export FwdConfig, FwdConfigWidth
export AugmentedReturn
import ..EnzymeCore: needs_primal, runtime_activity, strong_zero
export needs_primal, needs_shadow, width, overwritten, runtime_activity, runtime_active, strong_zero
export primal_type, shadow_type, tape_type, easy_scalar_rule, forward_rule_return_type, augmented_rule_return_type

import Base: unwrapva, isvarargtype, unwrap_unionall, rewrap_unionall

"""
    forward(fwdconfig, func::Annotation{typeof(f)}, RT::Type{<:Annotation}, args::Annotation...)

Calculate the forward derivative. The first argument is a [`FwdConfig`](@ref) object
describing parameters of the differentiation.
The second argument `func` is the callable to which the rule applies,
either wrapped in a [`Const`](@ref)), or a [`Duplicated`](@ref) if it is a closure.
The third argument is the return type annotation, and all other arguments are the annotated arguments
to the function `f`.

Valid types for `RT` are:
  - [`EnzymeCore.Duplicated`](@ref)
  - [`EnzymeCore.DuplicatedNoNeed`](@ref)
  - [`EnzymeCore.Const`](@ref)

The return from this function must be a type matching [`forward_rule_return_type`](@ref) when given the `fwdconfig` and `RT`.

If an argument of `f` is a type `T`, its annotation is `Const{EnzymeCore.TypeEgal{T}}`.
Write `::Const{EnzymeCore.TypeEgal{T}}` for a fixed type `T`, and `::Const{<:Type{T}}` if `T`
is a type variable. See [`EnzymeCore.TypeEgal`](@ref).
"""
function forward end

"""
    FwdConfig{NeedsPrimal, NeedsShadow, Width, RuntimeActivity, StrongZero}
    FwdConfigWidth{Width} = FwdConfig{<:Any, <:Any, Width}

Configuration type to dispatch on in custom forward rules (see [`forward`](@ref).
* `NeedsPrimal` and `NeedsShadow`: boolean values specifying whether the primal and shadow (resp.) should be returned.
* `Width`: an integer that specifies the number of adjoints/shadows simultaneously being propagated.
* `RuntimeActivity`: whether runtime activity is enabled. See the [FAQ](@ref faq-runtime-activity) for more information.
* `StrongZero`: whether strong zero is enabled. See the [FAQ](@ref faq-strong-zero) for more information.

Getters for the type parameters are provided by [`needs_primal`](@ref), [`needs_shadow`](@ref),
[`width`](@ref), `runtime_activity`, and `strong_zero`.
"""
struct FwdConfig{NeedsPrimal, NeedsShadow, Width, RuntimeActivity, StrongZero} end
const FwdConfigWidth{Width} = FwdConfig{<:Any, <:Any, Width}

"""
    needs_primal(::FwdConfig)
    needs_primal(::RevConfig)
    needs_primal(::Type{<:FwdConfig})
    needs_primal(::Type{<:RevConfig})

Whether a custom rule should return the original result of the function.
"""
@inline needs_primal(::FwdConfig{NeedsPrimal}) where {NeedsPrimal} = NeedsPrimal
@inline needs_primal(::Type{<:FwdConfig{NeedsPrimal}}) where {NeedsPrimal} = NeedsPrimal

"""
    needs_shadow(::FwdConfig)
    needs_shadow(::RevConfig)
    needs_shadow(::Type{<:FwdConfig})
    needs_shadow(::Type{<:RevConfig})

Whether a custom rule should return the shadow (derivative) of the function result.
"""
@inline needs_shadow(::FwdConfig{<:Any, NeedsShadow}) where {NeedsShadow} = NeedsShadow
@inline needs_shadow(::Type{<:FwdConfig{<:Any, NeedsShadow}}) where {NeedsShadow} = NeedsShadow


"""
    width(::FwdConfig)
    width(::RevConfig)
    width(::Type{<:FwdConfig})
    width(::Type{<:RevConfig})

Get the size of a batch.
"""
@inline width(::FwdConfig{<:Any, <:Any, Width}) where {Width} = Width
@inline width(::Type{<:FwdConfig{<:Any, <:Any, Width}}) where {Width} = Width

@inline runtime_activity(::FwdConfig{<:Any, <:Any, <:Any, RuntimeActivity}) where {RuntimeActivity} = RuntimeActivity
@inline runtime_activity(::Type{<:FwdConfig{<:Any, <:Any, <:Any, RuntimeActivity}}) where {RuntimeActivity} = RuntimeActivity
@inline strong_zero(::FwdConfig{<:Any, <:Any, <:Any, <:Any, StrongZero}) where {StrongZero} = StrongZero
@inline strong_zero(::Type{<:FwdConfig{<:Any, <:Any, <:Any, <:Any, StrongZero}}) where {StrongZero} = StrongZero


"""
    RevConfig{NeedsPrimal, NeedsShadow, Width, Overwritten, RuntimeActivity, StrongZero}
    RevConfigWidth{Width} = RevConfig{<:Any, <:Any, Width}

Configuration type to dispatch on in custom reverse rules (see [`augmented_primal`](@ref) and [`reverse`](@ref)).
* `NeedsPrimal` and `NeedsShadow`: boolean values specifying whether the primal and shadow (resp.) should be returned.
* `Width`: an integer that specifies the number of adjoints/shadows simultaneously being propagated.
* `Overwritten`: a tuple of booleans of whether each argument (including the function itself) is modified between the
   forward and reverse pass (`true` if potentially modified between).
* `RuntimeActivity`: whether runtime activity is enabled. See the [FAQ](@ref faq-runtime-activity) for more information.
* `StrongZero`: whether strong zero is enabled. See the [FAQ](@ref faq-strong-zero) for more information.

Getters for the type parameters are provided by [`needs_primal`](@ref), [`needs_shadow`](@ref), [`width`](@ref),
[`overwritten`](@ref), `runtime_activity`, and `strong_zero`.
"""
struct RevConfig{NeedsPrimal, NeedsShadow, Width, Overwritten, RuntimeActivity, StrongZero} end
const RevConfigWidth{Width} = RevConfig{<:Any, <:Any, Width}

@inline needs_primal(::RevConfig{NeedsPrimal}) where {NeedsPrimal} = NeedsPrimal
@inline needs_primal(::Type{<:RevConfig{NeedsPrimal}}) where {NeedsPrimal} = NeedsPrimal
@inline needs_shadow(::RevConfig{<:Any, NeedsShadow}) where {NeedsShadow} = NeedsShadow
@inline needs_shadow(::Type{<:RevConfig{<:Any, NeedsShadow}}) where {NeedsShadow} = NeedsShadow
@inline width(::RevConfig{<:Any, <:Any, Width}) where {Width} = Width
@inline width(::Type{<:RevConfig{<:Any, <:Any, Width}}) where {Width} = Width

"""
    overwritten(::RevConfig)
    overwritten(::Type{<:RevConfig})

A tuple of booleans for each argument (including the function itself), indicating if it
is modified between the forward and reverse pass (`true` if potentially modified
between).
"""
@inline overwritten(::RevConfig{<:Any, <:Any, <:Any, Overwritten}) where {Overwritten} = Overwritten
@inline overwritten(::Type{<:RevConfig{<:Any, <:Any, <:Any, Overwritten}}) where {Overwritten} = Overwritten

@inline runtime_activity(::RevConfig{<:Any, <:Any, <:Any, <:Any, RuntimeActivity}) where {RuntimeActivity} = RuntimeActivity
@inline runtime_activity(::Type{<:RevConfig{<:Any, <:Any, <:Any, <:Any, RuntimeActivity}}) where {RuntimeActivity} = RuntimeActivity
@inline strong_zero(::RevConfig{<:Any, <:Any, <:Any, <:Any, <:Any, StrongZero}) where {StrongZero} = StrongZero
@inline strong_zero(::Type{<:RevConfig{<:Any, <:Any, <:Any, <:Any, <:Any, StrongZero}}) where {StrongZero} = StrongZero

"""
    runtime_active(config, x::Annotation)
    runtime_active(config, x::Annotation, i)

Whether the argument `x` of a custom rule has a derivative. With `i`, this is about the `i`-th
shadow of a batch, and without it about any of them.

This is `false` for a `Const`. With runtime activity (see the [FAQ](@ref faq-runtime-activity))
it is also `false` for an argument that turns out to be constant when the function runs. The
shadow of such an argument is the primal itself, so a rule must neither read a derivative from
it nor write one into it.

Do not check for this with `x.dval === x.val`. `reshape` makes a new array on the same memory,
also for the shadow, so for a reshaped constant that is `false`.
"""
@inline runtime_active(config, ::Const) = false
@inline runtime_active(config, ::Union{Active, MixedDuplicated, BatchMixedDuplicated}) = true
@inline runtime_active(config, x::Union{Duplicated, DuplicatedNoNeed}) =
    !(runtime_activity(config) && same_memory(x.val, x.dval) === true)
@inline function runtime_active(config, x::Union{BatchDuplicated, BatchDuplicatedNoNeed})
    for i in eachindex(x.dval)
        runtime_active(config, x, i) && return true
    end
    return false
end
@inline runtime_active(config, x::Annotation, i) = runtime_active(config, x)
@inline runtime_active(config, x::Union{BatchDuplicated, BatchDuplicatedNoNeed}, i) =
    !(runtime_activity(config) && same_memory(x.val, x.dval[i]) === true)

# Whether the shadow `dx` is on the memory of the primal `x`, also as another array or in another
# wrapper. `nothing` if they are equal but not on any memory: the derivative of 1.0 can be 1.0.
@inline function same_memory(x::T, dx::T) where {T}
    if T <: DenseArray
        # The address of the elements, since two columns of a matrix are not the same.
        return isempty(x) ? nothing : pointer(x) == pointer(dx)
    elseif ismutabletype(T) || (isprimitivetype(T) && T <: Ref)
        return x === dx
    elseif fieldcount(T) == 0
        return x === dx ? nothing : false
    end
    return same_memory(x, dx, Val(fieldcount(T)))
end
@inline same_memory(x, dx) = false

# The same for the first `N` fields
@inline same_memory(x, dx, ::Val{0}) = nothing
@inline function same_memory(x, dx, ::Val{N}) where {N}
    # A field can be undefined, like `du2` of a `Tridiagonal`.
    isdefined(x, N) == isdefined(dx, N) || return false
    field = isdefined(x, N) ? same_memory(getfield(x, N), getfield(dx, N)) : nothing
    field === false && return false
    others = same_memory(x, dx, Val(N - 1))
    return others === nothing ? field : others
end

"""
    primal_type(::FwdConfig, ::Type{<:Annotation{RT}})
    primal_type(::RevConfig, ::Type{<:Annotation{RT}})
    primal_type(::Type{<:FwdConfig}, ::Type{<:Annotation{RT}})
    primal_type(::Type{<:RevConfig}, ::Type{<:Annotation{RT}})

Compute the expected primal return type given a reverse mode config and return activity
"""
@inline primal_type(config::FwdConfig, ::Type{<:Annotation{RT}}) where {RT} = needs_primal(config) ? RT : Nothing
@inline primal_type(config::RevConfig, ::Type{<:Annotation{RT}}) where {RT} = needs_primal(config) ? RT : Nothing
@inline primal_type(config::Type{<:FwdConfig}, ::Type{<:Annotation{RT}}) where {RT} = needs_primal(config) ? RT : Nothing
@inline primal_type(config::Type{<:RevConfig}, ::Type{<:Annotation{RT}}) where {RT} = needs_primal(config) ? RT : Nothing

"""
    shadow_type(::FwdConfig, ::Type{<:Annotation{RT}})
    shadow_type(::RevConfig, ::Type{<:Annotation{RT}})
    shadow_type(::Type{<:FwdConfig}, ::Type{<:Annotation{RT}})
    shadow_type(::Type{<:RevConfig}, ::Type{<:Annotation{RT}})

Compute the expected shadow return type given a reverse mode config and return activity
"""
@inline shadow_type(config::FwdConfig, ::Type{<:Annotation{RT}}) where {RT} = needs_shadow(config) ? (width(config) == 1 ? RT : NTuple{width(config), RT}) : Nothing
@inline shadow_type(config::RevConfig, ::Type{<:Annotation{RT}}) where {RT} = needs_shadow(config) ? (width(config) == 1 ? RT : NTuple{width(config), RT}) : Nothing
@inline shadow_type(config::Type{<:FwdConfig}, ::Type{<:Annotation{RT}}) where {RT} = needs_shadow(config) ? (width(config) == 1 ? RT : NTuple{width(config), RT}) : Nothing
@inline shadow_type(config::Type{<:RevConfig}, ::Type{<:Annotation{RT}}) where {RT} = needs_shadow(config) ? (width(config) == 1 ? RT : NTuple{width(config), RT}) : Nothing


"""
    forward_rule_return_type(C::FwdConfig, RT::Type{<:Annotation})
    forward_rule_return_type(::Type{<:FwdConfig}, RT::Type{<:Annotation})

Compute the expected result type of a custom forward rule, given the configuration `C` and return activity and type `RT`.

Consider `RealRt` as the original return type of the rule, accessible as `eltype(RT)`. The return type can be computed as follows:

If the shadow isn't needed, return the original result (of type `RealRt`) if requested by the config ([`needs_primal`](@ref)), otherwise nothing.

Otherwise, first construct a shadow return.
    If the [`width`](@ref) is one, the shadow is the same type as the primal (`RealRt`).
    If the [`width`](@ref) is not one, the shadow is a tuple containing `width` of the original return types (`NTuple{width,RealRt}`).

Finally, if both the primal and shadow are requested, return a [`EnzymeCore.Duplicated`](@ref) or [`EnzymeCore.BatchDuplicated`](@ref) of primal and shadows.
Otherwise, just return the shadows.

"""
@inline function forward_rule_return_type(C::Type{<:FwdConfig}, RT::Type{<:Annotation})
    RealRt = eltype(RT)
    needsPrimal = EnzymeRules.needs_primal(C)
    needsShadow = EnzymeRules.needs_shadow(C)
    width = EnzymeRules.width(C)
    return if !needsShadow
        if needsPrimal
            return RealRt
        else
            return Nothing
        end
    else
        @assert !(RT <: Const)
        if !needsPrimal
            ST = RealRt
            if width != 1
                ST = NTuple{Int(width), ST}
            end
            return ST
        else
            ST = if width == 1
                Duplicated{RealRt}
            else
                BatchDuplicated{RealRt, Int(width)}
            end
            return ST
        end
    end
end
@inline forward_rule_return_type(::FCT, RT::Type{<:Annotation}) where {FCT <: FwdConfig} = forward_rule_return_type(FCT, RT)


"""
    AugmentedReturn(primal, shadow, tape)

Augment the primal return value of a function with its shadow, as well as any additional information needed to correctly
compute the reverse pass, stored in `tape`.

Unless specified by the config that a variable is not overwritten, rules must assume any arrays/data structures/etc are
overwritten between the forward and the reverse pass. Any floats or variables passed by value are always preserved as is
(as are the arrays themselves, just not necessarily the values in the array).

See also [`augmented_primal`](@ref).
"""
struct AugmentedReturn{PrimalType, ShadowType, TapeType}
    primal::PrimalType
    shadow::ShadowType
    tape::TapeType
end

@inline function AugmentedReturn{PrimalType, ShadowType}(primal, shadow, cache) where {PrimalType, ShadowType}
    AT = AugmentedReturn{PrimalType, ShadowType, typeof(cache)}
    return AT(primal, shadow, cache)
end

@inline primal_type(::Type{<:AugmentedReturn{PrimalType}}) where {PrimalType} = PrimalType
@inline primal_type(::AugmentedReturn{PrimalType}) where {PrimalType} = PrimalType
@inline shadow_type(::Type{<:AugmentedReturn{<:Any, ShadowType}}) where {ShadowType} = ShadowType
@inline shadow_type(::AugmentedReturn{<:Any, ShadowType}) where {ShadowType} = ShadowType
@inline tape_type(::Type{<:AugmentedReturn{<:Any, <:Any, TapeType}}) where {TapeType} = TapeType
@inline tape_type(::AugmentedReturn{<:Any, <:Any, TapeType}) where {TapeType} = TapeType
struct AugmentedReturnFlexShadow{PrimalType, ShadowType, TapeType}
    primal::PrimalType
    shadow::ShadowType
    tape::TapeType
end
@inline primal_type(::Type{AugmentedReturnFlexShadow{PrimalType, ShadowType, TapeType}}) where {PrimalType, ShadowType, TapeType} = PrimalType
@inline primal_type(::AugmentedReturnFlexShadow{PrimalType, ShadowType, TapeType}) where {PrimalType, ShadowType, TapeType} = PrimalType
@inline shadow_type(::Type{AugmentedReturnFlexShadow{PrimalType, ShadowType, TapeType}}) where {PrimalType, ShadowType, TapeType} = ShadowType
@inline shadow_type(::AugmentedReturnFlexShadow{PrimalType, ShadowType, TapeType}) where {PrimalType, ShadowType, TapeType} = ShadowType
@inline tape_type(::Type{AugmentedReturnFlexShadow{PrimalType, ShadowType, TapeType}}) where {PrimalType, ShadowType, TapeType} = TapeType
@inline tape_type(::AugmentedReturnFlexShadow{PrimalType, ShadowType, TapeType}) where {PrimalType, ShadowType, TapeType} = TapeType
"""
    augmented_primal(::RevConfig, func::Annotation{typeof(f)}, RT::Type{<:Annotation}, args::Annotation...)

Code to run during the original forward pass through the code. Any additional data can be saved from forward to
reverse pass. This may be required as arguments might be overwritten before the reverse pass is run.

This should compute and mutate the same values as the original function (if requested).

It should also return a shadow data structure to hold derivatives (if requested).

Must return an [`AugmentedReturn`](@ref) type.
* The primal must be the same type of the original return if [`needs_primal(config)`](@ref needs_primal),
  otherwise nothing.
* The shadow must be nothing if [`needs_shadow(config)`](@ref needs_shadow) is `false`.
  If width is 1, the shadow should be the same type of the original return.
  If the width is greater than 1, the shadow should be `NTuple{original return, width}`.
* The tape can be any type (including `Nothing`), and is preserved for the reverse call.

See [`augmented_rule_return_type`](@ref) for more information.

For an argument of `f` that is a type, see [`EnzymeCore.TypeEgal`](@ref).
"""
function augmented_primal end

"""
    reverse(::RevConfig, func::Annotation{typeof(f)}, dret::Active, tape, args::Annotation...)
    reverse(::RevConfig, func::Annotation{typeof(f)}, ::Type{<:Annotation), tape, args::Annotation...)

Takes gradient of derivative, activity annotation, and tape. If there is an active return, `dret` is passed
as `Active{T}` with the derivative of the active return value. Otherwise, `dret` is passed
as `Type{Duplicated{T}}`, etc.
"""
function reverse end


"""
    augmented_rule_return_type(C::RevConfig, RT::Type{<:Annotation}, cache::Any)
    augmented_rule_return_type(::Type{<:RevConfig}, RT::Type{<:Annotation}, CacheType::Type)
    augmented_rule_return_type(C::RevConfig, RT::Type{<:Annotation})
    augmented_rule_return_type(::Type{<:RevConfig}, RT::Type{<:Annotation})

Compute the expected result type of a custom augmented forward pass rule, given the configuration `C` return activity and type `RT`, and cache `cache`.
Alternatively, this can be called with the configuration type, return activity, and cache type.

Consider `RealRt` as the original return type of the rule, accessible as `eltype(RT)`. The return type can be computed as follows:

We must return a struct of type [`AugmentedReturn`](@ref), which has three elements (and corresponding type parameter).

The first element is the primal type, which is the original result (of type `RealRt`) if requested by the config ([`needs_primal`](@ref)), otherwise nothing.

The second element is the shadow type, if requested by the config ([`needs_shadow`](@ref), otherwise nothing. If requested, the shadow is of type:
    If the [`width`](@ref) is one, the shadow is the same type as the primal (`RealRt`).
    If the [`width`](@ref) is not one, the shadow is a tuple containing `width` of the original return types (`NTuple{width,RealRt}`).

The third element is user defined, whatever type the cache is you want to save from forward to reverse pass. In this case, it
will be determined by `cache`, or `CacheType`.

If a cache type is not provided a unionall will be returned

"""
@inline function augmented_rule_return_type(C::Type{<:RevConfig}, RT::Type{<:Annotation})
    RealRt = eltype(RT)

    PrimalType = if EnzymeRules.needs_primal(C)
        RealRt
    else
        Nothing
    end

    ShadowType = if EnzymeRules.needs_shadow(C)
        if EnzymeRules.width(C) == 1
            RealRt
        else
            NTuple{EnzymeRules.width(C), RealRt}
        end
    else
        Nothing
    end

    return AugmentedReturn{PrimalType, ShadowType}
end

@inline function augmented_rule_return_type(C::Type{<:RevConfig}, RT::Type{<:Annotation}, CacheType::Type)
    return augmented_rule_return_type(C, RT){CacheType}
end

@generated function augmented_rule_return_type(rct::RevConfig, RT::Type{<:Annotation}, cache)
    return augmented_rule_return_type(rct, RT.parameters[1], cache)
end

@generated function augmented_rule_return_type(rct::RevConfig, RT::Type{<:Annotation})
    return augmented_rule_return_type(rct, RT.parameters[1])
end

function _annotate(@nospecialize(T))
    if isvarargtype(T)
        VA = T
        T = _annotate(Core.Compiler.unwrapva(VA))
        if isdefined(VA, :N)
            return Vararg{T, VA.N}
        else
            return Vararg{T}
        end
    else
        # Tuples are covariant, so this matches every annotation of `T`. A free TypeVar
        # here intersected with rule signatures before Julia 1.14, but not since.
        return _annotation_query(Annotation, T)
    end
end

# On Julia 1.14, the type of a type value `S` is `Core.TypeEgal{S}`, a strict subtype of
# `Type{S}`. Before Julia 1.14 it was `Type{S}`, and rules have `Const{Type{S}}` arguments.
# An annotation is invariant, so `Const{Type{S}}` does not match `Const{TypeEgal{S}}`.
# `_annotation_query(W, T)` is the type that finds the rules for the two forms:
# `Union{W{TypeEgal{S}}, W{Type{S}}}` if `T` is `TypeEgal{S}`, and `W{T}` for all other `T`.
# The rule check (`_rule_query`) and the rule call (`_relax_rule_signature`) use this one
# function, so that they agree. The rule check finds a rule with `Const{Type{S}}`, so that
# Enzyme gets to the rule call. Enzyme then throws an error for that rule.
#
# Do not use `W{<:Type{S}}` for the query. `Union{}` is a subtype of `Type{S}`, thus
# `W{<:Type{S}}` contains `W{Union{}}`. A rule for `Annotation{<:F}` also contains
# `W{Union{}}` for each `F`, so the query would find the rules of unrelated functions.
@static if isdefined(Core, :TypeEgal)
    function _annotation_query(@nospecialize(W), @nospecialize(T))
        if T isa Core.TypeEgal
            S = Base.type_parameter(T)
            return Union{W{T}, W{Type{S}}}
        end
        return W{T}
    end
else
    _annotation_query(@nospecialize(W), @nospecialize(T)) = W{T}
end

"""
    _relax_rule_signature(TT)

`TT` is the tuple type of the arguments of a rule call. Return a copy of `TT` in which
each `Const{Core.TypeEgal{S}}` is `Union{Const{Core.TypeEgal{S}}, Const{Type{S}}}`. Return `nothing` if `TT` has no
`Const{Core.TypeEgal{S}}`. Before Julia 1.14, the result is always `nothing`.
"""
function _relax_rule_signature(@nospecialize(TT::Type))
    @static if isdefined(Core, :TypeEgal)
        params = nothing
        for i in 1:length(TT.parameters)
            P = TT.parameters[i]
            if P isa DataType && P <: Const && P.parameters[1] isa Core.TypeEgal
                if params === nothing
                    params = collect(Any, TT.parameters)
                end
                params[i] = _annotation_query(Const, P.parameters[1])
            end
        end
        params === nothing && return nothing
        return Tuple{params...}
    else
        return nothing
    end
end
# Released versions of Enzyme import this function. EnzymeCore uses `_rule_query`.
function _annotate_tt(@nospecialize(TT0))
    TT = Base.unwrap_unionall(TT0)
    ft = TT.parameters[1]
    tt = []
    for TTp in TT.parameters[2:end]
        push!(tt, _annotate(Base.rewrap_unionall(TTp, TT0)))
    end
    return ft, tt
end

"""
    _rule_query(Config, TT)

Return the argument tuple type that finds the rules for the primal signature `TT`.
`Config` is `FwdConfig` or `RevConfig`.

`TT` can have `where` variables, for example `Tuple{F, Float64} where {F <: Function}`.
The result has the same variables around the full tuple. Thus a variable has the same
value at each position, and the result has no free type variable.
"""
function _rule_query(@nospecialize(Config), @nospecialize(TT0))
    TT = Base.unwrap_unionall(TT0)::DataType
    params = TT.parameters::Core.SimpleVector
    ft = params[1]
    n = length(params)
    tt = Vector{Any}(undef, n - 1)
    for i in 2:n
        tt[i - 1] = _annotate(params[i])
    end
    query = Tuple{<:Config, _annotation_query(Annotation, ft), Type{<:Annotation}, tt...}
    return Base.rewrap_unionall(query, TT0)
end

function has_frule_from_sig(
        @nospecialize(TT);
        world::UInt = Base.get_world_counter(),
        method_table::Union{Nothing, Core.Compiler.MethodTableView} = nothing,
        caller::Union{Nothing, Core.MethodInstance} = nothing
    )::Bool
    TT = _rule_query(FwdConfig, TT)
    return isapplicable(forward, TT; world, method_table, caller)
end

function has_rrule_from_sig(
        @nospecialize(TT);
        world::UInt = Base.get_world_counter(),
        method_table::Union{Nothing, Core.Compiler.MethodTableView} = nothing,
        caller::Union{Nothing, Core.MethodInstance} = nothing
    )::Bool
    TT = _rule_query(RevConfig, TT)
    return isapplicable(augmented_primal, TT; world, method_table, caller)
end

@inline function match_fully_covers(match)
    match = match::Core.MethodMatch
    return match.fully_covers
end

# `hasmethod` is a precise match using `Core.Compiler.findsup`,
# but here we want the broader query using `Core.Compiler.findall`.
# Also add appropriate backedges to the caller `MethodInstance` if given.
function isapplicable(
        @nospecialize(f), @nospecialize(TT);
        world::UInt = Base.get_world_counter(),
        method_table::Union{Nothing, Core.Compiler.MethodTableView} = nothing,
        caller::Union{Nothing, Core.MethodInstance} = nothing
    )::Bool
    tt = Base.to_tuple_type(TT)
    sig = Base.signature_type(f, tt)
    mt = ccall(:jl_method_table_for, Any, (Any,), sig)
    mt isa Core.MethodTable || return false
    if method_table === nothing
        method_table = Core.Compiler.InternalMethodTable(world)
    end
    result = Core.Compiler.findall(sig, method_table; limit = -1)
    (result === nothing || result === missing) && return false
    @static if isdefined(Core.Compiler, :MethodMatchResult)
        (; matches) = result
    else
        matches = result
    end
    # merged with Base.any on 1.12
    _any = isdefined(Core.Compiler, :_any) ? Core.Compiler._any : any
    fullmatch = _any(match_fully_covers, matches)
    if !fullmatch
        if caller isa Core.MethodInstance
            add_mt_backedge!(caller, mt, sig)
        end
    end
    if Core.Compiler.isempty(matches)
        return false
    else
        if caller isa Core.MethodInstance
            for i in 1:Core.Compiler.length(matches)
                match = Core.Compiler.getindex(matches, i)::Core.MethodMatch
                edge = Core.Compiler.specialize_method(match)::Core.MethodInstance
                add_backedge!(caller, edge, sig)
            end
        end
        return true
    end
end

function add_backedge!(caller::Core.MethodInstance, callee::Core.MethodInstance, @nospecialize(sig))
    ccall(:jl_method_instance_add_backedge, Cvoid, (Any, Any, Any), callee, sig, caller)
    return nothing
end

function add_mt_backedge!(caller::Core.MethodInstance, mt::Core.MethodTable, @nospecialize(sig))
    ccall(:jl_method_table_add_backedge, Cvoid, (Any, Any, Any), mt, sig, caller)
    return nothing
end

"""
    inactive(func::typeof(f), args...)

Mark a particular function as always being inactive in both its return result and the function call itself.
"""
function inactive end

function is_inactive_from_sig(
        @nospecialize(TT);
        world::UInt = Base.get_world_counter(),
        method_table::Union{Nothing, Core.Compiler.MethodTableView} = nothing,
        caller::Union{Nothing, Core.MethodInstance, Core.Compiler.MethodLookupResult} = nothing
    )
    return isapplicable(inactive, TT; world, method_table, caller)
end

"""
    inactive_noinl(func::typeof(f), args...)

Mark a particular function as always being inactive in both its return result and the function call itself,
but do not prevent inlining of the function.
"""
function inactive_noinl end

function is_inactive_noinl_from_sig(
        @nospecialize(TT);
        world::UInt = Base.get_world_counter(),
        method_table::Union{Nothing, Core.Compiler.MethodTableView} = nothing,
        caller::Union{Nothing, Core.MethodInstance, Core.Compiler.MethodLookupResult} = nothing
    )
    return isapplicable(inactive_noinl, TT; world, method_table, caller)
end

"""
    inactive_kwarg(func::typeof(f), args...; kwargs...)

Mark a particular function as always having inactive keyword arguments. The return does not matter, merely its declaration.

This function is currently considered internal/experimental and may not respect semver.
"""
function inactive_kwarg end

function is_inactive_kwarg_from_sig(
        @nospecialize(TT);
        world::UInt = Base.get_world_counter(),
        method_table::Union{Nothing, Core.Compiler.MethodTableView} = nothing,
        caller::Union{Nothing, Core.MethodInstance, Core.Compiler.MethodLookupResult} = nothing
    )
    return isapplicable(inactive_kwarg, TT; world, method_table, caller)
end

"""
    inactive_arg(func::typeof(f), args...; kwargs...)

Mark a particular function as always having inactive non-keyword arguments. The return type must be a tuple of Val's whose
value is the argument marked inactive.

This function is currently considered internal/experimental and may not respect semver.
"""
function inactive_arg end

function is_inactive_arg_from_sig(
        @nospecialize(TT);
        world::UInt = Base.get_world_counter(),
        method_table::Union{Nothing, Core.Compiler.MethodTableView} = nothing,
        caller::Union{Nothing, Core.MethodInstance, Core.Compiler.MethodLookupResult} = nothing
    )
    return isapplicable(inactive_arg, TT; world, method_table, caller)
end

"""
    noalias(func::typeof(f), args...)

Mark a particular function as always being a fresh allocation which does not alias any other
accessible memory.
"""
function noalias end

function noalias_from_sig(
        @nospecialize(TT);
        world::UInt = Base.get_world_counter(),
        method_table::Union{Nothing, Core.Compiler.MethodTableView} = nothing,
        caller::Union{Nothing, Core.MethodInstance, Core.Compiler.MethodLookupResult} = nothing
    )
    return isapplicable(noalias, TT; world, method_table, caller)
end

"""
    inactive_type(::Type{Ty})

Mark a particular type `Ty` as always being inactive.
"""
inactive_type(::Type) = false

@inline EnzymeCore.set_runtime_activity(mode::M, config::Config) where {M <: Mode, Config <: Union{FwdConfig, RevConfig}} = EnzymeCore.set_runtime_activity(mode, runtime_activity(config))

@inline EnzymeCore.set_strong_zero(mode::M, config::Config) where {M <: Mode, Config <: Union{FwdConfig, RevConfig}} = EnzymeCore.set_strong_zero(mode, strong_zero(config))

"""
    set_config(mode::Mode, config::Union{FwdConfig,RevConfig})

Return `mode` with every setting of `config` that applies to a nested differentiation.
Use this in a custom rule that calls `autodiff` (or `autodiff_deferred`) itself, so that
the nested call differentiates with the same settings as the code that invoked the rule.

Currently this sets runtime activity (see [`EnzymeCore.set_runtime_activity`](@ref))
and strong zero (see [`EnzymeCore.set_strong_zero`](@ref)). Settings that are added to
`FwdConfig` and `RevConfig` in the future will be applied here as well.

The other parameters of `config` describe what the rule has to return to its caller
(see [`needs_primal`](@ref), [`needs_shadow`](@ref) and [`width`](@ref)), not how the
nested call has to differentiate, so they are not applied.

```julia
function EnzymeRules.forward(config, func::Const{typeof(f)}, RT, x::Duplicated)
    autodiff(EnzymeRules.set_config(Forward, config), Const(g), Const, x)
    ...
end
```
"""
@inline set_config(mode::Mode, config::Union{FwdConfig, RevConfig}) =
    EnzymeCore.set_strong_zero(EnzymeCore.set_runtime_activity(mode, config), config)

include("easyrules.jl")

end # EnzymeRules
