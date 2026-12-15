using Enzyme
using Enzyme: EnzymeRules
using Test

# On Julia 1.14, `Core.Typeof(T)` for a type value `T` is `Core.TypeEgal{T}`, and
# `Const(T)` is `Const{Core.TypeEgal{T}}`. A rule that is written with `::Const{Type{T}}`
# does not accept this annotation. These tests make sure that Enzyme throws a
# `TypeArgumentRuleError` for such a rule on Julia 1.14, and applies the rule on earlier
# versions. Each rule returns a derivative that is different from the true derivative, so
# a test fails if Enzyme differentiates the primal.

const TYPE_RULE_ERROR = isdefined(Core, :TypeEgal)

# `f` calls `autodiff` for a function whose rule has a `Const{Type{T}}` argument.
function test_type_rule(f, expected)
    if TYPE_RULE_ERROR
        @test_throws Enzyme.Compiler.TypeArgumentRuleError f()
    else
        @test f() == expected
    end
    return nothing
end

struct TypeArgCtor
    x::Float64
end

@noinline ctor_use(x) = TypeArgCtor(x).x

@noinline scale_by(::Type{T}, x) where {T} = T(2) * x
@noinline scale_after(x, ::Type{T}) where {T} = T(2) * x

const CTOR_FACTOR = 42.0
const SCALE_FACTOR = 17.0

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{Type{TypeArgCtor}},
        RT::Type{<:Union{Duplicated, BatchDuplicated, DuplicatedNoNeed, BatchDuplicatedNoNeed}},
        x::Union{Duplicated{Float64}, BatchDuplicated{Float64}}
    )
    primal = TypeArgCtor(x.val)
    shadow = if EnzymeRules.width(config) == 1
        TypeArgCtor(CTOR_FACTOR * x.dval)
    else
        ntuple(i -> TypeArgCtor(CTOR_FACTOR * x.dval[i]), Val(EnzymeRules.width(config)))
    end
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return EnzymeRules.width(config) == 1 ? Duplicated(primal, shadow) : BatchDuplicated(primal, shadow)
    elseif EnzymeRules.needs_shadow(config)
        return shadow
    elseif EnzymeRules.needs_primal(config)
        return primal
    end
    return nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{Type{TypeArgCtor}},
        RT::Type{<:Active}, x::Active{Float64}
    )
    primal = EnzymeRules.needs_primal(config) ? TypeArgCtor(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{Type{TypeArgCtor}},
        dret::Active, tape, x::Active{Float64}
    )
    return (CTOR_FACTOR * dret.val.x,)
end

for (fn, Targ) in ((:scale_by, :(Ty::Const{Type{Float64}})), (:scale_after, :(Ty::Const{Type{Float64}})))
    fwdargs = fn == :scale_by ? (Targ, :(x::Union{Duplicated, BatchDuplicated})) : (:(x::Union{Duplicated, BatchDuplicated}), Targ)
    augargs = fn == :scale_by ? (Targ, :(x::Active)) : (:(x::Active), Targ)
    revret = fn == :scale_by ? :((nothing, SCALE_FACTOR * dret.val)) : :((SCALE_FACTOR * dret.val, nothing))
    @eval begin
        function EnzymeRules.forward(
                config::EnzymeRules.FwdConfig, ::Const{typeof($fn)},
                RT::Type{<:Union{Duplicated, BatchDuplicated, DuplicatedNoNeed, BatchDuplicatedNoNeed}},
                $(fwdargs...)
            )
            @assert Ty.val === Float64
            primal = Ty.val(2) * x.val
            shadow = if EnzymeRules.width(config) == 1
                SCALE_FACTOR * x.dval
            else
                ntuple(i -> SCALE_FACTOR * x.dval[i], Val(EnzymeRules.width(config)))
            end
            if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
                return EnzymeRules.width(config) == 1 ? Duplicated(primal, shadow) : BatchDuplicated(primal, shadow)
            elseif EnzymeRules.needs_shadow(config)
                return shadow
            elseif EnzymeRules.needs_primal(config)
                return primal
            end
            return nothing
        end

        function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfig, ::Const{typeof($fn)},
                RT::Type{<:Active}, $(augargs...)
            )
            @assert Ty.val === Float64
            primal = EnzymeRules.needs_primal(config) ? Ty.val(2) * x.val : nothing
            return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
        end

        function EnzymeRules.reverse(
                config::EnzymeRules.RevConfig, ::Const{typeof($fn)},
                dret::Active, tape, $(augargs...)
            )
            return $revret
        end
    end
end

@testset "Rule with Const{Type{T}} for a type as the function" begin
    test_type_rule(CTOR_FACTOR) do
        autodiff(Forward, ctor_use, Duplicated(3.0, 1.0))[1]
    end
    test_type_rule((CTOR_FACTOR, 3.0)) do
        autodiff(ForwardWithPrimal, ctor_use, Duplicated(3.0, 1.0))
    end
    test_type_rule((CTOR_FACTOR, 2 * CTOR_FACTOR)) do
        res = autodiff(Forward, ctor_use, BatchDuplicated(3.0, (1.0, 2.0)))[1]
        (res[1], res[2])
    end
    test_type_rule(CTOR_FACTOR) do
        autodiff(Reverse, ctor_use, Active, Active(3.0))[1][1]
    end
    test_type_rule(((CTOR_FACTOR,), 3.0)) do
        autodiff(ReverseWithPrimal, ctor_use, Active, Active(3.0))
    end
end

# Julia returns a struct of this size through an `sret` argument on all platforms.
struct TypeArgBigCtor
    a::Float64
    b::Float64
    c::Float64
    d::Float64
    e::Float64
end
TypeArgBigCtor(x::Float64) = TypeArgBigCtor(x, 2x, 3x, 4x, 5x)

@noinline function big_ctor_use(x)
    s = TypeArgBigCtor(x)
    return s.a + s.e
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{Type{TypeArgBigCtor}},
        RT::Type{<:Active}, x::Active{Float64}
    )
    primal = EnzymeRules.needs_primal(config) ? TypeArgBigCtor(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{Type{TypeArgBigCtor}},
        dret::Active, tape, x::Active{Float64}
    )
    return (CTOR_FACTOR * (dret.val.a + dret.val.e),)
end

@testset "Rule with Const{Type{T}} for a type that returns through sret" begin
    test_type_rule(2 * CTOR_FACTOR) do
        autodiff(Reverse, big_ctor_use, Active, Active(3.0))[1][1]
    end
end

@testset "Rule with Const{Type{T}} for a later type argument" begin
    wrap_by(x) = scale_by(Float64, x)
    wrap_after(x) = scale_after(x, Float64)

    for wrap in (wrap_by, wrap_after)
        test_type_rule(SCALE_FACTOR) do
            autodiff(Forward, wrap, Duplicated(3.0, 1.0))[1]
        end
        test_type_rule((SCALE_FACTOR, 6.0)) do
            autodiff(ForwardWithPrimal, wrap, Duplicated(3.0, 1.0))
        end
        test_type_rule((SCALE_FACTOR, 2 * SCALE_FACTOR)) do
            res = autodiff(Forward, wrap, BatchDuplicated(3.0, (1.0, 2.0)))[1]
            (res[1], res[2])
        end
        test_type_rule(SCALE_FACTOR) do
            autodiff(Reverse, wrap, Active, Active(3.0))[1][1]
        end
        test_type_rule(((SCALE_FACTOR,), 6.0)) do
            autodiff(ReverseWithPrimal, wrap, Active, Active(3.0))
        end
    end

    # The type is the argument that `autodiff` passes in.
    test_type_rule(SCALE_FACTOR) do
        autodiff(Forward, scale_by, Const(Float64), Duplicated(3.0, 1.0))[1]
    end
    test_type_rule(SCALE_FACTOR) do
        autodiff(Reverse, scale_after, Active, Active(3.0), Const(Float64))[1][1]
    end
end

@static if isdefined(Core, :TypeEgal)
    # When a rule for `Const{TypeEgal{T}}` and a rule for `Const{Type{T}}` both exist,
    # Enzyme uses the rule for `Const{TypeEgal{T}}` and throws no error.
    struct TypeArgBoth
        x::Float64
    end
    @noinline both_use(x) = TypeArgBoth(x).x

    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, ::Const{Type{TypeArgBoth}},
            RT::Type{<:Union{Duplicated, DuplicatedNoNeed}}, x::Duplicated{Float64}
        )
        shadow = TypeArgBoth(1.0e3 * x.dval)
        return EnzymeRules.needs_primal(config) ? Duplicated(TypeArgBoth(x.val), shadow) : shadow
    end
    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, ::Const{Core.TypeEgal{TypeArgBoth}},
            RT::Type{<:Union{Duplicated, DuplicatedNoNeed}}, x::Duplicated{Float64}
        )
        shadow = TypeArgBoth(5.0 * x.dval)
        return EnzymeRules.needs_primal(config) ? Duplicated(TypeArgBoth(x.val), shadow) : shadow
    end

    @testset "Rule for Const{TypeEgal{T}} has priority" begin
        @test autodiff(Forward, both_use, Duplicated(3.0, 1.0))[1] == 5.0
    end
end

# A rule for all `Const` arguments and a rule for `Const{Type{Float64}}`. The second rule is
# more specific. Before Julia 1.14, Enzyme uses it. On Julia 1.14 the first rule accepts the
# call, but Enzyme throws an error, because the derivative would change without a message.
@noinline specific_fn(::Type{T}, x) where {T} = T(2) * x

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(specific_fn)},
        RT::Type{<:Union{Duplicated, DuplicatedNoNeed}}, Ty::Const, x::Annotation
    )
    shadow = 1.0e3 * x.dval
    return EnzymeRules.needs_primal(config) ? Duplicated(2 * x.val, shadow) : shadow
end
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(specific_fn)},
        RT::Type{<:Union{Duplicated, DuplicatedNoNeed}}, Ty::Const{Type{Float64}}, x::Duplicated{Float64}
    )
    shadow = 7.0 * x.dval
    return EnzymeRules.needs_primal(config) ? Duplicated(2 * x.val, shadow) : shadow
end

@testset "Rule with Const{Type{T}} is more specific than a rule for all Const" begin
    specific_f64(x) = specific_fn(Float64, x)
    specific_f32(x) = specific_fn(Float32, x)
    test_type_rule(7.0) do
        autodiff(Forward, specific_f64, Duplicated(3.0, 1.0))[1]
    end
    @test autodiff(Forward, specific_f32, Duplicated(3.0, 1.0))[1] == 1.0e3
end

# A rule with a `Const{Type{T}}` argument and keyword arguments.
@noinline scale_kw(::Type{T}, x; s = 1.0) where {T} = T(2) * x * s

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(scale_kw)},
        RT::Type{<:Union{Duplicated, DuplicatedNoNeed}}, Ty::Const{Type{Float64}}, x::Duplicated{Float64};
        s = 1.0
    )
    shadow = 11.0 * s * x.dval
    return EnzymeRules.needs_primal(config) ? Duplicated(2 * x.val * s, shadow) : shadow
end

@testset "Rule with Const{Type{T}} and keyword arguments" begin
    kw_default(x) = scale_kw(Float64, x)
    kw_given(x) = scale_kw(Float64, x; s = 3.0)
    test_type_rule(11.0) do
        autodiff(Forward, kw_default, Duplicated(3.0, 1.0))[1]
    end
    test_type_rule(33.0) do
        autodiff(Forward, kw_given, Duplicated(3.0, 1.0))[1]
    end
end

# The rule check finds the rule on all Julia versions. Thus Enzyme gets to the rule call
# and throws the error there.
@testset "Rule check finds a rule with Const{Type{T}}" begin
    @test EnzymeRules.has_frule_from_sig(Tuple{typeof(scale_by), Core.Typeof(Float64), Float64}; world = Base.get_world_counter())
    @test EnzymeRules.has_rrule_from_sig(Tuple{typeof(scale_by), Core.Typeof(Float64), Float64}; world = Base.get_world_counter())
    @test EnzymeRules.has_frule_from_sig(Tuple{Core.Typeof(TypeArgCtor), Float64}; world = Base.get_world_counter())
    @test !EnzymeRules.has_frule_from_sig(Tuple{typeof(scale_by), Core.Typeof(Float32), Float64}; world = Base.get_world_counter())
end

@static if isdefined(Core, :TypeEgal)
    # The same as `TypeArgBoth`, but the rule for `Const{TypeEgal{T}}` is the first definition.
    struct TypeArgBothRev
        x::Float64
    end
    @noinline both_rev_use(x) = TypeArgBothRev(x).x

    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, ::Const{Core.TypeEgal{TypeArgBothRev}},
            RT::Type{<:Union{Duplicated, DuplicatedNoNeed}}, x::Duplicated{Float64}
        )
        shadow = TypeArgBothRev(5.0 * x.dval)
        return EnzymeRules.needs_primal(config) ? Duplicated(TypeArgBothRev(x.val), shadow) : shadow
    end
    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, ::Const{Type{TypeArgBothRev}},
            RT::Type{<:Union{Duplicated, DuplicatedNoNeed}}, x::Duplicated{Float64}
        )
        shadow = TypeArgBothRev(1.0e3 * x.dval)
        return EnzymeRules.needs_primal(config) ? Duplicated(TypeArgBothRev(x.val), shadow) : shadow
    end

    @testset "Rule for Const{TypeEgal{T}} has priority, first definition" begin
        @test autodiff(Forward, both_rev_use, Duplicated(3.0, 1.0))[1] == 5.0
    end

    # One rule with a `Const{Type{T}}` argument and a `Const{TypeEgal{T}}` argument.
    @noinline mixed_fn(::Type{A}, ::Type{B}, x) where {A, B} = A(2) * B(1) * x

    function EnzymeRules.forward(
            config::EnzymeRules.FwdConfig, ::Const{typeof(mixed_fn)},
            RT::Type{<:Union{Duplicated, DuplicatedNoNeed}},
            A::Const{Type{Float64}}, B::Const{Core.TypeEgal{Int}}, x::Duplicated{Float64}
        )
        shadow = 19.0 * x.dval
        return EnzymeRules.needs_primal(config) ? Duplicated(2 * x.val, shadow) : shadow
    end
    function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfig, ::Const{typeof(mixed_fn)}, RT::Type{<:Active},
            A::Const{Type{Float64}}, B::Const{Core.TypeEgal{Int}}, x::Active{Float64}
        )
        primal = EnzymeRules.needs_primal(config) ? 2 * x.val : nothing
        return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
    end
    function EnzymeRules.reverse(
            config::EnzymeRules.RevConfig, ::Const{typeof(mixed_fn)}, dret::Active, tape,
            A::Const{Type{Float64}}, B::Const{Core.TypeEgal{Int}}, x::Active{Float64}
        )
        return (nothing, nothing, 19.0 * dret.val)
    end

    @testset "Rule with Const{Type{T}} and Const{TypeEgal{T}} arguments" begin
        mixed_caller(x) = mixed_fn(Float64, Int, x)
        E = Enzyme.Compiler.TypeArgumentRuleError
        @test_throws E autodiff(Forward, mixed_caller, Duplicated(3.0, 1.0))
        @test_throws E autodiff(Reverse, mixed_caller, Active, Active(3.0))
        @test_throws E autodiff(Forward, mixed_fn, Const(Float64), Const(Int), Duplicated(3.0, 1.0))
    end
end

# A rule for `Annotation{<:F}` contains `Annotation{Union{}}` for each `F`. Enzyme must not
# apply such a rule to the call of a type that is not related to `F`.
@noinline unrelated_fn(x) = 2 * x

struct UnrelatedCtor
    x::Float64
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, fn::FA,
        RT::Type{<:Union{Duplicated, DuplicatedNoNeed}}, x::Duplicated{Float64}
    ) where {FA <: Annotation{<:typeof(unrelated_fn)}}
    shadow = 23.0 * x.dval
    return EnzymeRules.needs_primal(config) ? Duplicated(2 * x.val, shadow) : shadow
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, fn::FA, ::Type{<:Active}, x::Active{Float64}
    ) where {FA <: Annotation{<:typeof(unrelated_fn)}}
    primal = EnzymeRules.needs_primal(config) ? 2 * x.val : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, fn::FA, dret::Active, tape, x::Active{Float64}
    ) where {FA <: Annotation{<:typeof(unrelated_fn)}}
    return (23.0 * dret.val,)
end

@testset "Rule for Annotation{<:F} does not apply to the call of a type" begin
    @noinline unrelated_ctor_use(x) = UnrelatedCtor(3 * x).x
    @test EnzymeRules.has_frule_from_sig(Tuple{typeof(unrelated_fn), Float64}; world = Base.get_world_counter())
    @test !EnzymeRules.has_frule_from_sig(Tuple{Core.Typeof(UnrelatedCtor), Float64}; world = Base.get_world_counter())
    @test !EnzymeRules.has_rrule_from_sig(Tuple{Core.Typeof(UnrelatedCtor), Float64}; world = Base.get_world_counter())
    @test autodiff(Forward, unrelated_fn, Duplicated(3.0, 1.0))[1] == 23.0
    @test autodiff(Reverse, unrelated_fn, Active, Active(3.0))[1][1] == 23.0
    @test autodiff(Forward, unrelated_ctor_use, Duplicated(3.0, 1.0))[1] == 3.0
    @test autodiff(Reverse, unrelated_ctor_use, Active, Active(3.0))[1][1] == 3.0
end

@static if isdefined(Core, :TypeEgal)
    @testset "Message of TypeArgumentRuleError" begin
        msg = try
            autodiff(Forward, ctor_use, Duplicated(3.0, 1.0))
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("TypeArgumentRuleError", msg)
        @test occursin("EnzymeCore.TypeEgal", msg)
        @test occursin("type_arg_rules.jl", msg)
    end
end
