using Enzyme
using Enzyme.EnzymeRules
using Test

# A function with a rule keeps all its arguments. The inner forward pass reaches
# `nra_f` through a dynamic call, so Enzyme compiles that call as a separate thunk
# and caches its bitcode. The outer reverse pass imports this bitcode and calls
# the rule for `nra_f` again. Before the bitcode was cached, dead-argument
# elimination removed the unused argument `y` (or the unused keyword arguments of
# `nra_kw`), and the outer pass then failed with `length(parmsRemoved) == 0`.

@noinline nra_f(x, y) = x * x

function EnzymeRules.forward(config, ::Const{typeof(nra_f)}, ::Type{<:Duplicated}, x::Duplicated, y::Const)
    return Duplicated(nra_f(x.val, y.val), 2 * x.val * x.dval)
end

function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Const{typeof(nra_f)}, ::Type{<:Active}, x::Active, y::Const)
    return EnzymeRules.AugmentedReturn(nra_f(x.val, y.val), nothing, nothing)
end

function EnzymeRules.reverse(config::EnzymeRules.RevConfig, ::Const{typeof(nra_f)}, dret::Active, tape, x::Active, y::Const)
    return (2 * x.val * dret.val, nothing)
end

@noinline nra_kw(x; scale = 1.0) = x * x

function EnzymeRules.forward(config, ::Const{typeof(nra_kw)}, ::Type{<:Duplicated}, x::Duplicated; kwargs...)
    return Duplicated(nra_kw(x.val; kwargs...), 2 * x.val * x.dval)
end

function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Const{typeof(nra_kw)}, ::Type{<:Active}, x::Active; kwargs...)
    return EnzymeRules.AugmentedReturn(nra_kw(x.val; kwargs...), nothing, nothing)
end

function EnzymeRules.reverse(config::EnzymeRules.RevConfig, ::Const{typeof(nra_kw)}, dret::Active, tape, x::Active; kwargs...)
    return (2 * x.val * dret.val,)
end

nra_h(x) = nra_f(x, 3.0) + x
nra_hkw(x) = nra_kw(x; scale = 3.0) + x
const nra_dyn = Ref{Any}(nra_h)
const nra_dynkw = Ref{Any}(nra_hkw)
nra_g(x) = nra_dyn[](x)
nra_gkw(x) = nra_dynkw[](x)

nra_fwd(x) = autodiff_deferred(Forward, Const(nra_g), Duplicated, Duplicated(x, 1.0))[1]
nra_fwdkw(x) = autodiff_deferred(Forward, Const(nra_gkw), Duplicated, Duplicated(x, 1.0))[1]

nra_hrev(x) = nra_f(x, 4.0) + x
const nra_dynrev = Ref{Any}(nra_hrev)
nra_grev(x) = nra_dynrev[](x)
nra_rev(x) = autodiff_deferred(Reverse, Const(nra_grev), Active, Active(x))[1][1]

@testset "rule argument kept for nested differentiation" begin
    # reverse over forward: d²/dx² (x^2 + x) = 2
    @test nra_fwd(2.0) ≈ 5.0
    @test autodiff(Reverse, nra_fwd, Active, Active(2.0))[1][1] ≈ 2.0
    @test nra_fwdkw(2.0) ≈ 5.0
    @test autodiff(Reverse, nra_fwdkw, Active, Active(2.0))[1][1] ≈ 2.0
    # forward over reverse; the dynamic call in the inner reverse pass needs
    # runtime activity.
    @test nra_rev(2.0) ≈ 5.0
    @test autodiff(set_runtime_activity(Forward), nra_rev, Duplicated(2.0, 1.0))[1] ≈ 2.0
end
