module KWForwardRules

using Enzyme
using Enzyme.EnzymeRules
using Test

import .EnzymeRules: forward

function f_kw(x; kwargs...)
    return x^2
end

function forward(config, ::Const{typeof(f_kw)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated; kwargs...)
    return 10 + 2 * x.val * x.dval
end

@test autodiff(Forward, f_kw, Duplicated(2.0, 1.0))[1] ≈ 14.0

# TODO: autodiff wrapper with kwargs support

g(x, y) = f_kw(x; val = y)
@test autodiff(Forward, g, Duplicated(2.0, 1.0), Const(42.0))[1] ≈ 14.0

function f_kw2(x; kwargs...)
    return x^2
end

function forward(config, ::Const{typeof(f_kw2)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated)
    return 10 + 2 * x.val * x.dval
end

# Test that this errors due to missing kwargs in rule definition
g2(x, y) = f_kw2(x; val = y)
@test_throws MethodError autodiff(Forward, g2, Duplicated(2.0, 1.0), Const(42.0))[1] ≈ 14.0

function f_kw3(x; val = nothing)
    return x^2
end

function forward(config, ::Const{typeof(f_kw3)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated; dval = nothing)
    return 10 + 2 * x.val * x.dval
end

# Test that this errors due to missing kwargs in rule definition
g3(x, y) = f_kw3(x; val = y)
@test_throws MethodError autodiff(Forward, g3, Duplicated(2.0, 1.0), Const(42.0))[1] ≈ 14.0

function f_kw4(x; y = 2.0)
    return x * y
end

function forward(config, ::Const{typeof(f_kw4)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated; y)
    return 1000 * y + 2 * x.val * x.dval
end

# Test that this errors due to missing kwargs in rule definition
g4(x, y) = f_kw4(x; y)
@test autodiff(Forward, g4, Duplicated(2.0, 1.0), Const(42.0))[1] ≈ 42004.0
@test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(Forward, g4, Duplicated(2.0, 1.0), Duplicated(42.0, 1.0))[1]

# Issue #4094: non-constant kwargs NamedTuple with inline roots (mixing GC pointers
# and plain fields) must raise NonConstantKeywordArgException rather than asserting
# in push_box_for_argument! or enzyme_custom_setup_args.
mutable struct RootedKWHandle
    x::Float64
end

f_kw_rooted(x; h, flag) = flag ? 2x + h.x : 2x
function forward(config::EnzymeRules.FwdConfig, ::Const{typeof(f_kw_rooted)}, ::Type{RT}, x::Duplicated; kwargs...) where {RT}
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(2 * x.val, 2 * x.dval)
    elseif EnzymeRules.needs_shadow(config)
        return 2 * x.dval
    elseif EnzymeRules.needs_primal(config)
        return 2 * x.val
    else
        return nothing
    end
end

f_kw_rooted_unused(x; h, flag) = 2x
function forward(config::EnzymeRules.FwdConfig, ::Const{typeof(f_kw_rooted_unused)}, ::Type{RT}, x::Duplicated; kwargs...) where {RT}
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(2 * x.val, 2 * x.dval)
    elseif EnzymeRules.needs_shadow(config)
        return 2 * x.dval
    elseif EnzymeRules.needs_primal(config)
        return 2 * x.val
    else
        return nothing
    end
end

f_kw_rooted_mix(x; h, y) = 2x + h.x + y
function forward(config::EnzymeRules.FwdConfig, ::Const{typeof(f_kw_rooted_mix)}, ::Type{RT}, x::Duplicated; kwargs...) where {RT}
    return EnzymeRules.needs_primal(config) ? Duplicated(2 * x.val, 2 * x.dval) : 2 * x.dval
end

g_kw_rooted(x, h) = f_kw_rooted(x; h, flag = true)
g_kw_rooted_unused(x, h) = f_kw_rooted_unused(x; h, flag = true)
g_kw_rooted_mix(x, h, y) = f_kw_rooted_mix(x; h, y)
g_kw_rooted_dead(cond, x, h) = cond ? f_kw_rooted(x; h, flag = true) : 3x

@testset "Non-constant rooted kwargs (issue #4094)" begin
    @test autodiff(Forward, g_kw_rooted, Duplicated(1.0, 1.0), Const(RootedKWHandle(1.0))) == (2.0,)
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(
        Forward, g_kw_rooted, Duplicated(1.0, 1.0), Duplicated(RootedKWHandle(1.0), RootedKWHandle(0.0))
    )
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(
        ForwardWithPrimal, g_kw_rooted, Duplicated(1.0, 1.0), Duplicated(RootedKWHandle(1.0), RootedKWHandle(0.0))
    )
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(
        Forward, g_kw_rooted, Duplicated(1.0, 1.0), DuplicatedNoNeed(RootedKWHandle(1.0), RootedKWHandle(0.0))
    )
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(
        Forward, g_kw_rooted,
        BatchDuplicated(1.0, (1.0, 2.0)),
        BatchDuplicated(RootedKWHandle(1.0), (RootedKWHandle(0.0), RootedKWHandle(0.0))),
    )
    @static if VERSION >= v"1.12"
        @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(
            Forward, g_kw_rooted_unused, Duplicated(1.0, 1.0), Duplicated(RootedKWHandle(1.0), RootedKWHandle(0.0))
        )
    end
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(
        Forward, g_kw_rooted_mix, Duplicated(1.0, 1.0), Duplicated(RootedKWHandle(1.0), RootedKWHandle(0.0)), Const(1.0)
    )
    # On Julia 1.12+ the pointer and float live in separate root/data slots; before 1.12
    # storing a constant pointer into the active NamedTuple slot needs runtime activity.
    @static if VERSION >= v"1.12"
        @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(
            Forward, g_kw_rooted_mix, Duplicated(1.0, 1.0), Const(RootedKWHandle(1.0)), Duplicated(1.0, 1.0)
        )
    end
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(
        set_runtime_activity(Forward), g_kw_rooted_mix, Duplicated(1.0, 1.0), Const(RootedKWHandle(1.0)), Duplicated(1.0, 1.0)
    )
    @test autodiff(
        Forward, g_kw_rooted_dead, Const(false), Duplicated(1.0, 1.0), Duplicated(RootedKWHandle(1.0), RootedKWHandle(0.0))
    ) == (3.0,)
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(
        Forward, g_kw_rooted_dead, Const(true), Duplicated(1.0, 1.0), Duplicated(RootedKWHandle(1.0), RootedKWHandle(0.0))
    )
end

end # KWForwardRules
