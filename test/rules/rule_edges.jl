module RuleEdges

# The rules a compiled thunk was built from are edges of its code: a rule for a function the
# code does not call leaves the thunk alone, and a rule added, replaced or deleted for one
# it calls makes Julia build it again. (`ruleworlds.jl` has the worlds out of order.)

using Test
using Enzyme
import .EnzymeRules

const C = Enzyme.Compiler

inner(x) = x * x            # inlined into callee, which is inlined into outer
callee(x) = inner(x) + 0.0
outer(x) = callee(x) * 3.0
unrelated(x) = x + 1

fwd() = autodiff(Forward, outer, Duplicated(2.0, 1.0))[1]
rev() = autodiff(Reverse, outer, Active(2.0))[1][1]

# The number of pieces of code Julia holds for the thunks of `outer`.
function nthunks()
    n = 0
    for m in methods(C.thunk), mi in Base.specializations(m)
        occursin("typeof($(@__MODULE__).outer)", string(mi.specTypes)) || continue
        isdefined(mi, :cache) || continue
        ci = mi.cache
        while true
            if !hasfield(Core.CodeInstance, :owner) || ci.owner === nothing
                n += 1
            end
            isdefined(ci, :next) || break
            ci = ci.next
        end
    end
    return n
end

function values_and_rebuilt()
    before = nthunks()
    vf = Base.invokelatest(fwd)
    vr = Base.invokelatest(rev)
    return vf, vr, nthunks() - before
end

function def_forward(factor, X)
    @eval EnzymeRules.forward(config, func::Const{typeof(callee)}, ::Type{<:DuplicatedNoNeed}, x::$X) = $factor * x.dval
    @eval EnzymeRules.forward(config, func::Const{typeof(callee)}, ::Type{<:Duplicated}, x::$X) = Duplicated(func.val(x.val), $factor * x.dval)
    return nothing
end
function def_reverse(factor, X)
    @eval function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1}, func::Const{typeof(callee)}, ::Type{<:Active}, x::$X)
        return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? func.val(x.val) : nothing, nothing, nothing)
    end
    @eval EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1}, func::Const{typeof(callee)}, dret::Active, tape, x::$X) = ($factor * dret.val,)
    return nothing
end

# Deleting a method that replaced another brings the replaced one back (since Julia 1.12):
# delete until none is left.
function delete_all(rule, @nospecialize(sig))
    while true
        ms = Base.invokelatest(methods, rule, sig)
        isempty(ms) && return
        Base.delete_method(first(ms))
    end
    return
end

@testset "unrelated rules" begin
    @test values_and_rebuilt() == (12.0, 12.0, 2)
    @test values_and_rebuilt() == (12.0, 12.0, 0)

    @eval EnzymeRules.inactive(::typeof(unrelated), args...) = nothing
    @eval EnzymeRules.inactive_noinl(::typeof(unrelated), args...) = nothing
    @eval EnzymeRules.noalias(::typeof(unrelated), args...) = nothing
    @eval EnzymeRules.forward(config, ::Const{typeof(unrelated)}, ::Type{<:Duplicated}, x::Duplicated) = Duplicated(unrelated(x.val), x.dval)
    @eval function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1}, func::Const{typeof(unrelated)}, ::Type{<:Active}, x::Active)
        return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? func.val(x.val) : nothing, nothing, nothing)
    end
    @eval EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1}, func::Const{typeof(unrelated)}, dret::Active, tape, x::Active) = (dret.val,)

    vf, vr, rebuilt = values_and_rebuilt()
    @test (vf, vr) == (12.0, 12.0)
    if C.HAS_PRECISE_RULE_EDGES
        @test rebuilt == 0
    else
        # Before Julia 1.12 the code depends on every rule (see `HAS_PRECISE_RULE_EDGES`).
        @test rebuilt == 2
    end
end

@testset "relevant rules" begin
    # added
    @eval EnzymeRules.inactive(::typeof(callee), args...) = nothing
    @test values_and_rebuilt() == (0.0, 0.0, 2)
    @test values_and_rebuilt() == (0.0, 0.0, 0)

    # deleted
    delete_all(EnzymeRules.inactive, Tuple{typeof(callee), Vararg{Any}})
    # (the edge on the method that matched does this; one on the signature alone does
    # only since Julia 1.13.1, JuliaLang/julia#63227)
    @test values_and_rebuilt() == (12.0, 12.0, 2)

    # for a function inlined two levels down
    @eval EnzymeRules.inactive(::typeof(inner), args...) = nothing
    @test values_and_rebuilt() == (0.0, 0.0, 2)
    delete_all(EnzymeRules.inactive, Tuple{typeof(inner), Vararg{Any}})
    @test values_and_rebuilt() == (12.0, 12.0, 2)

    # forward and reverse rules: added
    def_forward(100.0, :Duplicated)
    def_reverse(100.0, :Active)
    @test values_and_rebuilt() == (300.0, 300.0, 2)
    @test values_and_rebuilt() == (300.0, 300.0, 0)

    # replaced: the same signatures, other bodies
    def_forward(1000.0, :Duplicated)
    def_reverse(1000.0, :Active)
    @test values_and_rebuilt() == (3000.0, 3000.0, 2)

    # a more specific method takes over
    def_forward(7.0, :(Duplicated{Float64}))
    def_reverse(7.0, :(Active{Float64}))
    @test values_and_rebuilt() == (21.0, 21.0, 2)

    # deleted
    delete_all(EnzymeRules.forward, Tuple{Any, Const{typeof(callee)}, Vararg{Any}})
    delete_all(EnzymeRules.augmented_primal, Tuple{Any, Const{typeof(callee)}, Vararg{Any}})
    delete_all(EnzymeRules.reverse, Tuple{Any, Const{typeof(callee)}, Vararg{Any}})
    @test values_and_rebuilt() == (12.0, 12.0, 2)
end

# Rule answers that only inference used. The function that gets the rule is inlined away, so
# no query of the compilation proper names it: the thunk depends on the rule through the
# inference results its code is built from (`Compiler.collect_inference_rule_deps!`).

fwd_of(f) = autodiff(Forward, f, Duplicated(2.0, 1.0))[1]
rev_of(f) = autodiff(Reverse, f, Active(2.0))[1][1]
both(f) = (Base.invokelatest(fwd_of, f), Base.invokelatest(rev_of, f))

# The inference result of `cached_mid` is in the cache when `cached_top` is compiled.
cached_leaf(x) = x * x
cached_mid(x) = cached_leaf(x) + 1.0
cached_top(x) = cached_mid(x) * 3.0

# The query is made by a constant-propagation frame, which is not cached.
constprop_leaf(x) = x * x
constprop_mid(x, n) = n == 2 ? constprop_leaf(x) : (n == 3 ? constprop_leaf(x) * x : x)
constprop_top(x) = constprop_mid(x, 2) * 3.0

# The query is made in a cycle of frames.
cycle_leaf(x) = x * x
cycle_a(x, n) = n <= 0 ? cycle_leaf(x) : cycle_b(x, n - 1)
cycle_b(x, n) = cycle_a(x, n - 1) * 1.0
cycle_top(x) = cycle_a(x, 4) * 3.0

# The function is an argument of the call that reaches it.
higher_leaf(x) = x * x
higher_apply(f, x) = f(x)
higher_top(x) = higher_apply(higher_leaf, x) * 3.0

@testset "rule answers only inference used" begin
    @test both(cached_mid) == (4.0, 4.0)
    @test both(cached_top) == (12.0, 12.0)
    @eval EnzymeRules.inactive(::typeof(cached_leaf), args...) = nothing
    @test both(cached_top) == (0.0, 0.0)

    @test both(constprop_top) == (12.0, 12.0)
    @eval EnzymeRules.inactive(::typeof(constprop_leaf), args...) = nothing
    @test both(constprop_top) == (0.0, 0.0)

    @test both(cycle_top) == (12.0, 12.0)
    @eval EnzymeRules.inactive(::typeof(cycle_leaf), args...) = nothing
    @test both(cycle_top) == (0.0, 0.0)

    @test both(higher_top) == (12.0, 12.0)
    @eval EnzymeRules.inactive(::typeof(higher_leaf), args...) = nothing
    @test both(higher_top) == (0.0, 0.0)
end

end # module
