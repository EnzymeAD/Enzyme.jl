module RuleOverlay

# Code built from a rule lookup under the method table of a back-end has the edges that
# make Julia build it again when a rule is defined, replaced or deleted in that table.

using Test
using Enzyme
import .EnzymeRules

const C = Enzyme.Compiler

Base.Experimental.@MethodTable(rule_table)

callee(x) = x
other(x) = x

# A generated function whose code is built from one rule answer, with the edges Enzyme
# takes for it. It returns how often it was generated, and the answer.
const generated = Ref(0)

function probe_generator(world::UInt, source, self)
    generated[] += 1
    sig = C.rule_query_sig(EnzymeRules.inactive, Tuple{typeof(callee), Float64})
    answer = C.compute_rule_answer(sig, world, (rule_table,), nothing)
    # Only the edges of the answer, also where Enzyme takes those of every rule.
    deps = C.RuleDeps(Base.IdSet{Any}(), false)
    push!(deps.answers, answer)
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))
    edges = C.add_rule_edges!(Any[], deps, Enzyme.API.DEM_ReverseModeCombined, world, min_world, max_world)
    stub = Core.GeneratedFunctionStub(identity, Core.svec(:self), Core.svec())
    ci = Enzyme.lower_generated_body(@__MODULE__, stub, world, source, :(return ($(generated[]), $(answer.value))))
    ci.edges = edges
    ci.min_world = world
    ci.max_world = typemax(UInt)
    C.bound_worlds!(ci, min_world, max_world)
    return ci
end

@eval function probe()
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, probe_generator))
end

ask() = Base.invokelatest(probe)

function delete_overlay_rules()
    while true
        matches = Base._methods_by_ftype(
            Tuple{typeof(EnzymeRules.inactive), typeof(callee), Vararg{Any}}, rule_table, -1, Base.get_world_counter()
        )
        isempty(matches) && return
        for match in matches
            Base.delete_method(match.method)
        end
    end
    return
end

@testset "rules in an overlay method table" begin
    n, value = ask()
    @test !value
    @test ask() == (n, false)

    # What is not a rule of the function leaves the code alone.
    @eval unrelated() = nothing
    @test ask() == (n, false)
    @static if VERSION >= v"1.12-"
        # Before Julia 1.12 the edge is on every method of the rule function in the table.
        @eval Base.Experimental.@overlay rule_table EnzymeRules.inactive(::typeof(other), x) = nothing
        @test ask() == (n, false)
    end

    # A rule defined in the overlay table.
    @eval Base.Experimental.@overlay rule_table EnzymeRules.inactive(::typeof(callee), x::Float64) = nothing
    n2, value = ask()
    @test n2 > n
    @test value
    @test ask() == (n2, true)

    # Another rule of the function, beside the one the lookup found.
    @eval Base.Experimental.@overlay rule_table EnzymeRules.inactive(::typeof(callee), x::Int) = nothing
    n3, value = ask()
    @test n3 > n2
    @test value

    # The rule replaced, then every rule of the function deleted.
    @eval Base.Experimental.@overlay rule_table EnzymeRules.inactive(::typeof(callee), x::Float64) = nothing
    n4, value = ask()
    @test n4 > n3
    @test value
    delete_overlay_rules()
    n5, value = ask()
    @test n5 > n4
    @test !value

    # A rule in the internal method table is still found.
    @eval EnzymeRules.inactive(::typeof(callee), x::Float64) = nothing
    n6, value = ask()
    @test n6 > n5
    @test value
end

end # module
