using Test
using EnzymeCore

@testset verbose = true "EnzymeCore" begin
    @testset "WithPrimal" begin
        @test EnzymeCore.WithPrimal(Reverse) === ReverseWithPrimal
        @test EnzymeCore.NoPrimal(Reverse) === Reverse
        @test EnzymeCore.WithPrimal(ReverseWithPrimal) === ReverseWithPrimal
        @test EnzymeCore.NoPrimal(ReverseWithPrimal) === Reverse

        @test EnzymeCore.WithPrimal(EnzymeCore.set_runtime_activity(Reverse)) === EnzymeCore.set_runtime_activity(ReverseWithPrimal)

        @test EnzymeCore.WithPrimal(Forward) === ForwardWithPrimal
        @test EnzymeCore.NoPrimal(Forward) === Forward
        @test EnzymeCore.WithPrimal(ForwardWithPrimal) === ForwardWithPrimal
        @test EnzymeCore.NoPrimal(ForwardWithPrimal) === Forward

        @test EnzymeCore.WithPrimal(ReverseSplitNoPrimal) === ReverseSplitWithPrimal
        @test EnzymeCore.NoPrimal(ReverseSplitNoPrimal) === ReverseSplitNoPrimal
        @test EnzymeCore.WithPrimal(ReverseSplitWithPrimal) === ReverseSplitWithPrimal
        @test EnzymeCore.NoPrimal(ReverseSplitWithPrimal) === ReverseSplitNoPrimal
    end

    @testset "needs_primal" begin
        @test EnzymeCore.needs_primal(Reverse) === false
        @test EnzymeCore.needs_primal(ReverseWithPrimal) === true
        @test EnzymeCore.needs_primal(Forward) === false
        @test EnzymeCore.needs_primal(ForwardWithPrimal) === true
        @test EnzymeCore.needs_primal(ReverseSplitNoPrimal) === false
        @test EnzymeCore.needs_primal(ReverseSplitWithPrimal) === true
    end

    @testset "Annotations" begin
        include("annotations.jl")
    end
    @testset "Miscellaneous" begin
        include("misc.jl")
    end
    @testset "Mode modification" begin
        include("mode_modification.jl")
    end
end

@testset "within_autodiff" begin
    @test !EnzymeCore.within_autodiff()
end

@testset "ignore_derivatives" begin
    @test EnzymeCore.ignore_derivatives(3) == 3
end

@testset "_rule_query" begin
    q = EnzymeCore.EnzymeRules._rule_query(
        EnzymeCore.EnzymeRules.FwdConfig,
        Tuple{typeof(sin), Float64},
    )
    @test q <: Tuple{
        <:EnzymeCore.EnzymeRules.FwdConfig,
        EnzymeCore.Annotation{typeof(sin)},
        Type{<:EnzymeCore.Annotation},
        EnzymeCore.Annotation{Float64},
    }
    q_ua = EnzymeCore.EnzymeRules._rule_query(
        EnzymeCore.EnzymeRules.RevConfig,
        Tuple{typeof(identity), T} where {T},
    )
    @test q_ua isa UnionAll

    # Defining a `show(::IO, ::Type{...})` method must not invalidate `_rule_query`.
    code = raw"""
        import EnzymeCore
        f = EnzymeCore.EnzymeRules._rule_query
        types = (Any, Any)
        function isvalid_code(f, types)
            m = which(f, types)
            sig = Tuple{Core.Typeof(f), types...}
            mi = nothing
            for s in Base.specializations(m)
                s === nothing && continue
                if s.specTypes == sig
                    mi = s
                    break
                end
            end
            mi === nothing && return false
            isdefined(mi, :cache) || return false
            ci = mi.cache
            while ci.max_world != typemax(UInt)
                isdefined(ci, :next) || return false
                ci = ci.next
            end
            return true
        end
        precompile(f, types) && isvalid_code(f, types) || error("_rule_query failed to compile")
        struct ShowQueryFoo end
        Base.show(io::IO, ::Type{ShowQueryFoo}) = print(io, "ShowQueryFoo")
        isvalid_code(f, types) || error("_rule_query was invalidated by Base.show(::IO, ::Type)")
    """
    exec = String[
        arg for arg in Base.julia_cmd().exec if !(
                startswith(arg, "--check-bounds") ||
                startswith(arg, "--code-coverage") ||
                startswith(arg, "--track-allocation") ||
                startswith(arg, "--inline") ||
                startswith(arg, "--pkgimages")
            )
    ]
    push!(exec, "--pkgimages=yes")
    @test success(`$(Cmd(exec)) --project=$(Base.active_project()) --startup-file=no -e $code`)
end
