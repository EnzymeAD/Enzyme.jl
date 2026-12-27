using Enzyme
using Enzyme.EnzymeRules
using Test

struct CompExVec <: Exception
    v::Vector{Any}
end

struct CompExActive <: Exception
    v::Vector{Float64}
end

# Mirrors the error-path pattern of Base.sync_end(::Channel{Any}), which stores
# heterogeneous exception structs (holding Task vs Vector{Any}) into a single
# CompositeException's Vector{Any}. Without marking CompositeException and its
# push!/pushfirst! methods inactive, inlining them triggers strict-aliasing
# IllegalTypeAnalysisException.
function composite_exception_heterogeneous(
        x::Float64, flag1::Bool, flag2::Bool, t::Task, v::Vector{Any}
    )
    c_ex = CompositeException()
    if flag1
        push!(c_ex, TaskFailedException(t))
    end
    if flag2
        pushfirst!(c_ex, CompExVec(v))
    end
    return x^2
end

function composite_exception_active_payload(x::Vector{Float64}, flag1::Bool, flag2::Bool)
    c_ex = CompositeException()
    if flag1
        push!(c_ex, CompExActive(x))
    end
    if flag2
        pushfirst!(c_ex, CompExActive(x))
    end
    return x[1]^2
end

@testset "Inactive CompositeException" begin
    @test EnzymeRules.is_inactive_from_sig(Tuple{Core.Typeof(Base.CompositeException)})
    @test EnzymeRules.is_inactive_from_sig(Tuple{Core.Typeof(Base.CompositeException), Vector{Any}})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.push!), Base.CompositeException, TaskFailedException})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.pushfirst!), Base.CompositeException, CompExVec})

    t = Task(() -> nothing)
    v = Any[]
    @test Enzyme.autodiff(
        Forward, composite_exception_heterogeneous,
        Duplicated(3.0, 1.0), Const(false), Const(false), Const(t), Const(v)
    )[1] ≈ 6.0
    @test Enzyme.autodiff(
        Forward, composite_exception_heterogeneous,
        Duplicated(3.0, 1.0), Const(true), Const(true), Const(t), Const(v)
    )[1] ≈ 6.0
    d_batch = Enzyme.autodiff(
        Forward, composite_exception_heterogeneous,
        BatchDuplicated(3.0, (1.0, -2.0)), Const(false), Const(false), Const(t), Const(v)
    )[1]
    @test d_batch[1] ≈ 6.0
    @test d_batch[2] ≈ -12.0
    @test Enzyme.autodiff(
        Reverse, composite_exception_heterogeneous, Active,
        Active(3.0), Const(false), Const(false), Const(t), Const(v)
    )[1][1] ≈ 6.0
    @test Enzyme.autodiff(
        Reverse, composite_exception_heterogeneous, Active,
        Active(3.0), Const(true), Const(true), Const(t), Const(v)
    )[1][1] ≈ 6.0

    @test Enzyme.autodiff(
        Forward, composite_exception_active_payload,
        Duplicated([3.0], [1.0]), Const(true), Const(true)
    )[1] ≈ 6.0
    dx = [0.0]
    Enzyme.autodiff(
        Reverse, composite_exception_active_payload, Active,
        Duplicated([3.0], dx), Const(true), Const(true)
    )
    @test dx ≈ [6.0]
end

hasmethod_pick(f, x) = hasmethod(f, Tuple{Int, Integer}) ? x : 2x
hasmethod_closure_barrier(x) = hasmethod_pick(Base.inferencebarrier((i, y) -> x), x)
hasmethod_closure_const(x) = hasmethod((i, y) -> x, Tuple{Int, Integer}) ? x : 2x
hasmethod_closure_false(x) = hasmethod_pick(Base.inferencebarrier((i::Float64, y::Float64) -> x), x)
hasmethod_runtime_type(x) = hasmethod((i, y) -> x, Base.inferencebarrier(Tuple{Int, Integer})) ? x : 2x
hasmethod_kw_world(x) = hasmethod(Base.inferencebarrier((i, y) -> x), Tuple{Int, Integer}; world = Base.get_world_counter()) ? x : 2x
hasmethod_kwnames(x) = hasmethod(Base.inferencebarrier((i, y; a = 1) -> x), Tuple{Int, Integer}, (:a,)) ? x : 2x
hasmethod_kwnames_world(x) = hasmethod(Base.inferencebarrier((i, y; a = 1) -> x), Tuple{Int, Integer}, (:a,); world = Base.get_world_counter()) ? x : 2x

@testset "Inactive hasmethod" begin
    @test EnzymeRules.is_inactive_noinl_from_sig(Tuple{typeof(Base.hasmethod), Any, Type{Tuple{Int, Integer}}})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.hasmethod), Any, Type{Tuple{Int, Integer}}, Tuple{Symbol}})

    for (fn, expected) in (
            (hasmethod_closure_barrier, 1.0),
            (hasmethod_closure_const, 1.0),
            (hasmethod_closure_false, 2.0),
            (hasmethod_runtime_type, 1.0),
            (hasmethod_kw_world, 1.0),
            (hasmethod_kwnames, 1.0),
            (hasmethod_kwnames_world, 1.0),
        )
        @test Enzyme.autodiff(Reverse, fn, Active, Active(3.0)) == ((expected,),)
        @test Enzyme.autodiff(set_runtime_activity(Reverse), fn, Active, Active(3.0)) == ((expected,),)
        @test Enzyme.autodiff(Forward, fn, Duplicated(3.0, 1.0)) == (expected,)
        @test Enzyme.autodiff(set_runtime_activity(Forward), fn, Duplicated(3.0, 1.0)) == (expected,)
    end
end
