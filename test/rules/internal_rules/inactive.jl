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
    @test EnzymeRules.is_inactive_from_sig(Tuple{Core.Typeof(Base.CompositeException)}; world = Base.get_world_counter())
    @test EnzymeRules.is_inactive_from_sig(Tuple{Core.Typeof(Base.CompositeException), Vector{Any}}; world = Base.get_world_counter())
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.push!), Base.CompositeException, TaskFailedException}; world = Base.get_world_counter())
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.pushfirst!), Base.CompositeException, CompExVec}; world = Base.get_world_counter())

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
