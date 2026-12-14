using Enzyme
using Enzyme.EnzymeRules
using Test

# Primal function
function my_func_union(x)
    return x * x
end

# Custom augmented primal returning a Union of AugmentedReturn types
@inline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(my_func_union)}, ::Type{<:Active}, x
    )
    primal = EnzymeRules.needs_primal(config) ? my_func_union(x.val) : nothing
    if x.val > 0.0
        return EnzymeRules.AugmentedReturn(primal, nothing, 1)
    else
        return EnzymeRules.AugmentedReturn(primal, nothing, 2.0)
    end
end

# Custom reverse rule consuming the union tape
@inline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{typeof(my_func_union)}, dret::Active, tape, x
    )
    # tape is a Union{Int64, Float64}
    dx = if tape isa Int64
        2.0 * x.val * tape
    else
        2.0 * x.val * tape
    end
    return (dx,)
end

@testset "Union sret return rule" begin
    grads = Enzyme.gradient(Reverse, my_func_union, 1.0)
    @test grads[1] ≈ 2.0
end

@noinline function sret_union_lookup(d::Dict{Symbol, Int}, k::Symbol)::Union{Int, Nothing}
    return get(d, k, nothing)
end

@noinline function sret_union_multi_int(flag::Int)::Union{Int64, Int32, Nothing}
    return flag == 1 ? Int64(1) : (flag == 2 ? Int32(2) : nothing)
end

@noinline function sret_union_float(x::Float64, flag::Bool)::Union{Float64, Nothing}
    return flag ? x * x : nothing
end

@testset "Union sret alloca typing and inactivity" begin
    d = Dict(:a => 1, :b => 2)
    function f_lookup(x::Vector{Float64}, d::Dict{Symbol, Int}, k::Symbol)
        idx = sret_union_lookup(d, k)
        idx === nothing && error("missing")
        return x[idx]^2
    end
    dx = zeros(2)
    Enzyme.autodiff(Reverse, f_lookup, Active, Duplicated([3.0, 4.0], dx), Const(d), Const(:b))
    @test dx == [0.0, 8.0]
    dx .= 0.0
    Enzyme.autodiff(set_runtime_activity(Reverse), f_lookup, Active, Duplicated([3.0, 4.0], dx), Const(d), Const(:b))
    @test dx == [0.0, 8.0]

    function f_multi_int(x::Vector{Float64}, flag::Int)
        idx = sret_union_multi_int(flag)
        idx === nothing && error("missing")
        return x[Int(idx)]^2
    end
    dx .= 0.0
    Enzyme.autodiff(Reverse, f_multi_int, Active, Duplicated([3.0, 4.0], dx), Const(2))
    @test dx == [0.0, 8.0]
    dx .= 0.0
    Enzyme.autodiff(set_runtime_activity(Reverse), f_multi_int, Active, Duplicated([3.0, 4.0], dx), Const(2))
    @test dx == [0.0, 8.0]

    function f_float(x::Float64, flag::Bool)
        v = sret_union_float(x, flag)
        return v === nothing ? 0.0 : 3.0 * v
    end
    @test Enzyme.autodiff(Reverse, f_float, Active, Active(2.0), Const(true))[1][1] ≈ 12.0
    @test Enzyme.autodiff(Reverse, f_float, Active, Active(2.0), Const(false))[1][1] ≈ 0.0
end
