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

struct SretPaddedElem
    val::UInt8
end
struct SretPaddedIter
    n::Int
end
@noinline Base.iterate(it::SretPaddedIter, state::Int = 1)::Union{Nothing, Tuple{SretPaddedElem, Int}} =
    state <= it.n ? (SretPaddedElem(UInt8(state)), state + 1) : nothing
@noinline sret_padded_map(c::Float64, b::SretPaddedElem) = c^Int(b.val)
sret_padded_foldl(it::SretPaddedIter, c::Float64) = sum(sret_padded_map(c, b) for b in it)

struct SretPaddedActiveElem
    w::Float64
    tag::UInt8
end
struct SretPaddedActiveIter
    scale::Float64
    n::Int
end
@noinline Base.iterate(it::SretPaddedActiveIter, state::Int = 1)::Union{Nothing, Tuple{SretPaddedActiveElem, Int}} =
    state <= it.n ? (SretPaddedActiveElem(it.scale * state^2, UInt8(state)), state + 1) : nothing
sret_padded_active_foldl(scale::Float64, c::Float64, n::Int) =
    sum((c^2) * (e.w^3) for e in SretPaddedActiveIter(scale, n))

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

    # Padded struct payload read out via llvm.memcpy / readonly nocapture calls (#3926)
    @static if VERSION >= v"1.11-"
        @test Enzyme.autodiff(Reverse, sret_padded_foldl, Active, Const(SretPaddedIter(4)), Active(2.0))[1][2] ≈
            sum(k * 2.0^(k - 1) for k in 1:4)
        res = Enzyme.autodiff(Reverse, sret_padded_active_foldl, Active, Active(1.5), Active(2.5), Const(4))
        @test res[1][1] ≈ sum((2.5^2) * 3 * (1.5 * k^2)^2 * k^2 for k in 1:4)
        @test res[1][2] ≈ sum(2 * 2.5 * (1.5 * k^2)^3 for k in 1:4)
    end
end
