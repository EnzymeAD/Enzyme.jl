using Test, TensorOperations, Random, StableRNGs, Enzyme, EnzymeTestUtils
using TensorOperations.VectorInterface: One, Zero

Random.seed!(123456)
const rng = StableRNG(123456)

@testset "tensorcontract!" begin
    pAB = ((3, 2, 4, 1), ())
    pA = ((2, 4, 5), (1, 3))
    pB = ((2, 1), (3,))
    @testset "($T₁, $T₂)" for (T₁, T₂) in (
            (Float64, Float64),
            (Float32, Float64),
            (ComplexF64, ComplexF64),
            (Float64, ComplexF64),
            (ComplexF64, Float64),
        )
        T = promote_type(T₁, T₂)

        A = rand(T₁, (2, 3, 4, 2, 5))
        B = rand(T₂, (4, 2, 3))
        C = rand(T, (5, 2, 3, 3))

        atol = length(C) * max(precision(T₁), precision(T₂))
        rtol = length(C) * max(precision(T₁), precision(T₂))
        zero_αβs = ((Zero(), Zero()), (randn(T), Zero()), (Zero(), randn(T)))
        αβs = (T == T₁ == T₂ == Float64) ? vcat(zero_αβs..., (randn(T), randn(T))) : ((randn(T), randn(T)),)
        # test zeros only once to avoid wasteful tests
        @testset for (α, β) in αβs
            Tαs = if α === Zero()
                (Const,)
            else
                (Active, Const)
            end
            Tβs = if β === Zero()
                (Const,)
            else
                (Active, Const)
            end
            for (Tα, Tβ) in zip(Tαs, Tβs)
                test_reverse(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (B, Duplicated), (pB, Const), (false, Const), (pAB, Const), (α, Tα), (β, Tβ); atol, rtol)
                test_reverse(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (α, Tα), (β, Tβ); atol, rtol)
                test_reverse(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (α, Tα), (β, Tβ); atol, rtol)

                test_reverse(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (B, Duplicated), (pB, Const), (false, Const), (pAB, Const), (α, Tα), (β, Tβ), (StridedBLAS(), Const); atol, rtol)
                test_reverse(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (α, Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                if !(T <: Real) && !(α === Zero()) && !(β === Zero())
                    test_reverse(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (real(α), Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                    test_reverse(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (false, Const), (pAB, Const), (α, Tα), (real(β), Tβ), (StridedNative(), Const); atol, rtol)
                    test_reverse(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (α, Tα), (real(β), Tβ), (StridedNative(), Const); atol, rtol)
                    test_reverse(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (α, Tα), (real(β), Tβ), (StridedNative(), Const); atol, rtol)
                end
            end
        end
        @testset for (α, β) in αβs
            Tαs = if α === Zero()
                (Const,)
            else
                (Duplicated, Const)
            end
            Tβs = if β === Zero()
                (Const,)
            else
                (Duplicated, Const)
            end
            for (Tα, Tβ) in zip(Tαs, Tβs)
                test_forward(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (B, Duplicated), (pB, Const), (false, Const), (pAB, Const), (α, Tα), (β, Tβ); atol, rtol)
                test_forward(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (α, Tα), (β, Tβ); atol, rtol)
                test_forward(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (α, Tα), (β, Tβ); atol, rtol)

                test_forward(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (B, Duplicated), (pB, Const), (false, Const), (pAB, Const), (α, Tα), (β, Tβ), (StridedBLAS(), Const); atol, rtol)
                test_forward(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (α, Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                if !(T <: Real) && !(α === Zero()) && !(β === Zero())
                    test_forward(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (real(α), Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                    test_forward(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (false, Const), (pAB, Const), (α, Tα), (real(β), Tβ), (StridedNative(), Const); atol, rtol)
                    test_forward(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (α, Tα), (real(β), Tβ), (StridedNative(), Const); atol, rtol)
                    test_forward(tensorcontract!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (B, Duplicated), (pB, Const), (true, Const), (pAB, Const), (α, Tα), (real(β), Tβ), (StridedNative(), Const); atol, rtol)
                end
            end
        end
    end
end

@testset "tensoradd!" begin
    pA = ((2, 1, 4, 3, 5), ())
    @testset "($T₁, $T₂)" for (T₁, T₂) in (
            (Float64, Float64),
            (Float32, Float64),
            (ComplexF64, ComplexF64),
            (Float64, ComplexF64),
        )
        T = promote_type(T₁, T₂)
        atol = max(precision(T₁), precision(T₂))
        rtol = max(precision(T₁), precision(T₂))

        A = rand(T₁, (2, 3, 4, 2, 1))
        C = rand(T₂, size.(Ref(A), pA[1]))
        zero_αβs = ((Zero(), Zero()), (randn(T), Zero()), (Zero(), randn(T)))
        αβs = (T == T₁ == T₂ == Float64) ? vcat(zero_αβs..., (randn(T), randn(T))) : ((randn(T), randn(T)),)
        # test zeros only once to avoid wasteful tests
        @testset for (α, β) in αβs
            Tαs = if α === Zero()
                (Const,)
            else
                (Active, Const)
            end
            Tβs = if β === Zero()
                (Const,)
            else
                (Active, Const)
            end
            for (Tα, Tβ) in zip(Tαs, Tβs)
                test_reverse(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (α, Tα), (β, Tβ); atol, rtol)
                test_reverse(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (α, Tα), (β, Tβ); atol, rtol)

                test_reverse(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (α, Tα), (β, Tβ), (StridedBLAS(), Const); atol, rtol)
                test_reverse(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (α, Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                if !(T <: Real) && !(α === Zero()) && !(β === Zero())
                    test_reverse(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (real(α), Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                    test_reverse(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (α, Tα), (real(β), Tβ), (StridedNative(), Const); atol, rtol)
                end
            end
        end
        # test zeros only once to avoid wasteful tests
        @testset for (α, β) in αβs
            Tαs = if α === Zero()
                (Const,)
            else
                (Duplicated, Const)
            end
            Tβs = if β === Zero()
                (Const,)
            else
                (Duplicated, Const)
            end
            for (Tα, Tβ) in zip(Tαs, Tβs)
                test_forward(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (α, Tα), (β, Tβ); atol, rtol)
                test_forward(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (α, Tα), (β, Tβ); atol, rtol)

                test_forward(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (α, Tα), (β, Tβ), (StridedBLAS(), Const); atol, rtol)
                test_forward(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (α, Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                if !(T <: Real) && !(α === Zero()) && !(β === Zero())
                    test_forward(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (real(α), Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                    test_forward(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (true, Const), (α, Tα), (real(β), Tβ), (StridedNative(), Const); atol, rtol)
                end
            end
        end
    end
end

@testset "tensortrace!" begin
    p = ((3, 5, 2), ())
    q = ((1,), (4,))
    @testset "($T₁, $T₂)" for (T₁, T₂) in
        (
            (Float64, Float64),
            (Float32, Float64),
            (ComplexF64, ComplexF64),
            (Float64, ComplexF64),
        )
        T = promote_type(T₁, T₂)
        atol = max(precision(T₁), precision(T₂))
        rtol = max(precision(T₁), precision(T₂))

        A = rand(T₁, (2, 3, 4, 2, 5))
        C = rand(T₂, size.(Ref(A), p[1]))
        zero_αβs = ((Zero(), Zero()), (randn(T), Zero()), (Zero(), randn(T)))
        αβs = (T == T₁ == T₂ == Float64) ? vcat(zero_αβs..., (randn(T), randn(T))) : ((randn(T), randn(T)),)
        # test zeros only once to avoid wasteful tests
        @testset for (α, β) in αβs
            Tαs = if α === Zero()
                (Const,)
            else
                (Active, Const)
            end
            Tβs = if β === Zero()
                (Const,)
            else
                (Active, Const)
            end
            for (Tα, Tβ) in zip(Tαs, Tβs)
                test_reverse(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (false, Const), (α, Tα), (β, Tβ); atol, rtol)
                test_reverse(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (true, Const), (α, Tα), (β, Tβ); atol, rtol)

                test_reverse(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (true, Const), (α, Tα), (β, Tβ), (StridedBLAS(), Const); atol, rtol)
                test_reverse(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (false, Const), (α, Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                if !(T <: Real) && !(α === Zero()) && !(β === Zero())
                    test_reverse(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (true, Const), (real(α), Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                    test_reverse(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (true, Const), (α, Tα), (real(β), Tβ), (StridedNative(), Const); atol, rtol)
                end
            end
        end
        # test zeros only once to avoid wasteful tests
        @testset for (α, β) in αβs
            Tαs = if α === Zero()
                (Const,)
            else
                (Duplicated, Const)
            end
            Tβs = if β === Zero()
                (Const,)
            else
                (Duplicated, Const)
            else
                (Duplicated,)
            end
            for (Tα, Tβ) in zip(Tαs, Tβs)
                test_forward(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (false, Const), (α, Tα), (β, Tβ); atol, rtol)
                test_forward(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (true, Const), (α, Tα), (β, Tβ); atol, rtol)

                test_forward(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (true, Const), (α, Tα), (β, Tβ), (StridedBLAS(), Const); atol, rtol)
                test_forward(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (false, Const), (α, Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                if !(T <: Real) && !(α === Zero()) && !(β === Zero())
                    test_forward(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (true, Const), (real(α), Tα), (β, Tβ), (StridedNative(), Const); atol, rtol)
                    test_forward(tensortrace!, Duplicated, (C, Duplicated), (A, Duplicated), (p, Const), (q, Const), (true, Const), (α, Tα), (real(β), Tβ), (StridedNative(), Const); atol, rtol)
                end
            end
        end
    end
end

@testset "tensorscalar ($T)" for T in (Float32, Float64, ComplexF64)
    atol = precision(T)
    rtol = precision(T)

    C = Array{T, 0}(undef, ())
    fill!(C, rand(T))
    test_reverse(tensorscalar, Active, (C, Duplicated); atol, rtol)
    test_forward(tensorscalar, Duplicated, (C, Duplicated); atol, rtol)
end

# dβ needs the original C whenever β is Active, also when its value is zero
@testset "tensoradd! with Active β = 0" begin
    pA = ((2, 1, 4, 3, 5), ())
    A = rand(Float64, (2, 3, 4, 2, 1))
    C = rand(Float64, size.(Ref(A), pA[1]))
    test_reverse(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (randn(), Active), (0.0, Active))
    test_reverse(tensoradd!, Duplicated, (C, Duplicated), (A, Duplicated), (pA, Const), (false, Const), (randn(), Active), (randn(), Const))
end

# under runtime activity, inactive operands can arrive as `Duplicated` with `dval === val`,
# see https://github.com/EnzymeAD/Enzyme.jl/issues/3623
const RUNTIME_ACTIVITY_OPS = Dict([1, 2] => randn(4, 4), [2, 3] => randn(4, 4))
function runtime_activity_f(x)
    total = 0.0
    for (_, op) in collect(RUNTIME_ACTIVITY_OPS)
        C = zeros(length(x))
        @tensor C[i] += op[i, j] * x[j]
        D = x * x'
        @tensor D[j, i] += op[i, j]
        T = fill(x[1])
        @tensor T[] += op[i, i]
        total += sum(C) + sum(D) + T[]
    end
    return total
end
@testset "runtime activity with inactive operands" begin
    ops = deepcopy(RUNTIME_ACTIVITY_OPS)
    x = randn(4)
    dx = zero(x)
    Enzyme.autodiff(set_runtime_activity(Reverse), Const(runtime_activity_f), Active, Duplicated(x, dx))
    @test all(RUNTIME_ACTIVITY_OPS[k] == ops[k] for k in keys(ops))
    @test dx ≈ sum(vec(sum(op; dims = 1)) .+ 2 * sum(x) .+ [1, 0, 0, 0] for op in values(ops))
end

# the intermediate `A * B` of the first block is needed in the reverse pass after the second block
# has reused (`BufferAllocator`) or the first block has freed (`ManualAllocator`) its storage
function enzyme_two_tensor_blocks(A, B, D, allocator)
    @tensor allocator = allocator C[a, b] := A[a, c] * B[c, d] * D[d, b]
    @tensor allocator = allocator E[a, b] := D[a, c] * B[c, d] * C[d, b]
    return sum(abs2, E)
end

@testset "temporaries of $(nameof(typeof(allocator)))" for allocator in
    (TensorOperations.ManualAllocator(), TensorOperations.BufferAllocator())
    A, B, D = randn(4, 4), randn(4, 4), randn(4, 4)
    function gradient(allocator)
        dA, dB, dD = zero(A), zero(B), zero(D)
        Enzyme.autodiff(
            Reverse, enzyme_two_tensor_blocks, Active,
            Duplicated(A, dA), Duplicated(B, dB), Duplicated(D, dD), Const(allocator)
        )
        return dA, dB, dD
    end
    ref = gradient(TensorOperations.DefaultAllocator())
    @test all(gradient(allocator) .≈ ref)
    @test all(gradient(allocator) .≈ ref)
end
