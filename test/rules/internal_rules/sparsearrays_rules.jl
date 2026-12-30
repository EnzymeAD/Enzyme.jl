using Enzyme
using EnzymeTestUtils
using FiniteDifferences
using LinearAlgebra
using SparseArrays
using Test

const T_test = Float64
struct RHS_test{M}
    A1::M
    A2::M
end
(r::RHS_test)(du, u, p, t) = (mul!(du, r.A1, u, -p[1], zero(T_test)); mul!(du, r.A2, u, p[2], one(T_test)); nothing)

mutable struct Integrator_test{RU, uType, pType}
    f::RU
    u::uType
    p::pType
    t::T_test
    dt::T_test
end

function step_test!(integ::Integrator_test)
    du = zeros(T_test, 2)
    integ.f(du, integ.u, integ.p, integ.t)
    integ.u .+= integ.dt .* du
    return integ.t += integ.dt
end

function solve_custom_test(integ)
    step_test!(integ)
    step_test!(integ)
    return integ.u[1] + integ.u[2]
end

const U_sparse_test = RHS_test(sparse(T_test[0.0 1.0; 0.0 0.0]), sparse(T_test[0.0 0.0; 1.0 0.0]))
function f_sparse_test(p)
    integ = Integrator_test(U_sparse_test, T_test[3.0, 4.0], p, 0.0, 0.1)
    return solve_custom_test(integ)
end

function f_with_sparse_constructor(p)
    A = sparse([1], [1], [1.0], 2, 2)
    return p[1] * sum(A)
end

@testset "Sparse construction" begin
    p = [2.0]
    dp = Enzyme.make_zero(p)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse),
        f_with_sparse_constructor,
        Active,
        Duplicated(p, dp),
    )[1]
    @test dp ≈ [1.0]
end

function test_sparse(M, v, α, β)
    tout = promote_type(eltype(M), eltype(v), typeof(α), typeof(β))
    if v isa AbstractVector
        C = zeros(tout, size(M, 1))
    else
        C = zeros(tout, size(M, 1), size(v, 2))
    end


    for Tret in (Duplicated, BatchDuplicated), TM in (Const, Duplicated, BatchDuplicated), Tv in (Const, Duplicated, BatchDuplicated),
            Tα in (Const, Active), Tβ in (Const, Active)

        are_activities_compatible(Tret, Tret, TM, Tv, Tα, Tβ) || continue
        test_reverse(LinearAlgebra.mul!, Tret, (C, Tret), (M, TM), (v, Tv), (α, Tα), (β, Tβ))
    end

    for Tret in (Duplicated, BatchDuplicated), TM in (Const, Duplicated, BatchDuplicated),
            Tv in (Const, Duplicated, BatchDuplicated), bα in (true, false), bβ in (true, false)
        are_activities_compatible(Tret, Tret, TM, Tv) || continue
        test_reverse(LinearAlgebra.mul!, Tret, (C, Tret), (M, TM), (v, Tv), (bα, Const), (bβ, Const))
    end

    return test_reverse(LinearAlgebra.mul!, Const, (C, Const), (M, Const), (v, Const), (α, Active), (β, Active))
end

@testset "SparseArrays spmatvec reverse rule" begin
    Ts = ComplexF64

    M0 = [
        0.0   1.50614;
        0.0  -0.988357;
        0.0   0.0
    ]


    M = SparseMatrixCSC((M0 .+ 2im * M0))
    v = rand(Ts, 2)
    α = rand(Ts)
    β = rand(Ts)

    # Purely complex
    test_sparse(M, v, α, β)

    # Purely real
    test_sparse(real(M), real(v), real(α), real(β))

    # Now test mixed. We only need to test what the variables are active
    C = zeros(ComplexF64, size(M0, 1))
    TB = (Duplicated, BatchDuplicated)
    for T in TB
        test_reverse(LinearAlgebra.mul!, T, (C, T), (real(M), T), (v, T), (α, Active), (β, Active))
        test_reverse(LinearAlgebra.mul!, T, (C, T), (M, T), (real(v), T), (α, Active), (β, Active))
        test_reverse(LinearAlgebra.mul!, T, (C, T), (real(M), T), (real(v), T), (α, Active), (β, Active))
        test_reverse(LinearAlgebra.mul!, T, (C, T), (M, T), (v, T), (real(α), Active), (β, Active))
        test_reverse(LinearAlgebra.mul!, T, (C, T), (real(M), T), (v, T), (real(α), Active), (β, Active))
        test_reverse(LinearAlgebra.mul!, T, (C, T), (M, T), (real(v), T), (real(α), Active), (β, Active))
        test_reverse(LinearAlgebra.mul!, T, (C, T), (real(M), T), (real(v), T), (real(α), Active), (β, Active))
        test_reverse(LinearAlgebra.mul!, T, (C, T), (M, T), (v, T), (α, Active), (real(β), Active))
    end
end

@testset "SparseArrays spmatmat reverse rule" begin
    Ts = ComplexF64

    M0 = [
        0.0   1.50614;
        0.0  -0.988357;
        0.0   0.0
    ]


    M = SparseMatrixCSC((M0 .+ 2im * M0))
    v = rand(Ts, 2, 2)
    α = rand(Ts)
    β = rand(Ts)

    # Now all the code paths are already tested in the vector case so we just make sure that
    # general matrix multiplication works
    test_sparse(M, v, α, β)

end

@testset "Sparse mul! with aliased shadow (primal corruption)" begin
    p = [1.0, 2.0]
    dp_sparse = Enzyme.make_zero(p)

    # Before the fix, this would corrupt U_sparse_test.A1.nzval and produce wrong gradients.
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), f_sparse_test, Active, Duplicated(p, dp_sparse))

    @test dp_sparse ≈ [-0.94, 0.53]
    @test U_sparse_test.A1.nzval == [1.0]
end

@testset "Sparse mul! with overwritten inputs (#3725)" begin
    K0 = sparse([1.0 2.0; 0.0 3.0])

    # Overwritten dense input `x`
    function f_overwritten_vec(v, K0)
        K = SparseMatrixCSC(2, 2, K0.colptr, K0.rowval, v)
        local x = [1.0, 1.0]
        y = zeros(eltype(v), 2)
        mul!(y, K, x)
        s = sum(y)
        x .= 0
        return s
    end

    # Overwritten sparse input `K.nzval`
    function f_overwritten_sparse(x, K0)
        K = copy(K0)
        y = zeros(eltype(x), 2)
        mul!(y, K, x)
        s = sum(y)
        K.nzval .= 0
        return s
    end

    # Repeated mul! reusing buffers in a loop
    K3 = sparse([0.8 0.2 0.0; 0.0 0.7 0.3; 0.1 0.0 0.9])
    x3 = [0.5, 1.0, 1.5]
    w3 = [1.0, -2.0, 0.5]
    function f_overwritten_loop(v, x0, K3, w3)
        K = SparseMatrixCSC(3, 3, K3.colptr, K3.rowval, v)
        p = copy(x0)
        q = similar(p)
        acc = zero(eltype(v))
        for _ in 1:10
            mul!(q, K, p)
            acc += dot(w3, q)
            p .= q
        end
        return acc
    end

    v = [1.0, 2.0, 3.0]
    x = [1.0, 2.0]
    v3 = copy(nonzeros(K3))
    fd_v3 = [
        central_fdm(5, 1)(t -> f_overwritten_loop(v3 .+ t .* (eachindex(v3) .== i), x3, K3, w3), 0.0)
            for i in eachindex(v3)
    ]
    fd_x3 = [
        central_fdm(5, 1)(t -> f_overwritten_loop(v3, x3 .+ t .* (eachindex(x3) .== i), K3, w3), 0.0)
            for i in eachindex(x3)
    ]

    for mode in (Enzyme.Reverse, Enzyme.set_runtime_activity(Enzyme.Reverse))
        @test Enzyme.gradient(mode, Const(f_overwritten_vec), v, Const(K0))[1] ≈ [1.0, 1.0, 1.0]
        @test Enzyme.gradient(mode, Const(f_overwritten_sparse), x, Const(K0))[1] ≈ [1.0, 5.0]
        gv, gx = Enzyme.gradient(mode, Const(f_overwritten_loop), v3, x3, Const(K3), Const(w3))[1:2]
        @test gv ≈ fd_v3
        @test gx ≈ fd_x3
    end

    # Batched reverse mode with overwritten inputs and batch width > length(A)
    A1 = sparse(reshape([2.0, 3.0], 1, 2))
    function f_batched_overwritten!(out, A, x)
        mul!(out, A, x)
        A.nzval .= 0
        x .= 0
        return nothing
    end
    out = zeros(1)
    douts = ([1.0], [2.0], [3.0], [4.0])
    dAs = ntuple(_ -> Enzyme.make_zero(A1), 4)
    dxs = ntuple(_ -> zeros(2), 4)
    Enzyme.autodiff(
        Enzyme.Reverse, Const(f_batched_overwritten!), Const,
        BatchDuplicated(out, douts),
        BatchDuplicated(copy(A1), dAs),
        BatchDuplicated([5.0, 7.0], dxs),
    )
    for b in 1:4
        @test dAs[b].nzval ≈ b .* [5.0, 7.0]
        @test dxs[b] ≈ b .* [2.0, 3.0]
    end
end

@testset "Sparse mul! in-place adjoint and edge cases" begin
    function call_mul!(C, A, B, α, β)
        mul!(C, A, B, α, β)
        return nothing
    end

    @testset "SparseMatrixCSCView (column-range SubArray)" begin
        S = sparse([1.0 2.0 3.0 0.0; 0.0 4.0 5.0 6.0; 7.0 0.0 8.0 9.0])
        dS = Enzyme.make_zero(S)
        x = [1.5, -2.5]
        dx = zero(x)
        y = zeros(3)
        dy0 = [1.0, 2.0, 3.0]
        dy = copy(dy0)
        Enzyme.autodiff(
            Enzyme.Reverse,
            call_mul!,
            Const,
            Duplicated(y, dy),
            Duplicated(view(S, :, 2:3), view(dS, :, 2:3)),
            Duplicated(x, dx),
            Const(2.0),
            Const(0.0),
        )
        expected = 2.0 .* (dy0 * x')
        @test all(iszero, dS[:, 1]) && all(iszero, dS[:, 4])
        for j in 1:2, i in 1:3
            @test dS[i, j + 1] ≈ (S[i, j + 1] != 0 ? expected[i, j] : 0.0)
        end
        @test dx ≈ 2.0 * view(S, :, 2:3)' * dy0

        Sc = SparseMatrixCSC(S .+ 2im .* S)
        for (V, v, α, β) in (
                (view(S, :, 2:3), [1.5, -2.5], 1.5, 0.3),
                (view(Sc, :, 2:3), ComplexF64[1.5 - 0.5im, -2.5 + 1.0im], 1.5 - 0.5im, 0.3 + 0.7im),
                (view(Sc, :, 2:3), ComplexF64[1.5 - 0.5im 0.2 + 0.4im; -2.5 + 1.0im 0.8 - 0.3im], 1.5 - 0.5im, 0.3 + 0.7im),
            )
            C = v isa AbstractVector ? zeros(eltype(V), size(V, 1)) : zeros(eltype(V), size(V, 1), size(v, 2))
            for T in (Duplicated, BatchDuplicated)
                test_reverse(LinearAlgebra.mul!, T, (C, T), (V, T), (v, T), (α, Active), (β, Active))
                test_reverse(LinearAlgebra.mul!, T, (C, T), (V, T), (v, T), (true, Const), (false, Const))
                test_reverse(LinearAlgebra.mul!, T, (C, T), (V, T), (v, T), (false, Const), (true, Const))
            end
        end
    end

    @testset "Zero allocations in _sparse_mul_pullback!" begin
        function measure_allocs(args::Vararg{Any, N}) where {N}
            Enzyme._sparse_mul_pullback!(args...)
            return @allocated Enzyme._sparse_mul_pullback!(args...)
        end
        A = sprand(ComplexF64, 50, 50, 0.2)
        dA = Enzyme.make_zero(A)
        dC = randn(ComplexF64, 50)
        B = randn(ComplexF64, 50)
        @test measure_allocs(dA, nothing, dC, nothing, B, 1.0 + 2.0im) == 0
        @test measure_allocs(dA, zero(B), dC, A, B, 1.0 + 2.0im) == 0
        V = view(dA, :, 5:40)
        Bsub = randn(ComplexF64, size(V, 2))
        @test measure_allocs(V, nothing, dC, nothing, Bsub, 1.0 + 2.0im) == 0
    end

    @testset "Active α" begin
        A = sparse([1.0 2.0; 0.0 3.0])
        x = [5.0, 7.0]
        dy = [1.0, 2.0]

        # All the inputs are overwritten after the product
        function overwrite!(y, A, x, α, β)
            mul!(y, A, x, α, β)
            nonzeros(A) .= 0
            x .= 0
            return nothing
        end
        y, dA, dx = [1.0, 1.0], Enzyme.make_zero(A), zero(x)
        dα, dβ = Enzyme.autodiff(
            Enzyme.Reverse, Const(overwrite!), Const,
            Duplicated(y, copy(dy)), Duplicated(copy(A), dA), Duplicated(copy(x), dx), Active(0.5), Active(2.0),
        )[1][4:5]
        @test y ≈ 0.5 * A * x .+ 2
        @test dA ≈ sparse([2.5 3.5; 0.0 7.0])
        @test dx ≈ 0.5 * A' * dy
        @test dα ≈ dot(dy, A * x)
        @test dβ ≈ sum(dy)

        # The output can be a matrix with one column
        dA, dx = Enzyme.make_zero(A), zero(x)
        dα = Enzyme.autodiff(
            Enzyme.Reverse, Const(call_mul!), Const,
            Duplicated(ones(2, 1), reshape(copy(dy), 2, 1)), Duplicated(A, dA), Duplicated(x, dx), Active(0.5), Const(2.0),
        )[1][4]
        @test dA ≈ sparse([2.5 3.5; 0.0 7.0])
        @test dx ≈ 0.5 * A' * dy
        @test dα ≈ dot(dy, A * x)
    end

    @testset "Inputs that are constant at runtime" begin
        A, x, dy = sparse([1.0 2.0; 0.0 3.0]), [5.0, 7.0], [1.0, 2.0]
        for active_A in (false, true), active_x in (false, true), α in (Const(0.5), Active(0.5))
            dA = active_A ? Enzyme.make_zero(A) : A
            dx = active_x ? zero(x) : x
            derivs = Enzyme.autodiff(
                Enzyme.set_runtime_activity(Enzyme.Reverse), Const(call_mul!), Const,
                Duplicated(zeros(2), copy(dy)), Duplicated(A, dA), Duplicated(x, dx), α, Const(0.0),
            )[1]
            @test dA ≈ (active_A ? sparse([2.5 3.5; 0.0 7.0]) : A)
            @test dx ≈ (active_x ? 0.5 * A' * dy : [5.0, 7.0])
            α isa Active && @test derivs[4] ≈ dot(dy, A * x)
        end
    end

    @testset "Shadow with other stored entries than the matrix" begin
        A = sparse([1.0 2.0; 0.0 3.0])
        dA = sparse([1, 2], [1, 1], [0.0, 0.0], 2, 2)
        x, dx, dy = [5.0, 7.0], zeros(2), [1.0, 2.0]
        @test Enzyme._sparse_mul_pullback!(dA, dx, dy, A, x, 0.5) ≈ dot(dy, A * x)
        @test nonzeros(dA) ≈ [2.5, 5.0]
        @test dx ≈ 0.5 * A' * dy
    end

    @testset "Mixed eltypes (wider B) and Int32 indices" begin
        A32 = sparse(Float32[1.0 2.0; 0.0 3.0])
        dA32 = Enzyme.make_zero(A32)
        B64 = Float64[1.5 -0.5; 2.0 3.0]
        dB64 = zero(B64)
        C32 = zeros(Float32, 2, 2)
        dC32 = Float32[1.0 2.0; 3.0 4.0]
        expected_dA32 = Float32.(1.5f0 .* (dC32 * B64'))
        Enzyme.autodiff(
            Enzyme.Reverse,
            call_mul!,
            Const,
            Duplicated(C32, dC32),
            Duplicated(A32, dA32),
            Duplicated(B64, dB64),
            Const(1.5f0),
            Const(0.0f0),
        )
        @test dA32[1, 1] ≈ expected_dA32[1, 1]
        @test dA32[1, 2] ≈ expected_dA32[1, 2]
        @test dA32[2, 2] ≈ expected_dA32[2, 2]
        @test dA32[2, 1] == 0

        Ai32 = SparseMatrixCSC{Float64, Int32}(sparse([1.0 2.0; 0.0 3.0]))
        dAi32 = Enzyme.make_zero(Ai32)
        x = [1.5, 2.5]
        dx = zero(x)
        y = zeros(2)
        dy = [3.0, 4.0]
        Enzyme.autodiff(
            Enzyme.Reverse,
            call_mul!,
            Const,
            Duplicated(y, dy),
            Duplicated(Ai32, dAi32),
            Duplicated(x, dx),
            Const(true),
            Const(false),
        )
        @test dAi32[1, 1] ≈ 4.5 && dAi32[1, 2] ≈ 7.5 && dAi32[2, 2] ≈ 10.0 && dAi32[2, 1] == 0.0
    end

    @testset "Strong-zero α = false with NaN/Inf and empty/mismatched shadows" begin
        A = sparse([1.0 2.0; 0.0 3.0])
        dA = Enzyme.make_zero(A)
        y = zeros(2)
        Enzyme.autodiff(
            Enzyme.Reverse,
            call_mul!,
            Const,
            Duplicated(y, [NaN, 1.0]),
            Duplicated(A, dA),
            Const([Inf, 2.0]),
            Const(false),
            Const(true),
        )
        @test all(iszero, nonzeros(dA))

        # Empty / zero-nnz sparse matrices and views
        for (Ae, xe) in (
                (spzeros(2, 2), [1.0, 2.0]),
                (spzeros(2, 0), Float64[]),
                (view(spzeros(2, 3), :, 2:1), Float64[]),
                (view(spzeros(2, 3), :, 2:3), [1.0, 2.0]),
            )
            dAe = Ae isa SubArray ? view(Enzyme.make_zero(parent(Ae)), parentindices(Ae)...) : Enzyme.make_zero(Ae)
            ye = zeros(2)
            Enzyme.autodiff(
                Enzyme.Reverse,
                call_mul!,
                Const,
                Duplicated(ye, [1.0, 1.0]),
                Duplicated(Ae, dAe),
                Const(xe),
                Const(1.0),
                Const(0.0),
            )
            @test all(iszero, nonzeros(dAe))
        end

        # Mismatched shadow dimensions and mismatched shadow nzval length (zero(A))
        @test_throws DimensionMismatch Enzyme.autodiff(
            Enzyme.Reverse,
            call_mul!,
            Const,
            Duplicated(zeros(2), [1.0]),
            Duplicated(A, Enzyme.make_zero(A)),
            Const([1.0, 2.0]),
            Const(1.0),
            Const(0.0),
        )
        @test_throws BoundsError Enzyme.autodiff(
            Enzyme.Reverse,
            call_mul!,
            Const,
            Duplicated(zeros(2), [1.0, 1.0]),
            Duplicated(A, zero(A)),
            Const([1.0, 2.0]),
            Const(1.0),
            Const(0.0),
        )
    end
end
