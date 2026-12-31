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

    @testset "Zero allocations in _sparse_accumulate_outer!" begin
        function measure_allocs(dA, dC, B, α)
            Enzyme._sparse_accumulate_outer!(dA, dC, B, α)
            return @allocated Enzyme._sparse_accumulate_outer!(dA, dC, B, α)
        end
        A = sprand(ComplexF64, 50, 50, 0.2)
        dA = Enzyme.make_zero(A)
        dC = randn(ComplexF64, 50)
        B = randn(ComplexF64, 50)
        @test measure_allocs(dA, dC, B, 1.0 + 2.0im) == 0
        V = view(dA, :, 5:40)
        Bsub = randn(ComplexF64, size(V, 2))
        @test measure_allocs(V, dC, Bsub, 1.0 + 2.0im) == 0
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

    @testset "Fused _sparse_adjoint_mul_and_dot! and zero allocations" begin
        function measure_adj_allocs(dB, A, dC, α, B)
            Enzyme._sparse_adjoint_mul_and_dot!(dB, A, dC, α, B)
            return @allocated Enzyme._sparse_adjoint_mul_and_dot!(dB, A, dC, α, B)
        end

        A = sprand(ComplexF64, 40, 35, 0.25)
        dC = randn(ComplexF64, 40, 3)
        B = randn(ComplexF64, 35, 3)
        dB = zeros(ComplexF64, 35, 3)
        α = 1.2 - 0.7im

        @test measure_adj_allocs(dB, A, dC, α, B) == 0
        fill!(dB, 0)
        dα = Enzyme._sparse_adjoint_mul_and_dot!(dB, A, dC, α, B)
        @test dB ≈ conj(α) * (A' * dC)
        @test dα ≈ conj(dot(dC, A * B))

        # Mixed complex->real projection allocates 0 bytes
        dB_real = zeros(Float64, 35, 3)
        @test measure_adj_allocs(dB_real, A, dC, α, B) == 0
        fill!(dB_real, 0)
        dα_real = Enzyme._sparse_adjoint_mul_and_dot!(dB_real, A, dC, α, B)
        @test dB_real ≈ real.(conj(α) .* (A' * dC))
        @test dα_real ≈ conj(dot(dC, A * B))

        # SparseMatrixCSCView, B === nothing, and dB === nothing paths
        V = view(A, :, 5:25)
        Bsub = randn(ComplexF64, size(V, 2), 3)
        dBsub = zeros(ComplexF64, size(V, 2), 3)
        @test measure_adj_allocs(dBsub, V, dC, α, Bsub) == 0
        @test measure_adj_allocs(dBsub, V, dC, α, nothing) == 0
        @test measure_adj_allocs(nothing, V, dC, α, Bsub) == 0
        fill!(dBsub, 0)
        @test Enzyme._sparse_adjoint_mul_and_dot!(dBsub, V, dC, α, Bsub) ≈ conj(dot(dC, V * Bsub))
        @test dBsub ≈ conj(α) * (V' * dC)
        @test Enzyme._sparse_adjoint_mul_and_dot!(nothing, V, dC, α, Bsub) ≈ conj(dot(dC, V * Bsub))

        # Strong-zero α = false does not pollute dB with NaN
        dB_nan = zeros(Float64, 2)
        A2 = sparse([1.0 2.0; 0.0 3.0])
        @test Enzyme._sparse_adjoint_mul_and_dot!(dB_nan, A2, [NaN, 1.0], false, nothing) === nothing
        @test all(iszero, dB_nan)

        # Dimension mismatch guard
        @test_throws DimensionMismatch Enzyme._sparse_adjoint_mul_and_dot!(
            zeros(3), A2, [1.0, 2.0], 1.0, nothing
        )
        @test_throws DimensionMismatch Enzyme._sparse_adjoint_mul_and_dot!(
            nothing, A2, [1.0, 2.0], 1.0, zeros(3)
        )
    end

    @testset "Fused dα with overwritten inputs and runtime-activity caching" begin
        A0 = sparse(ComplexF64[1.0 + 0.5im 2.0 - 0.3im; 0.0 3.0 + 1.0im])
        B0 = ComplexF64[0.7 - 0.2im, -1.1 + 0.4im]
        C0 = ComplexF64[0.2 + 0.1im, -0.3 + 0.5im]
        α0 = 1.5 - 0.4im
        β0 = 0.6 + 0.2im

        function mul_overwrite!(C, A, B, α, β)
            mul!(C, A, B, α, β)
            A.nzval .= 0
            B .= 0
            return nothing
        end

        for mode in (Enzyme.Reverse, Enzyme.set_runtime_activity(Enzyme.Reverse))
            # Active B + active α (fused path, no cache_α)
            for A_const in (false, true)
                C = copy(C0); dC = ComplexF64[1.0 + 0.3im, -0.5 + 0.8im]
                A = copy(A0); dA = Enzyme.make_zero(A)
                B = copy(B0); dB = zero(B)
                dC_init = copy(dC)
                res = Enzyme.autodiff(
                    mode, Const(mul_overwrite!), Const,
                    Duplicated(C, dC),
                    A_const ? Const(A) : Duplicated(A, dA),
                    Duplicated(B, dB),
                    Active(α0), Active(β0),
                )[1]
                @test res[4] ≈ conj(dot(dC_init, A0 * B0))
                @test res[5] ≈ conj(dot(dC_init, C0))
                @test dB ≈ conj(α0) * (A0' * dC_init)
                if !A_const
                    expected_dA = conj(α0) * (dC_init * B0')
                    @test dA[1, 1] ≈ expected_dA[1, 1]
                    @test dA[1, 2] ≈ expected_dA[1, 2]
                    @test dA[2, 2] ≈ expected_dA[2, 2]
                end
                @test dC ≈ conj(β0) .* dC_init
            end

            # Const B + active α (cache_α path, overwritten A and B)
            C = copy(C0); dC = ComplexF64[1.0 + 0.3im, -0.5 + 0.8im]
            A = copy(A0); B = copy(B0)
            dC_init = copy(dC)
            res = Enzyme.autodiff(
                mode, Const(mul_overwrite!), Const,
                Duplicated(C, dC), Const(A), Const(B), Active(α0), Active(β0),
            )[1]
            @test res[4] ≈ conj(dot(dC_init, A0 * B0))
            @test res[5] ≈ conj(dot(dC_init, C0))
            @test dC ≈ conj(β0) .* dC_init
        end

        # Runtime-activity tape skips unused caches
        cfg_rta = Enzyme.EnzymeCore.EnzymeRules.RevConfig{
            false, false, 1, (false, true, true, true, false, false), true, false,
        }()
        # Runtime-const C: nothing cached
        C_rc = copy(C0); A_rc = copy(A0); B_rc = copy(B0)
        ret_rc = Enzyme.EnzymeCore.EnzymeRules.augmented_primal(
            cfg_rta, Const(LinearAlgebra.mul!), Const{typeof(C_rc)},
            Duplicated(C_rc, C_rc), Duplicated(A_rc, Enzyme.make_zero(A_rc)),
            Duplicated(B_rc, zero(B_rc)), Active(α0), Active(β0),
        )
        @test ret_rc.tape.C === nothing && ret_rc.tape.A === nothing &&
            ret_rc.tape.B === nothing && ret_rc.tape.α === nothing

        # Active B + active α: cache_α is skipped (fused with dB)
        C_f = copy(C0); A_f = copy(A0); B_f = copy(B0)
        ret_f = Enzyme.EnzymeCore.EnzymeRules.augmented_primal(
            cfg_rta, Const(LinearAlgebra.mul!), Const{typeof(C_f)},
            Duplicated(C_f, zero(C_f)), Duplicated(A_f, A_f),
            Duplicated(B_f, zero(B_f)), Active(α0), Const(true),
        )
        @test ret_f.tape.A !== nothing && ret_f.tape.B !== nothing && ret_f.tape.α === nothing

        # Runtime-const A + Const α: cache_B is skipped
        C_a = copy(C0); A_a = copy(A0); B_a = copy(B0)
        ret_a = Enzyme.EnzymeCore.EnzymeRules.augmented_primal(
            cfg_rta, Const(LinearAlgebra.mul!), Const{typeof(C_a)},
            Duplicated(C_a, zero(C_a)), Duplicated(A_a, A_a),
            Duplicated(B_a, zero(B_a)), Const(α0), Const(true),
        )
        @test ret_a.tape.A !== nothing && ret_a.tape.B === nothing && ret_a.tape.α === nothing

        # Runtime-const B + Const α: cache_A is skipped
        C_b = copy(C0); A_b = copy(A0); B_b = copy(B0)
        ret_b = Enzyme.EnzymeCore.EnzymeRules.augmented_primal(
            cfg_rta, Const(LinearAlgebra.mul!), Const{typeof(C_b)},
            Duplicated(C_b, zero(C_b)), Duplicated(A_b, Enzyme.make_zero(A_b)),
            Duplicated(B_b, B_b), Const(α0), Const(true),
        )
        @test ret_b.tape.A === nothing && ret_b.tape.B !== nothing && ret_b.tape.α === nothing

        # Batched runtime activity with mixed active and runtime-const lanes
        C_bm = copy(C0); dC1 = ComplexF64[1.0 + 0.3im, -0.5 + 0.8im]
        A_bm = copy(A0); dA1 = Enzyme.make_zero(A_bm)
        B_bm = copy(B0); dB1 = zero(B_bm)
        dC1_init = copy(dC1)
        res_bm = Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse),
            Const(call_mul!), Const,
            BatchDuplicated(C_bm, (dC1, C_bm)),
            BatchDuplicated(A_bm, (dA1, A_bm)),
            BatchDuplicated(B_bm, (dB1, B_bm)),
            Active(α0), Active(β0),
        )[1]
        @test res_bm[4][1] ≈ conj(dot(dC1_init, A0 * B0))
        @test res_bm[4][2] == zero(α0)
        @test res_bm[5][1] ≈ conj(dot(dC1_init, C0))
        @test res_bm[5][2] == zero(β0)
        expected_dA1 = conj(α0) * (dC1_init * B0')
        @test dA1[1, 1] ≈ expected_dA1[1, 1]
        @test dA1[1, 2] ≈ expected_dA1[1, 2]
        @test dA1[2, 2] ≈ expected_dA1[2, 2]
        @test dB1 ≈ conj(α0) * (A0' * dC1_init)
        @test dC1 ≈ conj(β0) .* dC1_init
        @test B_bm == B0
        @test A_bm.nzval == A0.nzval

        # Both C lanes active, only lane 1 of B active (lane 2 exercises dB === nothing on fused path)
        C_bm2 = copy(C0)
        dC2_1 = ComplexF64[1.0 + 0.3im, -0.5 + 0.8im]
        dC2_2 = ComplexF64[-0.4 + 0.9im, 0.7 - 0.2im]
        dC2_1_init = copy(dC2_1)
        dC2_2_init = copy(dC2_2)
        B_bm2 = copy(B0)
        dB2_1 = zero(B_bm2)
        res_bm2 = Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse),
            Const(call_mul!), Const,
            BatchDuplicated(C_bm2, (dC2_1, dC2_2)),
            Const(copy(A0)),
            BatchDuplicated(B_bm2, (dB2_1, B_bm2)),
            Active(α0), Active(1.0),
        )[1]
        @test res_bm2[4][1] ≈ conj(dot(dC2_1_init, A0 * B0))
        @test res_bm2[4][2] ≈ conj(dot(dC2_2_init, A0 * B0))
        @test res_bm2[5][1] ≈ real(conj(dot(dC2_1_init, C0)))
        @test res_bm2[5][2] ≈ real(conj(dot(dC2_2_init, C0)))
        @test dB2_1 ≈ conj(α0) * (A0' * dC2_1_init)
        @test B_bm2 == B0
        @test dC2_1 == dC2_1_init && dC2_2 == dC2_2_init

        # SubArray + SparseMatrixCSCView under runtime activity
        A_full = sparse(
            ComplexF64[
                1.0 + 0.5im 2.0 - 0.3im 0.4 + 0.1im;
                0.0 3.0 + 1.0im -0.2 + 0.6im
            ]
        )
        A_view = view(A_full, :, 1:2)
        C_buf = ComplexF64[0.0, C0[1], C0[2]]
        dC_buf = ComplexF64[0.0, 1.0 + 0.3im, -0.5 + 0.8im]
        B_buf = ComplexF64[0.0, B0[1], B0[2]]
        dB_buf = zero(B_buf)
        C_view = view(C_buf, 2:3)
        dC_view = view(dC_buf, 2:3)
        B_view = view(B_buf, 2:3)
        dB_view = view(dB_buf, 2:3)
        dC_view_init = copy(dC_view)
        res_v = Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse),
            Const(call_mul!), Const,
            Duplicated(C_view, dC_view),
            Const(A_view),
            Duplicated(B_view, dB_view),
            Active(α0), Active(β0),
        )[1]
        @test res_v[4] ≈ conj(dot(dC_view_init, A_view * B0))
        @test res_v[5] ≈ conj(dot(dC_view_init, C0))
        @test dB_view ≈ conj(α0) * (A_view' * dC_view_init)
        @test dC_view ≈ conj(β0) .* dC_view_init
    end
end
