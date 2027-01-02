using Enzyme
using EnzymeTestUtils
using LinearAlgebra
using Test

@testset "BLAS rules" begin
    RTs = (Float32, Float64)
    RCs = (ComplexF32, ComplexF64)
    n = 10

    @testset for fun in (BLAS.dot, BLAS.dotu, BLAS.dotc)

        # Wrap `test_reverse` and `test_forward` in `Ref` containers to be able to capture
        # and test any warnings issued by `@generated` functions.
        testrev = Ref{Any}(test_reverse)
        testfwd = Ref{Any}(test_forward)

        @testset "forward" begin
            @testset for Tret in (
                        Const,
                        Duplicated,
                        DuplicatedNoNeed,
                        BatchDuplicated,
                        BatchDuplicatedNoNeed,
                    ),
                    Tx in (Const, Duplicated, BatchDuplicated),
                    Ty in (Const, Duplicated, BatchDuplicated),
                    T in (fun == BLAS.dot ? RTs : RCs),
                    (sz, inc) in ((10, 1), ((2, 20), -2))

                are_activities_compatible(Tret, Tx, Ty) || continue

                x = randn(T, sz)
                y = randn(T, sz)
                atol = rtol = sqrt(eps(real(T)))
                @test_nowarn testfwd[](fun, Tret, n, (x, Tx), inc, (y, Ty), inc; atol, rtol)
            end
        end

        @testset "reverse" begin
            @testset for Tret in (Const, Active),
                    Tx in (Const, Duplicated, BatchDuplicated),
                    Ty in (Const, Duplicated, BatchDuplicated),
                    T in (fun == BLAS.dot ? RTs : RCs),
                    (sz, inc) in ((10, 1), ((2, 20), -2))

                are_activities_compatible(Tret, Tx, Ty) || continue

                x = randn(T, sz)
                y = randn(T, sz)
                atol = rtol = sqrt(eps(real(T)))
                @test_nowarn testrev[](fun, Tret, n, (x, Tx), inc, (y, Ty), inc; atol, rtol)
            end
        end
    end
end

@testset "Native triangular BLAS derivatives (no fallback)" begin
    # Runs `f()` and returns its result and what it wrote to `stderr`. The fallback warning
    # is emitted while `autodiff` is compiled. Calling `f` dynamically makes that happen
    # here, and not earlier, when the enclosing testset is inferred.
    function capture_stderr(f)
        pipe = Pipe()
        ret = redirect_stderr(pipe) do
            res = Base.invokelatest(f)
            flush(stderr)
            return res
        end
        close(pipe.in)
        err = read(pipe.out, String)
        close(pipe.out)
        return ret, err
    end
    function no_blas_fallback(f)
        ret, err = capture_stderr(f)
        @test !occursin("Using fallback BLAS replacements", err)
        return ret
    end

    # `rot!` has no native rule, so its warning must be visible to the check above.
    run_rot!(x, y) = (BLAS.rot!(length(x), x, 1, y, 1, 0.6, 0.8); nothing)
    _, err = capture_stderr() do
        autodiff(Forward, run_rot!, Duplicated([1.0, 2.0], [1.0, 0.0]), Duplicated([3.0, 4.0], [0.0, 1.0]))
    end
    @test occursin("Using fallback BLAS replacements", err)

    tri_mask(A, uplo, diag) =
        uplo == 'L' ? (diag == 'U' ? tril(A, -1) : tril(A)) : (diag == 'U' ? triu(A, 1) : triu(A))
    tri_op(A, trans) = trans == 'N' ? A : trans == 'T' ? transpose(A) : adjoint(A)

    run_trmv!(uplo, trans, diag, A, x) = (BLAS.trmv!(uplo, trans, diag, A, x); nothing)
    run_trsv!(uplo, trans, diag, A, x) = (BLAS.trsv!(uplo, trans, diag, A, x); nothing)
    run_trmm!(side, uplo, trans, diag, α, A, B) = (BLAS.trmm!(side, uplo, trans, diag, α, A, B); nothing)
    run_trsm!(side, uplo, trans, diag, α, A, B) = (BLAS.trsm!(side, uplo, trans, diag, α, A, B); nothing)

    @testset "forward $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
        n, m = 3, 2
        A = T.(reshape(1:(n * n), n, n)) ./ T(10) + T(3) * I
        dA = T.(reshape((n * n):-1:1, n, n)) ./ T(7)
        if T <: Complex
            A = A .+ im .* (T(1) .* reshape(1:(n * n), n, n) ./ T(13))
            dA = dA .- im .* (T(1) .* reshape(1:(n * n), n, n) ./ T(11))
            α = T(1.3 - 0.4im)
            dα = T(-0.2 + 0.5im)
        else
            α = T(1.3)
            dα = T(-0.2)
        end
        x0 = T[0.5, -1.2, 0.7]
        dx0 = T[-0.3, 0.4, 0.9]
        B0 = T[0.5 -0.4; -1.2 0.8; 0.7 0.2]
        dB0 = T[-0.3 0.1; 0.4 -0.6; 0.9 0.3]
        tol = sqrt(eps(real(T))) * 10
        trans_list = T <: Complex ? ('N', 'C') : ('N', 'T')

        for uplo in ('L', 'U'), trans in trans_list, diag in ('N', 'U')
            x, dx = copy(x0), copy(dx0)
            no_blas_fallback() do
                autodiff(
                    Forward, run_trmv!, Const(uplo), Const(trans), Const(diag),
                    Duplicated(A, dA), Duplicated(x, dx),
                )
            end
            M = tri_op(tri_mask(A, uplo, diag) + (diag == 'U' ? I : zero(A)), trans)
            dM = tri_op(tri_mask(dA, uplo, diag), trans)
            @test dx ≈ M * dx0 + dM * x0 atol = tol rtol = tol

            x, dx = copy(x0), copy(dx0)
            no_blas_fallback() do
                autodiff(
                    Forward, run_trsv!, Const(uplo), Const(trans), Const(diag),
                    Duplicated(A, dA), Duplicated(x, dx),
                )
            end
            y = M \ x0
            @test dx ≈ M \ (dx0 - dM * y) atol = tol rtol = tol
        end

        for side in ('L', 'R'), uplo in ('L', 'U'), trans in trans_list, diag in ('N', 'U')
            Bi = side == 'L' ? B0 : copy(transpose(B0))
            dBi = side == 'L' ? dB0 : copy(transpose(dB0))
            M = tri_op(tri_mask(A, uplo, diag) + (diag == 'U' ? I : zero(A)), trans)
            dM = tri_op(tri_mask(dA, uplo, diag), trans)

            B, dB = copy(Bi), copy(dBi)
            no_blas_fallback() do
                autodiff(
                    Forward, run_trmm!, Const(side), Const(uplo), Const(trans), Const(diag),
                    Duplicated(α, dα), Duplicated(A, dA), Duplicated(B, dB),
                )
            end
            exp_mm = side == 'L' ?
                (dα * M * Bi + α * dM * Bi + α * M * dBi) :
                (dα * Bi * M + α * Bi * dM + α * dBi * M)
            @test dB ≈ exp_mm atol = tol rtol = tol

            B, dB = copy(Bi), copy(dBi)
            no_blas_fallback() do
                autodiff(
                    Forward, run_trsm!, Const(side), Const(uplo), Const(trans), Const(diag),
                    Duplicated(α, dα), Duplicated(A, dA), Duplicated(B, dB),
                )
            end
            X = side == 'L' ? (M \ (α * Bi)) : ((α * Bi) / M)
            exp_sm = side == 'L' ?
                (M \ (dα * Bi + α * dBi - dM * X)) :
                ((dα * Bi + α * dBi - X * dM) / M)
            @test dB ≈ exp_sm atol = tol rtol = tol
        end
    end

    @testset "reverse trsv! $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
        n = 3
        A = T.(reshape(1:(n * n), n, n)) ./ T(10) + T(3) * I
        if T <: Complex
            A = A .+ im .* (T(1) .* reshape(1:(n * n), n, n) ./ T(13))
            x0 = T[0.5 + 0.2im, -1.2 + 0.4im, 0.7 - 0.3im]
            dy0 = T[-0.3 + 0.1im, 0.4 - 0.5im, 0.9 + 0.2im]
        else
            x0 = T[0.5, -1.2, 0.7]
            dy0 = T[-0.3, 0.4, 0.9]
        end
        tol = sqrt(eps(real(T))) * 10
        trans_list = T <: Complex ? ('N', 'T', 'C') : ('N', 'T')
        for uplo in ('L', 'U'), trans in trans_list, diag in ('N', 'U')
            x, dx = copy(x0), copy(dy0)
            dA = zero(A)
            no_blas_fallback() do
                autodiff(
                    Reverse, run_trsv!, Const(uplo), Const(trans), Const(diag),
                    Duplicated(A, dA), Duplicated(x, dx),
                )
            end
            M = tri_op(tri_mask(A, uplo, diag) + (diag == 'U' ? I : zero(A)), trans)
            y = M \ x0
            w = adjoint(M) \ dy0
            full_dM = -w * adjoint(y)
            exp_dA = tri_mask(
                trans == 'N' ? full_dM : trans == 'T' ? copy(transpose(full_dM)) : copy(adjoint(full_dM)),
                uplo, diag,
            )
            @test dA ≈ exp_dA atol = tol rtol = tol
            @test dx ≈ w atol = tol rtol = tol
        end
    end

    @testset "reverse trsm! $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
        n, m = 3, 2
        A = T.(reshape(1:(n * n), n, n)) ./ T(10) + T(3) * I
        if T <: Complex
            A = A .+ im .* (T(1) .* reshape(1:(n * n), n, n) ./ T(13))
            B0 = T[0.5 + 0.1im -0.4 + 0.3im; -1.2 - 0.2im 0.8 + 0.5im; 0.7 - 0.4im 0.2 + 0.6im]
            dX0 = T[-0.3 + 0.2im 0.1 - 0.4im; 0.4 + 0.3im -0.6 - 0.1im; 0.9 - 0.2im 0.3 + 0.5im]
            α = T(1.3 - 0.4im)
        else
            B0 = T[0.5 -0.4; -1.2 0.8; 0.7 0.2]
            dX0 = T[-0.3 0.1; 0.4 -0.6; 0.9 0.3]
            α = T(1.3)
        end
        tol = sqrt(eps(real(T))) * 10
        trans_list = T <: Complex ? ('N', 'T', 'C') : ('N', 'T')
        for side in ('L', 'R'), uplo in ('L', 'U'), trans in trans_list, diag in ('N', 'U')
            Bi = side == 'L' ? copy(B0) : copy(transpose(B0))
            dXi = side == 'L' ? copy(dX0) : copy(transpose(dX0))
            B, dB = copy(Bi), copy(dXi)
            dA = zero(A)
            no_blas_fallback() do
                autodiff(
                    Reverse, run_trsm!, Const(side), Const(uplo), Const(trans), Const(diag),
                    Const(α), Duplicated(A, dA), Duplicated(B, dB),
                )
            end
            M = tri_op(tri_mask(A, uplo, diag) + (diag == 'U' ? I : zero(A)), trans)
            X = side == 'L' ? (M \ (α * Bi)) : ((α * Bi) / M)
            W = side == 'L' ? (adjoint(M) \ dXi) : (dXi / adjoint(M))
            full_dM = side == 'L' ? (-W * adjoint(X)) : (-adjoint(X) * W)
            exp_dA = tri_mask(
                trans == 'N' ? full_dM : trans == 'T' ? copy(transpose(full_dM)) : copy(adjoint(full_dM)),
                uplo, diag,
            )
            @test dA ≈ exp_dA atol = tol rtol = tol
            @test dB ≈ conj(α) * W atol = tol rtol = tol
        end
    end

    @testset "Native complex BLAS/LAPACK reverse (no fallback)" begin
        for T in (ComplexF32, ComplexF64)
            tol = sqrt(eps(real(T))) * 20
            n = 4
            M = T.(reshape(1:(n * n), n, n)) ./ T(10) .+ im .* T.(reshape((n * n):-1:1, n, n)) ./ T(13)
            H = M * adjoint(M) + T(n + 2) * I
            A = M + T(3) * I
            B = T.(reshape(1:(n * n), n, n)) ./ T(7) .- im .* T.(reshape((n * n):-1:1, n, n)) ./ T(11)
            C0 = T.(reshape(1:(n * n), n, n)) ./ T(9) .+ im .* T.(reshape(1:(n * n), n, n)) ./ T(15)
            x0 = T[0.5 + 0.2im, -1.2 + 0.4im, 0.7 - 0.3im, -0.4 + 0.6im]
            y0 = T[-0.3 + 0.1im, 0.4 - 0.5im, 0.9 + 0.2im, 0.6 - 0.1im]
            α = T(1.3 - 0.4im)
            β = T(0.5 + 0.3im)
            rα = real(T)(1.3)
            rβ = real(T)(0.5)

            # #2869: mul! + abs2(tr(...))
            function f_mul_tr(u, c, tmp)
                mul!(tmp, u, c)
                return abs2(tr(tmp))
            end
            du = zero(A)
            tmp = zero(A)
            dtmp = zero(A)
            no_blas_fallback() do
                autodiff(Reverse, f_mul_tr, Active, Duplicated(A, du), Const(B), Duplicated(tmp, dtmp))
            end
            # d/du |tr(u*c)|^2 = 2 * tr(u*c) * c'
            @test du ≈ 2 * tr(A * B) * adjoint(B) atol = tol rtol = tol

            # gemv!, hemv!, symv!
            for t in ('N', 'T', 'C')
                y, dy = copy(y0), copy(x0)
                dA, dx = zero(A), zero(x0)
                no_blas_fallback() do
                    autodiff(
                        Reverse,
                        (t, α, A, x, β, y) -> (BLAS.gemv!(t, α, A, x, β, y); nothing),
                        Const(t), Const(α), Duplicated(A, dA), Duplicated(x0, dx), Const(β), Duplicated(y, dy),
                    )
                end
                # Adjoint check against forward mode
                dA_f, dx_f, dy_f = copy(B), copy(y0), copy(x0)
                y_f = copy(y0)
                autodiff(
                    Forward,
                    (t, α, A, x, β, y) -> (BLAS.gemv!(t, α, A, x, β, y); nothing),
                    Const(t), Const(α), Duplicated(A, dA_f), Duplicated(x0, dx_f), Const(β), Duplicated(y_f, dy_f),
                )
                @test real(dot(x0, dy_f)) ≈ real(dot(dA, dA_f) + dot(dx, dx_f) + dot(dy, x0)) atol = tol rtol = tol
            end

            # hemm!, symm!, herk!, syrk!
            for uplo in ('L', 'U')
                C, dC = copy(C0), copy(B)
                dH, dB = zero(H), zero(B)
                no_blas_fallback() do
                    autodiff(
                        Reverse,
                        (u, α, H, B, β, C) -> (BLAS.hemm!('L', u, α, H, B, β, C); nothing),
                        Const(uplo), Const(α), Duplicated(H, dH), Duplicated(B, dB), Const(β), Duplicated(C, dC),
                    )
                end
                dH_f, dB_f, dC_f = copy(A), copy(C0), copy(B)
                dH_f = T(0.5) * (dH_f + adjoint(dH_f))
                C_f = copy(C0)
                autodiff(
                    Forward,
                    (u, α, H, B, β, C) -> (BLAS.hemm!('L', u, α, H, B, β, C); nothing),
                    Const(uplo), Const(α), Duplicated(H, dH_f), Duplicated(B, dB_f), Const(β), Duplicated(C_f, dC_f),
                )
                mask = uplo == 'L' ? tril(dH) : triu(dH)
                mask_f = uplo == 'L' ? tril(dH_f) : triu(dH_f)
                @test real(dot(B, dC_f)) ≈ real(dot(mask, mask_f) + dot(dB, dB_f) + dot(dC, B)) atol = tol rtol = tol

                # herk!
                C, dC = copy(H), copy(B)
                dA = zero(A)
                no_blas_fallback() do
                    autodiff(
                        Reverse,
                        (u, α, A, β, C) -> (BLAS.herk!(u, 'N', α, A, β, C); nothing),
                        Const(uplo), Const(rα), Duplicated(A, dA), Const(rβ), Duplicated(C, dC),
                    )
                end
                dA_f, dC_f = copy(B), copy(C0)
                C_f = copy(H)
                autodiff(
                    Forward,
                    (u, α, A, β, C) -> (BLAS.herk!(u, 'N', α, A, β, C); nothing),
                    Const(uplo), Const(rα), Duplicated(A, dA_f), Const(rβ), Duplicated(C_f, dC_f),
                )
                cmask = uplo == 'L' ? tril(B) : triu(B)
                cfmask = uplo == 'L' ? tril(dC_f) : triu(dC_f)
                crmask = uplo == 'L' ? tril(dC) : triu(dC)
                c0mask = uplo == 'L' ? tril(C0) : triu(C0)
                @test real(dot(cmask, cfmask)) ≈ real(dot(dA, dA_f) + dot(crmask, c0mask)) atol = tol rtol = tol

                # potrf! + potrs!
                H_r, dH_r = copy(H), zero(H)
                B_r, dB_r = copy(B), copy(C0)
                no_blas_fallback() do
                    autodiff(
                        Reverse,
                        (u, H, B) -> (LAPACK.potrf!(u, H); LAPACK.potrs!(u, H, B); nothing),
                        Const(uplo), Duplicated(H_r, dH_r), Duplicated(B_r, dB_r),
                    )
                end
                H_f, dH_f = copy(H), T(0.5) * (A + adjoint(A))
                B_f, dB_f = copy(B), copy(C0)
                autodiff(
                    Forward,
                    (u, H, B) -> (LAPACK.potrf!(u, H); LAPACK.potrs!(u, H, B); nothing),
                    Const(uplo), Duplicated(H_f, dH_f), Duplicated(B_f, dB_f),
                )
                hmask_r = uplo == 'L' ? tril(dH_r) : triu(dH_r)
                hmask_f = uplo == 'L' ? tril(T(0.5) * (A + adjoint(A))) : triu(T(0.5) * (A + adjoint(A)))
                @test real(dot(C0, dB_f)) ≈ real(dot(hmask_r, hmask_f) + dot(dB_r, C0)) atol = tol rtol = tol
            end

            # nrm2 & scal!
            dx = zero(x0)
            no_blas_fallback() do
                autodiff(Reverse, x -> BLAS.nrm2(length(x), x, 1), Active, Duplicated(x0, dx))
            end
            @test dx ≈ x0 ./ norm(x0) atol = tol rtol = tol

            # #1456: A * A' stays Hermitian under forward and reverse AD (and composes with cholesky)
            dS_f, S_f = no_blas_fallback() do
                autodiff(ForwardWithPrimal, X -> X * adjoint(X), Duplicated, Duplicated(A, B))
            end
            @test ishermitian(S_f)
            @test dS_f ≈ B * adjoint(A) + A * adjoint(B) atol = tol rtol = tol

            S_r = zero(A)
            dS_r = copy(C0)
            dA_r = zero(A)
            no_blas_fallback() do
                autodiff(
                    Reverse,
                    (S, X) -> (mul!(S, X, adjoint(X)); nothing),
                    Const,
                    Duplicated(S_r, dS_r),
                    Duplicated(A, dA_r),
                )
            end
            @test ishermitian(S_r)
            @test dA_r ≈ (C0 + adjoint(C0)) * A atol = tol rtol = tol
        end
    end

    @testset "Native real syr! forward and reverse (no fallback)" begin
        for T in (Float32, Float64), uplo in ('L', 'U')
            tol = sqrt(eps(T)) * 20
            x0 = T[0.5, -1.2, 0.7]
            dx_f = T[-0.3, 0.4, 0.9]
            A0 = T[1.0 0.2 0.3; 0.2 2.0 0.4; 0.3 0.4 3.0]
            B = T[0.4 -0.1 0.2; 0.3 0.5 -0.2; -0.1 0.6 0.8]
            α, dα = T(1.3), T(-0.2)

            A_r, dA_r = copy(A0), copy(B)
            dx_r = zero(x0)
            res = no_blas_fallback() do
                autodiff(
                    Reverse,
                    (u, a, x, A) -> (BLAS.syr!(u, a, x, A); nothing),
                    Const(uplo),
                    Active(α),
                    Duplicated(x0, dx_r),
                    Duplicated(A_r, dA_r),
                )
            end
            dα_r = res[1][2]

            A_f, dA_f = copy(A0), copy(B)
            no_blas_fallback() do
                autodiff(
                    Forward,
                    (u, a, x, A) -> (BLAS.syr!(u, a, x, A); nothing),
                    Const(uplo),
                    Duplicated(α, dα),
                    Duplicated(x0, dx_f),
                    Duplicated(A_f, dA_f),
                )
            end

            mask(M) = uplo == 'L' ? tril(M) : triu(M)
            @test dot(mask(B), mask(dA_f)) ≈
                dα_r * dα + dot(dx_r, dx_f) + dot(mask(dA_r), mask(B)) atol = tol rtol = tol
        end
    end

    @testset "high-level wrappers (#2618, #2813, #3905)" begin
        U = [1.4 0.3 0.0; 0.0 1.2 0.2; 0.0 0.0 1.1]
        C = [0.5 -0.2 0.4; 0.1 0.8 -0.3]
        v = [1.0, -2.0, 0.5]
        f_chol(u) = sum(Matrix(Cholesky(u, 'U', 0)))
        f_rdiv(u, c) = sum(c / UpperTriangular(u))
        f_mulv(u, x) = sum(UpperTriangular(u) * x)
        @test no_blas_fallback(() -> Enzyme.gradient(Forward, f_chol, U)[1]) ≈
            Enzyme.gradient(Reverse, f_chol, U)[1]
        @test no_blas_fallback(() -> Enzyme.gradient(Forward, Const(f_rdiv), U, Const(C))[1]) ≈
            no_blas_fallback(() -> Enzyme.gradient(Reverse, Const(f_rdiv), U, Const(C))[1])
        @test no_blas_fallback(() -> Enzyme.gradient(Forward, Const(f_mulv), U, Const(v))[1]) ≈
            Enzyme.gradient(Reverse, Const(f_mulv), U, Const(v))[1]
    end
end
