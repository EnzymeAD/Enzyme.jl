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
        # and test the warnings issued by `@generated` functions.  Also, prepare the
        # expected warning message to test.
        testrev = Ref{Any}(test_reverse)
        testfwd = Ref{Any}(test_forward)
        warn_msg = fun === BLAS.dot ? "" : r"Using fallback BLAS replacements"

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
                @test_warn warn_msg testfwd[](fun, Tret, n, (x, Tx), inc, (y, Ty), inc; atol, rtol)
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
                @test_warn warn_msg testrev[](fun, Tret, n, (x, Tx), inc, (y, Ty), inc; atol, rtol)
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

    @testset "reverse trsv! $T" for T in (Float32, Float64)
        n = 3
        A = T.(reshape(1:(n * n), n, n)) ./ T(10) + T(3) * I
        x0 = T[0.5, -1.2, 0.7]
        dy0 = T[-0.3, 0.4, 0.9]
        tol = sqrt(eps(T)) * 10
        for uplo in ('L', 'U'), trans in ('N', 'T'), diag in ('N', 'U')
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
            w = transpose(M) \ dy0
            full_dM = -w * transpose(y)
            exp_dA = tri_mask(trans == 'N' ? full_dM : copy(transpose(full_dM)), uplo, diag)
            @test dA ≈ exp_dA atol = tol rtol = tol
            @test dx ≈ w atol = tol rtol = tol
        end
    end

    @testset "reverse trsm! $T" for T in (Float32, Float64)
        n, m = 3, 2
        A = T.(reshape(1:(n * n), n, n)) ./ T(10) + T(3) * I
        B0 = T[0.5 -0.4; -1.2 0.8; 0.7 0.2]
        dX0 = T[-0.3 0.1; 0.4 -0.6; 0.9 0.3]
        α = T(1.3)
        tol = sqrt(eps(T)) * 10
        for side in ('L', 'R'), uplo in ('L', 'U'), trans in ('N', 'T'), diag in ('N', 'U')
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
            W = side == 'L' ? (transpose(M) \ dXi) : (dXi / transpose(M))
            full_dM = side == 'L' ? (-W * transpose(X)) : (-transpose(X) * W)
            exp_dA = tri_mask(trans == 'N' ? full_dM : copy(transpose(full_dM)), uplo, diag)
            @test dA ≈ exp_dA atol = tol rtol = tol
            @test dB ≈ α * W atol = tol rtol = tol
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
