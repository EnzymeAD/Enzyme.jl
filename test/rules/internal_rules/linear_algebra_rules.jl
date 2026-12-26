using Enzyme
using EnzymeTestUtils
using FiniteDifferences
using LinearAlgebra
using SparseArrays
using Test

@testset "Linear Solve" begin
    A = Float64[2 3; 5 7]
    dA = zero(A)
    b = Float64[11, 13]
    db = zero(b)

    forward, pullback = Enzyme.autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(\)}, Duplicated, Duplicated{typeof(A)}, Duplicated{typeof(b)})

    tape, primal, shadow = forward(Const(\), Duplicated(A, dA), Duplicated(b, db))

    dy = Float64[17, 19]
    copyto!(shadow, dy)

    pullback(Const(\), Duplicated(A, dA), Duplicated(b, db), tape)

    z = transpose(A) \ dy

    y = A \ b
    @test dA ≈ (-z * transpose(y))
    @test db ≈ z

    db = zero(b)

    forward, pullback = Enzyme.autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(\)}, Duplicated, Const{typeof(A)}, Duplicated{typeof(b)})

    tape, primal, shadow = forward(Const(\), Const(A), Duplicated(b, db))

    dy = Float64[17, 19]
    copyto!(shadow, dy)

    pullback(Const(\), Const(A), Duplicated(b, db), tape)

    z = transpose(A) \ dy

    y = A \ b
    @test db ≈ z

    dA = zero(A)

    forward, pullback = Enzyme.autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(\)}, Duplicated, Duplicated{typeof(A)}, Const{typeof(b)})

    tape, primal, shadow = forward(Const(\), Duplicated(A, dA), Const(b))

    dy = Float64[17, 19]
    copyto!(shadow, dy)

    pullback(Const(\), Duplicated(A, dA), Const(b), tape)

    z = transpose(A) \ dy

    y = A \ b
    @test dA ≈ (-z * transpose(y))

    # Ensure multi dim doesn't crash
    function test2!(A)
        A .= A \ [1.0 0;0.0 1.0]
        return nothing
    end

    A = rand(2, 2)
    dA = [1.0 0.0; 0.0 0.0]

    Enzyme.autodiff(
        Enzyme.Reverse,
        test2!,
        Enzyme.Duplicated(A, dA),
    )
end

function overwriting_solve(A, b, c)
    y = A \ b
    fill!(A, 0)
    fill!(b, 0)
    return dot(c, y)
end

# The pullback for a non-square A was that for a square one (#4163)
@testset "Reverse least-squares solve" begin
    At = [1.0 2.0; 3.0 4.0; 5.0 7.0]
    bt = [1.0, 0.0, 2.0]
    Aw = collect(At')
    bw = [1.0, 2.0]
    @testset "size(A) = $(size(A)), size(b) = $(size(b))" for (A, b) in (
            (At, bt), (At, [bt reverse(bt)]), (At[:, 1:1], bt),
            (Aw, bw), (Aw, [bw reverse(bw)]), (Aw[1:1, :], [2.0]),
        )
        test_reverse(\, Duplicated, (A, Duplicated), (b, Duplicated))
    end
    test_reverse(\, Duplicated, (At, Duplicated), (bt, Const))
    test_reverse(\, Duplicated, (Aw, Const), (bw, Duplicated))
    test_reverse(\, BatchDuplicated, (At, BatchDuplicated), (bt, BatchDuplicated))

    @testset "complex, size(A) = $(size(A)), size(b) = $(size(b))" for (A, b) in (
            (At, bt), (At, [bt reverse(bt)]), (Aw, bw), (Aw, [bw reverse(bw)]),
        )
        test_reverse(\, Duplicated, (A + im * A .^ 2, Duplicated), (b .- im, Duplicated))
    end

    @testset "overwritten, size(A) = $(size(A))" for (A, b, c) in ((At, bt, bw), (Aw, bw, bt))
        dA, db = zero(A), zero(b)
        autodiff(Reverse, overwriting_solve, Active, Duplicated(copy(A), dA), Duplicated(copy(b), db), Const(c))
        fA, fb = FiniteDifferences.grad(central_fdm(5, 1), (A, b) -> overwriting_solve(copy(A), copy(b), c), A, b)
        @test dA ≈ fA
        @test db ≈ fb
    end

    # The derivative for a rank-deficient A is that for perturbations that keep the rank
    u, v = [1.0, 2.0, 4.0], [1.0, 3.0]
    @testset "rank-deficient, size(A) = $(size(A))" for (A, b, c) in ((u * v', bt, bw), (v * u', bw, bt))
        dA, db = zero(A), zero(b)
        autodiff(Reverse, overwriting_solve, Active, Duplicated(copy(A), dA), Duplicated(copy(b), db), Const(c))
        @test db ≈ pinv(A)' * c
        # A -> (1 + t) A
        @test dot(dA, A) ≈ -dot(c, A \ b)
    end
end

function tr_solv(A, B, uplo, trans, diag, idx)
    B = copy(B)
    LAPACK.trtrs!(uplo, trans, diag, A, B)
    return @inbounds B[idx]
end

@testset "Reverse triangular solve" begin
    A = [0.7550523937508613 0.7979976952197996 0.29318222271218364; 0.4416768066117529 0.4335305304334933 0.8895389673238051; 0.07752980210005678 0.05978245503334367 0.4504482683752542]
    B = [0.10527381151977078 0.5450388247476627 0.3179106723232359 0.43919576779182357 0.20974326586875847; 0.7551160501548224 0.049772782182839426 0.09284926395551141 0.07862188927391855 0.17346407477062986; 0.6258040138863172 0.5928022963567454 0.24251650865340169 0.6626410383247967 0.32752198021506784]
    for idx in 1:15
        for uplo in ('L', 'U')
            for diag in ('N', 'U')
                for trans in ('N', 'T')
                    dA = zero(A)
                    dB = zero(B)
                    Enzyme.autodiff(Reverse, tr_solv, Duplicated(A, dA), Duplicated(B, dB), Const(uplo), Const(trans), Const(diag), Const(idx))
                    fA = FiniteDifferences.grad(central_fdm(5, 1), A -> tr_solv(A, B, uplo, trans, diag, idx), A)[1]
                    fB = FiniteDifferences.grad(central_fdm(5, 1), B -> tr_solv(A, B, uplo, trans, diag, idx), B)[1]

                    if max(abs.(dA)...) >= 1.0e-10 || max(abs.(fA)...) >= 1.0e-10
                        @test dA ≈ fA
                    end
                    if max(abs.(dB)...) >= 1.0e-10 || max(abs.(fB)...) >= 1.0e-10
                        @test dB ≈ fB
                    end
                end
            end
        end
    end
end

function chol_lower0(x)
    c = copy(x)
    C, info = LinearAlgebra.LAPACK.potrf!('L', c)
    return c[2, 1]
end

function chol_upper0(x)
    c = copy(x)
    C, info = LinearAlgebra.LAPACK.potrf!('U', c)
    return c[1, 2]
end

@testset "Cholesky PotRF" begin
    x = reshape([1.0, -0.10541615131279458, 0.6219810761363638, 0.293343219811946, -0.10541615131279458, 1.0, -0.05258941747718969, 0.34629296878264443, 0.6219810761363638, -0.05258941747718969, 1.0, 0.4692436399208845, 0.293343219811946, 0.34629296878264443, 0.4692436399208845, 1.0], 4, 4)
    dL = zero(x)
    dL[2, 1] = 1.0

    @test Enzyme.gradient(Reverse, chol_lower0, x)[1] ≈ [0.05270807565639164 0.0 0.0 0.0; 1.0000000000000024 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0]

    @test Enzyme.gradient(Forward, chol_lower0, x)[1] ≈ [0.05270807565639164 0.0 0.0 0.0; 1.0000000000000024 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0]

    @test FiniteDifferences.grad(central_fdm(5, 1), chol_lower0, x)[1] ≈ [0.05270807565639164 0.0 0.0 0.0; 1.0000000000000024 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0]

    @test Enzyme.gradient(Forward, chol_upper0, x)[1] ≈ [0.05270807565639728 0.9999999999999999 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0]
    @test Enzyme.gradient(Reverse, chol_upper0, x)[1] ≈ [0.05270807565639728 0.9999999999999999 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0]
    @test FiniteDifferences.grad(central_fdm(5, 1), chol_upper0, x)[1] ≈ [0.05270807565639728 0.9999999999999999 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0]
end


function tchol_lower(x, row, col)
    c = copy(x)
    C, info = LinearAlgebra.LAPACK.potrf!('L', c)
    return c[row, col]
end
function tchol_upper(x, row, col)
    c = copy(x)
    C, info = LinearAlgebra.LAPACK.potrf!('U', c)
    return c[row, col]
end

@testset "Cholesky PotRF 3x3" begin

    x = [1.0 0.13147601759884564 0.5282944836504488; 0.13147601759884564 1.0 0.18506733179093515; 0.5282944836504488 0.18506733179093515 1.0]
    for i in 1:size(x, 1)
        for j in 1:size(x, 2)
            reverse_grad = Enzyme.gradient(Reverse, x -> tchol_lower(x, i, j), x)[1]
            forward_grad = Enzyme.gradient(Forward, x -> tchol_lower(x, i, j), x)[1]
            finite_diff = FiniteDifferences.grad(central_fdm(5, 1), x -> tchol_lower(x, i, j), x)[1]
            @test reverse_grad ≈ finite_diff
            @test forward_grad ≈ finite_diff

            reverse_grad = Enzyme.gradient(Reverse, x -> tchol_upper(x, i, j), x)[1]
            forward_grad = Enzyme.gradient(Forward, x -> tchol_upper(x, i, j), x)[1]
            finite_diff = FiniteDifferences.grad(central_fdm(5, 1), x -> tchol_upper(x, i, j), x)[1]
            @test reverse_grad ≈ finite_diff
            @test forward_grad ≈ finite_diff
        end
    end
end

function tcholsolv_lower(A, B, i)
    c = copy(B)
    C, info = LinearAlgebra.LAPACK.potrs!('L', A, c)
    return c[i]
end
function tcholsolv_upper(A, B, i)
    c = copy(B)
    C, info = LinearAlgebra.LAPACK.potrs!('U', A, c)
    return c[i]
end


@testset "Cholesky PotRS 3x5" begin

    x = [1.0 0.13147601759884564 0.5282944836504488; 0.13147601759884564 1.0 0.18506733179093515; 0.5282944836504488 0.18506733179093515 1.0]
    for i in 1:15
        B = [3.1 2.7 5.9 2.4 1.6; 7.9 8.2 1.3 9.4 5.5; 4.7 2.9 9.8 7.1 4.3]
        reverse_grad = Enzyme.gradient(Reverse, Const(B -> tcholsolv_lower(x, B, i)), B)[1]
        # forward_grad  = Enzyme.gradient(Forward, B -> tcholsolv_lower(x, B, i), B)[1]
        finite_diff = FiniteDifferences.grad(central_fdm(5, 1), B -> tcholsolv_lower(x, B, i), B)[1]
        @test reverse_grad ≈ finite_diff
        # @test forward_grad  ≈ finite_diff

        reverse_grad = Enzyme.gradient(Reverse, Const(B -> tcholsolv_upper(x, B, i)), B)[1]
        # forward_grad  = Enzyme.gradient(Forward, B -> tcholsolv_upper(x, B, i), B))[1]
        finite_diff = FiniteDifferences.grad(central_fdm(5, 1), B -> tcholsolv_upper(x, B, i), B)[1]
        @test reverse_grad ≈ finite_diff
        # @test forward_grad  ≈ finite_diff

        reverse_grad = Enzyme.gradient(Reverse, Const(x -> tcholsolv_lower(x, B, i)), x)[1]
        #forward_grad  = Enzyme.gradient(Forward, x -> tcholsolv_lower(x, B, i), x)[1]
        finite_diff = FiniteDifferences.grad(central_fdm(5, 1), x -> tcholsolv_lower(x, B, i), x)[1]
        @test reverse_grad ≈ finite_diff
        #@test forward_grad  ≈ finite_diff
        #
        reverse_grad = Enzyme.gradient(Reverse, Const(x -> tcholsolv_upper(x, B, i)), x)[1]
        #forward_grad  = Enzyme.gradient(Forward, x -> tcholsolv_upper(x, B, i), x)[1]
        finite_diff = FiniteDifferences.grad(central_fdm(5, 1), x -> tcholsolv_upper(x, B, i), x)[1]
        @test reverse_grad ≈ finite_diff
        #@test forward_grad  ≈ finite_diff
    end
end

function two_blas(a, b)
    a = copy(a)
    @inline LinearAlgebra.LAPACK.potrf!('L', a)
    @inline LinearAlgebra.LAPACK.potrf!('L', b)
    return a[1, 1] + b[1, 1]
end

@testset "Forward Mode runtime activity" begin

    # The inputs have to be positive definite: the potrf rule leaves the shadow
    # untouched when the factorization fails (`info != 0`).
    a = [2.7 3.5; 3.5 9.2]
    da = [7.2 5.3; 4.7 2.9]

    b = [3.1 5.6; 5.6 19]
    db = [1.3 6.5; 0.13 0.19]

    res = Enzyme.autodiff(Forward, two_blas, Duplicated(a, da), Duplicated(b, db))[1]
    @test res ≈ 2.5600654222812564

    a = [2.7 3.5; 3.5 9.2]
    da = [7.2 5.3; 4.7 2.9]

    b = [3.1 5.6; 5.6 19]
    db = [1.3 6.5; 0.13 0.19]

    res = Enzyme.autodiff(set_runtime_activity(Forward), two_blas, Duplicated(a, da), Duplicated(b, db))[1]
    @test res ≈ 2.5600654222812564

    a = [2.7 3.5; 3.5 9.2]
    da = [7.2 5.3; 4.7 2.9]

    b = [3.1 5.6; 5.6 19]

    # Runtime activity: a shadow aliasing the primal marks `b` as constant, so only
    # `a` contributes and `b` is left holding the primal factor.
    res = Enzyme.autodiff(set_runtime_activity(Forward), two_blas, Duplicated(a, da), Duplicated(b, b))[1]
    @test res ≈ 7.2 / (2 * sqrt(2.7))
    @test LowerTriangular(b) ≈ cholesky([3.1 5.6; 5.6 19]).L

end

@testset "Cholesky" begin
    function symmetric_definite(n::Int = 10)
        α = one(Float64)
        A = spdiagm(-1 => α * ones(n - 1), 0 => 4 * ones(n), 1 => conj(α) * ones(n - 1))
        b = A * Float64[1:n;]
        return A, b
    end

    function divdriver_NC(x, fact, b)
        res = fact \ b
        x .= res
        return nothing
    end

    function ldivdriver_NC(x, fact, b)
        ldiv!(fact, b)
        x .= b
        return nothing
    end

    function divdriver(x, A, b)
        fact = cholesky(A)
        divdriver_NC(x, fact, b)
    end

    function divdriver_herm(x, A, b)
        fact = cholesky(Hermitian(A))
        divdriver_NC(x, fact, b)
    end

    function divdriver_sym(x, A, b)
        fact = cholesky(Symmetric(A))
        divdriver_NC(x, fact, b)
    end

    function ldivdriver(x, A, b)
        fact = cholesky(A)
        ldivdriver_NC(x, fact, b)
    end

    function ldivdriver_herm(x, A, b)
        fact = cholesky(Hermitian(A))
        ldivdriver_NC(x, fact, b)
    end

    function ldivdriver_sym(x, A, b)
        fact = cholesky(Symmetric(A))
        ldivdriver_NC(x, fact, b)
    end

    # Test forward
    function fwdJdxdb(driver, A, b)
        adJ = zeros(size(A))
        dA = Duplicated(A, zeros(size(A)))
        db = Duplicated(b, zeros(length(b)))
        dx = Duplicated(zeros(length(b)), zeros(length(b)))
        for i in 1:length(b)
            copyto!(dA.val, A)
            copyto!(db.val, b)
            fill!(dA.dval, 0.0)
            fill!(db.dval, 0.0)
            fill!(dx.dval, 0.0)
            db.dval[i] = 1.0
            Enzyme.autodiff(
                Forward,
                driver,
                dx,
                dA,
                db
            )
            adJ[i, :] = dx.dval
        end
        return adJ
    end

    function const_fwdJdxdb(driver, A, b)
        adJ = zeros(length(b), length(b))
        db = Duplicated(b, zeros(length(b)))
        dx = Duplicated(zeros(length(b)), zeros(length(b)))
        for i in 1:length(b)
            copyto!(db.val, b)
            fill!(db.dval, 0.0)
            fill!(dx.dval, 0.0)
            db.dval[i] = 1.0
            Enzyme.autodiff(
                Forward,
                driver,
                dx,
                Const(A),
                db
            )
            adJ[i, :] = dx.dval
        end
        return adJ
    end

    function batchedfwdJdxdb(driver, A, b)
        n = length(b)
        function seed(i)
            x = zeros(n)
            x[i] = 1.0
            return x
        end
        adJ = zeros(size(A))
        dA = BatchDuplicated(A, ntuple(i -> zeros(size(A)), n))
        db = BatchDuplicated(b, ntuple(i -> seed(i), n))
        dx = BatchDuplicated(zeros(length(b)), ntuple(i -> zeros(length(b)), n))
        Enzyme.autodiff(
            Forward,
            driver,
            dx,
            dA,
            db
        )
        for i in 1:n
            adJ[i, :] = dx.dval[i]
        end
        return adJ
    end

    # Test reverse
    function revJdxdb(driver, A, b)
        adJ = zeros(size(A))
        dA = Duplicated(A, zeros(size(A)))
        db = Duplicated(b, zeros(length(b)))
        dx = Duplicated(zeros(length(b)), zeros(length(b)))
        for i in 1:length(b)
            copyto!(dA.val, A)
            copyto!(db.val, b)
            fill!(dA.dval, 0.0)
            fill!(db.dval, 0.0)
            fill!(dx.dval, 0.0)
            dx.dval[i] = 1.0
            Enzyme.autodiff(
                Reverse,
                driver,
                dx,
                dA,
                db
            )
            adJ[i, :] = db.dval
        end
        return adJ
    end

    function const_revJdxdb(driver, A, b)
        adJ = zeros(length(b), length(b))
        db = Duplicated(b, zeros(length(b)))
        dx = Duplicated(zeros(length(b)), zeros(length(b)))
        for i in 1:length(b)
            copyto!(db.val, b)
            fill!(db.dval, 0.0)
            fill!(dx.dval, 0.0)
            dx.dval[i] = 1.0
            Enzyme.autodiff(
                Reverse,
                driver,
                dx,
                Const(A),
                db
            )
            adJ[i, :] = db.dval
        end
        return adJ
    end

    function batchedrevJdxdb(driver, A, b)
        n = length(b)
        function seed(i)
            x = zeros(n)
            x[i] = 1.0
            return x
        end
        adJ = zeros(size(A))
        dA = BatchDuplicated(A, ntuple(i -> zeros(size(A)), n))
        db = BatchDuplicated(b, ntuple(i -> zeros(length(b)), n))
        dx = BatchDuplicated(zeros(length(b)), ntuple(i -> seed(i), n))
        Enzyme.autodiff(
            Reverse,
            driver,
            dx,
            dA,
            db
        )
        for i in 1:n
            adJ[i, :] .= db.dval[i]
        end
        return adJ
    end

    function Jdxdb(driver, A, b)
        x = A \ b
        dA = zeros(size(A))
        db = zeros(length(b))
        J = zeros(length(b), length(b))
        for i in 1:length(b)
            db[i] = 1.0
            dx = A \ db
            db[i] = 0.0
            J[i, :] = dx
        end
        return J
    end

    function JdxdA(driver, A, b)
        db = zeros(length(b))
        J = zeros(length(b), length(b))
        for i in 1:length(b)
            db[i] = 1.0
            dx = A \ db
            db[i] = 0.0
            J[i, :] = dx
        end
        return J
    end

    @testset "Testing $op" for (op, driver, driver_NC) in (
            (:\, divdriver, divdriver_NC),
            (:\, divdriver_herm, divdriver_NC),
            (:\, divdriver_sym, divdriver_NC),
            (:ldiv!, ldivdriver, ldivdriver_NC),
            (:ldiv!, ldivdriver_herm, ldivdriver_NC),
            (:ldiv!, ldivdriver_sym, ldivdriver_NC),
        )
        A, b = symmetric_definite(10)
        n = length(b)
        A = Matrix(A)
        x = zeros(n)
        x = driver(x, A, b)
        fdm = forward_fdm(2, 1)

        function b_one(b)
            _x = zeros(length(b))
            driver(_x, A, b)
            return _x
        end

        fdJ = op == :\ ? FiniteDifferences.jacobian(fdm, b_one, copy(b))[1] : nothing
        fwdJ = fwdJdxdb(driver, A, b)
        revJ = revJdxdb(driver, A, b)
        batchedrevJ = batchedrevJdxdb(driver, A, b)
        batchedfwdJ = batchedfwdJdxdb(driver, A, b)
        J = Jdxdb(driver, A, b)

        if op == :\
            @test isapprox(fwdJ, fdJ)
        end

        @test isapprox(fwdJ, revJ)
        @test isapprox(fwdJ, batchedrevJ)
        @test isapprox(fwdJ, batchedfwdJ)

        fwdJ = const_fwdJdxdb(driver_NC, cholesky(A), b)
        revJ = const_revJdxdb(driver_NC, cholesky(A), b)
        if op == :\
            @test isapprox(fwdJ, fdJ)
        end
        @test isapprox(fwdJ, revJ)

        function h(A, b)
            A = copy(A)
            LinearAlgebra.LAPACK.potrf!('U', A)
            b2 = copy(b)
            LinearAlgebra.LAPACK.potrs!('U', A, b2)
            @inbounds b2[1]
        end

        A = [1.3 0.5; 0.5 1.5]
        b = [1.0, 2.0]
        dA = zero(A)
        Enzyme.autodiff(Reverse, h, Active, Duplicated(A, dA), Const(b))
        # dA_fwd  = Enzyme.gradient(Forward, A->h(A, b), A)[1]
        dA_fd = FiniteDifferences.grad(central_fdm(5, 1), A -> h(A, b), A)[1]

        @test isapprox(dA, dA_fd)
    end
end

function chol_upper(x)
    x = reshape(x, 4, 4)
    x = parent(cholesky(Hermitian(x)).U)
    x = convert(typeof(x), UpperTriangular(x))
    return x[1, 2]
end

@testset "Cholesky upper triangular v1" begin
    x = [1.0, -0.10541615131279458, 0.6219810761363638, 0.293343219811946, -0.10541615131279458, 1.0, -0.05258941747718969, 0.34629296878264443, 0.6219810761363638, -0.05258941747718969, 1.0, 0.4692436399208845, 0.293343219811946, 0.34629296878264443, 0.4692436399208845, 1.0]

    @test Enzyme.gradient(Forward, chol_upper, x)[1] ≈ [0.05270807565639728, 0.0, 0.0, 0.0, 0.9999999999999999, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    @test Enzyme.gradient(Reverse, chol_upper, x)[1] ≈ [0.05270807565639728, 0.0, 0.0, 0.0, 0.9999999999999999, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
end

@testset "Linear solve for triangular matrices" begin
    @testset for T in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular),
            TE in (Float64, ComplexF64), sizeB in ((3,), (3, 3))
        n = sizeB[1]
        M = rand(TE, n, n)
        B = rand(TE, sizeB...)
        Y = zeros(TE, sizeB...)
        A = T(M)
        @testset "test through constructor" begin
            _A = T(A)
            f!(Y, A, B, ::T) where {T} = ldiv!(Y, T(A), B)
            for TY in (Const, Duplicated, BatchDuplicated),
                    TM in (Const, Duplicated, BatchDuplicated),
                    TB in (Const, Duplicated, BatchDuplicated)
                are_activities_compatible(Const, TY, TM, TB) || continue
                test_reverse(f!, TY, (Y, TY), (M, TM), (B, TB), (_A, Const); atol = 1.0e-5, rtol = 1.0e-5)
            end
        end
        @testset "test through `Adjoint` wrapper (regression test for #1306)" begin
            # Test that we get the same derivative for `M` as for the adjoint of its
            # (materialized) transpose. It's the same matrix, but represented differently
            function f!(Y, A, B)
                ldiv!(Y, A, B)
                return nothing
            end
            A1 = T(M)
            A2 = T(conj(permutedims(M))')
            dA1 = make_zero(A1)
            dA2 = make_zero(A2)
            dB1 = make_zero(B)
            dB2 = make_zero(B)
            dY1 = rand(TE, sizeB...)
            dY2 = copy(dY1)
            autodiff(Reverse, f!, Duplicated(Y, dY1), Duplicated(A1, dA1), Duplicated(B, dB1))
            autodiff(Reverse, f!, Duplicated(Y, dY2), Duplicated(A2, dA2), Duplicated(B, dB2))
            @test dA1.data ≈ dA2.data
            @test dB1 ≈ dB2
        end
    end
end

@testset "(matrix) det/logdet" begin
    @testset "forward" begin
        @testset for RT in (Const, DuplicatedNoNeed, Duplicated),
                Tx in (Const, Duplicated)
            xr = [4.0 3.0; 2.0 1.0]
            test_forward(LinearAlgebra.det, RT, (xr, Tx))

            xc = ComplexF64[4.0 + 0.0im 3.0; 2.0 - 0.0im 1.0]
            test_forward(LinearAlgebra.det, RT, (xc, Tx))
            xc = ComplexF64[4.0 + 0.0im 0.0; 0.0 - 0.0im 1.0]
            test_forward(LinearAlgebra.logdet, RT, (xc, Tx))
        end
    end
    @testset "reverse" begin
        @testset for RT in (Const, Active), Tx in (Const, Duplicated)
            x = [4.0 3.0; 2.0 1.0]
            test_reverse(LinearAlgebra.det, RT, (x, Tx))

            x = ComplexF64[4.0 + 0.0im 3.0; 2.0 - 0.0im 1.0]
            test_reverse(LinearAlgebra.det, RT, (x, Tx))
            x = [4.0 0.0; 0.0 1.0]
            test_reverse(LinearAlgebra.logdet, RT, (x, Tx))
        end
    end
end

@testset "Triangular solves in derivatives" begin
    for T in (Float64, ComplexF64), n in (1, 3), m in (0, 1, 4)
        M = randn(T, n, n) + 3n * I
        B = m == 0 ? randn(T, n) : randn(T, n, m)
        for W in (LowerTriangular, UpperTriangular, UnitLowerTriangular, UnitUpperTriangular),
                A in (W(M), W(transpose(M)), W(adjoint(M)), Transpose(W(M)), Adjoint(W(M)))
            @test Enzyme._trisolve(A, B) ≈ A \ B
            X = copy(B)
            @test Enzyme._trisolve!(A, X) === X
            @test X ≈ A \ B
        end
    end

    # What BLAS cannot solve with directly falls back to `\`
    M = randn(4, 4) + 12I
    B = randn(4, 2)
    A = LowerTriangular(sparse(M))
    @test Enzyme._trisolve(A, B) ≈ A \ B
    A = LowerTriangular(M)
    Bv = view(randn(8, 2), 1:2:8, :)
    @test Enzyme._trisolve(A, Bv) ≈ A \ Bv
    @test Enzyme._trisolve(LowerTriangular(Float32.(M)), B) ≈ LowerTriangular(Float32.(M)) \ B
    @test Enzyme._trisolve(Diagonal(diag(M)), B) ≈ Diagonal(diag(M)) \ B
end

@testset "Triangular products in derivatives" begin
    # n = 12 is large enough to use BLAS rather than the generic multiplication
    for T in (Float64, ComplexF64), n in (1, 3, 12), m in (0, 4)
        M = randn(T, n, n) + 3n * I
        B = m == 0 ? randn(T, n) : randn(T, n, m)
        dB = m == 0 ? randn(T, n) : randn(T, n, m)
        for W in (LowerTriangular, UpperTriangular, UnitLowerTriangular, UnitUpperTriangular),
                A in (W(M), W(transpose(M)), W(adjoint(M)), Transpose(W(M)), Adjoint(W(M)))
            X = copy(dB)
            @test Enzyme._trimul_sub!(X, A, B, similar(B)) === X
            @test X ≈ dB - A * B
        end
    end
    # What BLAS cannot multiply with directly falls back to `mul!`
    M = randn(4, 4) + 12I
    B = randn(4, 2)
    dB = randn(4, 2)
    A = LowerTriangular(sparse(M))
    @test Enzyme._trimul_sub!(copy(dB), A, B, similar(B)) ≈ dB - A * B
end

@testset "Cholesky factors in derivatives" begin
    for T in (Float64, ComplexF64), uplo in (:U, :L), m in (0, 4)
        A0 = randn(T, 3, 3)
        C = cholesky(Hermitian(A0' * A0 + 3I, uplo))
        D = Cholesky(randn(T, 3, 3), C.uplo, 0)
        B = m == 0 ? randn(T, 3) : randn(T, 3, m)
        dB = m == 0 ? randn(T, 3) : randn(T, 3, m)
        for F in (:L, :U)
            @test Enzyme._chol_trisolve!(C, Val(F), copy(B)) ≈ getproperty(C, F) \ B
            @test Enzyme._chol_trimul_sub!(copy(dB), D, Val(F), B, similar(B)) ≈ dB - getproperty(D, F) * B
        end
    end
end

@testset "Cholesky ldiv! forward with a matrix right-hand side" begin
    function solve_sum(A, B, uplo)
        C = cholesky(Symmetric(A, uplo))
        X = copy(B)
        ldiv!(C, X)
        return sum(abs2, X)
    end
    for uplo in (:U, :L), m in (0, 4)
        n = 3
        A0 = randn(n, n)
        A = A0' * A0 + n * I
        B = m == 0 ? randn(n) : randn(n, m)
        dA = randn(n, n)
        dA = dA + dA'
        dB = m == 0 ? randn(n) : randn(n, m)
        fd = central_fdm(5, 1)(t -> solve_sum(A + t * dA, B + t * dB, uplo), 0.0)
        @test autodiff(Forward, solve_sum, Duplicated(A, copy(dA)), Duplicated(B, copy(dB)), Const(uplo))[1] ≈ fd
        res = autodiff(
            Forward, solve_sum, BatchDuplicated(A, (copy(dA), 2 .* dA)), BatchDuplicated(B, (copy(dB), 2 .* dB)), Const(uplo)
        )[1]
        @test res[1] ≈ fd
        @test res[2] ≈ 2fd
    end
end

@testset "Cholesky ldiv! forward with NoNeed return" begin
    for uplo in (:U, :L), m in (0, 3)
        n = 3
        A0 = [1.4 0.2 -0.1; 0.3 1.2 0.4; -0.2 0.1 1.5]
        C = cholesky(Symmetric(A0' * A0 + n * I, uplo))
        dC1 = Cholesky([0.1 -0.2 0.3; 0.4 0.2 -0.1; -0.3 0.5 0.2], C.uplo, 0)
        dC2 = Cholesky(2 .* dC1.factors, C.uplo, 0)
        B = m == 0 ? [0.5, -1.0, 0.3] : [0.5 -0.2 0.1; -1.0 0.4 0.7; 0.3 0.8 -0.5]
        dB1 = m == 0 ? [-0.2, 0.4, 0.1] : [-0.2 0.3 -0.4; 0.4 -0.1 0.2; 0.1 0.5 -0.3]
        dB2 = 2 .* dB1

        # Const factorization
        Xref, dXref = copy(B), copy(dB1)
        autodiff(Forward, ldiv!, Duplicated, Const(C), Duplicated(Xref, dXref))
        X, dX = copy(B), copy(dB1)
        ret = autodiff(Forward, ldiv!, Const(C), Duplicated(X, dX))
        @test ret[1] === dX
        @test X ≈ Xref
        @test dX ≈ dXref

        # Active factorization, width 1 (omitting return activity selects DuplicatedNoNeed)
        Xref, dXref = copy(B), copy(dB1)
        autodiff(Forward, ldiv!, Duplicated, Duplicated(C, dC1), Duplicated(Xref, dXref))
        X, dX = copy(B), copy(dB1)
        ret = autodiff(Forward, ldiv!, Duplicated(C, dC1), Duplicated(X, dX))
        @test ret[1] === dX
        @test X ≈ Xref
        @test dX ≈ dXref

        # Active factorization, batch width 2 (omitting return activity selects BatchDuplicatedNoNeed)
        Xref, dXref1, dXref2 = copy(B), copy(dB1), copy(dB2)
        autodiff(Forward, ldiv!, BatchDuplicated, BatchDuplicated(C, (dC1, dC2)), BatchDuplicated(Xref, (dXref1, dXref2)))
        X, dX1, dX2 = copy(B), copy(dB1), copy(dB2)
        ret = autodiff(Forward, ldiv!, BatchDuplicated(C, (dC1, dC2)), BatchDuplicated(X, (dX1, dX2)))
        @test Tuple(ret[1]) === (dX1, dX2)
        @test X ≈ Xref
        @test dX1 ≈ dXref1
        @test dX2 ≈ dXref2
    end
end

@testset "Cholesky ldiv! forward runtime activity and shadow uplo" begin
    for uplo in (:U, :L), m in (0, 2)
        A0 = Float64[2.2 -0.3 0.1; 0.4 1.8 -0.2; -0.1 0.5 2.5]
        A = A0' * A0 + 2I
        C = cholesky(Symmetric(A, uplo))
        dF = Float64[0.2 -0.1 0.3; 0.4 -0.2 0.1; -0.3 0.2 0.5]
        B0 = m == 0 ? Float64[1.0, -0.5, 0.25] : Float64[1.0 0.2; -0.5 0.8; 0.25 -0.4]
        dB0 = m == 0 ? Float64[-0.2, 0.3, 0.1] : Float64[-0.2 0.4; 0.3 -0.1; 0.1 0.5]

        # Mismatched shadow `uplo` metadata must still read the primal's triangle.
        other_uplo = C.uplo == 'U' ? 'L' : 'U'
        B_ref, dB_ref = copy(B0), copy(dB0)
        autodiff(ForwardWithPrimal, Const(ldiv!), Duplicated, Duplicated(C, Cholesky(copy(dF), C.uplo, 0)), Duplicated(B_ref, dB_ref))
        B_mis, dB_mis = copy(B0), copy(dB0)
        autodiff(
            ForwardWithPrimal,
            Const(ldiv!),
            Duplicated,
            Duplicated(C, Cholesky(copy(dF), other_uplo, 0)),
            Duplicated(B_mis, dB_mis),
        )
        @test B_mis ≈ B_ref
        @test dB_mis ≈ dB_ref

        # Runtime activity: aliased factor shadow behaves like Const(C).
        B_ca, dB_ca = copy(B0), copy(dB0)
        autodiff(ForwardWithPrimal, Const(ldiv!), Duplicated, Const(C), Duplicated(B_ca, dB_ca))
        B_ra, dB_ra = copy(B0), copy(dB0)
        autodiff(set_runtime_activity(ForwardWithPrimal), Const(ldiv!), Duplicated, Duplicated(C, C), Duplicated(B_ra, dB_ra))
        @test B_ra ≈ B_ca
        @test dB_ra ≈ dB_ca

        # Runtime activity: aliased RHS shadow leaves RHS equal to primal solution.
        B_rb = copy(B0)
        autodiff(
            set_runtime_activity(ForwardWithPrimal),
            Const(ldiv!),
            Duplicated,
            Duplicated(C, Cholesky(copy(dF), C.uplo, 0)),
            Duplicated(B_rb, B_rb),
        )
        @test B_rb ≈ B_ca
    end
end

# `T` is a static parameter so that `T(M)` is a static call. A closure capturing
# `T` from a loop is type unstable on Julia 1.10 and 1.11, and the dynamic call
# to the constructor then needs runtime activity in forward mode.
function make_f_ow(::Type{T}, W) where {T}
    return function f_ow(M, B)
        Y = fill(ComplexF64(7.0, -3.0), size(B))
        ldiv!(Y, T(M), B)
        s = sum(real, W .* Y)
        # Overwrite both Y and M after ldiv! so both must be cached properly.
        Y .= ComplexF64(-9.0, 4.0)
        M .= ComplexF64(5.0, -2.0)
        return s
    end
end

@testset "Complex triangular ldiv! reverse with overwritten inputs and runtime activity" begin
    function fwd_grad(f, M0, B0)
        gM = zeros(ComplexF64, size(M0))
        gB = zeros(ComplexF64, size(B0))
        for (X0, gX, isM) in ((M0, gM, true), (B0, gB, false))
            for i in eachindex(X0)
                dX = zeros(ComplexF64, size(X0))
                dX[i] = 1.0
                r = if isM
                    autodiff(Forward, Const(f), Duplicated(copy(M0), dX), Const(copy(B0)))[1]
                else
                    autodiff(Forward, Const(f), Const(copy(M0)), Duplicated(copy(B0), dX))[1]
                end
                dX[i] = im
                imv = if isM
                    autodiff(Forward, Const(f), Duplicated(copy(M0), dX), Const(copy(B0)))[1]
                else
                    autodiff(Forward, Const(f), Const(copy(M0)), Duplicated(copy(B0), dX))[1]
                end
                gX[i] = r + im * imv
            end
        end
        return gM, gB
    end

    for T in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular),
            sizeB in ((3,), (3, 2))
        M0 = ComplexF64[
            2.1 + 0.3im -0.4 + 0.2im 0.1 - 0.5im
            0.3 + 0.1im 1.9 - 0.2im -0.2 + 0.4im
            -0.1 + 0.6im 0.5 - 0.1im 2.4 + 0.2im
        ]
        B0 = sizeB == (3,) ? ComplexF64[1.0 - 0.2im, -0.5 + 0.7im, 0.3 + 0.4im] :
            ComplexF64[1.0 - 0.2im 0.2 + 0.9im; -0.5 + 0.7im -0.8 + 0.1im; 0.3 + 0.4im 0.6 - 0.3im]
        W = conj.(B0) .* 0.5 .+ ComplexF64(0.1, -0.2)
        f_ow = make_f_ow(T, W)
        gM_ref, gB_ref = fwd_grad(f_ow, M0, B0)
        dM = zeros(ComplexF64, size(M0))
        dB = zeros(ComplexF64, size(B0))
        autodiff(Reverse, Const(f_ow), Active, Duplicated(copy(M0), dM), Duplicated(copy(B0), dB))
        @test dM ≈ gM_ref atol = 1.0e-10 rtol = 1.0e-10
        @test dB ≈ gB_ref atol = 1.0e-10 rtol = 1.0e-10

        # Runtime activity: aliasing shadow with primal must leave the aliased input untouched.
        M_rt = copy(M0)
        B_rt = copy(B0)
        Y_rt = similar(B0)
        dY_rt = conj.(W)
        dM_rt = zeros(ComplexF64, size(M0))
        autodiff(
            set_runtime_activity(Reverse),
            Const(ldiv!),
            Const,
            Duplicated(Y_rt, dY_rt),
            Duplicated(T(M_rt), T(dM_rt)),
            Duplicated(B_rt, B_rt),
        )
        @test B_rt == B0
        @test dM_rt ≈ gM_ref atol = 1.0e-10 rtol = 1.0e-10
    end
end

@testset "Forward dense linear solve" begin
    A = [2.0 0.5; 0.3 1.5]
    b = [1.0, 2.0]

    # https://github.com/EnzymeAD/Enzyme.jl/issues/4272
    f(A, b) = sum(A \ b)
    dA_rev = zero(A)
    db_rev = zero(b)
    autodiff(Reverse, f, Active, Duplicated(copy(A), dA_rev), Duplicated(copy(b), db_rev))
    @test autodiff(Forward, f, Duplicated(copy(A), ones(2, 2)), Duplicated(copy(b), ones(2)))[1] ≈
        sum(dA_rev) + sum(db_rev)

    for RT in (Const, Duplicated, DuplicatedNoNeed, BatchDuplicated, BatchDuplicatedNoNeed),
            TA in (Const, Duplicated, BatchDuplicated),
            TB in (Const, Duplicated, BatchDuplicated)
        are_activities_compatible(RT, TA, TB) || continue
        test_forward(\, RT, (A, TA), (b, TB))
    end

    # Diagonal, lower triangular, upper triangular and general matrices are each solved differently
    for T in (Float64, ComplexF64),
            M in ([2.0 0.0; 0.0 3.0], [2.0 0.0; 0.4 3.0], [2.0 0.5; 0.0 3.0], A),
            B in (b, [1.0 0.3; 2.0 -0.5])
        c = T <: Complex ? T(1, 0.3) : one(T)
        test_forward(\, Duplicated, (c .* M, Duplicated), (c .* B, Duplicated))
    end

    # The element types of A and B may differ
    test_forward(\, Duplicated, ((1 + 0.3im) .* A, Duplicated), (b, Duplicated))
    test_forward(\, Duplicated, (A, Duplicated), ((1 + 0.3im) .* b, Duplicated))
    test_forward(\, Duplicated, ([2 1; 1 3], Const), (b, Duplicated))
    test_forward(\, Duplicated, (A, Duplicated), ([1, 2], Const))

    # With runtime activity, a shadow that is the primal marks an inactive argument
    dA = [0.1 -0.2; 0.3 0.1]
    db = [0.2, -0.1]
    rta = set_runtime_activity(Forward)
    @test autodiff(rta, \, Duplicated(A, A), Duplicated(b, db))[1] ≈ A \ db
    @test autodiff(rta, \, Duplicated(A, dA), Duplicated(b, b))[1] ≈ -(A \ (dA * (A \ b)))
    @test autodiff(rta, \, Duplicated(A, A), Duplicated(b, b))[1] == zeros(2)
    dys = autodiff(rta, \, BatchDuplicated(A, (dA, A)), BatchDuplicated(b, (db, db)))[1]
    @test dys[1] ≈ A \ (db - dA * (A \ b))
    @test dys[2] ≈ A \ db

    # A least-squares solve is linear in B. Its derivative with respect to A is not implemented.
    At = [1.0 2.0; 3.0 4.0; 5.0 7.0]
    bt = [1.0, 0.0, 2.0]
    test_forward(\, Duplicated, (At, Const), (bt, Duplicated))
    test_forward(\, Duplicated, (collect(At'), Const), (b, Duplicated))
    @test_throws ArgumentError autodiff(Forward, \, Duplicated(copy(At), zero(At)), Duplicated(copy(bt), zero(bt)))

    # `a \ b` for a vector `a` is `pinv(a) * b`, which the rule does not apply to
    test_forward(\, Duplicated, ([1.0, 2.0], Duplicated), ([3.0, 4.0], Duplicated))
end
