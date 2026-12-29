using Enzyme, Test, LogExpFunctions

xlogydiff(x) = xlogy(x[1], 23.0)
@testset "LogExpFunctions" begin

    x = [0.0]

    grad_forward = Enzyme.gradient(Enzyme.Forward, xlogydiff, x)
    grad_reverse = Enzyme.gradient(Enzyme.Reverse, xlogydiff, x)

    @test grad_forward[1] ≈ [log(23.0)]
    @test grad_reverse[1] ≈ [log(23.0)]

    # xlogy: Float64 and Float32, including x == 0
    for T in (Float64, Float32)
        rtol = T == Float64 ? 1.0e-12 : 1.0e-5
        for (a, b) in ((T(0.0), T(2.5)), (T(0.0), T(0.0)), (T(2.0), T(3.5)))
            expected_da = log(b)
            expected_db = iszero(a) ? zero(T) : a / b
            da_rev, db_rev = autodiff(Reverse, xlogy, Active, Active(a), Active(b))[1]
            @test isequal(da_rev, expected_da) || isapprox(da_rev, expected_da; rtol)
            @test isequal(db_rev, expected_db) || isapprox(db_rev, expected_db; rtol)
            da_fwd = autodiff(Forward, xlogy, Duplicated(a, one(T)), Const(b))[1]
            db_fwd = autodiff(Forward, xlogy, Const(a), Duplicated(b, one(T)))[1]
            @test isequal(da_fwd, expected_da) || isapprox(da_fwd, expected_da; rtol)
            @test isequal(db_fwd, expected_db) || isapprox(db_fwd, expected_db; rtol)
        end
    end

    # xlog1py: https://github.com/EnzymeAD/Enzyme.jl/issues/3579
    for T in (Float64, Float32)
        rtol = T == Float64 ? 1.0e-12 : 1.0e-5
        for (a, b) in ((T(0.0), T(2.5)), (T(0.0), T(-1.0)), (T(2.0), T(3.5)), (T(-1.5), T(-0.25)))
            expected_da = log1p(b)
            expected_db = iszero(a) ? zero(T) : a / (one(T) + b)
            da_rev, db_rev = autodiff(Reverse, xlog1py, Active, Active(a), Active(b))[1]
            @test isequal(da_rev, expected_da) || isapprox(da_rev, expected_da; rtol)
            @test isequal(db_rev, expected_db) || isapprox(db_rev, expected_db; rtol)
            da_fwd = autodiff(Forward, xlog1py, Duplicated(a, one(T)), Const(b))[1]
            db_fwd = autodiff(Forward, xlog1py, Const(a), Duplicated(b, one(T)))[1]
            @test isequal(da_fwd, expected_da) || isapprox(da_fwd, expected_da; rtol)
            @test isequal(db_fwd, expected_db) || isapprox(db_fwd, expected_db; rtol)
        end
    end

    # xexpy: https://github.com/EnzymeAD/Enzyme.jl/issues/3579
    for T in (Float64, Float32)
        rtol = T == Float64 ? 1.0e-12 : 1.0e-5
        for (a, b) in ((T(0.0), T(2.0)), (T(0.0), T(1000.0)), (T(2.0), T(-Inf)), (T(2.5), T(-1.2)))
            expected_da = exp(b)
            expected_db = xexpy(a, b)
            da_rev, db_rev = autodiff(Reverse, xexpy, Active, Active(a), Active(b))[1]
            @test isequal(da_rev, expected_da) || isapprox(da_rev, expected_da; rtol)
            @test isequal(db_rev, expected_db) || isapprox(db_rev, expected_db; rtol)
            da_fwd = autodiff(Forward, xexpy, Duplicated(a, one(T)), Const(b))[1]
            db_fwd = autodiff(Forward, xexpy, Const(a), Duplicated(b, one(T)))[1]
            @test isequal(da_fwd, expected_da) || isapprox(da_fwd, expected_da; rtol)
            @test isequal(db_fwd, expected_db) || isapprox(db_fwd, expected_db; rtol)
        end
    end

    # xlogx: https://github.com/EnzymeAD/Enzyme.jl/issues/3582
    for T in (Float64, Float32)
        rtol = T == Float64 ? 1.0e-12 : 1.0e-5
        for a in (T(0.0), T(0.5), T(1.0), T(3.25))
            expected = log(a) + one(T)
            d_rev = autodiff(Reverse, xlogx, Active, Active(a))[1][1]
            d_fwd = autodiff(Forward, xlogx, Duplicated(a, one(T)))[1]
            @test isequal(d_rev, expected) || isapprox(d_rev, expected; rtol)
            @test isequal(d_fwd, expected) || isapprox(d_fwd, expected; rtol)
        end
    end

    # logistic: https://github.com/EnzymeAD/Enzyme.jl/issues/3583
    for T in (Float64, Float32)
        rtol = T == Float64 ? 1.0e-12 : 1.0e-5
        pts = T == Float64 ? (-800.0, -40.0, -2.5, 0.0, 2.5, 40.0, 709.0, 709.78, 709.79, 720.0, 800.0) :
            (-120.0f0, -20.0f0, -2.5f0, 0.0f0, 2.5f0, 20.0f0, 120.0f0)
        for a in pts
            expected = logistic(a) * logistic(-a)
            d_rev = autodiff(Reverse, logistic, Active, Active(a))[1][1]
            d_fwd = autodiff(Forward, logistic, Duplicated(a, one(T)))[1]
            @test d_rev isa T && d_fwd isa T
            @test isapprox(d_rev, expected; rtol, atol = zero(T))
            @test isapprox(d_fwd, expected; rtol, atol = zero(T))
        end
        let (d1, d2) = autodiff(Forward, logistic, BatchDuplicated(T(1.2), (T(1.0), T(2.0))))[1]
            expected = logistic(T(1.2)) * logistic(T(-1.2))
            @test isapprox(d1, expected; rtol)
            @test isapprox(d2, T(2.0) * expected; rtol)
        end
    end

    # logaddexp and logsubexp: https://github.com/EnzymeAD/Enzyme.jl/issues/2496
    for T in (Float64, Float32)
        rtol = T == Float64 ? 1.0e-12 : 1.0e-5
        pairs = T == Float64 ?
            ((1.0, 2.0), (2.0, 1.0), (3.0, 3.0), (500.0, 500.0), (500.0, 0.0), (-800.0, -800.0), (2.0, -Inf)) :
            ((1.0f0, 2.0f0), (2.0f0, 1.0f0), (3.0f0, 3.0f0), (80.0f0, 80.0f0), (80.0f0, 0.0f0), (-100.0f0, -100.0f0))
        for (a, b) in pairs
            l = logaddexp(a, b)
            expected_da = exp(a - l)
            expected_db = exp(b - l)
            da_rev, db_rev = autodiff(Reverse, logaddexp, Active, Active(a), Active(b))[1]
            @test isapprox(da_rev, expected_da; rtol)
            @test isapprox(db_rev, expected_db; rtol)
            da_fwd = autodiff(Forward, logaddexp, Duplicated(a, one(T)), Const(b))[1]
            db_fwd = autodiff(Forward, logaddexp, Const(a), Duplicated(b, one(T)))[1]
            @test isapprox(da_fwd, expected_da; rtol)
            @test isapprox(db_fwd, expected_db; rtol)
        end

        sub_pairs = T == Float64 ?
            ((5.0, 2.0), (2.0, 5.0), (500.0, 499.0), (499.0, 500.0), (-800.0, -801.0), (5.0, -Inf), (-Inf, 5.0)) :
            ((5.0f0, 2.0f0), (2.0f0, 5.0f0), (80.0f0, 79.0f0), (79.0f0, 80.0f0))
        for (a, b) in sub_pairs
            l = logsubexp(a, b)
            s = b <= a ? one(T) : -one(T)
            expected_da = s * exp(a - l)
            expected_db = -s * exp(b - l)
            da_rev, db_rev = autodiff(Reverse, logsubexp, Active, Active(a), Active(b))[1]
            @test isapprox(da_rev, expected_da; rtol)
            @test isapprox(db_rev, expected_db; rtol)
            da_fwd = autodiff(Forward, logsubexp, Duplicated(a, one(T)), Const(b))[1]
            db_fwd = autodiff(Forward, logsubexp, Const(a), Duplicated(b, one(T)))[1]
            @test isapprox(da_fwd, expected_da; rtol)
            @test isapprox(db_fwd, expected_db; rtol)
        end
    end
end
