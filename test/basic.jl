using Enzyme
using Statistics
using Random
using UUIDs
using Test

include("common.jl")

make3() = (1.0, 2.0, 3.0)

@testset "Simple tests" begin
    f1(x) = 1.0 + x
    f2(x) = x * x
    @test autodiff(Reverse, f1, Active, Active(1.0))[1][1] ≈ 1.0
    @test autodiff(Forward, f1, Duplicated, Duplicated(1.0, 1.0))[1] ≈ 1.0
    @test autodiff(ForwardWithPrimal, f1, Duplicated, Duplicated(1.0, 1.0))[1] ≈ 1.0
    @test autodiff(Reverse, f2, Active, Active(1.0))[1][1] ≈ 2.0
    @test autodiff(Forward, f2, Duplicated(1.0, 1.0))[1] ≈ 2.0
    tup = autodiff(Forward, f2, BatchDuplicated(1.0, (1.0, 2.0, 3.0)))[1]
    @test tup[1] ≈ 2.0
    @test tup[2] ≈ 4.0
    @test tup[3] ≈ 6.0
    tup = autodiff(Forward, f2, BatchDuplicatedFunc{Float64, 3, typeof(make3)}(1.0))[1]
    @test tup[1] ≈ 2.0
    @test tup[2] ≈ 4.0
    @test tup[3] ≈ 6.0
    @test autodiff(Reverse, tanh, Active, Active(1.0))[1][1] ≈ 0.41997434161402606939
    @test autodiff(Forward, tanh, Duplicated(1.0, 1.0))[1] ≈ 0.41997434161402606939
    @test autodiff(Reverse, tanh, Active, Active(1.0f0))[1][1] ≈ Float32(0.41997434161402606939)
    @test autodiff(Forward, tanh, Duplicated(1.0f0, 1.0f0))[1] ≈ Float32(0.41997434161402606939)

    for T in (Float64, Float32, Float16)
        if T == Float16 && Sys.isapple()
            continue
        end
        res = autodiff(Reverse, tanh, Active, Active(T(1)))[1][1]
        @test res isa T
        cmp = if T == Float64
            T(0.41997434161402606939)
        else
            T(0.41997434161402606939f0)
        end
        @test res ≈ cmp
        res = autodiff(Forward, tanh, Duplicated(T(1), T(1)))[1]
        @test res isa T
        @test res ≈ cmp
    end

    test_scalar(f1, 1.0)
    test_scalar(f2, 1.0)
    test_scalar(log2, 1.0)
    test_scalar(log1p, 1.0)

    test_scalar(log10, 1.0)
    test_scalar(Base.acos, 0.9)

    test_scalar(Base.atan, 0.9)

    res = autodiff(Reverse, Base.atan, Active, Active(0.9), Active(3.4))[1]
    @test res[1] ≈ 3.4 / (0.9 * 0.9 + 3.4 * 3.4)
    @test res[2] ≈ -0.9 / (0.9 * 0.9 + 3.4 * 3.4)

    test_scalar(cbrt, 1.0)
    test_scalar(cbrt, 1.0f0; rtol = 1.0e-5, atol = 1.0e-5)
    test_scalar(Base.sinh, 1.0)
    test_scalar(Base.cosh, 1.0)
    test_scalar(Base.sinc, 2.2)
    test_scalar(Base.FastMath.sinh_fast, 1.0)
    test_scalar(Base.FastMath.cosh_fast, 1.0)
    test_scalar(Base.FastMath.exp_fast, 1.0)
    test_scalar(Base.FastMath.exp2_fast, 1.0)
    test_scalar(Base.FastMath.exp10_fast, 1.0)
    test_scalar(Base.Math.exp_fast, 1.0)
    test_scalar(Base.Math.exp2_fast, 1.0)
    test_scalar(Base.Math.exp10_fast, 1.0)
    test_scalar(Base.FastMath.exp2_fast, 1.0f0; rtol = 1.0e-5, atol = 1.0e-5)
    test_scalar(Base.FastMath.exp10_fast, 1.0f0; rtol = 1.0e-5, atol = 1.0e-5)
    test_scalar(Base.Math.exp_fast, 1.0f0; rtol = 1.0e-5, atol = 1.0e-5)
    test_scalar(Base.Math.exp2_fast, 1.0f0; rtol = 1.0e-5, atol = 1.0e-5)
    test_scalar(Base.Math.exp10_fast, 1.0f0; rtol = 1.0e-5, atol = 1.0e-5)
    test_scalar(Base.exp10, 1.0)
    test_scalar(Base.exp2, 1.0)
    test_scalar(Base.expm1, 1.0)
    test_scalar(x -> rem(x, 1), 0.7)
    test_scalar(x -> rem2pi(x, RoundDown), 0.7)
    test_scalar(x -> fma(x, x + 1, x / 3), 2.3)
    test_scalar(sqrt, 1.7 + 2.1im)

    @test autodiff(Forward, sincos, Duplicated(1.0, 1.0))[1][1] ≈ cos(1.0)

    @test autodiff(Reverse, (x) -> log(x), Active(2.0)) == ((0.5,),)

    a = [3.14]
    da = [0.0]
    sumcopy(x) = sum(copy(x))
    autodiff(Reverse, sumcopy, Duplicated(a, da))
    @test da[1] ≈ 1.0

    da = [2.7]
    @test autodiff(Forward, sumcopy, Duplicated(a, da))[1] ≈ 2.7

    da = [0.0]
    sumdeepcopy(x) = sum(deepcopy(x))
    autodiff(Reverse, sumdeepcopy, Duplicated(a, da))
    @test da[1] ≈ 1.0

    da = [2.7]
    @test autodiff(Forward, sumdeepcopy, Duplicated(a, da))[1] ≈ 2.7

end

@testset "Simple Complex tests" begin
    mul2(z) = 2 * z
    square(z) = z * z

    z = 1.0 + 1.0im

    @test_throws ErrorException autodiff(Reverse, mul2, Active, Active(z))
    @test_throws ErrorException autodiff(ReverseWithPrimal, mul2, Active, Active(z))
    @test autodiff(ReverseHolomorphic, mul2, Active, Active(z))[1][1] ≈ 2.0 + 0.0im
    @test autodiff(ReverseHolomorphicWithPrimal, mul2, Active, Active(z))[1][1] ≈ 2.0 + 0.0im
    @test autodiff(ReverseHolomorphicWithPrimal, mul2, Active, Active(z))[2] ≈ 2 * z

    z = 3.4 + 2.7im
    @test autodiff(ReverseHolomorphic, square, Active, Active(z))[1][1] ≈ 2 * z
    @test autodiff(ReverseHolomorphic, identity, Active, Active(z))[1][1] ≈ 1

    @test autodiff(ReverseHolomorphic, Base.inv, Active, Active(3.0 + 4.0im))[1][1] ≈ 0.0112 + 0.0384im

    mul3(z) = Base.inferencebarrier(2 * z)

    @test_throws MethodError autodiff(ReverseHolomorphic, mul3, Active, Active(z))
    @test_throws MethodError autodiff(ReverseHolomorphic, mul3, Active{Complex}, Active(z))

    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, sum, Active, Duplicated(vals, dvals))
    @test vals[1] ≈ 3.4 + 2.7im
    @test dvals[1] ≈ 1.0

    sumsq(x) = sum(x .* x)

    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, sumsq, Active, Duplicated(vals, dvals))
    @test vals[1] ≈ 3.4 + 2.7im
    @test dvals[1] ≈ 2 * (3.4 + 2.7im)

    sumsq2(x) = sum(abs2.(x))
    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, sumsq2, Active, Duplicated(vals, dvals))
    @test vals[1] ≈ 3.4 + 2.7im
    @test dvals[1] ≈ 2 * (3.4 + 2.7im)

    sumsq2C(x) = Complex{Float64}(sum(abs2.(x)))
    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, sumsq2C, Active, Duplicated(vals, dvals))
    @test vals[1] ≈ 3.4 + 2.7im
    @test dvals[1] ≈ 3.4 - 2.7im

    sumsq3(x) = sum(x .* conj(x))
    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, sumsq3, Active, Duplicated(vals, dvals))
    @test vals[1] ≈ 3.4 + 2.7im
    @test dvals[1] ≈ 3.4 - 2.7im

    sumsq3R(x) = Float64(sum(x .* conj(x)))
    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, sumsq3R, Active, Duplicated(vals, dvals))
    @test vals[1] ≈ 3.4 + 2.7im
    @test dvals[1] ≈ 2 * (3.4 + 2.7im)

    function setinact(z)
        z[1] *= 2
        nothing
    end

    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, setinact, Const, Duplicated(vals, dvals))
    @test vals[1] ≈ 2 * (3.4 + 2.7im)
    @test dvals[1] ≈ 0.0


    function setinact2(z)
        z[1] *= 2
        return 0.0 + 1.0im
    end

    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, setinact2, Const, Duplicated(vals, dvals))
    @test vals[1] ≈ 2 * (3.4 + 2.7im)
    @test dvals[1] ≈ 0.0

    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, setinact2, Active, Duplicated(vals, dvals))
    @test vals[1] ≈ 2 * (3.4 + 2.7im)
    @test dvals[1] ≈ 0.0


    function setact(z)
        z[1] *= 2
        return z[1]
    end

    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, setact, Const, Duplicated(vals, dvals))
    @test vals[1] ≈ 2 * (3.4 + 2.7im)
    @test dvals[1] ≈ 0.0

    vals = Complex{Float64}[3.4 + 2.7im]
    dvals = Complex{Float64}[0.0]
    autodiff(ReverseHolomorphic, setact, Active, Duplicated(vals, dvals))
    @test vals[1] ≈ 2 * (3.4 + 2.7im)
    @test dvals[1] ≈ 2.0

    function upgrade(z)
        z = ComplexF64(z)
        return z * z
    end
    @test autodiff(ReverseHolomorphic, upgrade, Active, Active(3.1))[1][1] ≈ 6.2
end

@testset "Simple Exception" begin
    f_simple_exc(x, i) = x[i]
    y = [1.0, 2.0]
    f_x = zero.(y)
    @test_throws BoundsError autodiff(Reverse, f_simple_exc, Duplicated(y, f_x), Const(0))
end

@testset "Simple tests" begin
    g(x) = real((x + im) * (1 - im * x))
    @test first(autodiff(Reverse, g, Active, Active(2.0))[1]) ≈ 2.0
    @test first(autodiff(Forward, g, Duplicated(2.0, 1.0))) ≈ 2.0
    @test first(autodiff(Reverse, g, Active, Active(3.0))[1]) ≈ 2.0
    @test first(autodiff(Forward, g, Duplicated(3.0, 1.0))) ≈ 2.0
    test_scalar(g, 2.0)
    test_scalar(g, 3.0)
    test_scalar(Base.inv, 3.0 + 4.0im)
end

@testset "Complex{Float32} inv, 1/z and sqrt" begin
    z = ComplexF32(0.7, -0.4)
    x = 1.3f0
    # derivatives of f at w, as the holomorphic derivative
    for (f, df) in ((inv, w -> -inv(w)^2), (w -> 1 / w, w -> -inv(w)^2), (sqrt, w -> inv(2 * sqrt(w))))
        fwd = autodiff(ForwardWithPrimal, f, Duplicated, Duplicated(z, one(z)))
        @test fwd[1] ≈ df(z)
        @test fwd[2] ≈ f(z)
        rev = autodiff(ReverseHolomorphicWithPrimal, f, Active, Active(z))
        @test rev[1][1] ≈ df(z)
        @test rev[2] ≈ f(z)
        # The Complex{Float32} value is built inside the differentiated function.
        g(t) = f(z * t)
        @test autodiff(Forward, g, Duplicated(x, 1.0f0))[1] ≈ df(z * x) * z
        @test autodiff(Reverse, t -> real(g(t)), Active, Active(x))[1][1] ≈ real(df(z * x) * z)
    end
end

@testset "Complex elementary math functions (issue #4182)" begin
    # Exact issue #4182 reproducer: imag(exp(complex(1.0, x))) at x == ±0.0
    f_exp_im(x) = imag(exp(complex(one(x), x)))
    for T in (Float32, Float64)
        for x in (zero(T), -zero(T), T(0.3))
            exact = exp(one(T)) * cos(x)
            @test autodiff(Forward, f_exp_im, Duplicated(x, one(T)))[1] ≈ exact
            @test autodiff(Reverse, f_exp_im, Active, Active(x))[1][1] ≈ exact
        end
    end
    @test autodiff(Forward, f_exp_im, Duplicated(1.0e-300, 1.0))[1] ≈ exp(1.0)
    @test autodiff(Reverse, f_exp_im, Active, Active(1.0e-300))[1][1] ≈ exp(1.0)

    # Unary complex math ops at axis / special-branch points for both Float32 and Float64
    for T in (Float32, Float64)
        C = Complex{T}
        tol = T == Float32 ? 1.0f-4 : 1.0e-11
        cases = (
            (exp, exp, C(1, 0)),
            (exp, exp, C(1, -zero(T))),
            (expm1, exp, C(1, 0)),
            (exp2, w -> T(log(2)) * exp2(w), C(1, 0)),
            (exp10, w -> T(log(10)) * exp10(w), C(1, 0)),
            (cis, w -> im * cis(w), C(1, 0)),
            (cispi, w -> T(pi) * im * cispi(w), C(1, 0)),
            (sin, cos, C(0, 1)),
            (cos, w -> -sin(w), C(0, 1)),
            (tan, w -> inv(cos(w))^2, C(0, 1)),
            (sinh, cosh, C(1, 0)),
            (cosh, sinh, C(1, 0)),
            (tanh, w -> inv(cosh(w))^2, C(1, 0)),
            (sinpi, w -> T(pi) * cospi(w), C(1, 0.5)),
            (cospi, w -> -T(pi) * sinpi(w), C(0.5, 0.5)),
            (log, inv, C(1, 0)),
            (log1p, w -> inv(1 + w), C(0.5, 0)),
            (asin, w -> inv(sqrt(1 - w)) * inv(sqrt(1 + w)), C(0, 1)),
            (acos, w -> -inv(sqrt(1 - w)) * inv(sqrt(1 + w)), C(0, 0)),
            (asinh, w -> inv(sqrt(1 - im * w)) * inv(sqrt(1 + im * w)), C(1, 0)),
            (acosh, w -> inv(sqrt(w - 1)) * inv(sqrt(w + 1)), C(-2, 0.5)),
            (atan, w -> inv(1 - im * w) * inv(1 + im * w), C(1, 0)),
            (atanh, w -> inv(1 - w) * inv(1 + w), C(0, 1)),
        )
        for (fn, dfn, z) in cases
            dval = dfn(z)
            fwd_re = autodiff(Forward, fn, Duplicated(z, C(1, 0)))[1]
            fwd_im = autodiff(Forward, fn, Duplicated(z, C(0, 1)))[1]
            @test isapprox(fwd_re, dval; rtol = tol, atol = tol)
            @test isapprox(fwd_im, im * dval; rtol = tol, atol = tol)

            rev_im = autodiff(Reverse, w -> imag(fn(w)), Active, Active(z))[1][1]
            @test isapprox(rev_im, im * conj(dval); rtol = tol, atol = tol)

            rev_holo = autodiff(ReverseHolomorphic, fn, Active, Active(z))[1][1]
            @test isapprox(rev_holo, dval; rtol = tol, atol = tol)
        end

        # sincospi (tuple return) at integer and half-integer real parts
        for z in (C(1, 0.5), C(0.5, 0.5))
            ds = T(pi) * cospi(z)
            dc = -T(pi) * sinpi(z)
            fwd_re = autodiff(Forward, sincospi, Duplicated(z, C(1, 0)))[1]
            fwd_im = autodiff(Forward, sincospi, Duplicated(z, C(0, 1)))[1]
            @test isapprox(fwd_re[1], ds; rtol = tol, atol = tol)
            @test isapprox(fwd_re[2], dc; rtol = tol, atol = tol)
            @test isapprox(fwd_im[1], im * ds; rtol = tol, atol = tol)
            @test isapprox(fwd_im[2], im * dc; rtol = tol, atol = tol)
            rev_sp = autodiff(
                Reverse, w -> begin
                    s, c = sincospi(w)
                    real(s) + imag(c)
                end, Active, Active(z)
            )[1][1]
            @test isapprox(rev_sp, conj(ds) + im * conj(dc); rtol = tol, atol = tol)
        end

        # Complex power ^: Complex^Complex, Complex^Real, Real^Complex
        zc = C(2, 0)
        pc = C(3, 0)
        dz_cc = pc * zc^(pc - 1)
        dp_cc = zc^pc * log(zc)
        @test isapprox(autodiff(Forward, ^, Duplicated(zc, C(0, 1)), Const(pc))[1], im * dz_cc; rtol = tol, atol = tol)
        @test isapprox(autodiff(Forward, ^, Const(zc), Duplicated(pc, C(0, 1)))[1], im * dp_cc; rtol = tol, atol = tol)
        rev_cc = autodiff(Reverse, (z, p) -> imag(z^p), Active, Active(zc), Active(pc))[1]
        @test isapprox(rev_cc[1], im * conj(dz_cc); rtol = tol, atol = tol)
        @test isapprox(rev_cc[2], im * conj(dp_cc); rtol = tol, atol = tol)

        pr = T(2.5)
        dz_cr = pr * zc^(pr - 1)
        dp_cr = zc^pr * log(zc)
        @test isapprox(autodiff(Forward, ^, Duplicated(zc, C(0, 1)), Const(pr))[1], im * dz_cr; rtol = tol, atol = tol)
        @test isapprox(autodiff(Forward, ^, Const(zc), Duplicated(pr, one(T)))[1], dp_cr; rtol = tol, atol = tol)
        rev_cr = autodiff(Reverse, (z, p) -> real(z^p) + imag(z^p), Active, Active(zc), Active(pr))[1]
        @test isapprox(rev_cr[1], (1 + im) * conj(dz_cr); rtol = tol, atol = tol)
        @test isapprox(rev_cr[2], real(dp_cr) + imag(dp_cr); rtol = tol, atol = tol)

        xr = T(2.0)
        dx_rc = pc * xr^(pc - 1)
        dp_rc = xr^pc * log(C(xr))
        @test isapprox(autodiff(Forward, ^, Duplicated(xr, one(T)), Const(pc))[1], dx_rc; rtol = tol, atol = tol)
        @test isapprox(autodiff(Forward, ^, Const(xr), Duplicated(pc, C(0, 1)))[1], im * dp_rc; rtol = tol, atol = tol)
        rev_rc = autodiff(Reverse, (x, p) -> real(x^p) + imag(x^p), Active, Active(xr), Active(pc))[1]
        @test isapprox(rev_rc[1], real(dx_rc) + imag(dx_rc); rtol = tol, atol = tol)
        @test isapprox(rev_rc[2], (1 + im) * conj(dp_rc); rtol = tol, atol = tol)

        # Boundary cases: z^0 has zero dz; 0^p (Re(p) >= 0) has zero dp
        @test autodiff(Forward, ^, Duplicated(zc, C(0, 1)), Const(C(0, 0)))[1] == zero(C)
        @test autodiff(Forward, ^, Const(C(0, 0)), Duplicated(pc, C(0, 1)))[1] == zero(C)
    end

    # Batched forward mode
    dzs = (ComplexF64(1.0, 0.0), ComplexF64(0.0, 1.0), ComplexF64(2.0, -3.0))
    z0 = ComplexF64(1.0, 0.0)
    bres = autodiff(Forward, exp, BatchDuplicated(z0, dzs))[1]
    for (r, dz) in zip(bres, dzs)
        @test r ≈ exp(z0) * dz
    end

    # StrongZero
    z_huge = ComplexF64(1000.0, 0.0)
    @test autodiff(set_strong_zero(Forward), exp, Duplicated(z_huge, ComplexF64(0.0, 0.0)))[1] === ComplexF64(0.0, 0.0)
    r_sz = autodiff(set_strong_zero(Forward), exp, Duplicated(z_huge, ComplexF64(0.0, 1.0)))[1]
    @test real(r_sz) == 0.0 && !isnan(real(r_sz)) && isinf(imag(r_sz)) && imag(r_sz) > 0
    @test autodiff(set_strong_zero(Reverse), z -> 0.0 * imag(exp(z)), Active, Active(z_huge))[1][1] === ComplexF64(0.0, 0.0)

    # Mixed ComplexF32 and ComplexF64 in the same function
    function mixed_cmplx(z64::ComplexF64, z32::ComplexF32)
        a = exp(z64) + sin(z64) + atanh(z64) + (z64 + 2.0)^ComplexF64(1.5, 0.0)
        b = exp(z32) + sin(z32) + atanh(z32) + (z32 + 2.0f0)^ComplexF32(1.5f0, 0.0f0)
        return imag(a) + Float64(imag(b))
    end
    z64 = ComplexF64(0.0, 0.5)
    z32 = ComplexF32(0.0f0, 0.5f0)
    rev_mix = autodiff(Reverse, mixed_cmplx, Active, Active(z64), Active(z32))[1]
    @test rev_mix[1] ≈ ComplexF64(
        autodiff(Forward, mixed_cmplx, Duplicated(z64, ComplexF64(1.0, 0.0)), Const(z32))[1],
        autodiff(Forward, mixed_cmplx, Duplicated(z64, ComplexF64(0.0, 1.0)), Const(z32))[1],
    ) rtol = 1.0e-10
    @test rev_mix[2] ≈ ComplexF32(
        autodiff(Forward, mixed_cmplx, Const(z64), Duplicated(z32, ComplexF32(1.0f0, 0.0f0)))[1],
        autodiff(Forward, mixed_cmplx, Const(z64), Duplicated(z32, ComplexF32(0.0f0, 1.0f0)))[1],
    ) rtol = 1.0f-5

    # Nested 2nd-order AD through companion-calling complex ops at axis points
    g_exp(x) = real(exp(complex(1.0, x)))
    dg_exp_rev(x) = autodiff_deferred(Reverse, Const(g_exp), Active, Active(x))[1][1]
    @test autodiff(Forward, dg_exp_rev, Duplicated(0.0, 1.0))[1] ≈ -exp(1.0)
    @test autodiff(Reverse, dg_exp_rev, Active, Active(0.0))[1][1] ≈ -exp(1.0)

    g_sin(x) = imag(sin(complex(x, 1.0)))
    dg_sin_rev(x) = autodiff_deferred(Reverse, Const(g_sin), Active, Active(x))[1][1]
    @test autodiff(Forward, dg_sin_rev, Duplicated(0.0, 1.0))[1] ≈ -sinh(1.0)
    @test autodiff(Reverse, dg_sin_rev, Active, Active(0.0))[1][1] ≈ -sinh(1.0)

    g_sinpi(x) = imag(sinpi(complex(x, 0.5)))
    dg_sinpi_rev(x) = autodiff_deferred(Reverse, Const(g_sinpi), Active, Active(x))[1][1]
    @test autodiff(Forward, dg_sinpi_rev, Duplicated(1.0, 1.0))[1] ≈ pi^2 * sinh(0.5 * pi)
end

abstract type AbsFwdType end

# Two copies of the same type.
struct FwdNormal1{T <: Real} <: AbsFwdType
    σ::T
end

struct FwdNormal2{T <: Real} <: AbsFwdType
    σ::T
end

fwdlogpdf(d) = d.σ

function simple_absactfunc(x)
    dists = AbsFwdType[FwdNormal1{Float64}(1.0)]
    return @inbounds dists[1].σ
end

@testset "Simple Forward Mode active runtime activity" begin
    res = Enzyme.autodiff(set_runtime_activity(Enzyme.ForwardWithPrimal), Enzyme.Const(simple_absactfunc), Duplicated{Float64}, Duplicated(2.7, 3.1))
    @test res[1] == 0.0
    @test res[2] == 1.0

    res = Enzyme.autodiff(set_runtime_activity(Enzyme.Forward), Enzyme.Const(simple_absactfunc), Duplicated{Float64}, Duplicated(2.7, 3.1))
    @test res[1] == 0.0


    @static if VERSION < v"1.11-"
    else
        res = Enzyme.autodiff(Enzyme.ForwardWithPrimal, Enzyme.Const(simple_absactfunc), Duplicated{Float64}, Duplicated(2.7, 3.1))
        @test res[1] == 0.0
        @test res[2] == 1.0

        res = Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(simple_absactfunc), Duplicated{Float64}, Duplicated(2.7, 3.1))
        @test res[1] == 0.0
    end
end

function absactfunc(x)
    dists = AbsFwdType[FwdNormal1{Float64}(1.0), FwdNormal2{Float64}(x)]
    res = Vector{Float64}(undef, 2)
    for i in 1:length(dists)
        @inbounds res[i] = fwdlogpdf(dists[i])
    end
    return @inbounds res[1] + @inbounds res[2]
end

@testset "Forward Mode active runtime activity" begin
    res = Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(absactfunc), Duplicated(2.7, 3.1))
    @test res[1] ≈ 3.1

    res = Enzyme.autodiff(set_runtime_activity(Enzyme.Forward), Enzyme.Const(absactfunc), Duplicated(2.7, 3.1))
    @test res[1] ≈ 3.1
end

# dot product (https://github.com/EnzymeAD/Enzyme.jl/issues/495)
@testset "Dot product" for T in (Float32, Float64)
    xx = rand(T, 10)
    grads = zeros(T, size(xx))
    autodiff(Reverse, (y) -> mapreduce(x -> x * x, +, y), Duplicated(xx, grads))
    @test xx .* 2 == grads

    xx = rand(T, 10)
    grads = zeros(T, size(xx))
    autodiff(Reverse, (x) -> sum(x .* x), Duplicated(xx, grads))
    @test xx .* 2 == grads

    xx = rand(T, 10)
    grads = zeros(T, size(xx))
    autodiff(Reverse, (x) -> x' * x, Duplicated(xx, grads))
    @test xx .* 2 == grads
end

@testset "Compare against" begin
    x = 3.0
    fd = central_fdm(5, 1)(sin, x)

    @test fd ≈ cos(x)
    @test fd ≈ first(autodiff(Reverse, sin, Active, Active(x)))[1]
    @test fd ≈ first(autodiff(Forward, sin, Duplicated(x, 1.0)))

    x = 0.2 + sin(3.0)
    fd = central_fdm(5, 1)(asin, x)

    @test fd ≈ 1 / sqrt(1 - x * x)
    @test fd ≈ first(autodiff(Reverse, asin, Active, Active(x)))[1]
    @test fd ≈ first(autodiff(Forward, asin, Duplicated(x, 1.0)))
    test_scalar(asin, x)

    function foo(x)
        a = sin(x)
        b = 0.2 + a
        c = asin(b)
        return c
    end

    x = 3.0
    fd = central_fdm(5, 1)(foo, x)

    @test fd ≈ cos(x) / sqrt(1 - (0.2 + sin(x)) * (0.2 + sin(x)))
    @test fd ≈ first(autodiff(Reverse, foo, Active, Active(x)))[1]
    @test fd ≈ first(autodiff(Forward, foo, Duplicated(x, 1.0)))
    test_scalar(foo, x)

    # Input type shouldn't matter
    x = 3
    @test fd ≈ cos(x) / sqrt(1 - (0.2 + sin(x)) * (0.2 + sin(x)))
    @test fd ≈ first(autodiff(Reverse, foo, Active, Active(x)))[1]
    # They do matter for duplicated, which can't be auto promoted
    # @test fd ≈ first(autodiff(Forward, foo, Duplicated(x, 1)))

    f74(a, c) = a * √c
    @test √3 ≈ first(autodiff(Reverse, f74, Active, Active(2), Const(3)))[1]
    @test √3 ≈ first(autodiff(Forward, f74, Duplicated(2.0, 1.0), Const(3)))
end

@testset "SinCos" begin
    function sumsincos(theta)
        a, b = sincos(theta)
        return a + b
    end
    test_scalar(sumsincos, 1.0, rtol = 1.0e-5, atol = 1.0e-5)
end

@testset "BoxFloat" begin
    function boxfloat(x)
        x = ccall(:jl_box_float64, Any, (Float64,), x)
        (sin(x)::Float64 + x)::Float64
    end
    @test 0.5838531634528576 ≈ Enzyme.autodiff(Reverse, boxfloat, Active, Active(2.0))[1][1]
    @test 0.5838531634528576 ≈ Enzyme.autodiff(Forward, boxfloat, Duplicated, Duplicated(2.0, 1.0))[1]
    res = Enzyme.autodiff(Forward, boxfloat, BatchDuplicated, BatchDuplicated(2.0, (1.0, 2.0)))[1]
    @test 0.5838531634528576 ≈ res[1]
    @test 1.1677063269057153 ≈ res[2]
end

"""
    J(ν, z) := ∑ (−1)^k / Γ(k+1) / Γ(k+ν+1) * (z/2)^(ν+2k)
"""
function mybesselj(ν, z, atol = 1.0e-8)
    k = 0
    s = (z / 2)^ν / factorial(ν)
    out = s
    while abs(s) > atol
        k += 1
        s *= (-1) / k / (k + ν) * (z / 2)^2
        out += s
    end
    return out
end
mybesselj0(z) = mybesselj(0, z)
mybesselj1(z) = mybesselj(1, z)

@testset "Bessel" begin
    autodiff(Reverse, mybesselj, Active, Const(0), Active(1.0))
    autodiff(Reverse, mybesselj, Active, Const(0), Active(1.0))
    autodiff(Forward, mybesselj, Const(0), Duplicated(1.0, 1.0))
    autodiff(Forward, mybesselj, Const(0), Duplicated(1.0, 1.0))
    @testset "besselj0/besselj1" for x in (1.0, -1.0, 0.0, 0.5, 10, -17.1) # 1.5 + 0.7im)
        test_scalar(mybesselj0, x, rtol = 1.0e-5, atol = 1.0e-5)
        test_scalar(mybesselj1, x, rtol = 1.0e-5, atol = 1.0e-5)
    end
end

@testset "Base functions" begin
    f1(x) = prod(ntuple(i -> i * x, 3))
    @test autodiff(Reverse, f1, Active, Active(2.0))[1][1] == 72
    @test autodiff(Forward, f1, Duplicated(2.0, 1.0))[1] == 72

    f2(x) = x * something(nothing, 2)
    @test autodiff(Reverse, f2, Active, Active(1.0))[1][1] == 2
    @test autodiff(Forward, f2, Duplicated(1.0, 1.0))[1] == 2

    f3(x) = x * sum(unique([x, 2.0, 2.0, 3.0]))
    @test autodiff(Reverse, f3, Active, Active(1.0))[1][1] == 7
    @test autodiff(Forward, f3, Duplicated(1.0, 1.0))[1] == 7

    for rf in (reduce, foldl, foldr)
        f4(x) = rf(*, [1.0, x, x, 3.0])
        @test autodiff(Reverse, f4, Active, Active(2.0))[1][1] == 12
        @test autodiff(Forward, f4, Duplicated(2.0, 1.0))[1] == 12
    end

    f5(x) = sum(accumulate(+, [1.0, x, x, 3.0]))
    @test autodiff(Reverse, f5, Active, Active(2.0))[1][1] == 5
    @test autodiff(Forward, f5, Duplicated(2.0, 1.0))[1] == 5

    f6(x) = x |> inv |> abs
    @test autodiff(Reverse, f6, Active, Active(-2.0))[1][1] == 1 / 4
    @test autodiff(Forward, f6, Duplicated(-2.0, 1.0))[1] == 1 / 4

    f7(x) = (inv ∘ abs)(x)
    @test autodiff(Reverse, f7, Active, Active(-2.0))[1][1] == 1 / 4
    @test autodiff(Forward, f7, Duplicated(-2.0, 1.0))[1] == 1 / 4

    f8(x) = x * count(i -> i > 1, [0.5, x, 1.5])
    @test autodiff(Reverse, f8, Active, Active(2.0))[1][1] == 2
    @test autodiff(Forward, f8, Duplicated(2.0, 1.0))[1] == 2

    Enzyme.API.strictAliasing!(false)
    function f9(x)
        y = []
        foreach(i -> push!(y, i^2), [1.0, x, x])
        return sum(y)
    end
    @test autodiff(Reverse, f9, Active, Active(2.0))[1][1] == 8
    @test autodiff(Forward, f9, Duplicated(2.0, 1.0))[1] == 8

    Enzyme.API.strictAliasing!(true)
    f10(x) = hypot(x, 2x)
    @test autodiff(Reverse, f10, Active, Active(2.0))[1][1] == sqrt(5)
    @test autodiff(Forward, f10, Duplicated(2.0, 1.0))[1] == sqrt(5)

    f11(x) = x * sum(LinRange(x, 10.0, 6))
    @test autodiff(Reverse, f11, Active, Active(2.0))[1][1] == 42
    @test autodiff(Forward, f11, Duplicated(2.0, 1.0))[1] == 42

    f12(x, k) = get(Dict(1 => 1.0, 2 => x, 3 => 3.0), k, 1.0)
    @test autodiff(Reverse, f12, Active, Active(2.0), Const(2))[1] == (1.0, nothing)
    @test autodiff(Forward, f12, Duplicated(2.0, 1.0), Const(2)) == (1.0,)
    @test autodiff(Reverse, f12, Active, Active(2.0), Const(3))[1] == (0.0, nothing)
    @test autodiff(Forward, f12, Duplicated(2.0, 1.0), Const(3)) == (0.0,)
    @test autodiff(Reverse, f12, Active, Active(2.0), Const(4))[1] == (0.0, nothing)
    @test autodiff(Forward, f12, Duplicated(2.0, 1.0), Const(4)) == (0.0,)

    f13(x) = muladd(x, 3, x)
    @test autodiff(Reverse, f13, Active, Active(2.0))[1][1] == 4
    @test autodiff(Forward, f13, Duplicated(2.0, 1.0))[1] == 4

    f14(x) = x * cmp(x, 3)
    @test autodiff(Reverse, f14, Active, Active(2.0))[1][1] == -1
    @test autodiff(Forward, f14, Duplicated(2.0, 1.0))[1] == -1

    f15(x) = x * argmax([1.0, 3.0, 2.0])
    @test autodiff(Reverse, f15, Active, Active(3.0))[1][1] == 2
    @test autodiff(Forward, f15, Duplicated(3.0, 1.0))[1] == 2

    f16(x) = evalpoly(2, (1, 2, x))
    @test autodiff(Reverse, f16, Active, Active(3.0))[1][1] == 4
    @test autodiff(Forward, f16, Duplicated(3.0, 1.0))[1] == 4

    f17(x) = @evalpoly(2, 1, 2, x)
    @test autodiff(Reverse, f17, Active, Active(3.0))[1][1] == 4
    @test autodiff(Forward, f17, Duplicated(3.0, 1.0))[1] == 4

    f18(x) = widemul(x, 5.0f0)
    @test autodiff(Reverse, f18, Active, Active(2.0f0))[1][1] == 5
    @test autodiff(Forward, f18, Duplicated(2.0f0, 1.0f0))[1] == 5

    f19(x) = copysign(x, -x)
    @test autodiff(Reverse, f19, Active, Active(2.0))[1][1] == -1
    @test autodiff(Forward, f19, Duplicated(2.0, 1.0))[1] == -1

    f20(x) = sum([ifelse(i > 5, i, zero(i)) for i in [x, 2x, 3x, 4x]])
    @test autodiff(Reverse, f20, Active, Active(2.0))[1][1] == 7
    @test autodiff(Forward, f20, Duplicated(2.0, 1.0))[1] == 7

    function f21(x)
        nt = (a = x, b = 2x, c = 3x)
        return nt.c
    end
    @test autodiff(Reverse, f21, Active, Active(2.0))[1][1] == 3
    @test autodiff(Forward, f21, Duplicated(2.0, 1.0))[1] == 3

    f22(x) = sum(fill(x, (3, 3)))
    @test autodiff(Reverse, f22, Active, Active(2.0))[1][1] == 9
    @test autodiff(Forward, f22, Duplicated(2.0, 1.0))[1] == 9

    function f23(x)
        a = similar(rand(3, 3))
        fill!(a, x)
        return sum(a)
    end
    @test autodiff(Reverse, f23, Active, Active(2.0))[1][1] == 9
    @test autodiff(Forward, f23, Duplicated(2.0, 1.0))[1] == 9

    function f24(x)
        try
            return 3x
        catch
            return 2x
        end
    end
    @test autodiff(Reverse, f24, Active, Active(2.0))[1][1] == 3
    @test autodiff(Forward, f24, Duplicated(2.0, 1.0))[1] == 3

    function f25(x)
        try
            sqrt(-1.0)
            return 3x
        catch
            return 2x
        end
    end
    @test autodiff(Reverse, f25, Active, Active(2.0))[1][1] == 2
    @test autodiff(Forward, f25, Duplicated(2.0, 1.0))[1] == 2

    f26(x) = circshift([1.0, 2x, 3.0], 1)[end]
    @test autodiff(Reverse, f26, Active, Active(2.0))[1][1] == 2
    @test autodiff(Forward, f26, Duplicated(2.0, 1.0))[1] == 2

    f27(x) = repeat([x 3x], 3)[2, 2]
    @test autodiff(Reverse, f27, Active, Active(2.0))[1][1] == 3
    @test autodiff(Forward, f27, Duplicated(2.0, 1.0))[1] == 3

    f28(x) = x * sum(trues(4, 3))
    @test autodiff(Reverse, f28, Active, Active(2.0))[1][1] == 12
    @test autodiff(Forward, f28, Duplicated(2.0, 1.0))[1] == 12

    f29(x) = sum(Set([1.0, x, 2x, x]))
    @static if VERSION ≥ v"1.11-"
        @test autodiff(set_runtime_activity(Reverse), f29, Active, Active(2.0))[1][1] == 3
        @test autodiff(set_runtime_activity(Forward), f29, Duplicated(2.0, 1.0))[1] == 3
    else
        @test autodiff(Reverse, f29, Active, Active(2.0))[1][1] == 3
        @test autodiff(Forward, f29, Duplicated(2.0, 1.0))[1] == 3
    end

    f30(x) = reverse([x 2.0 3x])[1]
    @test autodiff(Reverse, f30, Active, Active(2.0))[1][1] == 3
    @test autodiff(Forward, f30, Duplicated(2.0, 1.0))[1] == 3
end

@testset "Taylor series tests" begin

    # Taylor series for `-log(1-x)`
    # eval at -log(1-1/2) = -log(1/2)
    function euroad(f::T) where {T}
        g = zero(T)
        for i in 1:(10^7)
            g += f^i / i
        end
        return g
    end

    euroad′(x) = first(autodiff(Reverse, euroad, Active, Active(x)))[1]

    @test euroad(0.5) ≈ -log(0.5) # -log(1-x)
    @test euroad′(0.5) ≈ 2.0 # d/dx -log(1-x) = 1/(1-x)
    test_scalar(euroad, 0.5)
end
@testset "Statistics" begin
    f1(x) = var([x, 2.0, 3.0])
    @test autodiff(Reverse, f1, Active, Active(0.0))[1][1] ≈ -5 / 3
    @test autodiff(Forward, f1, Duplicated(0.0, 1.0))[1] ≈ -5 / 3

    f2(x) = varm([x, 2.0, 3.0], 5 / 3)
    @test autodiff(Reverse, f2, Active, Active(0.0))[1][1] ≈ -5 / 3
    @test autodiff(Forward, f2, Duplicated(0.0, 1.0))[1] ≈ -5 / 3

    f3(x) = std([x, 2.0, 3.0])
    @test autodiff(Reverse, f3, Active, Active(0.0))[1][1] ≈ -0.54554472559
    @test autodiff(Forward, f3, Duplicated(0.0, 1.0))[1] ≈ -0.54554472559

    f4(x) = stdm([x, 2.0, 3.0], 5 / 3)
    @test autodiff(Reverse, f4, Active, Active(0.0))[1][1] ≈ -0.54554472559
    @test autodiff(Forward, f4, Duplicated(0.0, 1.0))[1] ≈ -0.54554472559

    f5(x) = cor([2.0, x, 1.0], [1.0, 2.0, 3.0])
    @test autodiff(Reverse, f5, Active, Active(4.0))[1][1] ≈ 0.1169024412
    @test autodiff(Forward, f5, Duplicated(4.0, 1.0))[1] ≈ 0.1169024412

    f6(x) = cov([2.0, x, 1.0])
    @test autodiff(Reverse, f6, Active, Active(4.0))[1][1] ≈ 5 / 3
    @test autodiff(Forward, f6, Duplicated(4.0, 1.0))[1] ≈ 5 / 3

    f7(x) = median([2.0, 1.0, x])
    @test autodiff(Reverse, f7, Active, Active(1.5))[1][1] == 1
    @test autodiff(Forward, f7, Duplicated(1.5, 1.0))[1] == 1
    @test autodiff(Reverse, f7, Active, Active(2.5))[1][1] == 0
    @test autodiff(Forward, f7, Duplicated(2.5, 1.0))[1] == 0

    f8(x) = middle([2.0, x, 1.0])
    @test autodiff(Reverse, f8, Active, Active(2.5))[1][1] == 0.5
    @test autodiff(Forward, f8, Duplicated(2.5, 1.0))[1] == 0.5
    @test autodiff(Reverse, f8, Active, Active(1.5))[1][1] == 0
    @test autodiff(Forward, f8, Duplicated(1.5, 1.0))[1] == 0

    f9(x) = sum(quantile([1.0, x], [0.5, 0.7]))
    @test autodiff(Reverse, f9, Active, Active(2.0))[1][1] == 1.2
    @test autodiff(Forward, f9, Duplicated(2.0, 1.0))[1] == 1.2
end

@testset "hvcat_fill" begin
    if isdefined(Base, :hvcat_fill!)
        ar = Matrix{Float64}(undef, 2, 3)
        dar = [1.0 2.0 3.0; 4.0 5.0 6.0]

        res = first(Enzyme.autodiff(Reverse, Base.hvcat_fill!, Const, Duplicated(ar, dar), Active((1, 2.2, 3, 4.4, 5, 6.6))))

        @test res[2][1] == 0
        @test res[2][2] ≈ 2.0
        @test res[2][3] ≈ 0
        @test res[2][4] ≈ 4.0
        @test res[2][5] ≈ 0
        @test res[2][6] ≈ 6.0
    end
end

function named_deepcopy(x, nt)
    nt2 = deepcopy(nt)
    return nt2.a + x[1]
end

@testset "Deepcopy" begin
    nt = (a = 0.0,)
    x = [0.5]

    @test Enzyme.gradient(Forward, named_deepcopy, x, Const(nt))[1] ≈ [1.0]
    @test Enzyme.gradient(Reverse, named_deepcopy, x, Const(nt))[1] ≈ [1.0]
end

@testset "Duplicated" begin
    x = Ref(1.0)
    y = Ref(2.0)

    ∇x = Ref(0.0)
    ∇y = Ref(0.0)

    autodiff(Reverse, (a, b) -> a[] * b[], Active, Duplicated(x, ∇x), Duplicated(y, ∇y))

    @test ∇y[] == 1.0
    @test ∇x[] == 2.0
end

@testset "Nested Type Error" begin
    nested_f(x) = sum(tanh, x)

    function nested_df!(dx, x)
        make_zero!(dx)
        autodiff_deferred(Reverse, Const(nested_f), Active, Duplicated(x, dx))
        return nothing
    end

    function nested_hvp!(hv, v, x)
        make_zero!(hv)
        autodiff(Forward, nested_df!, Const, Duplicated(make_zero(x), hv), Duplicated(x, v))
        return nothing
    end

    x = [0.5]

    # primal: sanity check
    @test nested_f(x) ≈ sum(tanh, x)

    # gradient: works
    dx = make_zero(x)
    nested_df!(dx, x)

    @test dx ≈ (sech.(x) .^ 2)

    v = first(onehot(x))
    hv = make_zero(v)
    nested_hvp!(hv, v, x)
    @test hv ≈ [-2 * tanh(0.5) * sech(0.5)^2]
end

const CONST_VAL = 2.0
f_const_global(x) = x^2 * CONST_VAL

MUTABLE_VAL = 2.0
f_mutable_global(x) = x^2 * MUTABLE_VAL

TYPED_VAL::Float64 = 2.0
f_typed_global(x) = x^2 * TYPED_VAL

@testset "Globals" begin
    @test Enzyme.autodiff(Reverse, f_const_global, Active, Active(3.0))[1][1] ≈ 12.0
    @test Enzyme.autodiff(Reverse, f_mutable_global, Active, Active(3.0))[1][1] ≈ 12.0
    @test Enzyme.autodiff(Reverse, f_typed_global, Active, Active(3.0))[1][1] ≈ 12.0
end

const GLOB_DICT_3311 = Dict{Int, Int}()
function f_glob_dict_3311(x)
    get(GLOB_DICT_3311, 1, nothing)
    GLOB_DICT_3311[1] = 2
    get(GLOB_DICT_3311, 1, nothing)
    return x
end

@testset "Global Dict mutation and constant folding" begin
    empty!(GLOB_DICT_3311)
    res = Enzyme.autodiff(Forward, f_glob_dict_3311, Duplicated(1.0, 1.0))[1]
    @test res ≈ 1.0
end

# A derivative compiled into another one refers to the Dict's fields by their literal addresses.
# Folding those loads would keep the memories the Dict had at compile time.
const GLOB_DICT_NESTED = Dict{Int, Float64}()
f_glob_dict_nested(x) = x^2 * get(GLOB_DICT_NESTED, 1, 1.0)
df_glob_dict_nested(x) = autodiff_deferred(Reverse, Const(f_glob_dict_nested), Active, Active(x))[1][1]

@testset "Global Dict that grows after a nested derivative is compiled" begin
    @test autodiff(Forward, df_glob_dict_nested, Duplicated(3.0, 1.0))[1] ≈ 2.0
    # enough entries for the Dict to replace its memories on every Julia version
    for k in 1:100
        GLOB_DICT_NESTED[k] = 2.0
    end
    @test autodiff(Forward, df_glob_dict_nested, Duplicated(3.0, 1.0))[1] ≈ 4.0
end

using LinearAlgebra

struct WrapJ11{T, V}
    ρ::T
    λQ::V
end

function combined_j11(d::WrapJ11, p::Vector{Float64}, z::Vector{ComplexF64})
    N = length(d.λQ)
    ld = sum(log, d.λQ)
    cp = abs(dot(z, z))
    return d.ρ * ld - N * 0.5 + cp + @inbounds p[1]
end

const Z_DATA_J11 = ComplexF64[1.0 + 1.0im]
const LAMBDA_J11 = [2.0]

@testset "Julia 1.11 generic_setup" begin
    p0 = [1.0]
    ρ0 = 1.5
    dp = zero(p0)

    res = Enzyme.autodiff(
        set_runtime_activity(Enzyme.Reverse),
        Const((p, ρ, z) -> combined_j11(WrapJ11(ρ, LAMBDA_J11), p, z)), Active,
        Duplicated(p0, dp), Active(ρ0), Const(Z_DATA_J11)
    )

    @test res[1][2] ≈ log(2.0)
end

struct LJ_3206
    cutoff::Float32
    use_neighbors::Bool
end

struct CRF_3206
    cutoff::Float32
    use_neighbors::Bool
end

use_neighbors_3206(inter) = inter.use_neighbors

mutable struct Sys_3206{P}
    sigma::Float32
    inters::P
end

@inline force_3206(::LJ_3206, sys) = sys.sigma
@inline force_3206(::CRF_3206, sys) = 1.0f0

@inline sum_forces_3206(inters::Tuple{T}, sys) where {T} = force_3206(inters[1], sys)
@inline sum_forces_3206(inters::Tuple, sys) =
    force_3206(first(inters), sys) + sum_forces_3206(Base.tail(inters), sys)

function loss_3206(sigma, inters)
    sys = Sys_3206(sigma, inters)
    inters_nl = filter(use_neighbors_3206, sys.inters)
    return sum_forces_3206(inters_nl, sys)
end

@testset "filter tuple" begin
    inters = (LJ_3206(1.2f0, true), CRF_3206(2.3f0, true))
    res = autodiff(set_runtime_activity(Reverse), loss_3206, Active, Active(0.4f0), Const(inters))
    @test res[1][1] ≈ 1.0f0
end

struct ReverseLossCallback_BCM{S, B}
    sol::S
    buffer::B
end

struct PresetTimeCallback_BCM{T, A}
    times::T
    affect!::A
end

struct CallbackSet_BCM{C}
    callbacks::C
end

function separate_nonunique_bcm(t)
    duplicates = filter(Returns(false), [(0.0, 1)])
    occurrences = last.(duplicates)
    duplicate_times = isempty(occurrences) ? nothing : [[0.0]]
    return t, duplicate_times
end

make_buffer_bcm(::Val{:none}) = nothing
make_buffer_bcm(::Val{:vector}) = Float64[]

function generate_callbacks_bcm(solution_value, isdae, times, buffer_val)
    t, duplicate_times = separate_nonunique_bcm(times)
    solution = isdae ? solution_value : nothing
    buffer = make_buffer_bcm(buffer_val)

    cb = PresetTimeCallback_BCM(
        times,
        ReverseLossCallback_BCM(solution, buffer)
    )

    cb_set = if duplicate_times !== nothing
        cb_duplicate = PresetTimeCallback_BCM(
            duplicate_times[1],
            ReverseLossCallback_BCM(solution, cb.affect!.buffer)
        )
        CallbackSet_BCM((cb, nothing, cb_duplicate))
    else
        CallbackSet_BCM((cb, nothing))
    end

    return cb_set, duplicate_times
end

function differentiate_bcm(buffer_val)
    solution = [0.5]
    times = collect(range(0.0, 1.0, length = 5))

    return Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Forward),
        Enzyme.Const(generate_callbacks_bcm),
        Enzyme.Const(solution),
        Enzyme.Const(false),
        Enzyme.Duplicated(times, ones(length(times))),
        Enzyme.Const(buffer_val)
    )
end

@testset "OverrideBCMaterialize nothing propagation" begin
    # Test Val(:none) (works previously)
    res_none = differentiate_bcm(Val(:none))
    @test res_none !== nothing

    # Test Val(:vector) (previously failed on 1.11 with IllegalTypeAnalysisException)
    res_vector = differentiate_bcm(Val(:vector))
    @test res_vector !== nothing
end

# Two broadcast arguments whose element-type queries each spawn an inference
# frame, with the second callee calling back into the first. On Julia 1.13 the
# broadcast rewrite used to die in `Compiler.merge_call_chain!` with
# `TypeError: typeassert expected InferenceState, got Nothing` (Comrade
# integration test, #3545).
bc_sibling_h(x) = x * 2
bc_sibling_k(x) = bc_sibling_h(x) + 1
bc_sibling_g(a, b) = a + b
bc_sibling_f(x) = sum(bc_sibling_g.(bc_sibling_h.(x), bc_sibling_k.(x)))

bc_mutual_h(x) = x > 0 ? x * 2 : bc_mutual_k(-x)
bc_mutual_k(x) = x < 0 ? bc_mutual_h(-x) : x + 1
bc_mutual_f(x) = sum(bc_sibling_g.(bc_mutual_h.(x), bc_mutual_k.(x)))

@testset "Broadcast eltype inference with sibling frames" begin
    @test Enzyme.gradient(Reverse, bc_sibling_f, [1.0, 2.0])[1] ≈ [4.0, 4.0]
    @test Enzyme.gradient(Forward, bc_sibling_f, [1.0, 2.0])[1] ≈ [4.0, 4.0]
    @test Enzyme.gradient(Reverse, bc_mutual_f, [1.0, 2.0])[1] ≈ [3.0, 3.0]
    @test Enzyme.gradient(Forward, bc_mutual_f, [1.0, 2.0])[1] ≈ [3.0, 3.0]
end


# Issue #2464: `uv_random` (behind `Random.RandomDevice` and `UUIDs.uuid4`) must be
# known to be inactive and not to free memory, otherwise reverse mode fails with
# "No create nofree of empty function (uv_random)".
function rand_device(x::Float64, out::Vector{UInt64})
    out[1] = rand(Random.RandomDevice(), UInt64)
    return x * 2.0
end

@static if VERSION >= v"1.11"
    @testset "uv_random via RandomDevice" begin
        out = [UInt64(0)]
        @test Enzyme.autodiff(Forward, rand_device, Duplicated(2.0, 1.0), Const(out)) == (2.0,)
        @test Enzyme.autodiff(Reverse, rand_device, Active(2.0), Const(out)) == ((2.0, nothing),)
    end
end

# Issue #2464: `uuid4()` masks a `UInt128` with the RFC 4122 version/variant
# constant, which does not fit in 64 bits. Type analysis used to sign-extend it
# and abort the process (fixed in EnzymeAD/Enzyme#3205, Enzyme_jll 0.0.293).
function make_uuid4(x::Float64, out::Vector{UUIDs.UUID})
    out[1] = UUIDs.uuid4()
    return x * 2.0
end

@testset "uuid4 i128 mask" begin
    out = [UUIDs.UUID(0)]
    @test Enzyme.autodiff(Forward, make_uuid4, Duplicated(2.0, 1.0), Const(out)) == (2.0,)
    @test out[1] != UUIDs.UUID(0)
    @test Enzyme.autodiff(Reverse, make_uuid4, Active(2.0), Const(out)) == ((2.0, nothing),)
end

# Issue #3868: on Julia 1.13.2+, copying small float tuples into a mutable struct
# is lowered via integer chunks (load i64 / store i64) and packed via SROA
# (zext + shl + or disjoint). Differentiating the packed integer requires handling
# the disjoint `or`.
mutable struct Prob3868
    tspan::Tuple{Float32, Float32}
end
make3868(t) = Prob3868((t[1], t[2]))
f3868(a, b) = (p = Base.inferencebarrier(make3868)((a, b))::Prob3868; p.tspan[1] * p.tspan[2])

@testset "Packed float tuple in mutable struct (issue #3868)" begin
    @test autodiff(Reverse, f3868, Active, Active(2.0f0), Active(3.0f0)) == ((3.0f0, 2.0f0),)
    @test autodiff(Forward, f3868, Duplicated, Duplicated(2.0f0, 1.0f0), Const(3.0f0))[1] ≈ 3.0f0
    @test autodiff(Forward, f3868, Duplicated, Const(2.0f0), Duplicated(3.0f0, 1.0f0))[1] ≈ 2.0f0
end

const ARITH_CONST_MATRIX = [1.0 2.0 3.0; 4.0 5.0 6.0]
const ARITH_CONST_COLUMN = reshape([1.0, 2.0], 2, 1)
arith_add_const(x) = sum(x + ARITH_CONST_MATRIX)
arith_sub_const(x) = sum(ARITH_CONST_MATRIX - x)
arith_add3_const(x) = sum(x + ARITH_CONST_MATRIX + ARITH_CONST_MATRIX)
arith_sub_reshape(v) = sum(ARITH_CONST_COLUMN - v)

# Since Julia 1.14, `+` and `-` of two `Array`s use `map`. That gave an
# EnzymeRuntimeActivityError if one array was active and one was constant.
@testset "Array arithmetic with a constant array" begin
    x = [0.5 1.5 2.5; 3.5 4.5 5.5]
    v = [0.5, 1.5]
    for mode in (Forward, Reverse)
        @test Enzyme.gradient(mode, arith_add_const, x)[1] == fill(1.0, 2, 3)
        @test Enzyme.gradient(mode, arith_sub_const, x)[1] == fill(-1.0, 2, 3)
        @test Enzyme.gradient(mode, arith_add3_const, x)[1] == fill(1.0, 2, 3)
        @test Enzyme.gradient(mode, arith_sub_reshape, v)[1] == fill(-1.0, 2)
    end
end
