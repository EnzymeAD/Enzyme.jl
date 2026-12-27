using Enzyme
using EnzymeTestUtils
using FiniteDifferences
using Test

@testset "BigFloat arithmetic" begin
    a = BigFloat(1.234)
    da = BigFloat(-0.23)
    b = BigFloat(0.56)
    db = BigFloat(0.27)
    af64 = 1.234 # for testing mixed methods
    daf64 = -0.23 # for testing mixed methods
    bf64 = 0.56 # for testing mixed methods
    dbf64 = 0.27 # for testing mixed methods

    @test autodiff(Enzyme.Forward, BigFloat, Duplicated)[:1] isa BigFloat
    @test autodiff(Enzyme.Forward, zero, Duplicated, Const(BigFloat))[:1] ≈ 0

    @test autodiff(Enzyme.Forward, +, Duplicated, Duplicated(a, da), Duplicated(b, db))[:1] ≈ da + db
    @test autodiff(Enzyme.Forward, +, Duplicated, Duplicated(a, da), Duplicated(bf64, dbf64))[:1] ≈ da + dbf64
    @test autodiff(Enzyme.Forward, -, Duplicated, Duplicated(a, da))[:1] ≈ -da
    @test autodiff(Enzyme.Forward, -, Duplicated, Duplicated(a, da), Duplicated(b, db))[:1] ≈ da - db
    @test autodiff(Enzyme.Forward, -, Duplicated, Duplicated(a, da), Duplicated(bf64, dbf64))[:1] ≈ da - dbf64
    @test autodiff(Enzyme.Forward, *, Duplicated, Duplicated(a, da), Duplicated(b, db))[:1] ≈ b * da + a * db
    @test autodiff(Enzyme.Forward, *, Duplicated, Duplicated(a, da), Duplicated(bf64, dbf64))[:1] ≈ bf64 * da + a * dbf64
    @test autodiff(Enzyme.Forward, /, Duplicated, Duplicated(a, da), Duplicated(b, db))[:1] ≈ da / b - db * a / b^2
    @test autodiff(Enzyme.Forward, /, Duplicated, Duplicated(a, da), Duplicated(bf64, dbf64))[:1] ≈ da / bf64 - dbf64 * a / bf64^2

    @test autodiff(Enzyme.Forward, inv, Duplicated, Duplicated(a, da))[:1] ≈ -(one(BigFloat) / a^2) * da
    @test autodiff(Enzyme.Forward, sin, Duplicated, Duplicated(a, da))[:1] ≈ cos(a) * da
    @test autodiff(Enzyme.Forward, cos, Duplicated, Duplicated(a, da))[:1] ≈ -sin(a) * da
    @test autodiff(Enzyme.Forward, tan, Duplicated, Duplicated(a, da))[:1] ≈ autodiff(Enzyme.Forward, tan, Duplicated, Duplicated(af64, daf64))[1]
end

@testset "BigFloat integer constructors" begin
    a = BigFloat(1.234)
    da = BigFloat(-0.23)

    # BigFloat(::Clong) / BigFloat(::Culong) construct a constant, so the shadow is zero
    @test autodiff(Enzyme.Forward, BigFloat, Duplicated, Const(2))[:1] ≈ 0
    @test autodiff(Enzyme.Forward, BigFloat, Duplicated, Const(UInt(2)))[:1] ≈ 0

    # ... but the primal value must still be right, and propagate through arithmetic
    mul2(x) = x * BigFloat(2)
    @test autodiff(Enzyme.Forward, mul2, Duplicated, Duplicated(a, da))[:1] ≈ 2 * da
    umul2(x) = x * BigFloat(UInt(2))
    @test autodiff(Enzyme.Forward, umul2, Duplicated, Duplicated(a, da))[:1] ≈ 2 * da

    # on Windows `Clong === Int32`, so `BigFloat(::Int64)` takes the generic
    # `Integer -> BigInt` path; `Int128` and `BigInt` exercise it on every platform
    @test autodiff(Enzyme.Forward, BigFloat, Duplicated, Const(Int128(2)))[:1] ≈ 0
    @test autodiff(Enzyme.Forward, BigFloat, Duplicated, Const(big(2)))[:1] ≈ 0
    i128mul2(x) = x * BigFloat(Int128(2))
    @test autodiff(Enzyme.Forward, i128mul2, Duplicated, Duplicated(a, da))[:1] ≈ 2 * da
    dres = autodiff(Enzyme.Forward, i128mul2, BatchDuplicated, BatchDuplicated(a, (da, 2da)))[1]
    @test dres[1] ≈ 2 * da
    @test dres[2] ≈ 4 * da

    # the constructor also has to keep working under a non-default precision
    setprecision(BigFloat, 512) do
        @test precision(BigFloat(3)) == 512
        mul3(x) = x * BigFloat(3)
        @test autodiff(Enzyme.Forward, mul3, Duplicated, Duplicated(a, da))[:1] ≈ 3 * da
    end

    # `eps(::Type{BigFloat})` is `nextfloat(BigFloat(1)) - BigFloat(1)`, so it goes
    # through the integer constructor; without a rule this fails to compile.
    # NOTE: using the result of `eps(BigFloat)` in an *active* position (e.g.
    # `x * eps(BigFloat)`) still segfaults -- Enzyme miscompiles the BigFloat
    # construction inside `nextfloat`/`_duplicate` when it has to differentiate it.
    epsconst(x) = x * x + zero(eps(BigFloat))
    @test autodiff(Enzyme.Forward, epsconst, Duplicated, Duplicated(a, da))[:1] ≈ 2 * a * da

    function eps_store!(out, one_bf)
        out[1] = eps(BigFloat)
        out[2] = nextfloat(one_bf)
        out[3] = prevfloat(one_bf)
        return nothing
    end
    one_bf = BigFloat(1.0)
    out = Vector{BigFloat}(undef, 3)
    autodiff(Enzyme.Forward, Const(eps_store!), Const(out), Const(one_bf))
    @test out[1] == eps(BigFloat)
    @test out[2] == nextfloat(one_bf)
    @test out[3] == prevfloat(one_bf)
end

@testset "BigFloat tryparse / parse and IEEEFloat conversions" begin
    a = BigFloat(1.234)
    da = BigFloat(-0.23)

    parse_mul(x) = x * parse(BigFloat, "2.5")
    @test autodiff(Enzyme.Forward, parse_mul, Duplicated, Duplicated(a, da))[:1] ≈ BigFloat(2.5) * da
    dres = autodiff(Enzyme.Forward, parse_mul, BatchDuplicated, BatchDuplicated(a, (da, 2da)))[1]
    @test dres[1] ≈ BigFloat(2.5) * da
    @test dres[2] ≈ BigFloat(5.0) * da

    str_ctor_mul(x) = x * BigFloat("2.5")
    @test autodiff(Enzyme.Forward, str_ctor_mul, Duplicated, Duplicated(a, da))[:1] ≈ BigFloat(2.5) * da

    # Mixing parsed BigFloat with active BigFloat in a Vector without runtime activity
    vec_parsed(x) = (v = BigFloat[parse(BigFloat, "2.5"), x]; v[1] * v[2])
    @test autodiff(Enzyme.Forward, vec_parsed, Duplicated, Duplicated(a, da))[1] ≈ BigFloat(2.5) * da

    # DiffEqCallbacks._quadrature_table pattern: setprecision + parse(BigFloat, s) + Float32 conversion
    rows = [["-5.77350269189625764509148780501957455647601751270126876018602326483977672302933345694e-01", "0.5"]]
    function qtable_scale(x::Float32)
        tab = setprecision(BigFloat, 288) do
            [BigFloat[parse(BigFloat, s) for s in row] for row in rows]
        end
        f32 = [Float32.(row) for row in tab]
        return x * f32[1][1]
    end
    expected = Float32(-1 / sqrt(3))
    @test autodiff(Enzyme.Forward, qtable_scale, Duplicated(1.0f0, 1.0f0))[1] ≈ expected
    @test autodiff(set_runtime_activity(Enzyme.Forward), qtable_scale, Duplicated(1.0f0, 1.0f0))[1] ≈ expected
    d2 = autodiff(Enzyme.Forward, qtable_scale, BatchDuplicated(1.0f0, (1.0f0, 2.0f0)))[1]
    @test d2[1] ≈ expected
    @test d2[2] ≈ 2 * expected
    @test autodiff(Enzyme.Reverse, qtable_scale, Active, Active(1.0f0))[1][1] ≈ expected
    @test autodiff(set_runtime_activity(Enzyme.Reverse), qtable_scale, Active, Active(1.0f0))[1][1] ≈ expected

    # Failed tryparse returning nothing and Const return
    tryparse_fail(x) = tryparse(BigFloat, "not_a_number") === nothing ? 2.0 * x : 3.0 * x
    @test autodiff(Enzyme.Forward, tryparse_fail, Duplicated(1.0, 1.0))[1] == 2.0
    @test autodiff(Enzyme.Reverse, tryparse_fail, Active, Active(1.0))[1][1] == 2.0

    parse_unused(x) = (parse(BigFloat, "1.5"); 3.0 * x)
    @test autodiff(Enzyme.Forward, parse_unused, Duplicated(1.0, 1.0))[1] == 3.0
    @test autodiff(Enzyme.Reverse, parse_unused, Active, Active(1.0))[1][1] == 3.0

    # Preserves custom precision on shadow (width 1 and batched)
    sh = autodiff(Enzyme.Forward, s -> parse(BigFloat, s; precision = 288), Duplicated, Const("1.25"))[1]
    @test precision(sh) == 288
    @test sh == 0
    sh2 = autodiff(
        Enzyme.Forward,
        (s, _) -> parse(BigFloat, s; precision = 288),
        BatchDuplicated,
        Const("1.25"),
        BatchDuplicated(1.0, (1.0, 2.0)),
    )[1]
    @test precision(sh2[1]) == 288 && precision(sh2[2]) == 288 && sh2[1] !== sh2[2]

    # IEEEFloat(::BigFloat) conversions (Forward & Reverse, width 1 & batched, Const, RA, RoundingMode)
    for T in (Float16, Float32, Float64)
        @test autodiff(Enzyme.Forward, x -> T(x), Duplicated(BigFloat(1.5), BigFloat(2.25)))[1] == T(2.25)
        @test autodiff(Enzyme.Forward, x -> T(x), Const(BigFloat(1.5)))[1] == zero(T)
        d2t = autodiff(Enzyme.Forward, x -> T(x), BatchDuplicated(BigFloat(1.5), (BigFloat(2.0), BigFloat(-3.0))))[1]
        @test d2t[1] == T(2.0) && d2t[2] == T(-3.0)

        # Directed rounding applies to primal, not linearly scaled tangent
        tiny = BigFloat(eps(T)) / BigFloat(16)
        df, pr = autodiff(Enzyme.ForwardWithPrimal, x -> T(x, RoundUp), Duplicated(BigFloat(1.0) + tiny, -tiny))
        @test pr == nextfloat(one(T))
        @test df == T(-tiny)

        # Width-1 Reverse
        dx = BigFloat(0.0)
        autodiff(Enzyme.Reverse, x -> T(x), Active, Duplicated(BigFloat(1.5), dx))
        @test dx == BigFloat(1.0)

        # Reverse with RoundingMode
        dx_r = BigFloat(0.0)
        autodiff(Enzyme.Reverse, x -> T(x, RoundDown), Active, Duplicated(BigFloat(1.5), dx_r))
        @test dx_r == BigFloat(1.0)

        # Batched Reverse (width 2) with both equal and distinct per-lane adjoint seeds
        bf_in = BigFloat(1.5)
        dx1, dx2 = BigFloat(0.0), BigFloat(0.0)
        autodiff(Enzyme.Reverse, x -> T(x), Active, BatchDuplicated(bf_in, (dx1, dx2)))
        @test dx1 == BigFloat(1.0) && dx2 == BigFloat(1.0)

        dx_b1, dx_b2 = BigFloat(0.0), BigFloat(0.0)
        out_b = T[zero(T)]
        dout_b1 = T[T(3.0)]
        dout_b2 = T[T(-2.0)]
        autodiff(
            Enzyme.Reverse,
            (out, x) -> (out[1] = T(x); nothing),
            BatchDuplicated(out_b, (dout_b1, dout_b2)),
            BatchDuplicated(bf_in, (dx_b1, dx_b2)),
        )
        @test dx_b1 == BigFloat(3.0) && dx_b2 == BigFloat(-2.0)

        # Runtime activity: aliased shadow must not be mutated
        x_const = BigFloat(1.5)
        autodiff(set_runtime_activity(Enzyme.Reverse), x -> T(x), Active, Duplicated(x_const, x_const))
        @test x_const == BigFloat(1.5)
        @test autodiff(set_runtime_activity(Enzyme.Forward), x -> T(x), Duplicated(x_const, x_const))[1] == zero(T)
    end
end
