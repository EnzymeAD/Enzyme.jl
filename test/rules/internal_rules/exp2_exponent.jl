using Enzyme
using Test

@testset "exp2(::Integer) and exponent" begin
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.exp2), Int64})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.exp2), Int32})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.exp2), UInt64})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.exp2), BigInt})
    @test !EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.exp2), Float64})
    @test !EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.exp2), Float32})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.exponent), Float64})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.exponent), Float32})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.exponent), Float16})
    @static if isdefined(Base.Math, :_exponent_finite_nonzero)
        @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.Math._exponent_finite_nonzero), Float64})
        @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Base.Math._exponent_finite_nonzero), Float32})
    end

    # Floating-point exp2 must remain active
    @test autodiff(Forward, exp2, Duplicated(2.5, 1.0))[1] ≈ exp2(2.5) * log(2.0)
    @test autodiff(Reverse, exp2, Active(2.5))[1][1] ≈ exp2(2.5) * log(2.0)
    @test autodiff(Forward, exp2, Duplicated(2.5f0, 1.0f0))[1] ≈ exp2(2.5f0) * log(2.0f0)
    @test autodiff(Reverse, exp2, Active(2.5f0))[1][1] ≈ exp2(2.5f0) * log(2.0f0)

    # Integer exp2: normal, subnormal, overflow, signed/unsigned, Bool
    f_exp2(x, k) = x * exp2(k)
    for k in (
            Int64(-1075), Int64(-1050), Int64(-1025), Int64(0), Int64(5), Int64(1024),
            Int32(-1025), Int32(3), Int128(-1025), Int128(3), UInt64(5), UInt32(3), true, false,
        )
        expected = exp2(k)
        @test autodiff(Forward, f_exp2, Duplicated(2.5, 1.0), Const(k))[1] === expected
        bd = autodiff(Forward, f_exp2, BatchDuplicated(2.5, (1.0, 2.0)), Const(k))[1]
        @test bd[1] === expected && bd[2] === 2.0 * expected
        @test autodiff(Reverse, f_exp2, Active(2.5), Const(k))[1][1] === expected
    end

    # exp2(exponent(x)) across Float64, Float32, Float16 including subnormals and large values
    f_exp2_exp(x) = x * oftype(x, exp2(exponent(x)))
    for x in (2.5, -3.75, 1.0e-315, 1.0e200, 2.5f0, -3.75f0, 1.0f-40, Float16(2.5))
        expected = oftype(x, exp2(exponent(x)))
        @test autodiff(Forward, f_exp2_exp, Duplicated(x, one(x)))[1] ≈ expected
        bd = autodiff(Forward, f_exp2_exp, BatchDuplicated(x, (one(x), oftype(x, 2))))[1]
        @test bd[1] ≈ expected && bd[2] ≈ oftype(x, 2) * expected
        @test autodiff(Reverse, f_exp2_exp, Active(x))[1][1] ≈ expected
    end

    # Direct top-level differentiation
    @test autodiff(ForwardWithPrimal, exp2, Duplicated, Const(3)) === (0.0, 8.0)
    @test autodiff(ForwardWithPrimal, exponent, Const, Duplicated(2.5, 1.0)) === (1,)
    @test autodiff(Reverse, exponent, Const, Active(2.5))[1][1] === 0.0

    # Internal non-throwing helper
    @static if isdefined(Base.Math, :_exponent_finite_nonzero)
        f_efn(x) = x * exp2(Base.Math._exponent_finite_nonzero(x))
        @test autodiff(Forward, f_efn, Duplicated(2.5, 1.0))[1] === 2.0
        @test autodiff(Reverse, f_efn, Active(2.5))[1][1] === 2.0
    end

    # DomainError on exponent(0.0) is preserved
    @test_throws DomainError autodiff(Forward, f_exp2_exp, Duplicated(0.0, 1.0))
    @test_throws DomainError autodiff(Reverse, f_exp2_exp, Active(0.0))

    # Reverse mode inside a loop
    function loop_exp2(xs)
        s = 0.0
        for i in eachindex(xs)
            s += xs[i] * exp2(exponent(xs[i]))
        end
        return s
    end
    xs = [1.5, 3.5, 0.25, 1.0e-315]
    dxs = zero(xs)
    autodiff(Reverse, loop_exp2, Active, Duplicated(xs, dxs))
    @test dxs == [exp2(exponent(x)) for x in xs]
end
