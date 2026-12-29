using Enzyme
using EnzymeTestUtils
import Random
using Test

@testset "hypot rules" begin
    @testset "forward" begin
        @testset for RT in (Const, DuplicatedNoNeed, Duplicated),
                Tx in (Const, Duplicated),
                Ty in (Const, Duplicated),
                Tz in (Const, Duplicated),
                Txs in (Const, Duplicated)

            x, y, z, xs = 2.0, 3.0, 5.0, 17.0
            test_forward(hypot, RT, (x, Tx), (y, Ty))
            test_forward(hypot, RT, (x, Tx), (y, Ty), (z, Tz))
            test_forward(hypot, RT, (x, Tx), (y, Ty), (z, Tz), (xs, Txs))

            x, y, z, xs = 2.0 + 7.0im, 3.0 + 11.0im, 5.0 + 13.0im, 17.0 + 19.0im
            test_forward(hypot, RT, (x, Tx), (y, Ty))
            test_forward(hypot, RT, (x, Tx), (y, Ty), (z, Tz))
            test_forward(hypot, RT, (x, Tx), (y, Ty), (z, Tz), (xs, Txs))

            test_forward(hypot, RT, (1.0f0, Tx), (2.0, Ty), (3.0, Tz); rtol = 1.0e-3, atol = 1.0e-3)
            test_forward(hypot, RT, (1.0f0 + 2.0f0im, Tx), (2.0, Ty), (3.0, Tz); rtol = 1.0e-3, atol = 1.0e-3)
        end
    end
    @testset "reverse" begin
        @testset for RT in (Active,),
                Tx in (Const, Active),
                Ty in (Const, Active),
                Tz in (Const, Active),
                Txs in (Const, Active)

            x, y, z, xs = 2.0, 3.0, 5.0, 17.0
            test_reverse(hypot, RT, (x, Tx), (y, Ty))
            test_reverse(hypot, RT, (x, Tx), (y, Ty), (z, Tz))
            test_reverse(hypot, RT, (x, Tx), (y, Ty), (z, Tz), (xs, Txs))

            x, y, z, xs = 2.0 + 7.0im, 3.0 + 11.0im, 5.0 + 13.0im, 17.0 + 19.0im
            test_reverse(hypot, RT, (x, Tx), (y, Ty))
            test_reverse(hypot, RT, (x, Tx), (y, Ty), (z, Tz))
            test_reverse(hypot, RT, (x, Tx), (y, Ty), (z, Tz), (xs, Txs))

            test_reverse(hypot, RT, (1.0f0, Tx), (2.0, Ty), (3.0, Tz); rtol = 1.0e-3, atol = 1.0e-3)
            test_reverse(hypot, RT, (1.0f0 + 2.0f0im, Tx), (2.0, Ty), (3.0, Tz); rtol = 1.0e-3, atol = 1.0e-3)
        end
    end
end

@testset "complex sinpi, cospi, sincospi" begin
    for z in (1.0 + 0.7im, -2.0 + 0.7im, 1.5 + 0.7im, -1.5 + 0.7im, 0.3 + 0.7im, -1.25 + 0.7im)
        for fn in (sinpi, cospi, sincospi, tanpi)
            @testset "$fn($z)" begin
                for RT in (Const, DuplicatedNoNeed, Duplicated, BatchDuplicatedNoNeed, BatchDuplicated),
                        Tz in (Const, Duplicated, BatchDuplicated)
                    if (RT <: Union{BatchDuplicated, BatchDuplicatedNoNeed}) != (Tz <: BatchDuplicated)
                        Tz <: Const || continue
                    end
                    test_forward(fn, RT, (z, Tz))
                end
                for RT in (Const, Active), Tz in (Const, Active)
                    test_reverse(fn, RT, (z, Tz))
                end
            end
        end
    end

    # ComplexF32 precision preservation
    for z in (1.5f0 + 0.7f0im, -1.5f0 + 0.7f0im, 1.0f0 + 0.7f0im)
        df_sin = autodiff(Forward, sinpi, Duplicated(z, one(z)))[1]
        @test df_sin isa ComplexF32
        @test df_sin ≈ Float32(π) * cospi(z) rtol = 1.0e-5
        df_cos = autodiff(Forward, cospi, Duplicated(z, one(z)))[1]
        @test df_cos isa ComplexF32
        @test df_cos ≈ -Float32(π) * sinpi(z) rtol = 1.0e-5
        df_sc = autodiff(Forward, sincospi, Duplicated(z, one(z)))[1]
        @test df_sc isa Tuple{ComplexF32, ComplexF32}
        @test df_sc[1] ≈ Float32(π) * cospi(z) rtol = 1.0e-5
        @test df_sc[2] ≈ -Float32(π) * sinpi(z) rtol = 1.0e-5
    end
end
