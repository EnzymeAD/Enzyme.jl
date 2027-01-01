using Enzyme
using Test

mutable struct SimpleMut
    a::Float64
    b::Int
end

mutable struct NestedMut
    a::Float64
    inner::SimpleMut
end

mutable struct ArrayMut
    a::Float64
    arr::Vector{Float64}
end

@testset "recursive_accumulate" begin
    @testset "atomic=false" begin
        # Test SimpleMut
        x = SimpleMut(1.0, 2)
        y = SimpleMut(3.0, 4)
        Enzyme.Compiler.recursive_accumulate(x, y)
        @test x.a ≈ 4.0
        @test x.b == 2

        # Test NestedMut
        x = NestedMut(1.0, SimpleMut(2.0, 3))
        y = NestedMut(4.0, SimpleMut(5.0, 6))
        inner = x.inner
        Enzyme.Compiler.recursive_accumulate(x, y)
        @test x.a ≈ 5.0
        @test x.inner.a ≈ 7.0
        @test x.inner.b == 3
        # Check for pointer-identity
        @test x.inner === inner
        # Test ArrayMut
        x = ArrayMut(1.0, [2.0, 3.0])
        y = ArrayMut(4.0, [5.0, 6.0])
        arr = x.arr
        Enzyme.Compiler.recursive_accumulate(x, y)
        @test x.a ≈ 5.0
        @test x.arr ≈ [7.0, 9.0]
        @test x.arr === arr # pointer identity

        # Test Core.Box
        b1 = Core.Box(SimpleMut(1.0, 2))
        b2 = Core.Box(SimpleMut(3.0, 4))
        Enzyme.Compiler.recursive_accumulate(b1, b2)
        @test b1.contents.a ≈ 4.0
        @test b1.contents.b == 2

        # Test RefValue
        r1 = Ref(1.0)
        r2 = Ref(2.0)
        Enzyme.Compiler.recursive_accumulate(r1, r2)
        @test r1[] ≈ 3.0

        # Test Ref{Tuple{Tuple{Float64, Float32}}}
        r1 = Ref(((1.0, 2.0f0),))
        r2 = Ref(((3.0, 4.0f0),))
        Enzyme.Compiler.recursive_accumulate(r1, r2)
        @test r1[][1][1] ≈ 4.0
        @test r1[][1][2] ≈ 6.0f0

        # Test with custom function f
        x = ArrayMut(1.0, [2.0, 3.0])
        y = ArrayMut(4.0, [5.0, 6.0])
        Enzyme.Compiler.recursive_accumulate(x, y, Val(false), x -> x * 2)
        @test x.a ≈ 9.0
        @test x.arr ≈ [12.0, 15.0]
    end

    @testset "atomic=true" begin
        # Test SimpleMut
        x = SimpleMut(1.0, 2)
        y = SimpleMut(3.0, 4)
        Enzyme.Compiler.recursive_accumulate(x, y, Val(true))
        @test x.a ≈ 4.0
        @test x.b == 2

        # Test Array directly
        arr1 = [2.0, 3.0]
        arr2 = [5.0, 6.0]
        Enzyme.Compiler.recursive_accumulate(arr1, arr2, Val(true))
        @test arr1 ≈ [7.0, 9.0]

        # Test RefValue
        r1 = Ref(1.0)
        r2 = Ref(2.0)
        Enzyme.Compiler.recursive_accumulate(r1, r2, Val(true))
        @test r1[] ≈ 3.0

        # Test Ref{Tuple{Tuple{Float64, Float32}}}
        r1 = Ref(((1.0, 2.0f0),))
        r2 = Ref(((3.0, 4.0f0),))
        Enzyme.Compiler.recursive_accumulate(r1, r2, Val(true))
        @test r1[][1][1] ≈ 4.0
        @test r1[][1][2] ≈ 6.0f0

        # Test with custom function f on Array
        arr1 = [2.0, 3.0]
        arr2 = [5.0, 6.0]
        Enzyme.Compiler.recursive_accumulate(arr1, arr2, Val(true), x -> x * 2)
        @test arr1 ≈ [12.0, 15.0]

        # Test Float16, ComplexF64, and zero_y=Val(true)
        f16_1 = Float16[1.5, 2.5]
        f16_2 = Float16[3.0, 4.0]
        GC.@preserve f16_1 f16_2 begin
            for i in eachindex(f16_1)
                Enzyme.Compiler.atomic_accumulate!(pointer(f16_1, i), pointer(f16_2, i), identity, Val(true))
            end
        end
        @test f16_1 == Float16[4.5, 6.5]
        @test f16_2 == Float16[0.0, 0.0]

        c1 = ComplexF64[1.0 + 2.0im, 3.0 + 4.0im]
        c2 = ComplexF64[5.0 + 6.0im, 7.0 + 8.0im]
        GC.@preserve c1 c2 begin
            for i in eachindex(c1)
                Enzyme.Compiler.atomic_accumulate!(pointer(c1, i), pointer(c2, i), identity, Val(true))
            end
        end
        @test c1 == ComplexF64[6.0 + 8.0im, 10.0 + 12.0im]
        @test c2 == ComplexF64[0.0 + 0.0im, 0.0 + 0.0im]

        @test Enzyme.Compiler.atomic_accumulate_supported(Float16)
        @test Enzyme.Compiler.atomic_accumulate_supported(Float32)
        @test Enzyme.Compiler.atomic_accumulate_supported(Float64)
        @test Enzyme.Compiler.atomic_accumulate_supported(ComplexF64)
        @test Enzyme.Compiler.atomic_accumulate_supported(Tuple{Float64, Int, Float32})
        @test !Enzyme.Compiler.atomic_accumulate_supported(BigFloat)
        @test !Enzyme.Compiler.atomic_accumulate_supported(Complex{BigFloat})
        @test !Enzyme.Compiler.atomic_accumulate_supported(Vector{Float64})
        @test !Enzyme.Compiler.atomic_accumulate_supported(Any)

        @test !Enzyme._atomic_inline_supported(BigFloat)
        @test !Enzyme._atomic_inline_supported(Complex{BigFloat})
        bf_into = BigFloat[1.0, 2.0]
        bf_from = BigFloat[3.0, 4.0]
        bf_primal = BigFloat[5.0, 6.0]
        Enzyme.accumulate_into(bf_into, IdDict(), bf_from, bf_primal, Val(false), Val(true))
        @test bf_into == BigFloat[4.0, 6.0]
        @test bf_from == BigFloat[0.0, 0.0]

        cbf_into = Complex{BigFloat}[1.0 + 2.0im]
        cbf_from = Complex{BigFloat}[3.0 + 4.0im]
        cbf_primal = Complex{BigFloat}[5.0 + 6.0im]
        Enzyme.accumulate_into(cbf_into, IdDict(), cbf_from, cbf_primal, Val(false), Val(true))
        @test cbf_into == Complex{BigFloat}[4.0 + 6.0im]
        @test cbf_from == Complex{BigFloat}[0.0 + 0.0im]
    end
end
