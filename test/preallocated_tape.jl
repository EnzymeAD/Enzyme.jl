using Enzyme
using Test

function looped(x, n)
    s = 1.0
    for i in 1:n
        s = sin(s) * x[i] + 0.5s
    end
    return s
end

function unbounded(x)
    s = x[1]
    while s < 100
        s = s * s + 1
    end
    return s
end

@testset "Preallocated tape" begin
    x = [0.3, 0.4, 0.5, 0.6]
    expected = Enzyme.gradient(Reverse, x -> looped(x, 4), x)[1]

    @testset "Combined" begin
        dx = zero(x)
        autodiff(set_preallocated_tape(Reverse), looped, Active, Duplicated(x, dx), Const(4))
        @test dx ≈ expected
    end

    @testset "Split" begin
        mode = set_preallocated_tape(ReverseSplitNoPrimal)
        types = (Const{typeof(looped)}, Active, Duplicated{Vector{Float64}}, Const{Int})
        forward, reverse = autodiff_thunk(mode, types...)
        forward_size, reverse_size = Enzyme.tape_size_thunk(mode, types...)

        dx = zero(x)
        args = (Const(looped), Duplicated(x, dx), Const(4))
        bytes = forward_size(args...)
        @test bytes >= 4 * sizeof(Float64)
        # The size depends on the trip count alone.
        @test forward_size(Const(looped), Duplicated(x, dx), Const(2)) < bytes

        buffer = Vector{UInt8}(undef, bytes)
        scratch = Vector{UInt8}(undef, max(reverse_size(args...), 1))
        GC.@preserve buffer scratch begin
            tape, = forward(args..., Enzyme.Compiler.TapeBuffer(pointer(buffer)))
            reverse(args..., 1.0, tape, Enzyme.Compiler.TapeBuffer(pointer(scratch)))
        end
        @test dx ≈ expected

        @test_throws ArgumentError Enzyme.tape_size_thunk(ReverseSplitNoPrimal, types...)
    end

    @testset "Trip count unknown before the loop runs" begin
        @test_throws Enzyme.Compiler.EnzymePreallocatedTapeError autodiff(
            set_preallocated_tape(Reverse), unbounded, Active, Duplicated([1.5], [0.0])
        )
        # The default mode allocates as it goes.
        dx = [0.0]
        autodiff(Reverse, unbounded, Active, Duplicated([1.5], dx))
        @test dx[1] != 0
    end
end
