using Enzyme, LinearAlgebra, Test

# A buffer reached through a raw pointer, which only `owner` keeps valid.
mutable struct PreservedBuffer
    ptr::Ptr{Float64}
    owner::Vector{Float64}
end

@noinline function PreservedBuffer(vals::Vector{Float64})
    owner = copy(vals)
    return PreservedBuffer(pointer(owner), owner)
end

@noinline weak_owner(buf::PreservedBuffer) = WeakRef(buf.owner)

function copy_then_release(y::Vector{Float64}, buf::PreservedBuffer, next::Vector{Float64})
    owner = buf.owner
    GC.@preserve owner y unsafe_copyto!(pointer(y), buf.ptr, 2)
    buf.ptr = pointer(next)
    buf.owner = next
    return y[1] * y[2]
end

@testset "Shadow of a preserved value stays alive for the reverse pass" begin
    y = zeros(2)
    dy = zeros(2)
    buf = PreservedBuffer([3.0, 5.0])
    dbuf = PreservedBuffer([0.0, 0.0])
    next = [7.0, 9.0]
    dnext = zeros(2)
    # Once the forward pass has run, `dbuf` no longer refers to this buffer.
    old = weak_owner(dbuf)

    forward, reverse = autodiff_thunk(
        ReverseSplitNoPrimal,
        Const{typeof(copy_then_release)},
        Active,
        Duplicated{Vector{Float64}},
        Duplicated{PreservedBuffer},
        Duplicated{Vector{Float64}},
    )
    args = (Duplicated(y, dy), Duplicated(buf, dbuf), Duplicated(next, dnext))
    tape = forward(Const(copy_then_release), args...)[1]
    GC.gc(true)
    @test old.value !== nothing
    # The reverse pass writes through the pointer, so it can only run if the
    # buffer is still there.
    if old.value !== nothing
        reverse(Const(copy_then_release), args..., 1.0, tape)
        @test old.value == [5.0, 3.0]
        @test dnext == [0.0, 0.0]
        @test dy == [0.0, 0.0]
    end
end

# Lets go of the buffer and collects while still inside the region preserving it.
function release_then_copy(
        y::Vector{Float64},
        buf::PreservedBuffer,
        next::Vector{Float64},
        old::WeakRef,
        alive::Base.RefValue{Bool},
    )
    owner = buf.owner
    GC.@preserve owner y begin
        ptr = buf.ptr
        buf.ptr = pointer(next)
        buf.owner = next
        GC.gc(true)
        alive[] = old.value !== nothing
        unsafe_copyto!(pointer(y), ptr, 2)
    end
    return nothing
end

@testset "Shadow of a preserved value stays alive in forward mode" begin
    y = zeros(2)
    dy = zeros(2)
    buf = PreservedBuffer([3.0, 5.0])
    dbuf = PreservedBuffer([1.0, 2.0])
    next = [7.0, 9.0]
    dnext = zeros(2)
    old = weak_owner(dbuf)
    alive = Ref(false)

    autodiff(
        Forward,
        release_then_copy,
        Const,
        Duplicated(y, dy),
        Duplicated(buf, dbuf),
        Duplicated(next, dnext),
        Const(old),
        Const(alive),
    )
    @test alive[]
    @test dy == [1.0, 2.0]
end

@static if VERSION >= v"1.11"
    # Issue #3871: Reverse mode through BLAS.gemv! into a MemoryRef-backed array
    # must preserve the shadow Memory root across the BLAS call.
    struct RefVec3871{T} <: DenseVector{T}
        ref::MemoryRef{T}
        len::Int
    end
    Base.size(a::RefVec3871) = (a.len,)
    Base.getindex(a::RefVec3871, i::Int) =
        Core.memoryrefget(Core.memoryrefnew(a.ref, i, false), :not_atomic, false)
    Base.similar(::RefVec3871, ::Type{T}, (n,)::Tuple{Int}) where {T} =
        RefVec3871(memoryref(Memory{T}(undef, n)), n)
    Base.strides(::RefVec3871) = (1,)
    Base.elsize(::Type{RefVec3871{T}}) where {T} = sizeof(T)
    Base.cconvert(::Type{<:Ptr}, a::RefVec3871) = a.ref
    Base.unsafe_convert(::Type{Ptr{T}}, a::RefVec3871{T}) where {T} =
        Base.unsafe_convert(Ptr{T}, a.ref)

    function gemv_memoryref_3871(A, x)
        y = similar(x, Float64, (size(A, 1),))
        BLAS.gemv!('N', 1.0, A, x, 0.0, y)
        return y[1]
    end

    @testset "Reverse BLAS.gemv! into MemoryRef-backed vector (#3871)" begin
        x = RefVec3871(memoryref(Memory{Float64}([2.0])), 1)
        A, dA = [3.0;;], [0.0;;]
        autodiff(Reverse, gemv_memoryref_3871, Active, Duplicated(A, dA), Const(x))
        @test dA == [2.0;;]

        # Split mode with GC between forward and reverse passes.
        fwd, rev = autodiff_thunk(
            ReverseSplitNoPrimal,
            Const{typeof(gemv_memoryref_3871)},
            Active,
            Duplicated{Matrix{Float64}},
            Duplicated{RefVec3871{Float64}},
        )
        A2, dA2 = [3.0 4.0], [0.0 0.0]
        x2 = RefVec3871(memoryref(Memory{Float64}([2.0, 5.0])), 2)
        dx2 = RefVec3871(memoryref(Memory{Float64}([0.0, 0.0])), 2)
        tape = fwd(Const(gemv_memoryref_3871), Duplicated(A2, dA2), Duplicated(x2, dx2))[1]
        GC.gc(true)
        rev(Const(gemv_memoryref_3871), Duplicated(A2, dA2), Duplicated(x2, dx2), 1.0, tape)
        @test dA2 == [2.0 5.0]
        @test [dx2[1], dx2[2]] == [3.0, 4.0]
    end
end
