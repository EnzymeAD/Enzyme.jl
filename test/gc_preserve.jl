using Enzyme, Test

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
