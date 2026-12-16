using Enzyme, Test

# A `Float64` literal stored into a stack slot past `maxtypeoffset` (512 bytes): SROA
# leaves its bits as an `i64` constant, whose type analysis cannot tell from those of a
# pointer. The datum of slots 3 and 4 is past byte 512 of the tuple built by `map`, and
# used to get a tangent equal to its value (EnzymeAD/Enzyme.jl#4142).
struct LargeOffsetOp
    scalar::Float64
    K::Vector{Float64}
    pad::NTuple{20, Float64}
end
struct LargeOffsetRel{O}
    d::Int
    s::Int
    name::Symbol
    op::O
    data::Float64
    c::Int
end

const LARGE_OFFSET_PAD = ntuple(Returns(0.0), 20)
large_offset_op(β) = LargeOffsetOp(β, [1.0], LARGE_OFFSET_PAD)
large_offset_pairs(β) = (
    :xmin => large_offset_op(β) => 1.0, :xmin => large_offset_op(β) => 0.2,
    :ymin => large_offset_op(β) => 0.5, :ymin => large_offset_op(β) => 0.3,
)
large_offset_rel(p, i) = LargeOffsetRel(
    p.first === :xmin ? 1 : 2, 1, p.first, p.second.first, p.second.second, i
)
@noinline large_offset_build(prs) = map(large_offset_rel, prs, (1, 2, 3, 4))
@noinline large_offset_split(r) = ([r.op.scalar], [r.data])

struct LargeOffsetLoss{K} end
function (::LargeOffsetLoss{K})(p) where {K}
    x, y = large_offset_split(large_offset_build(large_offset_pairs(p[1]))[K])
    return sum(abs2, x) + sum(y)
end

@testset "Float constant stored past maxtypeoffset" begin
    for k in 1:4
        f = Const(LargeOffsetLoss{k}())
        @test only(Enzyme.gradient(set_runtime_activity(Forward), f, [2.0]))[1] ≈ 4.0
        @test only(Enzyme.gradient(Forward, f, [2.0]))[1] ≈ 4.0
        # Julia < 1.12 emits IR for which reverse mode cannot type a value of the
        # loss (an EnzymeNoTypeError), with or without the stores past byte 512.
        if VERSION >= v"1.12"
            @test only(Enzyme.gradient(Reverse, f, [2.0]))[1] ≈ 4.0
        end
    end
end

# Dynamic indexing of an NTuple{64, Float64} past maxtypeoffset (EnzymeAD/Enzyme.jl#4137),
# including storing through an untyped pointer where only the load from the tuple carries
# the Float64 type.
@noinline function large_tuple_setter!(
        buffer::AbstractArray{T, D}, values::NTuple{N, T}, idxs::NTuple{N, CartesianIndex{D}}
    ) where {T, D, N}
    return @inbounds for i in 1:N
        buffer[idxs[i]] = values[i]
    end
end
@noinline function large_tuple_setter_rawptr!(
        ptr::Ptr{Cvoid}, values::NTuple{N, Float64}, idxs::NTuple{N, Int}
    ) where {N}
    p = Ptr{Float64}(ptr)
    return @inbounds for i in 1:N
        unsafe_store!(p, values[i], idxs[i])
    end
end

function large_tuple_loss(x, ::Val{N}) where {N}
    buf = zeros(N)
    large_tuple_setter!(buf, ntuple(i -> i * x[1], Val(N)), ntuple(CartesianIndex, Val(N)))
    return sum(buf)
end
function large_tuple_loss_rawptr(x, ::Val{N}) where {N}
    buf = zeros(N)
    GC.@preserve buf large_tuple_setter_rawptr!(
        Ptr{Cvoid}(pointer(buf)), ntuple(i -> i * x[1], Val(N)), ntuple(identity, Val(N))
    )
    return sum(buf)
end

@testset "Dynamic indexing of NTuple past maxtypeoffset (#4137)" begin
    for N in (63, 64)
        expected = N * (N + 1) / 2
        x = [1.0]
        dx = [0.0]
        autodiff(Reverse, large_tuple_loss, Active, Duplicated(x, dx), Const(Val(N)))
        @test dx[1] ≈ expected

        x = [1.0]
        dx = [0.0]
        autodiff(Reverse, large_tuple_loss_rawptr, Active, Duplicated(x, dx), Const(Val(N)))
        @test dx[1] ≈ expected

        @test only(autodiff(Forward, large_tuple_loss, Duplicated([1.0], [1.0]), Const(Val(N)))) ≈ expected
    end
end
