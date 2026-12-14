using Enzyme, Test
using LLVM
import Enzyme.EnzymeRules
using Enzyme.EnzymeRules

# Tapes that Julia does not store inline.
#
# Enzyme reads and writes a tape in the layout of its LLVM type. Julia does not store an
# immutable inline if it has a GC-tracked pointer and either a field of 32768 bytes or
# more, or a last field at offset 65536 or more (`jl_datatype_isinlinealloc`). The Julia
# type that mirrors such a tape, or a tape that holds such a tape, has another layout than
# the LLVM type. Each function below gets such a tape.

const BigBitsTuple = NTuple{4100, Float64} # 32800 bytes
const MidBitsTuple = NTuple{2800, Float64} # 22400 bytes

const TapeToLoad = Enzyme.Compiler.EnzymeTapeToLoad

# A tuple of type `T` with the values of `v`.
load_tuple(::Type{T}, v::Vector{Float64}) where {T} = GC.@preserve v unsafe_load(Ptr{T}(pointer(v)))

function big_tape_data()
    buf = collect(range(0.5, 2.0; length = 4100))
    r = Ref(load_tuple(BigBitsTuple, buf))
    r2 = Ref(r[])
    return buf, r, r2
end

# Collect, fill the freed memory, and collect again. An object that the GC did not find
# through the tape is gone or overwritten after this.
@noinline function gc_stress()
    GC.gc(true)
    junk = Vector{Float64}[]
    for _ in 1:20_000
        # the size of the array that the tape of `big_tape_outer` holds
        push!(junk, fill(-1.0e9, 1))
    end
    for _ in 1:64
        # about the size of the object of a tape
        push!(junk, fill(-1.0e9, 4200))
    end
    GC.gc(true)
    return length(junk)
end

@noinline big_tape_inner(t::BigBitsTuple, v, i) = t[i] * v[1]^2

# The tape holds `t` (the caller overwrites it) next to GC-tracked pointers: one field
# of 32800 bytes.
@noinline function big_tape_outer(x, r, r2, i)
    t = r[]
    r[] = r2[]
    v = [x[1]]
    return big_tape_inner(t, v, i)
end

# The tape holds the tape of `big_tape_outer`.
@noinline function big_tape_mid(x, r, r2, i)
    w = [x[1]]
    y = big_tape_outer(x, r, r2, i)
    x[1] = 7.0
    return y * w[1]
end

# The tape holds the tape of `big_tape_mid`, which holds the tape of `big_tape_outer`.
function big_tape_top(x, r, r2, i)
    w = [x[1]]
    y = big_tape_mid(x, r, r2, i)
    x[1] = 9.0
    return y * w[1]
end

# The forward pass, a collection, and the reverse pass of the split mode of `f`.
# Return the type of the tape and the primal result. `dynamic` hides the type of the
# tape from the call of the reverse pass, as a rule or a container of tapes does.
function split_run(f::F, x, dx, consts::Vararg{Any, N}; dynamic::Bool = false) where {F, N}
    cargs = map(Const, consts)
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(f)}, Active{Float64},
        Duplicated{Vector{Float64}}, map(typeof, cargs)...
    )
    tape, primal, _ = fwd(Const(f), Duplicated(x, dx), cargs...)
    gc_stress()
    if dynamic
        Base.inferencebarrier(rev)(Const(f), Duplicated(x, dx), cargs..., 1.0, Base.inferencebarrier(tape))
    else
        rev(Const(f), Duplicated(x, dx), cargs..., 1.0, tape)
    end
    return EnzymeRules.tape_type(fwd), primal
end

# The size of the largest field and the offset of the last field of `T`.
function field_extent(::Type{T}) where {T}
    offsets = Int[fieldoffset(T, i) for i in 1:fieldcount(T)]
    sizes = diff(vcat(offsets, sizeof(T)))
    return maximum(sizes), last(offsets)
end

@testset "Tape with a large field" begin
    for dynamic in (false, true)
        buf, r, r2 = big_tape_data()
        x = [1.5]
        dx = [0.0]
        TT, primal = split_run(big_tape_outer, x, dx, r, r2, 3; dynamic)
        @test TT <: TapeToLoad
        @test !Base.allocatedinline(eltype(TT))
        @test primal ≈ buf[3] * 1.5^2
        @test dx[1] ≈ 2 * buf[3] * 1.5
    end
end

@testset "Tape that holds a tape with a large field" begin
    buf, r, r2 = big_tape_data()
    x = [1.5]
    dx = [0.0]
    TT, primal = split_run(big_tape_mid, x, dx, r, r2, 3)
    @test TT <: TapeToLoad
    # The tape itself has no large field. One of its members is not inline.
    @test Base.allocatedinline(eltype(TT))
    @test !Enzyme.Compiler.tape_layout_inline(eltype(TT))
    @test primal ≈ buf[3] * 1.5^3
    @test dx[1] ≈ 3 * buf[3] * 1.5^2
end

@testset "Two levels of tapes around a tape with a large field" begin
    buf, r, r2 = big_tape_data()
    x = [1.5]
    dx = [0.0]
    TT, primal = split_run(big_tape_top, x, dx, r, r2, 3)
    @test TT <: TapeToLoad
    @test primal ≈ buf[3] * 1.5^4
    @test dx[1] ≈ 4 * buf[3] * 1.5^3
end

# No field of this tape has 32768 bytes, but the last field is at an offset past 65536.
@noinline offset_tape_inner(a::MidBitsTuple, b::MidBitsTuple, c::MidBitsTuple, d::MidBitsTuple, v, i) =
    (a[i] + 2 * b[i] + 3 * c[i] + 4 * d[i]) * v[1]^2

@noinline function offset_tape_outer(x, ra, rb, rc, rd, r2, i)
    a = ra[]
    b = rb[]
    c = rc[]
    d = rd[]
    ra[] = r2[]
    rb[] = r2[]
    rc[] = r2[]
    rd[] = r2[]
    v = [x[1]]
    return offset_tape_inner(a, b, c, d, v, i)
end

function offset_tape_data()
    buf = collect(range(0.5, 2.0; length = 2800))
    refs = ntuple(k -> Ref(load_tuple(MidBitsTuple, k .* buf)), 4)
    r2 = Ref(load_tuple(MidBitsTuple, zero(buf)))
    return buf, refs, r2
end

@testset "Tape with a field at a large offset" begin
    buf, refs, r2 = offset_tape_data()
    x = [1.5]
    dx = [0.0]
    TT, primal = split_run(offset_tape_outer, x, dx, refs..., r2, 3)
    @test TT <: TapeToLoad
    largest, last_offset = field_extent(eltype(TT))
    @test largest < 32768
    @test last_offset >= 65536
    @test !Base.allocatedinline(eltype(TT))
    # a + 2b + 3c + 4d with a = buf, b = 2buf, c = 3buf, d = 4buf
    @test primal ≈ 30 * buf[3] * 1.5^2
    @test dx[1] ≈ 2 * 30 * buf[3] * 1.5
end

@testset "Batch of width 2" begin
    buf, r, r2 = big_tape_data()
    x = [1.5]
    dx1 = [0.0]
    dx2 = [0.0]
    fwd, rev = autodiff_thunk(
        ReverseSplitWidth(ReverseSplitWithPrimal, Val(2)), Const{typeof(big_tape_outer)}, Active{Float64},
        BatchDuplicated{Vector{Float64}, 2}, Const{typeof(r)}, Const{typeof(r)}, Const{Int}
    )
    @test EnzymeRules.tape_type(fwd) <: TapeToLoad
    tape, primal, _ = fwd(Const(big_tape_outer), BatchDuplicated(x, (dx1, dx2)), Const(r), Const(r2), Const(3))
    gc_stress()
    rev(Const(big_tape_outer), BatchDuplicated(x, (dx1, dx2)), Const(r), Const(r2), Const(3), (1.0, 2.0), tape)
    @test primal ≈ buf[3] * 1.5^2
    @test dx1[1] ≈ 2 * buf[3] * 1.5
    @test dx2[1] ≈ 2 * 2 * buf[3] * 1.5
end

# The augmented forward pass allocates the shadow of a mixed return next to the tape.
function big_tape_mixed(x, r, r2, i)
    t = r[]
    r[] = r2[]
    v = [x[1]]
    return (big_tape_inner(t, v, i), x)
end

# Each forward pass allocates the shadow of the return and then the object of the tape, so
# the GC often runs at one of these allocations. The tapes stay live across the later
# forward passes and a collection.
function many_tapes(fwd::F, rev::R, r, r2, n) where {F, R}
    xs = [[1.0 + k / n] for k in 1:n]
    dxs = [[0.0] for _ in 1:n]
    tapes = [fwd(Const(big_tape_mixed), Duplicated(xs[k], dxs[k]), Const(r), Const(r2), Const(3))[1] for k in 1:n]
    gc_stress()
    for k in n:-1:1
        rev(Const(big_tape_mixed), Duplicated(xs[k], dxs[k]), Const(r), Const(r2), Const(3), (1.0, dxs[k]), tapes[k])
    end
    return dxs
end

@testset "Mixed return next to the tape" begin
    buf, r, r2 = big_tape_data()
    x = [1.5]
    dx = [0.0]
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(big_tape_mixed)}, MixedDuplicated,
        Duplicated{Vector{Float64}}, Const{typeof(r)}, Const{typeof(r)}, Const{Int}
    )
    @test EnzymeRules.tape_type(fwd) <: TapeToLoad
    tape, res, dres = fwd(Const(big_tape_mixed), Duplicated(x, dx), Const(r), Const(r2), Const(3))
    gc_stress()
    @test res[1] ≈ buf[3] * 1.5^2
    @test res[2] === x
    @test dres[][2] === dx
    rev(Const(big_tape_mixed), Duplicated(x, dx), Const(r), Const(r2), Const(3), (1.0, dx), tape)
    @test dx[1] ≈ 2 * buf[3] * 1.5

    n = 2000
    dxs = many_tapes(fwd, rev, r, r2, n)
    @test all(k -> dxs[k][1] ≈ 2 * buf[3] * (1.0 + k / n), 1:n)
end

# A dynamic call: Enzyme compiles the callee on its own at run time, and the caller keeps
# the tape of the callee as a Julia value.
function big_tape_dynamic(x, r, r2, i)
    f = Base.inferencebarrier(big_tape_outer)
    y = f(x, r, r2, i)::Float64
    x[1] = 7.0
    return y
end

@testset "Tape through a dynamic call" begin
    for mode in (ReverseWithPrimal, set_runtime_activity(ReverseWithPrimal))
        buf, r, r2 = big_tape_data()
        x = [1.5]
        dx = [0.0]
        res = autodiff(mode, big_tape_dynamic, Active, Duplicated(x, dx), Const(r), Const(r2), Const(3))
        gc_stress()
        @test res[2] ≈ buf[3] * 1.5^2
        @test dx[1] ≈ 2 * buf[3] * 1.5
    end
end

# The rule keeps the tape of a thunk in its own tape.
@noinline big_tape_via_rule(x, r, r2, i) = big_tape_outer(x, r, r2, i)

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, func::Const{typeof(big_tape_via_rule)}, ::Type{<:Active},
        x::Duplicated, r::Const, r2::Const, i::Const
    )
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(big_tape_outer)}, Active{Float64},
        Duplicated{Vector{Float64}}, Const{typeof(r.val)}, Const{typeof(r2.val)}, Const{Int}
    )
    tape, primal, _ = fwd(Const(big_tape_outer), x, r, r2, i)
    return AugmentedReturn(needs_primal(config) ? primal : nothing, nothing, (rev, tape))
end

function EnzymeRules.reverse(
        config::RevConfigWidth{1}, func::Const{typeof(big_tape_via_rule)}, dret::Active, tape,
        x::Duplicated, r::Const, r2::Const, i::Const
    )
    gc_stress()
    rev, inner = tape
    rev(Const(big_tape_outer), x, r, r2, i, dret.val, inner)
    return (nothing, nothing, nothing, nothing)
end

function big_tape_rule_user(x, r, r2, i)
    y = big_tape_via_rule(x, r, r2, i)
    x[1] = 0.0
    return 2 * y
end

@testset "Tape of a thunk in the tape of a rule" begin
    buf, r, r2 = big_tape_data()
    x = [1.5]
    dx = [0.0]
    res = autodiff(ReverseWithPrimal, big_tape_rule_user, Active, Duplicated(x, dx), Const(r), Const(r2), Const(3))
    @test res[2] ≈ 2 * buf[3] * 1.5^2
    @test dx[1] ≈ 4 * buf[3] * 1.5
end

# Enzyme keeps the tape of each iteration in an object on the heap, which it replaces with
# a larger one as the loop goes on. The collection in the loop runs while that object is
# part filled.
@noinline gc_in_loop() = (GC.gc(); nothing)

function big_tape_while_loop(x, r, r2, limit)
    s = 0.0
    i = 1
    while s < limit
        s += big_tape_outer(x, r, r2, i)
        gc_in_loop()
        i += 1
    end
    return s
end

@testset "Tapes on the heap" begin
    limit = 10.0
    buf, r, r2 = big_tape_data()
    n = findfirst(>=(limit), cumsum(buf .* 1.5^2))
    x = [1.5]
    dx = [0.0]
    res = autodiff(ReverseWithPrimal, big_tape_while_loop, Active, Duplicated(x, dx), Const(r), Const(r2), Const(limit))
    @test n > 4
    @test res[2] ≈ sum(buf[1:n]) * 1.5^2
    @test dx[1] ≈ 2 * sum(buf[1:n]) * 1.5
end

# Enzyme allocates the object of the tape of a recursive function itself.
function small_tape_recursive(x)
    if x[2] <= 0
        return 0.0
    end
    x[2] -= 1
    v = [x[1] * 1.5]
    y = x[1] * v[1]
    x[1] = y
    return y * v[1] + small_tape_recursive(x)
end

function small_tape_tail_recursive(x)
    if x[2] <= 0
        return x[1]
    end
    x[2] -= 1
    y = x[1] * x[1]
    x[1] = y
    return small_tape_tail_recursive(x)
end

function big_tape_recursive(x, r, r2, n)
    if n == 0
        return 0.0
    end
    w = [x[1]]
    y = big_tape_outer(x, r, r2, n)
    gc_in_loop()
    return y * w[1] + big_tape_recursive(x, r, r2, n - 1)
end

@testset "Tape of a recursive function" begin
    for f in (small_tape_recursive, small_tape_tail_recursive), dynamic in (false, true)
        x = [1.1, 3.0]
        dx = [0.0, 0.0]
        TT, primal = split_run(f, x, dx; dynamic)
        @test TT <: TapeToLoad
        h = 1.0e-6
        @test primal ≈ f([1.1, 3.0])
        @test dx[1] ≈ (f([1.1 + h, 3.0]) - f([1.1 - h, 3.0])) / (2h) rtol = 1.0e-6
    end

    buf, r, r2 = big_tape_data()
    x = [1.5]
    dx = [0.0]
    res = autodiff(ReverseWithPrimal, big_tape_recursive, Active, Duplicated(x, dx), Const(r), Const(r2), Const(3))
    @test res[2] ≈ sum(buf[1:3]) * 1.5^3
    @test dx[1] ≈ 3 * sum(buf[1:3]) * 1.5^2
end

# A tape that Julia stores inline keeps its type and goes by value.
function small_tape(x)
    v = [x[1]]
    x[1] = 0.0
    return v[1]^2
end

@noinline function small_tape_fill!(v, x, i)
    v[1] = x[1] * i
    return nothing
end

@noinline small_tape_inner(v) = v[1]^2

@noinline function small_tape_outer(x, i)
    v = Vector{Float64}(undef, 1)
    small_tape_fill!(v, x, i)
    x[1] += 1.0
    return small_tape_inner(v)
end

# The tape is one GC-tracked pointer, to the tapes of the calls.
function small_tape_loop(x, n)
    s = 0.0
    for i in 1:n
        s += small_tape_outer(x, i)
    end
    return s
end

@testset "Tape that Julia stores inline" begin
    x = [1.5]
    dx = [0.0]
    TT, primal = split_run(small_tape, x, dx)
    @test !(TT <: TapeToLoad)
    @test Base.allocatedinline(TT)
    @test Enzyme.Compiler.tape_layout_inline(TT)
    @test primal ≈ 1.5^2
    @test dx[1] ≈ 2 * 1.5

    x = [1.5]
    dx = [0.0]
    TT, primal = split_run(small_tape_loop, x, dx, 4)
    @test !(TT <: TapeToLoad)
    # the sum of ((1.5 + i - 1) * i)^2 for i in 1:4, and its derivative
    @test primal ≈ 461.5
    @test dx[1] ≈ 230.0
end

# The offset of each GC-tracked pointer of an object of the type `T`.
function julia_root_offsets!(offs::Vector{Int}, ::Type{T}, base::Int = 0) where {T}
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        off = base + Int(fieldoffset(T, i))
        if FT === Any || !Base.allocatedinline(FT)
            push!(offs, off)
        elseif !Base.datatype_pointerfree(FT)
            julia_root_offsets!(offs, FT, off)
        end
    end
    return offs
end

@testset "Layout of a tape in Julia" begin
    LLVM.Context() do _
        dl = LLVM.DataLayout(LLVM.JITTargetMachine())
        T_double = LLVM.DoubleType()
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), 10)

        small = LLVM.StructType(LLVM.LLVMType[T_prjlvalue, T_double])
        big = LLVM.StructType(LLVM.LLVMType[T_prjlvalue, LLVM.ArrayType(T_double, 4100), T_prjlvalue])
        nested = LLVM.StructType(LLVM.LLVMType[T_double, big, T_prjlvalue])
        nested2 = LLVM.StructType(LLVM.LLVMType[small, LLVM.ArrayType(nested, 2)])
        offset = LLVM.StructType(
            LLVM.LLVMType[
                T_prjlvalue, LLVM.ArrayType(T_double, 4000), LLVM.ArrayType(T_double, 4000),
                LLVM.ArrayType(T_double, 300), T_prjlvalue,
            ]
        )
        dense = LLVM.ArrayType(small, 5000)
        bits = LLVM.ArrayType(T_double, 10_000)

        # Julia holds these by value in the layout of the LLVM type.
        for T in (small, bits)
            TT = Enzyme.Compiler.tape_type(T)
            @test Enzyme.Compiler.julia_tape_type(T, false) === TT
            @test Enzyme.Compiler.julia_tape_type(T, true) === TapeToLoad{TT}
            @test Enzyme.Compiler.heap_tape_type(dl, T, 1) === (TT, false)
            @test Enzyme.Compiler.heap_tape_type(dl, T, 3) === (TT, false)
            @test Enzyme.Compiler.heap_tape_type(dl, T, nothing) === (TT, false)
        end

        # Julia does not hold these by value. `one_object` says that one object of the
        # mirror type still has the layout of the LLVM type: only a member that is not
        # inline changes the layout.
        for (T, one_object) in ((big, true), (offset, true), (dense, true), (nested, false), (nested2, false))
            TT = Enzyme.Compiler.tape_type(T)
            size = Int(LLVM.abi_size(dl, T))
            roots = Enzyme.Compiler.tape_root_offsets!(Int[], dl, T)
            @test Enzyme.Compiler.julia_tape_type(T, false) === TapeToLoad{TT}
            @test Enzyme.Compiler.tape_layout_inline(TT) == one_object
            @test (sizeof(TT) == size && julia_root_offsets!(Int[], TT) == roots) == one_object

            for n in (1, 3, nothing)
                found = Enzyme.Compiler.heap_tape_type(dl, T, n)
                @test found !== nothing
                ET, repeated = found
                @test repeated == !(n == 1 && one_object)
                @test sizeof(ET) == size
                @test julia_root_offsets!(Int[], ET) == roots
                if repeated
                    count = something(n, 5)
                    RT = Enzyme.Compiler.repeated_tuple_type(ET, count)
                    @test sizeof(RT) == count * size
                    expected = reduce(vcat, [roots .+ k * size for k in 0:(count - 1)])
                    @test julia_root_offsets!(Int[], RT) == expected
                end
            end
        end

        # The type for 5000 pointers has a few groups of fields, not a field per pointer.
        @test fieldcount(Enzyme.Compiler.heap_tape_type(dl, dense, nothing)[1]) < 10
    end
end
