using Enzyme, Test

const Chunk8U64 = NTuple{8, Core.VecElement{UInt64}}
const Chunk16U64 = NTuple{16, Core.VecElement{UInt64}}

struct Big6k
    val::Vector{Float64}
    pad::NTuple{750, Float64}
end

struct Big6kInt
    val::Vector{Float64}
    pad::NTuple{375, UInt128}
end

struct AllPtr824
    ptrs::NTuple{824, Vector{Float64}}
end

struct ActiveBig6k
    tag::Symbol
    val::Float64
    pad::NTuple{94, Chunk8U64}
end

struct Big33kVec
    val::Vector{Float64}
    pad1::NTuple{129, Chunk16U64}
    pad2::NTuple{129, Chunk16U64}
end

struct BoxedCallable
    a::Big33kVec
    b::Big33kVec
end
function (c::BoxedCallable)(y::Float64)
    return c.a.val[1] * y + c.b.val[1]
end

@noinline function make_big6k_pad()::NTuple{750, Float64}
    return Tuple(fill(0.0, 750))::NTuple{750, Float64}
end

@noinline function make_big6k_batch()::NTuple{12, Big6k}
    pad = make_big6k_pad()
    v = Vector{Any}(undef, 12)
    for i in 1:12
        v[i] = Big6k([Float64(i)], pad)
    end
    return Tuple(v)::NTuple{12, Big6k}
end

@noinline function make_chunk8_pad()::NTuple{94, Chunk8U64}
    z = ntuple(_ -> Core.VecElement(UInt64(0)), Val(8))
    return Tuple(fill(z, 94))::NTuple{94, Chunk8U64}
end

@noinline function make_u128_pad()::NTuple{375, UInt128}
    return Tuple(fill(UInt128(0), 375))::NTuple{375, UInt128}
end

@noinline function make_big6kint_batch()::NTuple{12, Big6kInt}
    pad = make_u128_pad()
    v = Vector{Any}(undef, 12)
    for i in 1:12
        v[i] = Big6kInt([Float64(i)], pad)
    end
    return Tuple(v)::NTuple{12, Big6kInt}
end

@noinline function make_allptr(val::Float64)::AllPtr824
    v = Vector{Any}(undef, 824)
    for i in 1:824
        v[i] = [val + i]
    end
    return AllPtr824(Tuple(v)::NTuple{824, Vector{Float64}})
end

@noinline function make_allptr_batch()::NTuple{12, AllPtr824}
    v = Vector{Any}(undef, 12)
    for i in 1:12
        v[i] = make_allptr(Float64(i))
    end
    return Tuple(v)::NTuple{12, AllPtr824}
end

@noinline function make_big33k(v::Float64)::Big33kVec
    z = ntuple(_ -> Core.VecElement(UInt64(0)), Val(16))
    p = Tuple(fill(z, 129))::NTuple{129, Chunk16U64}
    return Big33kVec([v], p, p)
end

function f_big6k(x::Big6k)
    x.val[1] = x.val[1]^2 + 1.0
    return x
end

function f_big6kint(x::Big6kInt)
    x.val[1] = x.val[1]^2 + 1.0
    return x
end

function f_allptr(x::AllPtr824)
    x.ptrs[1][1] += 1.0
    x.ptrs[end][1] += 2.0
    return x
end

function f_active_big6k(x::ActiveBig6k)
    return x.val * x.val
end

function f_active_12(
        a1::ActiveBig6k, c::Float64, a2::ActiveBig6k, a3::ActiveBig6k, a4::ActiveBig6k,
        a5::ActiveBig6k, a6::ActiveBig6k, a7::ActiveBig6k, a8::ActiveBig6k,
        a9::ActiveBig6k, a10::ActiveBig6k, a11::ActiveBig6k, a12::ActiveBig6k,
    )
    return c * (
        a1.val + 2 * a2.val + 3 * a3.val + 4 * a4.val +
            5 * a5.val + 6 * a6.val + 7 * a7.val + 8 * a8.val +
            9 * a9.val + 10 * a10.val + 11 * a11.val + 12 * a12.val
    )
end

function f_big33k(x::Big33kVec)
    x.val[1] = x.val[1]^2 + 3.0
    return x
end

function f_any_arg(x::Any)::Float64
    return (x::Vector{Float64})[1]^2
end

@testset "Boxed non-inline return & argument ABI (issue #4478)" begin
    # Verify preconditions for non-inline allocation (fielddesc_type > 1 with pointers).
    @test Base.allocatedinline(Big6k)
    @test !Base.allocatedinline(NTuple{12, Big6k})
    @test Base.allocatedinline(Big6kInt)
    @test !Base.allocatedinline(NTuple{12, Big6kInt})
    @test Base.allocatedinline(AllPtr824)
    @test !Base.allocatedinline(NTuple{12, AllPtr824})
    @test Base.allocatedinline(ActiveBig6k)
    @test !Base.allocatedinline(NTuple{12, ActiveBig6k})
    @test Base.allocatedinline(Big33kVec)
    @test !Base.allocatedinline(Tuple{Big33kVec, Big33kVec})
    @test !Base.allocatedinline(BoxedCallable)

    @testset "Big6k ForwardWithPrimal & Forward (FFIABI and InlineABI)" begin
        pad = make_big6k_pad()
        for abi in (FFIABI, InlineABI)
            x = Big6k([3.0], pad)
            dx = make_big6k_batch()
            res = autodiff(set_abi(ForwardWithPrimal, abi), f_big6k, BatchDuplicated(x, dx))
            GC.gc(true)
            GC.gc(true)
            @test res[2] === x
            @test res[2].val[1] == 10.0
            @test length(res[1]) == 12
            for i in 1:12
                @test res[1][i].val[1] == 6.0 * i
            end
        end

        x = Big6k([3.0], pad)
        dx = make_big6k_batch()
        res = autodiff(Forward, f_big6k, BatchDuplicated(x, dx))
        GC.gc(true)
        GC.gc(true)
        @test length(res[1]) == 12
        for i in 1:12
            @test res[1][i].val[1] == 6.0 * i
        end
    end

    @testset "AllPtr824 ForwardWithPrimal, runtime activity, and Forward" begin
        for mode in (ForwardWithPrimal, set_runtime_activity(ForwardWithPrimal))
            x = make_allptr(0.0)
            dx = make_allptr_batch()
            res = autodiff(mode, f_allptr, BatchDuplicated(x, dx))
            GC.gc(true)
            GC.gc(true)
            @test res[2] === x
            @test res[2].ptrs[1][1] == 2.0
            @test res[2].ptrs[end][1] == 826.0
            @test length(res[1]) == 12
            for i in 1:12
                @test res[1][i].ptrs[1][1] == Float64(i + 1)
                @test res[1][i].ptrs[end][1] == Float64(i + 824)
            end
        end

        x = make_allptr(0.0)
        dx = make_allptr_batch()
        res = autodiff(Forward, f_allptr, BatchDuplicated(x, dx))
        GC.gc(true)
        GC.gc(true)
        @test length(res[1]) == 12
        for i in 1:12
            @test res[1][i].ptrs[1][1] == Float64(i + 1)
            @test res[1][i].ptrs[end][1] == Float64(i + 824)
        end
    end

    @testset "ReverseSplitWithPrimal boxed shadow return (DEM_ReverseModePrimal)" begin
        pad = make_u128_pad()
        x = Big6kInt([3.0], pad)
        dx = make_big6kint_batch()
        aug, rev = autodiff_thunk(
            ReverseSplitWidth(ReverseSplitWithPrimal, Val(12)),
            Const{typeof(f_big6kint)},
            BatchDuplicated{Big6kInt, 12},
            BatchDuplicated{Big6kInt, 12},
        )
        tape, primal, shadow = aug(Const(f_big6kint), BatchDuplicated(x, dx))
        GC.gc(true)
        GC.gc(true)
        @test primal === x
        @test primal.val[1] == 10.0
        @test length(shadow) == 12
        for i in 1:12
            shadow[i].val[1] = Float64(i)
        end
        rev(Const(f_big6kint), BatchDuplicated(x, dx), tape)
        GC.gc(true)
        GC.gc(true)
        for i in 1:12
            @test dx[i].val[1] == 6.0 * i
        end
    end

    @testset "Reverse mode boxed Active field and boxed Active tuple NT" begin
        pad = make_chunk8_pad()
        x = ActiveBig6k(:x, 3.0, pad)
        aug, rev = autodiff_thunk(
            ReverseSplitWidth(ReverseSplitWithPrimal, Val(12)),
            Const{typeof(f_active_big6k)},
            Active{Float64},
            Active{ActiveBig6k},
        )
        tape, primal, _ = aug(Const(f_active_big6k), Active(x))
        @test primal == 9.0
        seeds = ntuple(Float64, Val(12))
        grads = rev(Const(f_active_big6k), Active(x), seeds, tape)[1][1]
        GC.gc(true)
        GC.gc(true)
        @test length(grads) == 12
        for i in 1:12
            @test grads[i].val == 6.0 * i
        end

        args = ntuple(i -> Active(ActiveBig6k(:a, Float64(i), pad)), Val(12))
        grads_p, primal_p = autodiff(ReverseWithPrimal, f_active_12, Active, args[1], Const(2.0), args[2:end]...)
        GC.gc(true)
        GC.gc(true)
        @test primal_p == 2.0 * sum(i * i for i in 1:12)
        @test grads_p[1].val == 2.0
        @test grads_p[2] === nothing
        for i in 2:12
            @test grads_p[i + 1].val == 2.0 * i
        end

        grads_only = autodiff(Reverse, f_active_12, Active, args[1], Const(2.0), args[2:end]...)[1]
        GC.gc(true)
        GC.gc(true)
        @test grads_only[1].val == 2.0
        @test grads_only[2] === nothing
        for i in 2:12
            @test grads_only[i + 1].val == 2.0 * i
        end
    end

    @testset "Boxed combinedReturn (Big33kVec, FFIABI and InlineABI)" begin
        for abi in (FFIABI, InlineABI)
            x = make_big33k(4.0)
            dx = make_big33k(2.0)
            res = autodiff(set_abi(ForwardWithPrimal, abi), f_big33k, Duplicated(x, dx))
            GC.gc(true)
            GC.gc(true)
            @test res[2] === x
            @test res[2].val[1] == 19.0
            @test res[1] === dx
            @test res[1].val[1] == 16.0
        end
    end

    @testset "Abstract BatchDuplicated{Any, 2} and boxed Duplicated callable" begin
        x = [3.0]
        dx = ([1.0], [2.0])
        res = autodiff(ForwardWithPrimal, f_any_arg, BatchDuplicated{Any, 2}(x, dx))
        GC.gc(true)
        GC.gc(true)
        @test res[2] == 9.0
        @test res[1][1] == 6.0
        @test res[1][2] == 12.0

        c = BoxedCallable(make_big33k(3.0), make_big33k(7.0))
        dc = BoxedCallable(make_big33k(2.0), make_big33k(5.0))
        res_c = autodiff(ForwardWithPrimal, Duplicated(c, dc), Duplicated(4.0, 1.0))
        GC.gc(true)
        GC.gc(true)
        @test res_c[2] == 3.0 * 4.0 + 7.0
        @test res_c[1] == 2.0 * 4.0 + 3.0 * 1.0 + 5.0
    end
end
