using Enzyme, Test

function ptrcopy(B, A)
    @static if VERSION < v"1.11"
        Base.unsafe_copyto!(B, 1, A, 1, 2)
    else
        Base.unsafe_copyto!(B.ref, A.ref, 2)
    end
    return nothing
end

@testset "Array of Pointer Copy" begin
    A = [[2.7, 3.1], [4.7, 5.6]]
    dA1 = [1.1, 4.3]
    dA2 = [17.2, 0.26]
    dA = [dA1, dA2]

    B = [[2.0, 4.0], [7.0, 11.0]]
    dB = Enzyme.make_zero(B)

    Enzyme.autodiff(set_runtime_activity(Reverse), ptrcopy, Duplicated(B, dB), Duplicated(A, dA))

    @test dB[1] === dA1
    @test dB[2] === dA2
end

function unsafe_wrap_test(a, i, x)
    GC.@preserve a begin
        ptr = pointer(a)
        b = Base.unsafe_wrap(Array, ptr, length(a))
        b[i] = x
    end
    return a[i]
end


@testset "Array tests" begin

    function arsum(f::Array{T}) where {T}
        g = zero(T)
        for elem in f
            g += elem
        end
        return g
    end

    inp = Float64[1.0, 2.0]
    dinp = Float64[0.0, 0.0]
    autodiff(Reverse, arsum, Active, Duplicated(inp, dinp))
    @test inp ≈ Float64[1.0, 2.0]
    @test dinp ≈ Float64[1.0, 1.0]

    @test autodiff(Forward, arsum, Duplicated(inp, dinp))[1] ≈ 2.0

    function f1(m)
        s = 0.0
        for (i, col) in enumerate(eachcol(m))
            s += i * sum(col)
        end
        return s
    end

    m = Float64[1 2 3; 4 5 6; 7 8 9]
    dm = zero(m)
    autodiff(Reverse, f1, Active, Duplicated(m, dm))
    @test dm == Float64[1 2 3; 1 2 3; 1 2 3]

    function f2(m)
        s = 0.0
        for (i, col) in enumerate(eachrow(m))
            s += i * sum(col)
        end
        return s
    end

    dm = zero(m)
    autodiff(Reverse, f2, Active, Duplicated(m, dm))
    @test dm == Float64[1 1 1; 2 2 2; 3 3 3]

    function my_conv_3(x, w)
        y = zeros(Float64, 2, 3, 4, 5)
        for hi in axes(y, 3)
            y[1] += w * x
        end
        return y
    end
    loss3(x, w) = sum(my_conv_3(x, w))
    x = 2.0
    w = 3.0
    dx, dw = Enzyme.autodiff(Reverse, loss3, Active(x), Active(w))[1]
    @test dw ≈ 4 * x
    @test dx ≈ 4 * w
end

@testset "Advanced array tests" begin
    function arsum2(f::Array{T}) where {T}
        return sum(f)
    end
    inp = Float64[1.0, 2.0]
    dinp = Float64[0.0, 0.0]
    autodiff(Reverse, arsum2, Active, Duplicated(inp, dinp))
    @test inp ≈ Float64[1.0, 2.0]
    @test dinp ≈ Float64[1.0, 1.0]

    @test autodiff(Forward, arsum2, Duplicated(inp, dinp))[1] ≈ 2.0
end

@testset "Advanced array tests sq" begin
    function arsumsq(f::Array{T}) where {T}
        return sum(f) * sum(f)
    end
    inp = Float64[1.0, 2.0]
    dinp = Float64[0.0, 0.0]
    autodiff(Reverse, arsumsq, Active, Duplicated(inp, dinp))
    @test inp ≈ Float64[1.0, 2.0]
    @test dinp ≈ Float64[6.0, 6.0]
end

@testset "Reshape Activity" begin
    function f(x, bias)
        mout = x + @inbounds vec(bias)[1]
        sin(mout)
    end

    x = [2.0]

    bias = Float32[0.0;;;]
    res = Enzyme.autodiff(Reverse, f, Active, Active(x[1]), Const(bias))

    @test bias[1][1] ≈ 0.0
    @test res[1][1] ≈ cos(x[1])
end

@testset "Reshape" begin

    function rs(x)
        y = reshape(x, 2, 2)
        y[1, 1] *= y[1, 2]
        y[2, 2] *= y[2, 1]
        nothing
    end

    data = Float64[1.0, 2.0, 3.0, 4.0]
    ddata = ones(4)

    autodiff(Reverse, rs, Duplicated(data, ddata))
    @test ddata ≈ [3.0, 5.0, 2.0, 2.0]

    data = Float64[1.0, 2.0, 3.0, 4.0]
    ddata = ones(4)
    autodiff(Forward, rs, Duplicated(data, ddata))
    @test ddata ≈ [4.0, 1.0, 1.0, 6.0]

    # Test for nested differentiation of reshape where Dead Argument Elimination could optimize the helper wrapper
    f_nested(x) = reshape(x, 1)[1]
    function g_nested(x)
        dx = zero(x)
        autodiff(set_runtime_activity(Reverse), f_nested, Duplicated(x, dx))
        return dx
    end
    xv = [3.0]
    dxv = [1.0]
    xm = reshape([3.0], 1, 1)
    dxm = reshape([1.0], 1, 1)
    @test autodiff(set_runtime_activity(Forward), g_nested, Duplicated(xv, dxv))[1] ≈ [0.0]
    @test autodiff(set_runtime_activity(Forward), g_nested, Duplicated(xm, dxm))[1] ≈ [0.0;;]
end

@testset "Array Copy" begin
    F = [2.0, 3.0]

    dF = [0.0, 0.0]

    function copytest(F)
        F2 = copy(F)
        @inbounds F[1] = 1.234
        @inbounds F[2] = 5.678
        @inbounds F2[1] * F2[2]
    end
    autodiff(Reverse, copytest, Duplicated(F, dF))
    @test F ≈ [1.234, 5.678]
    @test dF ≈ [3.0, 2.0]

    @test 31.0 ≈ autodiff(Forward, copytest, Duplicated([2.0, 3.0], [7.0, 5.0]))[1]

    function sh(x)
        Base.sizehint!(x, length(x))
        nothing
    end

    autodiff(Reverse, sh, Duplicated([1.0], [0.0]))
end


for RTA in (false, true)
    @testset "Array push runtime activity=$RTA" begin

        function pusher(x, y)
            push!(x, y)
            x[1] + x[2]
        end

        x = [2.3]
        dx = [0.0]
        rf = @static if VERSION < v"1.11-"
            nothing
        else
            dx.ref.mem
        end
        @test 1.0 ≈ first(Enzyme.autodiff(set_runtime_activity(Reverse, RTA), pusher, Duplicated(x, dx), Active(2.0)))[2]
        @static if VERSION < v"1.11-"
            @test dx ≈ [1.0]
        else
            @test dx ≈ [0.0, 0.0]
            @test rf ≈ [1.0]
        end
        @test x ≈ [2.3, 2.0]


        function pusher_ref(x, y, z)
            push!(x, y[])
            z[] = x[1] + x[2]
            nothing
        end

        yr = Ref(2.0)
        dyr = Ref(0.0)
        dyr2 = Ref(0.0)

        zr = Ref(2.0)
        dzr = Ref(1.0)
        dzr2 = Ref(2.7)

        x = [2.3]
        dx = [0.0]
        dx2 = [0.0]
        rf = @static if VERSION < v"1.11-"
            nothing
        else
            dx.ref.mem
        end

        rf2 = @static if VERSION < v"1.11-"
            nothing
        else
            dx2.ref.mem
        end

        Enzyme.autodiff(set_runtime_activity(Reverse, RTA), pusher_ref, BatchDuplicated(x, (dx, dx2)), BatchDuplicated(yr, (dyr, dyr2)), BatchDuplicated(zr, (dzr, dzr2)))

        @test 1.0 ≈ dyr[]
        @test 2.7 ≈ dyr2[]

        @static if VERSION < v"1.11-"
            @test dx ≈ [1.0]
            @test dx2 ≈ [2.7]
        else
            @test dx ≈ [0.0, 0.0]
            @test dx2 ≈ [0.0, 0.0]
            @test rf ≈ [1.0]
            @test rf2 ≈ [2.7]
        end
        @test x ≈ [2.3, 2.0]

        function double_push(x)
            a = [0.5]
            push!(a, 1.0)
            push!(a, 1.0)
            return x
        end
        y, = Enzyme.autodiff(set_runtime_activity(Reverse, RTA), double_push, Active(1.0))[1]
        @test y == 1.0

        function aloss(a, arr)
            for i in 1:2500
                push!(arr, a)
            end
            return @inbounds arr[2500]
        end
        arr = Float64[]
        darr = Float64[]

        y = autodiff(
            set_runtime_activity(Reverse, RTA),
            aloss,
            Active,
            Active(1.0),
            Duplicated(arr, darr)
        )[1][1]
        @test y == 1.0
        @test arr ≈ ones(2500)

        arr = Float64[]

        y = autodiff(
            set_runtime_activity(Reverse, RTA),
            aloss,
            Active,
            Active(1.0),
            Const(arr)
        )[1][1]
        @test y == 0.0
        @test arr ≈ ones(2500)

        if RTA
            arr = Float64[]
            y = autodiff(
                set_runtime_activity(Reverse),
                aloss,
                Active,
                Active(1.0),
                Duplicated(arr, arr)
            )[1][1]
            @test y == 0.0
            @test arr ≈ ones(2500)
        end

    end
end

@noinline function extract_unsafe_wrap(colptr::Vector{Int}, nzval::Vector{Float64})
    pcol = Base.unsafe_convert(Ptr{Int}, colptr)
    pnz = Base.unsafe_convert(Ptr{Float64}, nzval)
    return (
        Base.unsafe_wrap(Array, pcol, length(colptr)),
        Base.unsafe_wrap(Array, pcol, (length(colptr), 1)),
        Base.unsafe_wrap(Array, pnz, length(nzval)),
        Base.unsafe_wrap(Array, pnz, (length(nzval), 1)),
    )
end

function unsafe_wrap_tuple_test(colptr::Vector{Int}, nzval::Vector{Float64})
    return GC.@preserve colptr nzval begin
        c1, c2, v1, v2 = extract_unsafe_wrap(colptr, nzval)
        v1[c1[1]] + 2.0 * v2[c2[1, 1], 1]
    end
end

@testset "Unsafe wrap" begin
    autodiff(Forward, unsafe_wrap_test, Duplicated(zeros(1), zeros(1)), Const(1), Duplicated(1.0, 2.0))

    colptr = [2, 3]
    nzval = [3.0, 5.0]
    dnzval = zeros(2)
    @test autodiff(Forward, unsafe_wrap_tuple_test, Const(colptr), Duplicated(nzval, [0.0, 1.0]))[1] ≈ 3.0
    autodiff(Reverse, unsafe_wrap_tuple_test, Active, Const(colptr), Duplicated(nzval, dnzval))
    @test dnzval ≈ [0.0, 3.0]
    fill!(dnzval, 0.0)
    autodiff(set_runtime_activity(Reverse), unsafe_wrap_tuple_test, Active, Const(colptr), Duplicated(nzval, dnzval))
    @test dnzval ≈ [0.0, 3.0]
end

# `__cat_offset!` copies an aggregate with inline roots through a critical edge
# that the phi of its roots gets split along.
vcat_view_scalar(x) = sum(abs2, vcat(view(x, 1:2), x[3]))

@testset "vcat of a view and a scalar" begin
    x = [1.0, 2.0, 3.0]
    dx = zero(x)
    autodiff(set_runtime_activity(Reverse), vcat_view_scalar, Active, Duplicated(x, dx))
    @test dx ≈ [2.0, 4.0, 6.0]
    @test Enzyme.gradient(Forward, vcat_view_scalar, x)[1] ≈ [2.0, 4.0, 6.0]
end

function row_copy_sumsq(A)
    B = similar(A, 1, size(A, 2))
    copyto!(B, view(A, 1, :))
    return sum(abs2, B)
end

function row_copy_self_sumsq(A)
    # `dest` aliases `src`, so `copyto!` first copies the view with `unaliascopy`
    copyto!(A, view(A, 2, :))
    return sum(abs2, A)
end

@testset "copyto! from a row view" begin
    # On Julia 1.13.1 the roots of the source view come either from the argument
    # or from `unaliascopy`, and LLVM hoists the load of the merged root into the
    # copy loop's preheader.
    for T in (Float64, ComplexF64)
        A = T[1 2 3; 4 5 6]
        dA = zero(A)
        autodiff(Reverse, row_copy_sumsq, Active, Duplicated(A, dA))
        @test dA ≈ T[2 4 6; 0 0 0]

        A = T[1 2 3; 4 5 6]
        dA = zero(A)
        autodiff(Reverse, row_copy_self_sumsq, Active, Duplicated(A, dA))
        @test dA ≈ T[0 0 6; 8 20 24]
    end
end

struct MixedFloatIntElem3708
    a::Float64
    n::Int
end

msum_3708(w) = sum(k * w[k].a for k in eachindex(w))
f_copyto_3708(dst, src) = (unsafe_copyto!(dst, 1, src, 2, 70); msum_3708(dst))
f_deleteat_3708(v) = (deleteat!(v, 4:5); msum_3708(v))

@testset "Multi-element memtransfer on mixed struct vector (#3708)" begin
    src = [MixedFloatIntElem3708(k, k) for k in 1:72]
    dsrc = [MixedFloatIntElem3708(0.0, 0) for _ in 1:72]
    dst = [MixedFloatIntElem3708(0.0, 0) for _ in 1:70]
    ddst = [MixedFloatIntElem3708(0.0, 0) for _ in 1:70]
    autodiff(Reverse, f_copyto_3708, Active, Duplicated(dst, ddst), Duplicated(src, dsrc))
    @test [dsrc[k].a for k in 1:72] ≈ vcat(0.0, collect(1.0:70.0), 0.0)

    @static if VERSION >= v"1.11-"
        v = [MixedFloatIntElem3708(k, k) for k in 1:75]
        dv = [MixedFloatIntElem3708(0.0, 0) for _ in 1:75]
        dm = dv.ref
        autodiff(Reverse, f_deleteat_3708, Active, Duplicated(v, dv))
        res = [memoryref(dm, k)[].a for k in 1:75]
        @test res ≈ vcat(1.0:3.0, [0.0, 0.0], 4.0:73.0)
    end
end

struct InlineUnionElem
    x::Float64
    u::Union{Nothing, Float64}
    y::Float64
end

inline_union_val(u::Float64) = u
inline_union_val(::Nothing) = 0.0

function inline_union_copy_loss(w, v)
    # of constant length, which is what gets an `enzyme_truetype`
    GC.@preserve w v unsafe_copyto!(pointer(w), pointer(v), 3)
    s = 0.0
    for e in w
        s += e.x * e.y + inline_union_val(e.u)^2
    end
    return s
end

@testset "memmove of structs with an inline Union field" begin
    v = [InlineUnionElem(k, 3.0, 2.0) for k in 1:3]
    dv = [InlineUnionElem(0.0, 0.0, 0.0) for _ in 1:3]
    w = [InlineUnionElem(0.0, 0.0, 0.0) for _ in 1:3]
    dw = [InlineUnionElem(0.0, 0.0, 0.0) for _ in 1:3]
    autodiff(Reverse, inline_union_copy_loss, Active, Duplicated(w, dw), Duplicated(v, dv))
    @test [e.x for e in dv] ≈ [2.0, 2.0, 2.0]
    @test dv[1].u == 6.0
    @test dv[2].u == 6.0
    @test dv[3].u == 6.0
    @test [e.y for e in dv] ≈ [1.0, 2.0, 3.0]
end

function union_array_prod(x)
    v = Vector{Union{Nothing, Float64}}(undef, 3)
    v[1] = x
    v[2] = nothing
    v[3] = 2x
    return (v[1]::Float64) * (v[3]::Float64)
end

@testset "Shadow of an isbits-Union array" begin
    @test autodiff(Reverse, union_array_prod, Active, Active(3.0))[1][1] ≈ 12.0
end

function resize_in_loop_loss(u::Float64, n::Int)
    k = Vector{Float64}(undef, 10)
    s = 0.0
    for _ in 1:n
        k[5] = 0.5 * u
        k[6] = 0.6 * u
        if length(k) < 16
            resize!(k, 16)
        end
        k[16] = k[6] + 0.16 * u
        s += k[16] + k[5]
        resize!(k, 10)
    end
    return s
end

function resize_in_loop_tuple_loss(u::NTuple{2, Float64}, n::Int)
    k = Vector{NTuple{2, Float64}}(undef, 10)
    s = 0.0
    for _ in 1:n
        k[5] = (0.5 * u[1], 0.5 * u[2])
        k[6] = (0.6 * u[1], 0.6 * u[2])
        if length(k) < 16
            resize!(k, 16)
        end
        prev = k[6]
        k[16] = (prev[1] + 0.16 * u[1], prev[2] + 0.16 * u[2])
        s += k[16][1] + k[16][2] + k[5][1] + k[5][2]
        resize!(k, 10)
    end
    return s
end

@noinline first_two_prod(x) = x[1] * x[2]

function resize_after_call(u)
    k = [u, 2u]
    y = first_two_prod(k)
    resize!(k, 16)
    return y + k[1]
end

@testset "Vector used before it is resized" begin
    @test autodiff(Reverse, resize_in_loop_loss, Active, Active(1.0), Const(1))[1][1] ≈ 1.26
    @test autodiff(Reverse, resize_in_loop_loss, Active, Active(1.0), Const(2))[1][1] ≈ 2.52
    @test autodiff(Reverse, resize_in_loop_loss, Active, Active(1.0), Const(3))[1][1] ≈ 3.78
    g1 = autodiff(Reverse, resize_in_loop_tuple_loss, Active, Active((1.0, 2.0)), Const(1))[1][1]
    @test g1[1] ≈ 1.26
    @test g1[2] ≈ 1.26
    g3 = autodiff(Reverse, resize_in_loop_tuple_loss, Active, Active((1.0, 2.0)), Const(3))[1][1]
    @test g3[1] ≈ 3.78
    @test g3[2] ≈ 3.78
    # Not on Julia 1.10, where the data pointer of an array is still taken to
    # never change.
    @static if VERSION >= v"1.11-"
        @test autodiff(Reverse, resize_after_call, Active, Active(3.0))[1][1] ≈ 13.0
    end
end

@static if VERSION >= v"1.11-"
    mutable struct MemoryRefBox
        ref::MemoryRef{Float64}
    end

    @noinline function MemoryRefBox(vals::Vector{Float64})
        mem = Memory{Float64}(undef, length(vals))
        copyto!(mem, vals)
        return MemoryRefBox(memoryref(mem))
    end

    @noinline weak_memory(box::MemoryRefBox) = WeakRef(box.ref.mem)

    function read_then_replace_ref(box::MemoryRefBox, next::MemoryRefBox)
        s = box.ref[] * memoryref(box.ref, 2)[]
        box.ref = next.ref
        return s
    end

    # The copy takes the pointer of `box.ref` without its memory.
    function copy_then_replace_ref(y::Memory{Float64}, box::MemoryRefBox, next::MemoryRefBox)
        c = box.ref[] > 0.0
        unsafe_copyto!(memoryref(y), box.ref, 2)
        box.ref = next.ref
        return c ? y[1] * y[2] : 0.0
    end

    @testset "MemoryRef used before it is replaced" begin
        box = MemoryRefBox([3.0, 5.0])
        dbox = MemoryRefBox([0.0, 0.0])
        next = MemoryRefBox([7.0, 9.0])
        dnext = MemoryRefBox([0.0, 0.0])
        dmem = dbox.ref.mem

        forward, reverse = autodiff_thunk(
            ReverseSplitNoPrimal,
            Const{typeof(read_then_replace_ref)},
            Active,
            Duplicated{MemoryRefBox},
            Duplicated{MemoryRefBox},
        )
        args = (Duplicated(box, dbox), Duplicated(next, dnext))
        tape = forward(Const(read_then_replace_ref), args...)[1]
        reverse(Const(read_then_replace_ref), args..., 1.0, tape)
        @test dmem == [5.0, 3.0]
        @test dnext.ref.mem == [0.0, 0.0]
    end

    @testset "Memory of a replaced MemoryRef stays alive for the reverse pass" begin
        y = Memory{Float64}(undef, 2)
        dy = fill!(Memory{Float64}(undef, 2), 0.0)
        box = MemoryRefBox([3.0, 5.0])
        dbox = MemoryRefBox([0.0, 0.0])
        next = MemoryRefBox([7.0, 9.0])
        dnext = MemoryRefBox([0.0, 0.0])
        # Once the forward pass has run, `dbox` no longer refers to this memory.
        old = weak_memory(dbox)

        forward, reverse = autodiff_thunk(
            ReverseSplitNoPrimal,
            Const{typeof(copy_then_replace_ref)},
            Active,
            Duplicated{Memory{Float64}},
            Duplicated{MemoryRefBox},
            Duplicated{MemoryRefBox},
        )
        args = (Duplicated(y, dy), Duplicated(box, dbox), Duplicated(next, dnext))
        tape = forward(Const(copy_then_replace_ref), args...)[1]
        GC.gc(true)
        @test old.value !== nothing
        # The reverse pass writes through the pointer, so it can only run if the
        # memory is still there.
        if old.value !== nothing
            reverse(Const(copy_then_replace_ref), args..., 1.0, tape)
            @test old.value == [5.0, 3.0]
            @test dnext.ref.mem == [0.0, 0.0]
            @test dy == [0.0, 0.0]
        end
    end
end
