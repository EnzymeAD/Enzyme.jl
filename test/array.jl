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

struct GMCmdA
    x::Float64
end

struct GMCmdB
    a::Float64
    b::Float64
end

struct GMWithPtr
    x::Float64
    r::Vector{Float64}
end

struct GMNestedUnion
    x::Float64
    u::Union{Float64, Nothing}
    y::Float64
end

struct GMUnalignedUnion
    u::Union{Tuple{Float32, UInt8}, Float32}
    y::Float64
end

struct GMWithPtrAndUnion
    x::Float64
    r::Vector{Float64}
    u::Union{Float64, Nothing}
end

struct GMInnerConflict
    u::Union{Float32, Float64}
end

struct GMOuterPlain
    a::Float64
    b::Float64
end

struct GMBig12
    t::NTuple{12, Float64}
end

struct GMBig12WithPtr
    t::NTuple{12, Float64}
    r::Vector{Float64}
end

function gm_union_push_loss(x, y)
    v = Union{GMCmdA, GMCmdB}[]
    for i in 1:10
        if isodd(i)
            push!(v, GMCmdA(x * i))
        else
            push!(v, GMCmdB(x * i, y * i))
        end
    end
    s = 0.0
    for c in v
        if c isa GMCmdA
            s += c.x
        else
            s += c.a + c.b
        end
    end
    return s
end

function gm_union_nothing_push_loss(x)
    v = Union{Float64, Nothing}[]
    for i in 1:6
        push!(v, isodd(i) ? x * i : nothing)
    end
    s = 0.0
    for c in v
        if c isa Float64
            s += c
        end
    end
    return s
end

function gm_copyto_only!(dst, src)
    copyto!(dst, src)
    return nothing
end

function gm_union_copy_loss(src)
    dst = similar(src)
    copyto!(dst, src)
    s = 0.0
    for c in dst
        if c isa GMCmdA
            s += 2.0 * c.x
        else
            s += 3.0 * c.a + 5.0 * c.b
        end
    end
    return s
end

function gm_union_base_copy_loss(src)
    dst = copy(src)
    s = 0.0
    for c in dst
        if c isa GMCmdA
            s += 2.0 * c.x
        else
            s += 3.0 * c.a + 5.0 * c.b
        end
    end
    return s
end

function gm_union_copy_const_loss(dst, src, a)
    copyto!(dst, src)
    s = 0.0
    for c in dst
        if c isa GMCmdA
            s += c.x * a
        else
            s += (c.a + c.b) * a
        end
    end
    return s
end

function gm_union_overwrite_loss(dst, src)
    copyto!(dst, src)
    return (dst[1]::Float64) + 2.0 * (dst[2]::Float64)
end

function gm_stale_nothing_scalar_loss(dst, x)
    s_arr = Union{Float64, Nothing}[x, 2x]
    s = s_arr[1]::Float64
    s_arr[1] = nothing
    copyto!(dst, s_arr)
    return s + (dst[2]::Float64)
end

function gm_union_shift_left(v)
    unsafe_copyto!(v, 1, v, 2, 3)
    return (v[1]::GMCmdA).x + 2.0 * (v[2]::GMCmdB).a + 3.0 * (v[2]::GMCmdB).b + 4.0 * (v[3]::GMCmdA).x
end

function gm_union_shift_right(v)
    unsafe_copyto!(v, 2, v, 1, 3)
    return (v[2]::GMCmdA).x + 2.0 * (v[3]::GMCmdB).a + 3.0 * (v[3]::GMCmdB).b + 4.0 * (v[4]::GMCmdA).x
end

function gm_union_shift_identity(v)
    unsafe_copyto!(v, 1, v, 1, 3)
    return (v[1]::GMCmdA).x + 2.0 * (v[2]::GMCmdB).a + 3.0 * (v[3]::GMCmdA).x
end

function gm_union_shift_from_nothing(v)
    unsafe_copyto!(v, 1, v, 2, 2)
    return (v[1]::Float64) + 2.0 * (v[2]::Float64)
end

function gm_nested_union_copy_loss(src)
    dst = similar(src)
    copyto!(dst, src)
    s = 0.0
    for e in dst
        s += 2.0 * e.x + 3.0 * e.y + (e.u isa Float64 ? 5.0 * e.u : 0.0)
    end
    return s
end

function gm_unaligned_union_copy_loss(src)
    dst = similar(src)
    copyto!(dst, src)
    s = 0.0
    for e in dst
        u = e.u
        s += 3.0 * e.y + (u isa Float32 ? Float64(u) * 2.0 : Float64(u[1]) * 5.0)
    end
    return s
end

function gm_withptr_union_copy_loss(src)
    dst = similar(src)
    copyto!(dst, src)
    s = 0.0
    for e in dst
        s += 2.0 * e.x + 3.0 * e.r[1] + (e.u isa Float64 ? 5.0 * e.u : 0.0)
    end
    return s
end

function gm_read_then_overwrite_union(dst, src)
    s = (dst[1]::GMCmdB).b
    copyto!(dst, src)
    return s + (dst[1]::GMCmdA).x
end

function gm_union_memref_offset_loss(src)
    dst = Union{Float64, Nothing}[nothing, nothing]
    unsafe_copyto!(memoryref(dst.ref.mem, 1), memoryref(src.ref.mem, 2), 2)
    return (dst[1]::Float64) * 3.0 + (dst[2]::Float64) * 5.0
end

function gm_memref_copy_loss(x)
    src = MemoryRef{Float64}[memoryref(x.ref.mem, 2)]
    dst = similar(src)
    copyto!(dst, src)
    return dst[1][] * 5.0
end

function gm_memref_const_loss(dst, src, a)
    copyto!(dst, src)
    return dst[1][] * a
end

function gm_union_ptr_copy_loss(x)
    src = Union{Ptr{Float64}, Nothing}[pointer(x), nothing]
    dst = similar(src)
    copyto!(dst, src)
    return unsafe_load(dst[1]::Ptr{Float64}) * 3.0
end

function gm_union_ptr_float_copy_loss(x, y)
    src = Union{Ptr{Float64}, Float64}[pointer(x), y]
    dst = similar(src)
    copyto!(dst, src)
    return unsafe_load(dst[1]::Ptr{Float64}) * 3.0 + (dst[2]::Float64) * 5.0
end

function gm_union_ptr_overlap_shift(x, y, z)
    v = Union{Tuple{Ptr{Float64}, Float64}, Tuple{Ptr{Float64}, Nothing}}[
        (pointer(x), x[1]),
        (pointer(y), nothing),
        (pointer(z), z[1]),
    ]
    unsafe_copyto!(v, 2, v, 1, 2)
    e2 = v[2]::Tuple{Ptr{Float64}, Float64}
    e3 = v[3]::Tuple{Ptr{Float64}, Nothing}
    return unsafe_load(e2[1]) * 2.0 + e2[2] * 3.0 + unsafe_load(e3[1]) * 5.0
end

function gm_withptr_copy_loss(src)
    dst = similar(src)
    copyto!(dst, src)
    return dst[1].x * 2.0 + dst[1].r[1] * 3.0 + dst[2].x * 5.0 + dst[2].r[1] * 7.0
end

function gm_withptr_const_loss(dst, src, a)
    copyto!(dst, src)
    return (dst[1].x + dst[1].r[1] + dst[2].x) * a
end

function gm_withptr_shift_left(v)
    unsafe_copyto!(v, 1, v, 2, 2)
    return v[1].x + 2.0 * v[1].r[1] + 3.0 * v[2].x + 5.0 * v[2].r[1]
end

function gm_withptr_shift_right(v)
    unsafe_copyto!(v, 2, v, 1, 2)
    return v[2].x + 2.0 * v[2].r[1] + 3.0 * v[3].x + 5.0 * v[3].r[1]
end

function gm_withptr_undef_copy_loss(src)
    dst = Vector{GMWithPtr}(undef, 2)
    unsafe_copyto!(dst, 1, src, 1, 2)
    return dst[1].x * 3.0 + dst[1].r[1] * 5.0
end

function gm_any_push_loss(x)
    v = Any[]
    for i in 1:6
        push!(v, [x * i])
    end
    s = 0.0
    for e in v
        s += (e::Vector{Float64})[1]
    end
    return s
end

function gm_any_const_loss(dst, src, x)
    copyto!(dst, src)
    return (dst[1]::Float64) * x + (dst[2]::Vector{Float64})[1] * x
end

function gm_any_undef_copy_loss(src)
    dst = Vector{Any}(undef, 2)
    unsafe_copyto!(dst, 1, src, 1, 2)
    return (dst[1]::Vector{Float64})[1] * 5.0
end

function gm_any_shift_right(v)
    unsafe_copyto!(v, 2, v, 1, 2)
    return (v[2]::Vector{Float64})[1] * 2.0 + (v[3]::Vector{Float64})[1] * 5.0
end

@static if VERSION >= v"1.11-"
    @testset "GenericMemory copyto" begin
        @testset "Boxed Vector{Any} push! and Const(src) non-interned zero boxes" begin
            @test autodiff(Reverse, gm_any_push_loss, Active, Active(0.5))[1][1] ≈ 21.0
            @test autodiff(Forward, gm_any_push_loss, Duplicated(0.5, 1.0))[1] ≈ 21.0

            # Repeated Rev -> Fwd must never mutate Julia's interned boxed 0.0
            for _ in 1:2
                src = Any[2.0, [3.0]]
                dst = Any[0.0, [0.0]]
                ddst = Any[0.0, [0.0]]
                @test autodiff(Reverse, gm_any_const_loss, Active, Duplicated(dst, ddst), Const(src), Active(5.0))[1][3] ≈ 5.0
                @test src == Any[2.0, [3.0]]

                dst2 = Any[0.0, [0.0]]
                ddst2 = Any[0.0, [0.0]]
                @test autodiff(Forward, gm_any_const_loss, Duplicated(dst2, ddst2), Const(src), Duplicated(5.0, 1.0))[1] ≈ 5.0
                @test ddst2 == Any[0.0, [0.0]]
            end
            @test Enzyme.make_zero(2.0) === 0.0

            src_a = Any[2.0, [3.0]]
            dst_a = Any[0.0, [0.0]]
            ddst_a = Any[0.0, [0.0]]
            @test autodiff(set_runtime_activity(Reverse), gm_any_const_loss, Active, Duplicated(dst_a, ddst_a), Duplicated(src_a, src_a), Active(5.0))[1][3] ≈ 5.0
            @test autodiff(set_runtime_activity(Forward), gm_any_const_loss, Duplicated(dst_a, ddst_a), Duplicated(src_a, src_a), Duplicated(5.0, 1.0))[1] ≈ 5.0

            # #undef boxed slot and Const(src) with #undef
            src_u = Vector{Any}(undef, 2)
            src_u[1] = [3.0]
            dsrc_u = Vector{Any}(undef, 2)
            dsrc_u[1] = [0.0]
            autodiff(Reverse, gm_any_undef_copy_loss, Active, Duplicated(src_u, dsrc_u))
            @test dsrc_u[1] == [5.0]
            @test !isassigned(dsrc_u, 2)

            # Overlapping shift
            dr1, dr2, dr3 = [0.0], [0.0], [0.0]
            va = Any[[1.0], [2.0], [3.0]]
            dva = Any[dr1, dr2, dr3]
            autodiff(Reverse, gm_any_shift_right, Active, Duplicated(va, dva))
            @test dr1 == [2.0] && dr2 == [5.0] && dr3 == [0.0]
            @test dva[2] === dr1 && dva[3] === dr2
        end

        @testset "Inline non-union structs (floats, GC pointers, shifts, #undef, batch)" begin
            for rta in (false, true)
                src = [GMWithPtr(2.0, [3.0]), GMWithPtr(4.0, [5.0])]
                dsrc = [GMWithPtr(0.0, [0.0]), GMWithPtr(0.0, [0.0])]
                autodiff(set_runtime_activity(Reverse, rta), gm_withptr_copy_loss, Active, Duplicated(src, dsrc))
                @test dsrc[1].x ≈ 2.0 && dsrc[1].r == [3.0]
                @test dsrc[2].x ≈ 5.0 && dsrc[2].r == [7.0]

                dsrc_f = [GMWithPtr(1.0, [1.0]), GMWithPtr(1.0, [1.0])]
                @test autodiff(set_runtime_activity(Forward, rta), gm_withptr_copy_loss, Duplicated(src, dsrc_f))[1] ≈ 17.0

                dst_c = [GMWithPtr(0.0, [0.0]), GMWithPtr(0.0, [0.0])]
                ddst_c = [GMWithPtr(0.0, [0.0]), GMWithPtr(0.0, [0.0])]
                @test autodiff(set_runtime_activity(Reverse, rta), gm_withptr_const_loss, Active, Duplicated(dst_c, ddst_c), Const(src), Active(7.0))[1][3] ≈ 9.0
                @test autodiff(set_runtime_activity(Forward, rta), gm_withptr_const_loss, Duplicated(dst_c, ddst_c), Const(src), Duplicated(7.0, 1.0))[1] ≈ 9.0
                @test src[1].r == [3.0] && src[2].r == [5.0]
            end

            # Runtime-inactive Duplicated(src, src)
            src_wp = [GMWithPtr(2.0, [3.0]), GMWithPtr(4.0, [5.0])]
            dst_wp = [GMWithPtr(0.0, [0.0]), GMWithPtr(0.0, [0.0])]
            ddst_wp = [GMWithPtr(0.0, [0.0]), GMWithPtr(0.0, [0.0])]
            @test autodiff(set_runtime_activity(Reverse), gm_withptr_const_loss, Active, Duplicated(dst_wp, ddst_wp), Duplicated(src_wp, src_wp), Active(7.0))[1][3] ≈ 9.0
            @test autodiff(set_runtime_activity(Forward), gm_withptr_const_loss, Duplicated(dst_wp, ddst_wp), Duplicated(src_wp, src_wp), Duplicated(7.0, 1.0))[1] ≈ 9.0
            @test src_wp[1].r == [3.0] && src_wp[2].r == [5.0]

            # #undef (NULL) pointer slot
            src_u = Vector{GMWithPtr}(undef, 2)
            src_u[1] = GMWithPtr(2.0, [3.0])
            dsrc_u = Vector{GMWithPtr}(undef, 2)
            dsrc_u[1] = GMWithPtr(0.0, [0.0])
            autodiff(Reverse, gm_withptr_undef_copy_loss, Active, Duplicated(src_u, dsrc_u))
            @test dsrc_u[1].x ≈ 3.0 && dsrc_u[1].r == [5.0]
            @test !isassigned(dsrc_u, 2)

            # Overlapping shifts
            dr1_l, dr2_l, dr3_l = [0.0], [0.0], [0.0]
            wp_l = [GMWithPtr(1.0, [10.0]), GMWithPtr(2.0, [20.0]), GMWithPtr(3.0, [30.0])]
            dwp_l = [GMWithPtr(0.0, dr1_l), GMWithPtr(0.0, dr2_l), GMWithPtr(0.0, dr3_l)]
            autodiff(Reverse, gm_withptr_shift_left, Active, Duplicated(wp_l, dwp_l))
            @test dwp_l[1].x ≈ 0.0 && dwp_l[2].x ≈ 1.0 && dwp_l[3].x ≈ 3.0
            @test dr1_l == [0.0] && dr2_l == [2.0] && dr3_l == [5.0]
            @test dwp_l[1].r === dr2_l && dwp_l[2].r === dr3_l

            dr1_r, dr2_r, dr3_r = [0.0], [0.0], [0.0]
            wp_r = [GMWithPtr(1.0, [10.0]), GMWithPtr(2.0, [20.0]), GMWithPtr(3.0, [30.0])]
            dwp_r = [GMWithPtr(0.0, dr1_r), GMWithPtr(0.0, dr2_r), GMWithPtr(0.0, dr3_r)]
            autodiff(Reverse, gm_withptr_shift_right, Active, Duplicated(wp_r, dwp_r))
            @test dwp_r[1].x ≈ 1.0 && dwp_r[2].x ≈ 3.0 && dwp_r[3].x ≈ 0.0
            @test dr1_r == [2.0] && dr2_r == [5.0] && dr3_r == [0.0]
            @test dwp_r[2].r === dr1_r && dwp_r[3].r === dr2_r

            # Pre-populated cotangent preservation + >8-float coalesced run loop + batch mode + zero-length
            big_src = [GMBig12WithPtr(ntuple(Float64, 12), [1.0])]
            big_dsrc = [GMBig12WithPtr(ntuple(_ -> 0.0, 12), [0.0])]
            big_dst = copy(big_src)
            big_ddst = [GMBig12WithPtr(ntuple(i -> Float64(2i), 12), [0.0])]
            autodiff(Reverse, gm_copyto_only!, Duplicated(big_dst, big_ddst), Duplicated(big_src, big_dsrc))
            @test big_dsrc[1].t == ntuple(i -> Float64(2i), 12)
            @test big_ddst[1].t == ntuple(_ -> 0.0, 12)

            src_b = [GMWithPtr(2.0, [1.0]), GMWithPtr(3.0, [2.0])]
            dsrc_b1 = [GMWithPtr(0.0, [0.0]), GMWithPtr(0.0, [0.0])]
            dsrc_b2 = [GMWithPtr(0.0, [0.0]), GMWithPtr(0.0, [0.0])]
            dst_b = copy(src_b)
            ddst_b1 = [GMWithPtr(4.0, [0.0]), GMWithPtr(5.0, [0.0])]
            ddst_b2 = [GMWithPtr(40.0, [0.0]), GMWithPtr(50.0, [0.0])]
            autodiff(Reverse, gm_copyto_only!, BatchDuplicated(dst_b, (ddst_b1, ddst_b2)), BatchDuplicated(src_b, (dsrc_b1, dsrc_b2)))
            @test dsrc_b1[1].x ≈ 4.0 && dsrc_b1[2].x ≈ 5.0
            @test dsrc_b2[1].x ≈ 40.0 && dsrc_b2[2].x ≈ 50.0
            @test ddst_b1[1].x ≈ 0.0 && ddst_b2[2].x ≈ 0.0

            z_src = GMWithPtr[]
            z_dsrc = GMWithPtr[]
            z_dst = GMWithPtr[]
            z_ddst = GMWithPtr[]
            autodiff(Reverse, gm_copyto_only!, Duplicated(z_dst, z_ddst), Duplicated(z_src, z_dsrc))
            @test isempty(z_dsrc)
        end

        @testset "isbits-Union push! growth" begin
            for rta in (false, true)
                dx, dy = autodiff(set_runtime_activity(Reverse, rta), gm_union_push_loss, Active, Active(0.3), Active(0.7))[1]
                @test dx ≈ 55.0
                @test dy ≈ 30.0
                @test autodiff(set_runtime_activity(Forward, rta), gm_union_push_loss, Duplicated(0.3, 1.0), Duplicated(0.7, 0.0))[1] ≈ 55.0
                @test autodiff(set_runtime_activity(Forward, rta), gm_union_push_loss, Duplicated(0.3, 0.0), Duplicated(0.7, 1.0))[1] ≈ 30.0

                dn = autodiff(set_runtime_activity(Reverse, rta), gm_union_nothing_push_loss, Active, Active(0.4))[1][1]
                @test dn ≈ 9.0
                @test autodiff(set_runtime_activity(Forward, rta), gm_union_nothing_push_loss, Duplicated(0.4, 1.0))[1] ≈ 9.0
            end
        end

        @testset "isbits-Union copy, copyto!, Const/RT-inactive src, stale bytes" begin
            for rta in (false, true)
                src = Union{GMCmdA, GMCmdB}[GMCmdA(2.0), GMCmdB(3.0, 4.0), GMCmdA(5.0)]
                dsrc = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0), GMCmdA(0.0)]
                autodiff(set_runtime_activity(Reverse, rta), gm_union_copy_loss, Active, Duplicated(src, dsrc))
                @test dsrc == Union{GMCmdA, GMCmdB}[GMCmdA(2.0), GMCmdB(3.0, 5.0), GMCmdA(2.0)]

                @static if VERSION >= v"1.13-"
                    dsrc_c = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0), GMCmdA(0.0)]
                    autodiff(set_runtime_activity(Reverse, rta), gm_union_base_copy_loss, Active, Duplicated(src, dsrc_c))
                    @test dsrc_c == Union{GMCmdA, GMCmdB}[GMCmdA(2.0), GMCmdB(3.0, 5.0), GMCmdA(2.0)]
                end

                dsrc_fwd = Union{GMCmdA, GMCmdB}[GMCmdA(1.0), GMCmdB(1.0, 1.0), GMCmdA(1.0)]
                @test autodiff(set_runtime_activity(Forward, rta), gm_union_copy_loss, Duplicated(src, dsrc_fwd))[1] ≈ 12.0

                # Const(src)
                dst = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0), GMCmdA(0.0)]
                ddst = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0), GMCmdA(0.0)]
                da = autodiff(set_runtime_activity(Reverse, rta), gm_union_copy_const_loss, Active, Duplicated(dst, ddst), Const(src), Active(7.0))[1][3]
                @test da ≈ 14.0
                @test autodiff(set_runtime_activity(Forward, rta), gm_union_copy_const_loss, Duplicated(dst, ddst), Const(src), Duplicated(7.0, 1.0))[1] ≈ 14.0
            end

            # Runtime-inactive Duplicated(src, src)
            src_rt = Union{GMCmdA, GMCmdB}[GMCmdA(2.0), GMCmdB(3.0, 4.0), GMCmdA(5.0)]
            dst_rt = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0), GMCmdA(0.0)]
            ddst_rt = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0), GMCmdA(0.0)]
            @test autodiff(set_runtime_activity(Reverse), gm_union_copy_const_loss, Active, Duplicated(dst_rt, ddst_rt), Duplicated(src_rt, src_rt), Active(7.0))[1][3] ≈ 14.0
            @test autodiff(set_runtime_activity(Forward), gm_union_copy_const_loss, Duplicated(dst_rt, ddst_rt), Duplicated(src_rt, src_rt), Duplicated(7.0, 1.0))[1] ≈ 14.0

            # Pre-populated cotangent preservation when tags match
            dst_p = Union{Float64, Nothing}[1.0, nothing]
            ddst_p = Union{Float64, Nothing}[7.0, nothing]
            src_p = Union{Float64, Nothing}[2.0, nothing]
            dsrc_p = Union{Float64, Nothing}[0.0, nothing]
            autodiff(Reverse, gm_copyto_only!, Duplicated(dst_p, ddst_p), Duplicated(src_p, dsrc_p))
            @test dsrc_p[1] ≈ 7.0
            @test ddst_p[1] ≈ 0.0

            # Read input dst[1]::GMCmdB, overwrite via copyto! with GMCmdA, read dst[1]::GMCmdA:
            # reverse must restore ddst[1]'s pre-copyto GMCmdB tag so input gradient is readable
            dst_ro = Union{GMCmdA, GMCmdB}[GMCmdB(2.0, 3.0)]
            ddst_ro = Union{GMCmdA, GMCmdB}[GMCmdB(0.0, 0.0)]
            src_ro = Union{GMCmdA, GMCmdB}[GMCmdA(4.0)]
            dsrc_ro = Union{GMCmdA, GMCmdB}[GMCmdA(0.0)]
            autodiff(Reverse, gm_read_then_overwrite_union, Active, Duplicated(dst_ro, ddst_ro), Duplicated(src_ro, dsrc_ro))
            @test dsrc_ro == Union{GMCmdA, GMCmdB}[GMCmdA(1.0)]
            @test ddst_ro == Union{GMCmdA, GMCmdB}[GMCmdB(0.0, 1.0)]

            # Stale bytes in ddst when tag changes Nothing -> Float64 must be zeroed
            dst_s = Union{Float64, Nothing}[nothing, nothing]
            ddst_s = Union{Float64, Nothing}[999.0, 888.0]
            ddst_s[1] = nothing
            ddst_s[2] = nothing
            src_s = Union{Float64, Nothing}[2.0, 3.0]
            dsrc_s = Union{Float64, Nothing}[0.0, 0.0]
            autodiff(Reverse, gm_union_overwrite_loss, Active, Duplicated(dst_s, ddst_s), Duplicated(src_s, dsrc_s))
            @test dsrc_s[1] ≈ 1.0
            @test dsrc_s[2] ≈ 2.0

            # Stale bytes in ddst[nothing] must not leak into dsrc when src[1] is nothing
            dst_sn = Union{Float64, Nothing}[nothing, nothing]
            ddst_sn = Union{Float64, Nothing}[999.0, 888.0]
            ddst_sn[1] = nothing
            ddst_sn[2] = nothing
            @test autodiff(Reverse, gm_stale_nothing_scalar_loss, Active, Duplicated(dst_sn, ddst_sn), Active(4.0))[1][2] ≈ 3.0
        end

        @testset "Conflicting unions and nested unions in split mode + GC" begin
            for T in (Union{Float32, Float64}, Union{Float64, Int64})
                src = T == Union{Float32, Float64} ? T[2.0f0, 3.0, 4.0f0] : T[2.0, 42, 3.0]
                dsrc = T == Union{Float32, Float64} ? T[0.0f0, 0.0, 0.0f0] : T[0.0, 0, 0.0]
                dst = copy(src)
                ddst = T == Union{Float32, Float64} ? T[5.0f0, 7.0, 11.0f0] : T[5.0, 0, 7.0]
                autodiff(Reverse, gm_copyto_only!, Duplicated(dst, ddst), Duplicated(src, dsrc))
                @test dsrc == (T == Union{Float32, Float64} ? T[5.0f0, 7.0, 11.0f0] : T[5.0, 0, 7.0])
                @test ddst == (T == Union{Float32, Float64} ? T[0.0f0, 0.0, 0.0f0] : T[0.0, 0, 0.0])
            end

            # Nested conflicting union inside outer union, in split mode with src tag mutation + GC
            src6 = Union{GMInnerConflict, GMOuterPlain}[GMInnerConflict(2.0f0), GMInnerConflict(3.0), GMOuterPlain(4.0, 5.0)]
            dsrc6 = Union{GMInnerConflict, GMOuterPlain}[GMInnerConflict(0.0f0), GMInnerConflict(0.0), GMOuterPlain(0.0, 0.0)]
            dst6 = Union{GMInnerConflict, GMOuterPlain}[GMOuterPlain(0.0, 0.0), GMOuterPlain(0.0, 0.0), GMInnerConflict(0.0)]
            ddst6 = Union{GMInnerConflict, GMOuterPlain}[GMOuterPlain(99.0, 88.0), GMOuterPlain(77.0, 66.0), GMInnerConflict(55.0)]
            fwd, rev = autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(gm_copyto_only!)}, Const, Duplicated{typeof(dst6)}, Duplicated{typeof(src6)})
            tape, _, _ = fwd(Const(gm_copyto_only!), Duplicated(dst6, ddst6), Duplicated(src6, dsrc6))
            @test ddst6 == Union{GMInnerConflict, GMOuterPlain}[GMInnerConflict(0.0f0), GMInnerConflict(0.0), GMOuterPlain(0.0, 0.0)]
            ddst6[1] = GMInnerConflict(3.0f0)
            ddst6[2] = GMInnerConflict(5.0)
            ddst6[3] = GMOuterPlain(7.0, 11.0)
            src6[1] = GMOuterPlain(0.0, 0.0)
            src6[2] = GMOuterPlain(0.0, 0.0)
            src6[3] = GMInnerConflict(0.0f0)
            GC.gc(true)
            rev(Const(gm_copyto_only!), Duplicated(dst6, ddst6), Duplicated(src6, dsrc6), tape)
            @test dsrc6 == Union{GMInnerConflict, GMOuterPlain}[GMInnerConflict(3.0f0), GMInnerConflict(5.0), GMOuterPlain(7.0, 11.0)]
            @test ddst6 == Union{GMInnerConflict, GMOuterPlain}[GMOuterPlain(0.0, 0.0), GMOuterPlain(0.0, 0.0), GMInnerConflict(0.0)]

            # OuterPlain.b at byte 8 must not be corrupted by GMInnerConflict's inline tag at byte 8
            src7 = Union{GMInnerConflict, GMOuterPlain}[GMOuterPlain(1.0, 2.0), GMOuterPlain(3.0, 4.0)]
            dsrc7 = Union{GMInnerConflict, GMOuterPlain}[GMOuterPlain(0.0, 0.0), GMOuterPlain(0.0, 0.0)]
            dst7 = copy(src7)
            ddst7 = Union{GMInnerConflict, GMOuterPlain}[GMOuterPlain(1.5, 2.5), GMOuterPlain(3.5, 4.5)]
            autodiff(Reverse, gm_copyto_only!, Duplicated(dst7, ddst7), Duplicated(src7, dsrc7))
            @test dsrc7 == Union{GMInnerConflict, GMOuterPlain}[GMOuterPlain(1.5, 2.5), GMOuterPlain(3.5, 4.5)]
            @test ddst7 == Union{GMInnerConflict, GMOuterPlain}[GMOuterPlain(0.0, 0.0), GMOuterPlain(0.0, 0.0)]
        end

        @testset "Overlapping union shifts and nested inline unions" begin
            v_l = Union{GMCmdA, GMCmdB}[GMCmdA(1.0), GMCmdA(2.0), GMCmdB(3.0, 4.0), GMCmdA(5.0)]
            dv_l = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdA(0.0), GMCmdB(0.0, 0.0), GMCmdA(0.0)]
            autodiff(Reverse, gm_union_shift_left, Active, Duplicated(v_l, dv_l))
            @test dv_l == Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdA(1.0), GMCmdB(2.0, 3.0), GMCmdA(4.0)]

            v_r = Union{GMCmdA, GMCmdB}[GMCmdA(1.0), GMCmdB(2.0, 3.0), GMCmdA(4.0), GMCmdA(5.0)]
            dv_r = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0), GMCmdA(0.0), GMCmdA(0.0)]
            autodiff(Reverse, gm_union_shift_right, Active, Duplicated(v_r, dv_r))
            @test dv_r == Union{GMCmdA, GMCmdB}[GMCmdA(1.0), GMCmdB(2.0, 3.0), GMCmdA(4.0), GMCmdA(0.0)]

            v_i = Union{GMCmdA, GMCmdB}[GMCmdA(1.0), GMCmdB(2.0, 3.0), GMCmdA(4.0)]
            dv_i = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0), GMCmdA(0.0)]
            autodiff(Reverse, gm_union_shift_identity, Active, Duplicated(v_i, dv_i))
            @test dv_i == Union{GMCmdA, GMCmdB}[GMCmdA(1.0), GMCmdB(2.0, 0.0), GMCmdA(3.0)]

            v_n = Union{Float64, Nothing}[nothing, 2.0, 3.0]
            dv_n = Union{Float64, Nothing}[999.0, 0.0, 0.0]
            dv_n[1] = nothing
            autodiff(Reverse, gm_union_shift_from_nothing, Active, Duplicated(v_n, dv_n))
            @test dv_n[1] === nothing
            @test dv_n[2] ≈ 1.0
            @test dv_n[3] ≈ 2.0

            # Nested inline union (aligned, unaligned maxsz, and combined with GC pointer)
            nu = [GMNestedUnion(1.0, 2.0, 3.0), GMNestedUnion(4.0, nothing, 5.0)]
            dnu = [GMNestedUnion(0.0, 0.0, 0.0), GMNestedUnion(0.0, nothing, 0.0)]
            autodiff(Reverse, gm_nested_union_copy_loss, Active, Duplicated(nu, dnu))
            @test dnu[1].x ≈ 2.0 && dnu[1].u ≈ 5.0 && dnu[1].y ≈ 3.0
            @test dnu[2].x ≈ 2.0 && dnu[2].u === nothing && dnu[2].y ≈ 3.0

            uu = [GMUnalignedUnion(2.0f0, 3.0), GMUnalignedUnion((4.0f0, 0x01), 5.0)]
            duu = [GMUnalignedUnion(0.0f0, 0.0), GMUnalignedUnion((0.0f0, 0x00), 0.0)]
            autodiff(Reverse, gm_unaligned_union_copy_loss, Active, Duplicated(uu, duu))
            @test duu[1] == GMUnalignedUnion(2.0f0, 3.0)
            @test duu[2] == GMUnalignedUnion((5.0f0, 0x00), 3.0)

            wpu = [GMWithPtrAndUnion(1.0, [2.0], 3.0), GMWithPtrAndUnion(4.0, [5.0], nothing)]
            dwpu = [GMWithPtrAndUnion(0.0, [0.0], 0.0), GMWithPtrAndUnion(0.0, [0.0], nothing)]
            autodiff(Reverse, gm_withptr_union_copy_loss, Active, Duplicated(wpu, dwpu))
            @test dwpu[1].x ≈ 2.0 && dwpu[1].r == [3.0] && dwpu[1].u ≈ 5.0
            @test dwpu[2].x ≈ 2.0 && dwpu[2].r == [3.0] && dwpu[2].u === nothing
        end

        @testset "Union batch mode, >8-float runs, zero-length, zero-size, and offset" begin
            src_b = Union{GMCmdA, GMCmdB}[GMCmdA(2.0), GMCmdB(3.0, 4.0)]
            dsrc_b1 = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0)]
            dsrc_b2 = Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0)]
            dst_b = copy(src_b)
            ddst_b1 = Union{GMCmdA, GMCmdB}[GMCmdA(1.0), GMCmdB(2.0, 3.0)]
            ddst_b2 = Union{GMCmdA, GMCmdB}[GMCmdA(10.0), GMCmdB(20.0, 30.0)]
            autodiff(Reverse, gm_copyto_only!, BatchDuplicated(dst_b, (ddst_b1, ddst_b2)), BatchDuplicated(src_b, (dsrc_b1, dsrc_b2)))
            @test dsrc_b1 == Union{GMCmdA, GMCmdB}[GMCmdA(1.0), GMCmdB(2.0, 3.0)]
            @test dsrc_b2 == Union{GMCmdA, GMCmdB}[GMCmdA(10.0), GMCmdB(20.0, 30.0)]
            @test ddst_b1 == Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0)]
            @test ddst_b2 == Union{GMCmdA, GMCmdB}[GMCmdA(0.0), GMCmdB(0.0, 0.0)]

            big_src = Union{GMBig12, Nothing}[GMBig12(ntuple(Float64, 12)), nothing]
            big_dsrc = Union{GMBig12, Nothing}[GMBig12(ntuple(_ -> 0.0, 12)), nothing]
            big_dst = copy(big_src)
            big_ddst = Union{GMBig12, Nothing}[GMBig12(ntuple(i -> Float64(2i), 12)), nothing]
            autodiff(Reverse, gm_copyto_only!, Duplicated(big_dst, big_ddst), Duplicated(big_src, big_dsrc))
            @test big_dsrc[1] == GMBig12(ntuple(i -> Float64(2i), 12))
            @test big_ddst[1] == GMBig12(ntuple(_ -> 0.0, 12))

            z_src = Union{GMCmdA, GMCmdB}[]
            z_dsrc = Union{GMCmdA, GMCmdB}[]
            z_dst = Union{GMCmdA, GMCmdB}[]
            z_ddst = Union{GMCmdA, GMCmdB}[]
            autodiff(Reverse, gm_copyto_only!, Duplicated(z_dst, z_ddst), Duplicated(z_src, z_dsrc))
            @test isempty(z_dsrc)

            zs_src = Union{Nothing, Missing}[nothing, missing, nothing]
            zs_dsrc = copy(zs_src)
            zs_dst = Union{Nothing, Missing}[missing, nothing, missing]
            zs_ddst = copy(zs_dst)
            autodiff(Reverse, gm_copyto_only!, Duplicated(zs_dst, zs_ddst), Duplicated(zs_src, zs_dsrc))
            @test isequal(zs_dst, zs_src)

            m_src = Union{Float64, Nothing}[nothing, 2.0, 4.0]
            m_dsrc = Union{Float64, Nothing}[nothing, 0.0, 0.0]
            autodiff(Reverse, gm_union_memref_offset_loss, Active, Duplicated(m_src, m_dsrc))
            @test m_dsrc[1] === nothing && m_dsrc[2] ≈ 3.0 && m_dsrc[3] ≈ 5.0
        end

        @testset "Inline MemoryRef and raw Ptr / union-Ptr elements" begin
            # Active MemoryRef{Float64} with non-zero offset
            xm = [1.0, 2.0, 3.0]
            dxm = [0.0, 0.0, 0.0]
            autodiff(Reverse, gm_memref_copy_loss, Active, Duplicated(xm, dxm))
            @test dxm == [0.0, 5.0, 0.0]
            @test autodiff(Forward, gm_memref_copy_loss, Duplicated(xm, [0.0, 1.0, 0.0]))[1] ≈ 5.0

            # Const(src) for Vector{MemoryRef{Float64}} must rebase shadow ptr into zeroed Memory
            xmc = [1.0, 2.0]
            mr_src = MemoryRef{Float64}[memoryref(xmc.ref.mem, 2)]
            mr_dst = similar(mr_src)
            mr_ddst = similar(mr_src)
            @test autodiff(Reverse, gm_memref_const_loss, Active, Duplicated(mr_dst, mr_ddst), Const(mr_src), Active(7.0))[1][3] ≈ 2.0
            @test xmc == [1.0, 2.0]
            @test autodiff(Forward, gm_memref_const_loss, Duplicated(mr_dst, mr_ddst), Const(mr_src), Duplicated(7.0, 1.0))[1] ≈ 2.0

            # Union{Ptr{Float64}, Nothing} and Union{Ptr{Float64}, Float64}
            xp = [2.0]
            dxp = [0.0]
            autodiff(Reverse, gm_union_ptr_copy_loss, Active, Duplicated(xp, dxp))
            @test dxp == [3.0]
            @test autodiff(Forward, gm_union_ptr_copy_loss, Duplicated(xp, [1.0]))[1] ≈ 3.0

            xp2 = [2.0]
            dxp2 = [0.0]
            _, dy = autodiff(Reverse, gm_union_ptr_float_copy_loss, Active, Duplicated(xp2, dxp2), Active(4.0))[1]
            @test dxp2 == [3.0]
            @test dy ≈ 5.0
            @test autodiff(Forward, gm_union_ptr_float_copy_loss, Duplicated(xp2, [1.0]), Duplicated(4.0, 1.0))[1] ≈ 8.0

            # Overlapping shift of Union containing raw Ptr + tag change
            xo, yo, zo = [2.0], [3.0], [4.0]
            dxo, dyo, dzo = [0.0], [0.0], [0.0]
            autodiff(Reverse, gm_union_ptr_overlap_shift, Active, Duplicated(xo, dxo), Duplicated(yo, dyo), Duplicated(zo, dzo))
            @test dxo == [5.0] && dyo == [5.0] && dzo == [0.0]
        end
    end
end
