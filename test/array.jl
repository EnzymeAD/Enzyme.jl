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

@testset "Heterogeneous vcat, hcat, hvcat, and hvncat" begin
    x = [1.0, 2.0, 3.0]
    y = [10.0, 20.0]
    M = [1.0 2.0; 3.0 4.0]
    C = ones(2, 2)

    # 1D vcat of SubArray + Vector
    f_vcat(v) = sum(abs2, vcat(view(v, 1:2), v))
    dx = zero(x)
    autodiff(Reverse, f_vcat, Active, Duplicated(x, dx))
    @test dx ≈ [4.0, 8.0, 6.0]

    dx = zero(x)
    _, val = autodiff(ReverseWithPrimal, f_vcat, Active, Duplicated(x, dx))
    @test dx ≈ [4.0, 8.0, 6.0]
    @test val ≈ f_vcat(x)

    @test autodiff(Forward, f_vcat, Duplicated(x, ones(3)))[1] ≈ 18.0
    @test autodiff(set_runtime_activity(Forward), f_vcat, Duplicated(x, ones(3)))[1] ≈ 18.0
    dx = zero(x)
    autodiff(set_runtime_activity(Reverse), f_vcat, Active, Duplicated(x, dx))
    @test dx ≈ [4.0, 8.0, 6.0]

    dx1, dx2 = zero(x), zero(x)
    autodiff(Reverse, f_vcat, Active, BatchDuplicated(x, (dx1, dx2)))
    @test dx1 ≈ [4.0, 8.0, 6.0]
    @test dx2 ≈ [4.0, 8.0, 6.0]
    d1, d2 = autodiff(Forward, f_vcat, BatchDuplicated(x, ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])))[1]
    @test d1 ≈ 4.0
    @test d2 ≈ 8.0

    # [view; vec]
    dx = zero(x)
    autodiff(Reverse, v -> sum(abs2, [view(v, 1:2); v]), Active, Duplicated(x, dx))
    @test dx ≈ [4.0, 8.0, 6.0]

    # hcat of SubArray + Matrix and [view mat]
    f_hcat(m) = sum(abs2, hcat(view(m, :, 1:1), m))
    dM = zero(M)
    autodiff(Reverse, f_hcat, Active, Duplicated(M, dM))
    @test dM ≈ [4.0 4.0; 12.0 8.0]
    @test autodiff(Forward, f_hcat, Duplicated(M, ones(2, 2)))[1] ≈ 28.0
    dM = zero(M)
    autodiff(set_runtime_activity(Reverse), f_hcat, Active, Duplicated(M, dM))
    @test dM ≈ [4.0 4.0; 12.0 8.0]
    @test autodiff(set_runtime_activity(Forward), f_hcat, Duplicated(M, ones(2, 2)))[1] ≈ 28.0

    dM = zero(M)
    autodiff(Reverse, m -> sum(abs2, [view(m, :, 1:1) m]), Active, Duplicated(M, dM))
    @test dM ≈ [4.0 4.0; 12.0 8.0]

    dM = zero(M)
    autodiff(Reverse, m -> sum(abs2, hcat(m, view(m, :, 1:1))), Active, Duplicated(M, dM))
    @test dM ≈ [4.0 4.0; 12.0 8.0]

    dM = zero(M)
    autodiff(Reverse, m -> sum(abs2, hcat(view(m, :, 1:1), m, m, m, m, m, m, m)), Active, Duplicated(M, dM))
    @test dM ≈ [16.0 28.0; 48.0 56.0]

    # 2D vcat of Matrix + SubArray
    dM = zero(M)
    autodiff(Reverse, m -> sum(abs2, vcat(m, view(m, 1:1, :))), Active, Duplicated(M, dM))
    @test dM ≈ [4.0 8.0; 6.0 8.0]

    # Other heterogeneous AbstractArray combinations
    dx = zero(x)
    autodiff(Reverse, v -> sum(abs2, vcat(view(v, 1:2), view(v, [1, 3]))), Active, Duplicated(x, dx))
    @test dx ≈ [4.0, 4.0, 6.0]

    dx = zero(x)
    autodiff(Reverse, v -> sum(abs2, vcat(v, 1.0:2.0)), Active, Duplicated(x, dx))
    @test dx ≈ [2.0, 4.0, 6.0]

    dM = zero(M)
    autodiff(Reverse, m -> sum(abs2, hcat(m, transpose(m))), Active, Duplicated(M, dM))
    @test dM ≈ [4.0 8.0; 12.0 16.0]

    dM = zero(M)
    autodiff(Reverse, m -> sum(abs2, vcat(m, transpose(m))), Active, Duplicated(M, dM))
    @test dM ≈ [4.0 8.0; 12.0 16.0]

    # Balanced and unbalanced hvcat + 3D hvncat
    dM = zero(M)
    autodiff(Reverse, m -> sum(abs2, hvcat((2, 2), view(m, :, 1:1), m, m, view(m, :, 1:1))), Active, Duplicated(M, dM))
    @test dM ≈ [8.0 8.0; 24.0 16.0]

    dM = zero(M)
    autodiff(Reverse, m -> sum(abs2, hvcat((2, 1), view(m, :, 1:1), m, [m[:, 1:1] m])), Active, Duplicated(M, dM))
    @test dM ≈ [8.0 8.0; 24.0 16.0]

    dM = zero(M)
    autodiff(Reverse, m -> sum(abs2, hvncat(3, view(m, :, 1:2), m)), Active, Duplicated(M, dM))
    @test dM ≈ [4.0 8.0; 12.0 16.0]

    # Mixed Vector + Matrix (dense=true path in hcat) and empty view
    dv = zeros(2)
    dM = zero(M)
    autodiff(Reverse, (v, m) -> sum(abs2, hcat(v, m)), Active, Duplicated([1.0, 2.0], dv), Duplicated(M, dM))
    @test dv ≈ [2.0, 4.0]
    @test dM ≈ [2.0 4.0; 6.0 8.0]

    dx = zero(x)
    autodiff(Reverse, v -> sum(abs2, vcat(view(v, 1:0), v)), Active, Duplicated(x, dx))
    @test dx ≈ [2.0, 4.0, 6.0]

    # Active + Const arguments (Julia < 1.13 requires runtime activity for `Base.unalias` in `setindex!`)
    dx = zero(x)
    autodiff(set_runtime_activity(Reverse), (v, c) -> sum(abs2, vcat(view(v, 1:2), c)), Active, Duplicated(x, dx), Const(y))
    @test dx ≈ [2.0, 4.0, 0.0]

    dM = zero(M)
    autodiff(set_runtime_activity(Reverse), (m, c) -> sum(abs2, hcat(view(m, :, 1:1), c)), Active, Duplicated(M, dM), Const(C))
    @test dM ≈ [2.0 0.0; 6.0 0.0]

    dM = zero(M)
    autodiff(set_runtime_activity(Reverse), (m, c) -> sum(abs2, hvcat((2, 2), view(m, :, 1:1), c, c, view(m, :, 1:1))), Active, Duplicated(M, dM), Const(C))
    @test dM ≈ [4.0 0.0; 12.0 0.0]

    @static if VERSION >= v"1.13-"
        dx = zero(x)
        autodiff(Reverse, (v, c) -> sum(abs2, vcat(view(v, 1:2), c)), Active, Duplicated(x, dx), Const(y))
        @test dx ≈ [2.0, 4.0, 0.0]

        dM = zero(M)
        autodiff(Reverse, (m, c) -> sum(abs2, hcat(view(m, :, 1:1), c)), Active, Duplicated(M, dM), Const(C))
        @test dM ≈ [2.0 0.0; 6.0 0.0]

        dM = zero(M)
        autodiff(Reverse, (m, c) -> sum(abs2, hvcat((2, 2), view(m, :, 1:1), c, c, view(m, :, 1:1))), Active, Duplicated(M, dM), Const(C))
        @test dM ≈ [4.0 0.0; 12.0 0.0]
    end

    # DimensionMismatch errors are preserved
    @test_throws DimensionMismatch autodiff(Reverse, m -> sum(abs2, hcat(view(m, 1:1, 1:1), m)), Active, Duplicated(M, zero(M)))
    @test_throws DimensionMismatch autodiff(Reverse, m -> sum(abs2, vcat(view(m, 1:1, 1:1), m)), Active, Duplicated(M, zero(M)))
end
