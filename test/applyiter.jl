using Enzyme, Test

concat() = ()
concat(a) = a
concat(a, b) = (a..., b...)
concat(a, b, c...) = concat(concat(a, b), c...)

metaconcat(x) = concat(x...)

metaconcat2(x, y) = concat(x..., y...)

midconcat(x, y) = (x, concat(y...)...)

metaconcat3(x, y, z) = concat(x..., y..., z...)

function metasumsq(f, args...)
    res = 0.0
    x = f(args...)
    for v in x
        v = v::Float64
        res += v * v
    end
    return res
end

function metasumsq2(f, args...)
    res = 0.0
    x = f(args...)
    for v in x
        for v2 in v
            v2 = v2::Float64
            res += v * v
        end
    end
    return res
end


function metasumsq3(f, args...)
    res = 0.0
    x = f(args...)
    for v in x
        v = v
        res += v * v
    end
    return res
end

function metasumsq4(f, args...)
    res = 0.0
    x = f(args...)
    for v in x
        for v2 in v
            v2 = v2
            res += v * v
        end
    end
    return res
end

function make_byref(out, fn, args...)
    out[] = fn(args...)
    return nothing
end

function tupapprox(a, b)
    if a isa Tuple && b isa Tuple
        if length(a) != length(b)
            return false
        end
        for (aa, bb) in zip(a, b)
            if !tupapprox(aa, bb)
                return false
            end
        end
        return true
    end
    if a isa Array && b isa Array
        if size(a) != size(b)
            return false
        end
        for i in length(a)
            if !tupapprox(a[i], b[i])
                return false
            end
        end
        return true
    end
    return a ≈ b
end

@testset "Const Apply iterate" begin
    function extiter()
        vals = Any[3]
        extracted = Tuple(vals)
        return extracted
    end

    fwd, rev = Enzyme.autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(extiter)}, Duplicated)

    tape, res, dres = fwd(Const(extiter))
    @test res == (3,)
    @test dres == (3,)
end

@testset "Reverse Apply iterate" begin
    x = [(2.0, 3.0), (7.9, 11.2)]
    y = [(13, 17), (25, 31)]
    dy_const = [(0, 0), (0, 0)]
    primal = 200.84999999999997
    @testset "tuple $label" for (label, dx_pre, dx_post) in [
            ("dx == 0", [(0.0, 0.0), (0.0, 0.0)], [(4.0, 6.0), (15.8, 22.4)]),
            ("dx != 0", [(1.0, -2.0), (-3.0, 4.0)], [(5.0, 4.0), (12.8, 26.4)]),
        ]
        dx = deepcopy(dx_pre)
        Enzyme.autodiff(Reverse, metasumsq, Active, Const(metaconcat), Duplicated(x, dx))
        @test tupapprox(dx, dx_post)

        dx = deepcopy(dx_pre)
        res = Enzyme.autodiff(ReverseWithPrimal, metasumsq, Active, Const(metaconcat), Duplicated(x, dx))
        @test res[2] ≈ primal
        @test tupapprox(dx, dx_post)

        dx = deepcopy(dx_pre)
        Enzyme.autodiff(Reverse, metasumsq3, Active, Const(metaconcat2), Duplicated(x, dx), Const(y))
        @test tupapprox(dx, dx_post)

        dx = deepcopy(dx_pre)
        dy = deepcopy(dy_const)
        Enzyme.autodiff(Reverse, metasumsq3, Active, Const(metaconcat2), Duplicated(x, dx), Duplicated(y, dy))
        @test tupapprox(dx, dx_post)
        @test tupapprox(dy, dy_const)
    end

    x = [[2.0, 3.0], [7.9, 11.2]]
    y = [[13, 17], [25, 31]]
    dy_const = [[0, 0], [0, 0]]
    primal = 200.84999999999997
    @testset "list $label" for (label, dx_pre, dx_post) in [
            ("dx == 0", [[0.0, 0.0], [0.0, 0.0]], [[4.0, 6.0], [15.8, 22.4]]),
            ("dx != 0", [[1.0, -2.0], [-3.0, 4.0]], [[5.0, 4.0], [12.8, 26.4]]),
        ]
        dx = deepcopy(dx_pre)
        Enzyme.autodiff(Reverse, metasumsq2, Active, Const(metaconcat), Duplicated(x, dx))
        @test dx ≈ dx_post

        dx = deepcopy(dx_pre)
        res = Enzyme.autodiff(ReverseWithPrimal, metasumsq2, Active, Const(metaconcat), Duplicated(x, dx))
        @test res[2] ≈ primal
        @test dx ≈ dx_post

        dx = deepcopy(dx_pre)
        Enzyme.autodiff(Reverse, metasumsq4, Active, Const(metaconcat2), Duplicated(x, dx), Const(y))
        @test dx ≈ dx_post

        dx = deepcopy(dx_pre)
        dy = deepcopy(dy_const)
        Enzyme.autodiff(Reverse, metasumsq4, Active, Const(metaconcat2), Duplicated(x, dx), Duplicated(y, dy))
        @test dx ≈ dx_post
        @test dy ≈ dy_const
    end
end

@testset "BatchReverse Apply iterate" begin
    x = [(2.0, 3.0), (7.9, 11.2)]
    y = [(13, 17), (25, 31)]
    dy_const = [(0, 0), (0, 0)]
    primal = 200.84999999999997
    out_pre, dout_pre, dout2_pre = 0.0, 1.0, 3.0
    @testset "tuple $label" for (label, dx_pre, dx_post, dx2_post) in [
            (
                "dx == 0",
                [(0.0, 0.0), (0.0, 0.0)],
                [(4.0, 6.0), (15.8, 22.4)],
                [(3 * 4.0, 3 * 6.0), (3 * 15.8, 3 * 22.4)],
            ),
            (
                "dx != 0",
                [(1.0, -2.0), (-3.0, 4.0)],
                [(5.0, 4.0), (12.8, 26.4)],
                [(1.0 + 3 * 4.0, -2.0 + 3 * 6.0), (-3.0 + 3 * 15.8, 4.0 + 3 * 22.4)],
            ),
        ]
        dx, dx2 = deepcopy.((dx_pre, dx_pre))
        out, dout, dout2 = Ref.((out_pre, dout_pre, dout2_pre))
        Enzyme.autodiff(Reverse, make_byref, Const, BatchDuplicatedNoNeed(out, (dout, dout2)), Const(metasumsq), Const(metaconcat), BatchDuplicated(x, (dx, dx2)))
        @test dout[] ≈ 0
        @test dout2[] ≈ 0
        @test tupapprox(dx, dx_post)
        @test tupapprox(dx2, dx2_post)

        dx, dx2 = deepcopy.((dx_pre, dx_pre))
        out, dout, dout2 = Ref.((out_pre, dout_pre, dout2_pre))
        Enzyme.autodiff(Reverse, make_byref, Const, BatchDuplicated(out, (dout, dout2)), Const(metasumsq), Const(metaconcat), BatchDuplicated(x, (dx, dx2)))
        @test out[] ≈ primal
        @test dout[] ≈ 0
        @test dout2[] ≈ 0
        @test tupapprox(dx, dx_post)
        @test tupapprox(dx2, dx2_post)

        dx, dx2 = deepcopy.((dx_pre, dx_pre))
        out, dout, dout2 = Ref.((out_pre, dout_pre, dout2_pre))
        Enzyme.autodiff(Reverse, make_byref, Const, BatchDuplicatedNoNeed(out, (dout, dout2)), Const(metasumsq3), Const(metaconcat2), BatchDuplicated(x, (dx, dx2)), Const(y))
        @test dout[] ≈ 0
        @test dout2[] ≈ 0
        @test tupapprox(dx, dx_post)
        @test tupapprox(dx2, dx2_post)

        dx, dx2 = deepcopy.((dx_pre, dx_pre))
        dy, dy2 = deepcopy.((dy_const, dy_const))
        out, dout, dout2 = Ref.((out_pre, dout_pre, dout2_pre))
        Enzyme.autodiff(Reverse, make_byref, Const, BatchDuplicatedNoNeed(out, (dout, dout2)), Const(metasumsq3), Const(metaconcat2), BatchDuplicated(x, (dx, dx2)), BatchDuplicated(y, (dy, dy2)))
        @test dout[] ≈ 0
        @test dout2[] ≈ 0
        @test tupapprox(dx, dx_post)
        @test tupapprox(dx2, dx2_post)
        @test tupapprox(dy, dy_const)
        @test tupapprox(dy2, dy_const)
    end

    x = [[2.0, 3.0], [7.9, 11.2]]
    y = [[13, 17], [25, 31]]
    dy_const = [[0, 0], [0, 0]]
    primal = 200.84999999999997
    out_pre, dout_pre, dout2_pre = 0.0, 1.0, 3.0
    @testset "tuple $label" for (label, dx_pre, dx_post, dx2_post) in [
            (
                "dx == 0",
                [[0.0, 0.0], [0.0, 0.0]],
                [[4.0, 6.0], [15.8, 22.4]],
                [[3 * 4.0, 3 * 6.0], [3 * 15.8, 3 * 22.4]],
            ),
            (
                "dx != 0",
                [[1.0, -2.0], [-3.0, 4.0]],
                [[5.0, 4.0], [12.8, 26.4]],
                [[1.0 + 3 * 4.0, -2.0 + 3 * 6.0], [-3.0 + 3 * 15.8, 4.0 + 3 * 22.4]],
            ),
        ]
        dx, dx2 = deepcopy.((dx_pre, dx_pre))
        out, dout, dout2 = Ref.((out_pre, dout_pre, dout2_pre))
        Enzyme.autodiff(Reverse, make_byref, Const, BatchDuplicatedNoNeed(out, (dout, dout2)), Const(metasumsq2), Const(metaconcat), BatchDuplicated(x, (dx, dx2)))
        @test dout[] ≈ 0
        @test dout2[] ≈ 0
        @test dx ≈ dx_post
        @test dx2 ≈ dx2_post

        dx, dx2 = deepcopy.((dx_pre, dx_pre))
        out, dout, dout2 = Ref.((out_pre, dout_pre, dout2_pre))
        Enzyme.autodiff(Reverse, make_byref, Const, BatchDuplicated(out, (dout, dout2)), Const(metasumsq2), Const(metaconcat), BatchDuplicated(x, (dx, dx2)))
        @test out[] ≈ primal
        @test dout[] ≈ 0
        @test dout2[] ≈ 0
        @test dx ≈ dx_post
        @test dx2 ≈ dx2_post

        dx, dx2 = deepcopy.((dx_pre, dx_pre))
        out, dout, dout2 = Ref.((out_pre, dout_pre, dout2_pre))
        Enzyme.autodiff(Reverse, make_byref, Const, BatchDuplicatedNoNeed(out, (dout, dout2)), Const(metasumsq4), Const(metaconcat2), BatchDuplicated(x, (dx, dx2)), Const(y))
        @test dout[] ≈ 0
        @test dout2[] ≈ 0
        @test dx ≈ dx_post
        @test dx2 ≈ dx2_post

        dx, dx2 = deepcopy.((dx_pre, dx_pre))
        dy, dy2 = deepcopy.((dy_const, dy_const))
        out, dout, dout2 = Ref.((out_pre, dout_pre, dout2_pre))
        Enzyme.autodiff(Reverse, make_byref, Const, BatchDuplicatedNoNeed(out, (dout, dout2)), Const(metasumsq4), Const(metaconcat2), BatchDuplicated(x, (dx, dx2)), BatchDuplicated(y, (dy, dy2)))
        @test dout[] ≈ 0
        @test dout2[] ≈ 0
        @test dx ≈ dx_post
        @test dx2 ≈ dx2_post
        @test dy ≈ dy_const
        @test dy2 ≈ dy_const
    end
end

@testset "Forward Apply iterate" begin
    x = [(2.0, 3.0), (7.9, 11.2)]
    dx = [(13.7, 15.2), (100.02, 304.1)]

    dres, = Enzyme.autodiff(Forward, metaconcat, Duplicated(x, dx))
    @test length(dres) == 4
    @test dres[1] ≈ 13.7
    @test dres[2] ≈ 15.2
    @test dres[3] ≈ 100.02
    @test dres[4] ≈ 304.1

    dres, res = Enzyme.autodiff(ForwardWithPrimal, metaconcat, Duplicated, Duplicated(x, dx))
    @test length(res) == 4
    @test res[1] ≈ 2.0
    @test res[2] ≈ 3.0
    @test res[3] ≈ 7.9
    @test res[4] ≈ 11.2
    @test length(dres) == 4
    @test dres[1] ≈ 13.7
    @test dres[2] ≈ 15.2
    @test dres[3] ≈ 100.02
    @test dres[4] ≈ 304.1


    a = [("a", "b"), ("c", "d")]
    da = [("e", "f"), ("g", "h")]

    dres, = Enzyme.autodiff(Forward, metaconcat, Duplicated(a, da))
    @test length(dres) == 4
    @test dres[1] == "a"
    @test dres[2] == "b"
    @test dres[3] == "c"
    @test dres[4] == "d"

    dres, res = Enzyme.autodiff(ForwardWithPrimal, metaconcat, Duplicated, Duplicated(a, da))
    @test length(res) == 4
    @test res[1] == "a"
    @test res[2] == "b"
    @test res[3] == "c"
    @test res[4] == "d"
    @test length(dres) == 4
    @test dres[1] == "a"
    @test dres[2] == "b"
    @test dres[3] == "c"
    @test dres[4] == "d"


    Enzyme.autodiff(Forward, metaconcat, Const(a))

    dres, = Enzyme.autodiff(Forward, midconcat, Duplicated(1.0, 7.0), Duplicated(a, da))
    @test length(dres) == 5
    @test dres[1] ≈ 7.0
    @test dres[2] == "a"
    @test dres[3] == "b"
    @test dres[4] == "c"
    @test dres[5] == "d"

    dres, res = Enzyme.autodiff(ForwardWithPrimal, midconcat, Duplicated, Duplicated(1.0, 7.0), Duplicated(a, da))
    @test length(res) == 5
    @test res[1] ≈ 1.0
    @test res[2] == "a"
    @test res[3] == "b"
    @test res[4] == "c"
    @test res[5] == "d"

    @test length(dres) == 5
    @test dres[1] ≈ 7.0
    @test dres[2] == "a"
    @test dres[3] == "b"
    @test dres[4] == "c"
    @test dres[5] == "d"


    dres, = Enzyme.autodiff(Forward, midconcat, Duplicated(1.0, 7.0), Const(a))
    @test length(dres) == 5
    @test dres[1] ≈ 7.0
    @test dres[2] == "a"
    @test dres[3] == "b"
    @test dres[4] == "c"
    @test dres[5] == "d"

    dres, res = Enzyme.autodiff(ForwardWithPrimal, midconcat, Duplicated, Duplicated(1.0, 7.0), Const(a))
    @test length(res) == 5
    @test res[1] ≈ 1.0
    @test res[2] == "a"
    @test res[3] == "b"
    @test res[4] == "c"
    @test res[5] == "d"
    @test length(dres) == 5
    @test dres[1] ≈ 7.0
    @test dres[2] == "a"
    @test dres[3] == "b"
    @test dres[4] == "c"
    @test dres[5] == "d"

    y = [(-92.0, -93.0), (-97.9, -911.2)]
    dy = [(-913.7, -915.2), (-9100.02, -9304.1)]

    dres, = Enzyme.autodiff(Forward, metaconcat2, Duplicated(x, dx), Duplicated(y, dy))
    @test length(dres) == 8
    @test dres[1] ≈ 13.7
    @test dres[2] ≈ 15.2
    @test dres[3] ≈ 100.02
    @test dres[4] ≈ 304.1
    @test dres[5] ≈ -913.7
    @test dres[6] ≈ -915.2
    @test dres[7] ≈ -9100.02
    @test dres[8] ≈ -9304.1

    dres, res = Enzyme.autodiff(ForwardWithPrimal, metaconcat2, Duplicated, Duplicated(x, dx), Duplicated(y, dy))
    @test length(res) == 8
    @test res[1] ≈ 2.0
    @test res[2] ≈ 3.0
    @test res[3] ≈ 7.9
    @test res[4] ≈ 11.2
    @test res[5] ≈ -92.0
    @test res[6] ≈ -93.0
    @test res[7] ≈ -97.9
    @test res[8] ≈ -911.2
    @test length(dres) == 8
    @test dres[1] ≈ 13.7
    @test dres[2] ≈ 15.2
    @test dres[3] ≈ 100.02
    @test dres[4] ≈ 304.1
    @test dres[5] ≈ -913.7
    @test dres[6] ≈ -915.2
    @test dres[7] ≈ -9100.02
    @test dres[8] ≈ -9304.1


    dres, = Enzyme.autodiff(Forward, metaconcat3, Duplicated(x, dx), Const(a), Duplicated(y, dy))
    @test length(dres) == 12
    @test dres[1] ≈ 13.7
    @test dres[2] ≈ 15.2
    @test dres[3] ≈ 100.02
    @test dres[4] ≈ 304.1

    @test dres[5] == "a"
    @test dres[6] == "b"
    @test dres[7] == "c"
    @test dres[8] == "d"

    @test dres[9] ≈ -913.7
    @test dres[10] ≈ -915.2
    @test dres[11] ≈ -9100.02
    @test dres[12] ≈ -9304.1

    dres, res = Enzyme.autodiff(ForwardWithPrimal, metaconcat3, Duplicated, Duplicated(x, dx), Const(a), Duplicated(y, dy))
    @test length(res) == 12
    @test res[1] ≈ 2.0
    @test res[2] ≈ 3.0
    @test res[3] ≈ 7.9
    @test res[4] ≈ 11.2

    @test res[5] == "a"
    @test res[6] == "b"
    @test res[7] == "c"
    @test res[8] == "d"

    @test res[9] ≈ -92.0
    @test res[10] ≈ -93.0
    @test res[11] ≈ -97.9
    @test res[12] ≈ -911.2

    @test length(dres) == 12
    @test dres[1] ≈ 13.7
    @test dres[2] ≈ 15.2
    @test dres[3] ≈ 100.02
    @test dres[4] ≈ 304.1

    @test dres[5] == "a"
    @test dres[6] == "b"
    @test dres[7] == "c"
    @test dres[8] == "d"

    @test dres[9] ≈ -913.7
    @test dres[10] ≈ -915.2
    @test dres[11] ≈ -9100.02
    @test dres[12] ≈ -9304.1


    dres, = Enzyme.autodiff(Forward, metaconcat, BatchDuplicated(x, (dx, dy)))
    @test length(dres[1]) == 4
    @test dres[1][1] ≈ 13.7
    @test dres[1][2] ≈ 15.2
    @test dres[1][3] ≈ 100.02
    @test dres[1][4] ≈ 304.1
    @test length(dres[2]) == 4
    @test dres[2][1] ≈ -913.7
    @test dres[2][2] ≈ -915.2
    @test dres[2][3] ≈ -9100.02
    @test dres[2][4] ≈ -9304.1

    dres, res = Enzyme.autodiff(ForwardWithPrimal, metaconcat, Duplicated, BatchDuplicated(x, (dx, dy)))
    @test length(res) == 4
    @test res[1] ≈ 2.0
    @test res[2] ≈ 3.0
    @test res[3] ≈ 7.9
    @test res[4] ≈ 11.2
    @test length(dres[1]) == 4
    @test dres[1][1] ≈ 13.7
    @test dres[1][2] ≈ 15.2
    @test dres[1][3] ≈ 100.02
    @test dres[1][4] ≈ 304.1
    @test length(dres[2]) == 4
    @test dres[2][1] ≈ -913.7
    @test dres[2][2] ≈ -915.2
    @test dres[2][3] ≈ -9100.02
    @test dres[2][4] ≈ -9304.1
end

@testset "legacy reverse apply iterate" begin
    function mktup(v)
        tup = tuple(v...)
        return tup[1][1] * tup[3][1]
    end

    data = [[3.0], nothing, [2.0]]
    ddata = [[0.0], nothing, [0.0]]

    Enzyme.autodiff(Reverse, mktup, Duplicated(data, ddata))
    @test ddata[1][1] ≈ 2.0
    @test ddata[3][1] ≈ 3.0

    function mktup2(v)
        tup = tuple(v...)
        return (tup[1][1] * tup[3])::Float64
    end

    data = [[3.0], nothing, 2.0]
    ddata = [[0.0], nothing, 0.0]

    Enzyme.autodiff(Reverse, mktup2, Duplicated(data, ddata))
    @test ddata[1][1] ≈ 2.0
    @test ddata[3] ≈ 3.0

    function mktup3(v)
        tup = tuple(v..., v...)
        return tup[1][1] * tup[1][1]
    end

    data = [[3.0]]
    ddata = [[0.0]]

    Enzyme.autodiff(Reverse, mktup3, Duplicated(data, ddata))
    @test ddata[1][1] ≈ 6.0
end

struct S{I, V}
    j::I
    v1::V
    v2::V
end

function invokeiter(a, n)
    r = fill(a, n)
    j = hcat(1:n...)
    v1 = view(r, permutedims(j, (2, 1)))
    S{typeof(j), typeof(v1)}(j, v1, view(r, j))
    return 1.0
end

@testset "Invoke within apply iterate" begin
    autodiff(set_runtime_activity(Reverse), invokeiter, Active, Active(1.0), Const(34))
end

# Julia 1.12 and later accept a `Method` as the target of `invoke`. A splat of more
# than 32 arguments makes the `invoke` go through the runtime iterate path.
@static if VERSION >= v"1.12"
    invoke_method_target(x::Number, ys::Vararg{Number}) = x * x * length(ys)
    const INVOKE_METHOD = which(invoke_method_target, Tuple{Number, Vararg{Number}})
    invoke_method_call(x, ys::Vararg{Number}) = invoke(invoke_method_target, INVOKE_METHOD, x, ys...)
    invoke_method_loss(a, n) = invoke_method_call(a, ones(n)...)

    @testset "Invoke with a Method target within apply iterate" begin
        res = autodiff(set_runtime_activity(Reverse), invoke_method_loss, Active, Active(2.0), Const(40))
        @test res[1][1] ≈ 160.0
        res = autodiff(set_runtime_activity(Forward), invoke_method_loss, Duplicated(2.0, 1.0), Const(40))
        @test res[1] ≈ 160.0
        res = autodiff(
            set_runtime_activity(Forward), invoke_method_loss, BatchDuplicated(2.0, (1.0, 2.0)), Const(40)
        )
        @test res[1][1] ≈ 160.0
        @test res[1][2] ≈ 320.0
    end
end

struct CustomSplatIter
    v::Vector{Float64}
end
Base.iterate(c::CustomSplatIter, st = 1) = st > length(c.v) ? nothing : (c.v[st]^2, st + 1)

struct EnumMixedItem{T}
    scale::Float64
    weights::Vector{T}
end

@testset "Splatted non-passive iterables" begin
    pts_v = Any[z -> [z[2]^2], z -> [z[3]^2]]
    pts_s = Any[z -> z[2]^2, z -> z[3]^2]
    pts_m = Any[z -> (z[2]^2, [z[3]^2])]
    x = [2.0, 3.0, 5.0]
    dx = [1.0, 1.0, 1.0]
    dx2 = ([1.0, 0.0, 0.0], [0.0, 1.0, 1.0])

    # Forward mode: Base.tuple and vcat with Base.Generator (width 1 & 2)
    f_tup_gen(z) = (z[1]^2, (p(z) for p in pts_s)...)
    @test autodiff(set_runtime_activity(Forward), Const(f_tup_gen), Duplicated(x, dx))[1] ==
        (4.0, 6.0, 10.0)
    r_tup_b = autodiff(set_runtime_activity(Forward), Const(f_tup_gen), BatchDuplicated(x, dx2))[1]
    @test r_tup_b[1] == (4.0, 0.0, 0.0)
    @test r_tup_b[2] == (0.0, 6.0, 10.0)

    f_vcat_gen(z) = vcat(z[1]^2, (p(z) for p in pts_v)...)
    @test autodiff(set_runtime_activity(Forward), Const(f_vcat_gen), Duplicated(x, dx))[1] ≈
        [4.0, 6.0, 10.0]
    r_vcat_b = autodiff(set_runtime_activity(Forward), Const(f_vcat_gen), BatchDuplicated(x, dx2))[1]
    @test r_vcat_b[1] ≈ [4.0, 0.0, 0.0]
    @test r_vcat_b[2] ≈ [0.0, 6.0, 10.0]

    # Reverse mode: Generator yielding scalars (ActiveState) and vectors (DupState)
    f_sum_gen_s(z) = sum(vcat(z[1]^2, (p(z) for p in pts_s)...))
    gs = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_sum_gen_s), Active, Duplicated(x, gs))
    @test gs ≈ [4.0, 6.0, 10.0]

    f_sum_gen_v(z) = sum(vcat(z[1]^2, (p(z) for p in pts_v)...))
    gv = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_sum_gen_v), Active, Duplicated(x, gv))
    @test gv ≈ [4.0, 6.0, 10.0]

    # ReverseSplitWithPrimal width=1 and width=2 (vector-valued vcat output)
    mode_sp = set_runtime_activity(ReverseSplitWithPrimal)
    fwd1, rev1 = autodiff_thunk(
        mode_sp, Const{typeof(f_vcat_gen)}, Duplicated{Vector{Float64}}, Duplicated{Vector{Float64}}
    )
    for ℓ in 1:3
        gx = zeros(3)
        tape, y, dy = fwd1(Const(f_vcat_gen), Duplicated(x, gx))
        @test y ≈ [4.0, 9.0, 25.0]
        fill!(dy, 0.0)
        dy[ℓ] = 1.0
        rev1(Const(f_vcat_gen), Duplicated(x, gx), tape)
        @test gx ≈ (ℓ == 1 ? [4.0, 0.0, 0.0] : ℓ == 2 ? [0.0, 6.0, 0.0] : [0.0, 0.0, 10.0])
    end

    fwd2, rev2 = autodiff_thunk(
        mode_sp,
        Const{typeof(f_vcat_gen)},
        BatchDuplicated{Vector{Float64}, 2},
        BatchDuplicated{Vector{Float64}, 2},
    )
    gx1, gx2 = zeros(3), zeros(3)
    tape2, y2, dy2 = fwd2(Const(f_vcat_gen), BatchDuplicated(x, (gx1, gx2)))
    @test y2 ≈ [4.0, 9.0, 25.0]
    fill!(dy2[1], 0.0)
    dy2[1][2] = 1.0
    fill!(dy2[2], 0.0)
    dy2[2][3] = 1.0
    rev2(Const(f_vcat_gen), BatchDuplicated(x, (gx1, gx2)), tape2)
    @test gx1 ≈ [0.0, 6.0, 0.0]
    @test gx2 ≈ [0.0, 0.0, 10.0]

    # Generator splatted into Base.tuple in Reverse mode
    f_tup_rev(z) = begin
        t = (z[1]^2, (p(z) for p in pts_s)...)
        return t[1] + 2.0 * t[2] + 3.0 * t[3]
    end
    gtr = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_tup_rev), Active, Duplicated(x, gtr))
    @test gtr ≈ [4.0, 12.0, 30.0]

    # Generator capturing ActiveState scalars (Forward & Reverse, width 1 & 2)
    f_act_cap(a, b) = sum(vcat(a^2, (a * c + b for c in Any[2.0, 3.0])...))
    da, db = autodiff(set_runtime_activity(Reverse), Const(f_act_cap), Active, Active(4.0), Active(5.0))[1]
    @test da ≈ 13.0
    @test db ≈ 2.0
    @test autodiff(set_runtime_activity(Forward), Const(f_act_cap), Duplicated(4.0, 1.0), Duplicated(5.0, 0.0))[1] ≈ 13.0
    r_act_b = autodiff(
        set_runtime_activity(Forward),
        Const(f_act_cap),
        BatchDuplicated(4.0, (1.0, 0.0)),
        BatchDuplicated(5.0, (0.0, 1.0)),
    )[1]
    @test r_act_b[1] ≈ 13.0
    @test r_act_b[2] ≈ 2.0

    # Batch reverse with ActiveState Generator capture
    f_act_cap_vec(a, b) = vcat(a^2, (a * c + b for c in Any[2.0, 3.0])...)
    fwd_ac, rev_ac = autodiff_thunk(
        ReverseSplitWidth(mode_sp, Val(2)),
        Const{typeof(f_act_cap_vec)},
        BatchDuplicated{Vector{Float64}, 2},
        Active{Float64},
        Active{Float64},
    )
    t_ac, y_ac, dy_ac = fwd_ac(Const(f_act_cap_vec), Active(4.0), Active(5.0))
    @test y_ac ≈ [16.0, 13.0, 17.0]
    fill!(dy_ac[1], 0.0)
    dy_ac[1][2] = 1.0
    fill!(dy_ac[2], 0.0)
    dy_ac[2][3] = 1.0
    (da_ac, db_ac) = rev_ac(Const(f_act_cap_vec), Active(4.0), Active(5.0), t_ac)[1]
    @test da_ac[1] ≈ 2.0
    @test da_ac[2] ≈ 3.0
    @test db_ac[1] ≈ 1.0
    @test db_ac[2] ≈ 1.0

    # Generator capturing MixedState (Active scalar + Duplicated Vector), width 1 & 2
    f_mix_cap(a, z) = sum(vcat(a^2, (a * p(z) for p in pts_s)...))
    gz = zeros(3)
    da_m, _ = autodiff(set_runtime_activity(Reverse), Const(f_mix_cap), Active, Active(2.0), Duplicated(x, gz))[1]
    @test da_m ≈ 2 * 2.0 + 9.0 + 25.0
    @test gz ≈ [0.0, 12.0, 20.0]

    f_mix_cap_vec(a, z) = vcat(a^2, (a * p(z) for p in pts_s)...)
    fwd_mc, rev_mc = autodiff_thunk(
        mode_sp,
        Const{typeof(f_mix_cap_vec)},
        BatchDuplicated{Vector{Float64}, 2},
        Active{Float64},
        BatchDuplicated{Vector{Float64}, 2},
    )
    gz1, gz2 = zeros(3), zeros(3)
    t_mc, _, dy_mc = fwd_mc(Const(f_mix_cap_vec), Active(2.0), BatchDuplicated(x, (gz1, gz2)))
    fill!(dy_mc[1], 0.0)
    dy_mc[1][2] = 1.0
    fill!(dy_mc[2], 0.0)
    dy_mc[2][3] = 1.0
    (da_mc, _) = rev_mc(Const(f_mix_cap_vec), Active(2.0), BatchDuplicated(x, (gz1, gz2)), t_mc)[1]
    @test da_mc[1] ≈ 9.0
    @test da_mc[2] ≈ 25.0
    @test gz1 ≈ [0.0, 12.0, 0.0]
    @test gz2 ≈ [0.0, 0.0, 20.0]

    # Generator yielding MixedState tuples (Float64, Vector{Float64})
    f_mix_el(z) = begin
        t = (z[1]^2, (p(z) for p in pts_m)...)
        return t[1] + t[2][1] + sum(t[2][2])
    end
    gm = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_mix_el), Active, Duplicated(x, gm))
    @test gm ≈ [4.0, 6.0, 10.0]

    # SizeUnknown iterator (Iterators.filter) — active, constant, and empty
    f_filt(z) = sum(vcat(0.0, Iterators.filter(v -> v > 0.0, z)...))
    gf = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_filt), Active, Duplicated([-1.0, 2.0, 3.0], gf))
    @test gf ≈ [0.0, 1.0, 1.0]
    @test autodiff(set_runtime_activity(Forward), Const(f_filt), Duplicated([-1.0, 2.0, 3.0], dx))[1] ≈ 2.0

    f_cfilt(z) = sum(vcat(z[1], Iterators.filter(v -> v > 2.0, 1.0:5.0)...))
    gcf = zeros(2)
    autodiff(set_runtime_activity(Reverse), Const(f_cfilt), Active, Duplicated([3.0, 4.0], gcf))
    @test gcf ≈ [1.0, 0.0]
    @test autodiff(set_runtime_activity(Forward), Const(f_cfilt), Duplicated([3.0, 4.0], [1.0, 1.0]))[1] ≈ 1.0

    f_empty(z) = sum(vcat(z[1]^2, Iterators.filter(v -> v > 100.0, z)...))
    ge = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_empty), Active, Duplicated(x, ge))
    @test ge ≈ [4.0, 0.0, 0.0]
    @test autodiff(set_runtime_activity(Forward), Const(f_empty), Duplicated(x, dx))[1] ≈ 4.0

    # Custom non-indexable iterator, zip, flatten, and multiple splatted iterables
    f_cust(z) = sum(vcat(0.0, CustomSplatIter(z)...))
    gc = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_cust), Active, Duplicated(x, gc))
    @test gc ≈ [4.0, 6.0, 10.0]
    @test autodiff(set_runtime_activity(Forward), Const(f_cust), Duplicated(x, dx))[1] ≈ 20.0

    f_zip(z) = sum(first, vcat((0.0, 0.0), Iterators.zip(z, 2 .* z)...))
    gzp = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_zip), Active, Duplicated(x, gzp))
    @test gzp ≈ [1.0, 1.0, 1.0]
    @test autodiff(set_runtime_activity(Forward), Const(f_zip), Duplicated(x, dx))[1] ≈ 3.0

    f_flat(z) = sum(vcat(0.0, Iterators.flatten((z, 2 .* z))...))
    gfl = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_flat), Active, Duplicated(x, gfl))
    @test gfl ≈ [3.0, 3.0, 3.0]
    @test autodiff(set_runtime_activity(Forward), Const(f_flat), Duplicated(x, dx))[1] ≈ 9.0

    pts1 = Any[z -> z[1]^2]
    pts2 = Any[z -> z[2]^3, z -> z[3]^2]
    f_multi(z) = sum(vcat((p(z) for p in pts1)..., (p(z) for p in pts2)...))
    gmu = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_multi), Active, Duplicated(x, gmu))
    @test gmu ≈ [4.0, 27.0, 10.0]
    @test autodiff(set_runtime_activity(Forward), Const(f_multi), Duplicated(x, dx))[1] ≈ 41.0

    # Static activity (without set_runtime_activity) with concrete Generator
    f_static_gen(z) = sum(vcat(0.0, (z[i]^2 for i in 1:3)...))
    gsg = zeros(3)
    autodiff(Reverse, Const(f_static_gen), Active, Duplicated(x, gsg))
    @test gsg ≈ [4.0, 6.0, 10.0]
    @test autodiff(Forward, Const(f_static_gen), Duplicated(x, dx))[1] ≈ 20.0

    # Generator over enumerate of heterogeneous MixedState items (exercises runtime_tuple_rev
    # with runtime-inactive MixedState values)
    items = Any[EnumMixedItem(2.0, [1.0, 3.0]), EnumMixedItem(4.0, [0.5f0, 1.5f0])]
    f_enum_items(z) = sum(vcat(z[1]^2, (it.scale * z[i + 1] * Float64(it.weights[1]) for (i, it) in enumerate(items))...))
    gei = zeros(3)
    autodiff(set_runtime_activity(Reverse), Const(f_enum_items), Active, Duplicated(x, gei))
    @test gei ≈ [4.0, 2.0, 2.0]
end
