using Enzyme
using Test

retty() = Float64

@testset "Const Return" begin
    res = Enzyme.autodiff(ForwardWithPrimal, retty, Const)
    @test res === NamedTuple{(Symbol("1"),), Tuple{Core.Typeof(Float64)}}((Float64,))
    res = Enzyme.autodiff(Forward, retty, Const)
    @test res === ()
end

@testset "ABI & Calling convention" begin

    f(x) = x

    # GhostType -> Nothing
    res = autodiff(Reverse, f, Const, Const(nothing))
    @test res === ((nothing,),)

    res = autodiff(Enzyme.set_abi(Reverse, NonGenABI), f, Const, Const(nothing))
    @test res === ((nothing,),)

    @test () === autodiff(Forward, f, Const, Const(nothing))
    @test () === autodiff(Enzyme.set_abi(Forward, NonGenABI), f, Const, Const(nothing))

    res = autodiff(Reverse, f, Const(nothing))
    @test res === ((nothing,),)

    @test () === autodiff(Forward, f, Const(nothing))

    res = autodiff_deferred(Reverse, Const(f), Const, Const(nothing))
    @test res === ((nothing,),)
    res = autodiff_deferred(Enzyme.set_abi(Reverse, NonGenABI), Const(f), Const, Const(nothing))
    @test res === ((nothing,),)

    @test () === autodiff_deferred(Forward, Const(f), Const, Const(nothing))
    @test () === autodiff_deferred(Enzyme.set_abi(Forward, NonGenABI), Const(f), Const, Const(nothing))

    # ConstType -> Type{Int}
    res = autodiff(Reverse, f, Const, Const(Int))
    @test res === ((nothing,),)
    @test () === autodiff(Forward, f, Const, Const(Int))

    res = autodiff(Reverse, f, Const(Int))
    @test res === ((nothing,),)
    @test () === autodiff(Forward, f, Const(Int))

    res = autodiff_deferred(Reverse, Const(f), Const, Const(Int))
    @test res === ((nothing,),)
    @test () === autodiff_deferred(Forward, Const(f), Const, Const(Int))

    # Complex numbers
    @test_throws ErrorException autodiff(Reverse, f, Active, Active(1.5 + 0.7im))
    cres, = autodiff(ReverseHolomorphic, f, Active, Active(1.5 + 0.7im))[1]
    @test cres ≈ 1.0 + 0.0im
    cres, = autodiff(Forward, f, Duplicated, Duplicated(1.5 + 0.7im, 1.0 + 0im))
    @test cres ≈ 1.0 + 0.0im

    @test_throws ErrorException autodiff(Reverse, f, Active(1.5 + 0.7im))
    cres, = autodiff(ReverseHolomorphic, f, Active(1.5 + 0.7im))[1]
    @test cres ≈ 1.0 + 0.0im
    cres, = autodiff(Forward, f, Duplicated(1.5 + 0.7im, 1.0 + 0im))
    @test cres ≈ 1.0 + 0.0im

    @test_throws ErrorException autodiff_deferred(Reverse, Const(f), Active, Active(1.5 + 0.7im))
    @test_throws ErrorException autodiff_deferred(ReverseHolomorphic, Const(f), Active, Active(1.5 + 0.7im))

    cres, = autodiff_deferred(Forward, Const(f), Duplicated, Duplicated(1.5 + 0.7im, 1.0 + 0im))
    @test cres ≈ 1.0 + 0.0im

    # Unused singleton argument
    unused(_, y) = y
    _, res0 = autodiff(Reverse, unused, Active, Const(nothing), Active(2.0))[1]
    @test res0 ≈ 1.0

    _, res0 = autodiff(Enzyme.set_abi(Reverse, NonGenABI), unused, Active, Const(nothing), Active(2.0))[1]
    @test res0 ≈ 1.0

    res0, = autodiff(Forward, unused, Duplicated, Const(nothing), Duplicated(2.0, 1.0))
    @test res0 ≈ 1.0
    res0, = autodiff(Forward, unused, Duplicated, Const(nothing), DuplicatedNoNeed(2.0, 1.0))
    @test res0 ≈ 1.0

    res0, = autodiff(Enzyme.set_abi(Forward, NonGenABI), unused, Duplicated, Const(nothing), Duplicated(2.0, 1.0))
    @test res0 ≈ 1.0

    _, res0 = autodiff(Reverse, unused, Const(nothing), Active(2.0))[1]
    @test res0 ≈ 1.0
    res0, = autodiff(Forward, unused, Const(nothing), Duplicated(2.9, 1.0))
    @test res0 ≈ 1.0

    # returning an Array, with Const
    function squareRetArray(x)
        x[1] *= 2
        x
    end
    x = [0.0]
    dx = [1.2]
    autodiff(Reverse, squareRetArray, Const, Duplicated(x, dx))
    @test dx[1] ≈ 2.4

    dx = [1.2]
    @test () === autodiff(Forward, squareRetArray, Const, Duplicated(x, dx))
    @test dx[1] ≈ 2.4

    x = [0.0]
    dx = [1.2]
    autodiff_deferred(Reverse, Const(squareRetArray), Const, Duplicated(x, dx))

    dx = [1.2]
    @test () === autodiff(Forward, squareRetArray, Const, Duplicated(x, dx))
    @test dx[1] ≈ 2.4

    # Multi arg => sret
    mul(x, y) = x * y
    pair = autodiff(Reverse, mul, Active, Active(2.0), Active(3.0))[1]
    @test pair[1] ≈ 3.0
    @test pair[2] ≈ 2.0

    pair = autodiff(Reverse, mul, Active(2.0), Active(3.0))[1]
    @test pair[1] ≈ 3.0
    @test pair[2] ≈ 2.0

    pair = autodiff_deferred(Reverse, Const(mul), Active, Active(2.0), Active(3.0))[1]
    @test pair[1] ≈ 3.0
    @test pair[2] ≈ 2.0

    pair, orig = autodiff(ReverseWithPrimal, mul, Active(2.0), Active(3.0))
    @test pair[1] ≈ 3.0
    @test pair[2] ≈ 2.0
    @test orig ≈ 6.0

    pair, orig = autodiff_deferred(ReverseWithPrimal, Const(mul), Active, Active(2.0), Active(3.0))
    @test pair[1] ≈ 3.0
    @test pair[2] ≈ 2.0
    @test orig ≈ 6.0

    function inplace(x)
        x[] *= 2
        return Float64
    end

    res = Ref(3.0)
    dres = Ref(1.0)
    pair, orig = autodiff(ReverseWithPrimal, inplace, Const, Duplicated(res, dres))
    @test pair == (nothing,)
    @test res[] ≈ 6.0
    @test dres[] ≈ 2.0
    @test orig == Float64

    res = Ref(3.0)
    dres = Ref(1.0)
    pair, orig = autodiff_deferred(ReverseWithPrimal, Const(inplace), Const, Duplicated(res, dres))
    @test pair == (nothing,)
    @test res[] ≈ 6.0
    @test dres[] ≈ 2.0
    @test orig == Float64

    function inplace2(x)
        x[] *= 2
        return nothing
    end

    res = Ref(3.0)
    dres = Ref(1.0)
    pair, orig = autodiff(ReverseWithPrimal, inplace2, Const, Duplicated(res, dres))
    @test pair == (nothing,)
    @test res[] ≈ 6.0
    @test dres[] ≈ 2.0
    @test orig == nothing

    res = Ref(3.0)
    dres = Ref(1.0)
    pair, orig = autodiff_deferred(ReverseWithPrimal, Const(inplace2), Const, Duplicated(res, dres))
    @test pair == (nothing,)
    @test res[] ≈ 6.0
    @test dres[] ≈ 2.0
    @test orig == nothing

    # Multi output
    # TODO broken arg convention?
    # tup(x) = (x, x*2)
    # pair = first(autodiff(Forward, tup, DuplicatedNoNeed, Duplicated(3.14, 1.0)))
    # @test pair[1] ≈ 1.0
    # @test pair[2] ≈ 2.0
    # pair = first(autodiff(Forward, tup, Duplicated(3.14, 1.0)))
    # @test pair[1] ≈ 1.0
    # @test pair[2] ≈ 2.0
    # pair = first(autodiff_deferred(Forward, tup, Duplicated(3.14, 1.0)))
    # @test pair[1] ≈ 1.0
    # @test pair[2] ≈ 2.0


    # SequentialType
    struct Foo
        baz::Int
        qux::Float64
    end

    g(x) = x.qux
    res2, = autodiff(Reverse, g, Active, Active(Foo(3, 1.2)))[1]
    @test res2.qux ≈ 1.0

    @test 1.0 ≈ first(autodiff(Forward, g, Duplicated, Duplicated(Foo(3, 1.2), Foo(0, 1.0))))

    res2, = autodiff(Reverse, g, Active(Foo(3, 1.2)))[1]
    @test res2.qux ≈ 1.0

    @test 1.0 ≈ first(autodiff(Forward, g, Duplicated(Foo(3, 1.2), Foo(0, 1.0))))

    unused2(_, y) = y.qux
    _, resF = autodiff(Reverse, unused2, Active, Const(nothing), Active(Foo(3, 2.0)))[1]
    @test resF.qux ≈ 1.0

    @test 1.0 ≈ first(autodiff(Forward, unused2, Duplicated, Const(nothing), Duplicated(Foo(3, 1.2), Foo(0, 1.0))))

    _, resF = autodiff(Reverse, unused2, Const(nothing), Active(Foo(3, 2.0)))[1]
    @test resF.qux ≈ 1.0

    @test 1.0 ≈ first(autodiff(Forward, unused2, Const(nothing), Duplicated(Foo(3, 1.2), Foo(0, 1.0))))

    h(x, y) = x.qux * y.qux
    res3 = autodiff(Reverse, h, Active, Active(Foo(3, 1.2)), Active(Foo(5, 3.4)))[1]
    @test res3[1].qux ≈ 3.4
    @test res3[2].qux ≈ 1.2

    @test 7 * 3.4 + 9 * 1.2 ≈ first(autodiff(Forward, h, Duplicated, Duplicated(Foo(3, 1.2), Foo(0, 7.0)), Duplicated(Foo(5, 3.4), Foo(0, 9.0))))

    res3 = autodiff(Reverse, h, Active(Foo(3, 1.2)), Active(Foo(5, 3.4)))[1]
    @test res3[1].qux ≈ 3.4
    @test res3[2].qux ≈ 1.2

    @test 7 * 3.4 + 9 * 1.2 ≈ first(autodiff(Forward, h, Duplicated(Foo(3, 1.2), Foo(0, 7.0)), Duplicated(Foo(5, 3.4), Foo(0, 9.0))))

    caller(f, x) = f(x)
    _, res4 = autodiff(Reverse, caller, Active, Const((x) -> x), Active(3.0))[1]
    @test res4 ≈ 1.0

    res4, = autodiff(Forward, caller, Duplicated, Const((x) -> x), Duplicated(3.0, 1.0))
    @test res4 ≈ 1.0

    _, res4 = autodiff(Reverse, caller, Const((x) -> x), Active(3.0))[1]
    @test res4 ≈ 1.0

    res4, = autodiff(Forward, caller, Const((x) -> x), Duplicated(3.0, 1.0))
    @test res4 ≈ 1.0

    struct LList
        next::Union{LList, Nothing}
        val::Float64
    end

    function sumlist(n::LList)
        sum = 0.0
        while n !== nothing
            sum += n.val
            n = n.next
        end
        sum
    end

    regular = LList(LList(nothing, 1.0), 2.0)
    shadow = LList(LList(nothing, 0.0), 0.0)
    ad = autodiff(Reverse, sumlist, Active, Duplicated(regular, shadow))
    @test ad === ((nothing,),)
    @test shadow.val ≈ 1.0 && shadow.next.val ≈ 1.0

    @test 2.0 ≈ first(autodiff(Forward, sumlist, Duplicated, Duplicated(regular, shadow)))

    mulr(x, y) = x[] * y[]
    x = Ref(2.0)
    y = Ref(3.0)
    dx = Ref(0.0)
    dy = Ref(0.0)
    n = autodiff(Reverse, mulr, Active, Duplicated(x, dx), Duplicated(y, dy))
    @test n === ((nothing, nothing),)
    @test dx[] ≈ 3.0
    @test dy[] ≈ 2.0

    x = Ref(2.0)
    y = Ref(3.0)
    dx = Ref(5.0)
    dy = Ref(7.0)
    @test 5.0 * 3.0 + 2.0 * 7.0 ≈ first(autodiff(Forward, mulr, Duplicated, Duplicated(x, dx), Duplicated(y, dy)))

    _, mid = Enzyme.autodiff(Reverse, (fs, x) -> fs[1](x), Active, Const((x -> x * x,)), Active(2.0))[1]
    @test mid ≈ 4.0

    _, mid = Enzyme.autodiff(Reverse, (fs, x) -> fs[1](x), Active, Const([x -> x * x]), Active(2.0))[1]
    @test mid ≈ 4.0

    mid, = Enzyme.autodiff(Forward, (fs, x) -> fs[1](x), Duplicated, Const((x -> x * x,)), Duplicated(2.0, 1.0))
    @test mid ≈ 4.0

    mid, = Enzyme.autodiff(Forward, (fs, x) -> fs[1](x), Duplicated, Const([x -> x * x]), Duplicated(2.0, 1.0))
    @test mid ≈ 4.0


    # deserves_argbox yes and no
    struct Bar
        r::Ref{Int}
    end

    # ConstType

    # primitive type Int128, Float64, Float128

    # returns: sret, const/ghost, !deserve_retbox
end

unstable_load(x) = Base.inferencebarrier(x)[1]

@testset "Any Return" begin
    x = [2.7]
    dx = [0.0]
    Enzyme.autodiff(Reverse, Const(unstable_load), Active, Duplicated(x, dx))
    @test dx ≈ [1.0]

    x = [2.7]
    dx = [0.0]
    Enzyme.autodiff_deferred(Reverse, Const(unstable_load), Active, Duplicated(x, dx))
    @test dx ≈ [1.0]
end

@testset "Mutable Struct ABI" begin
    mutable struct MStruct
        val::Float32
    end

    function sqMStruct(domain::Vector{MStruct}, x::Float32)
        @inbounds domain[1] = MStruct(x * x)
        return nothing
    end

    orig = [MStruct(0.0)]
    shadow = [MStruct(17.0)]
    Enzyme.autodiff(Forward, sqMStruct, Duplicated(orig, shadow), Duplicated(Float32(3.14), Float32(1.0)))
    @test 2.0 * 3.14 ≈ shadow[1].val

end

@testset "Thread helpers" begin
    function timesID(x)
        x * Threads.threadid()
    end
    function timesNum(x)
        x * Threads.nthreads()
    end
    @test Threads.threadid() ≈ Enzyme.autodiff(Reverse, timesID, Active(2.0))[1][1]
    @test Threads.nthreads() ≈ Enzyme.autodiff(Reverse, timesNum, Active(2.0))[1][1]
end

@testset "Closure ABI" begin
    function clo2(x)
        V = [x]
        y -> V[1] * y
    end
    f = clo2(2.0)
    @test 2.0 ≈ Enzyme.autodiff(Reverse, f, Active(3.0))[1][1][1]

    @test 2.0 ≈ Enzyme.autodiff(Forward, f, Duplicated(3.0, 1.0))[1]

    df = clo2(0.0)
    @test 2.0 ≈ Enzyme.autodiff(Reverse, Duplicated(f, df), Active(3.0))[1][1]
    @test 3.0 ≈ df.V[1]

    @test 2.0 * 7.0 + 3.0 * 5.0 ≈ first(Enzyme.autodiff(Forward, Duplicated(f, df), Duplicated(5.0, 7.0)))
end

@testset "Union return" begin
    @noinline function fwdunion(itr, cond)
        if cond
            return Base._InitialValue()
        else
            return itr[1]
        end
    end

    forward, pullback0 = Enzyme.autodiff_thunk(ReverseSplitModified(ReverseSplitWithPrimal, Val((true, true, false))), Const{typeof(fwdunion)}, Duplicated, Duplicated{Vector{Float64}}, Const{Bool})
    tape, primal, shadow = forward(Const(fwdunion), Duplicated(Float64[2.0], Float64[0.0]), Const(false))
    @test primal ≈ 2.0
    @test shadow[] ≈ 0.0

    forward, pullback1 = Enzyme.autodiff_thunk(ReverseSplitModified(ReverseSplitWithPrimal, Val((true, true, false))), Const{typeof(fwdunion)}, Duplicated, Duplicated{Vector{Float64}}, Const{Bool})
    tape, primal, shadow = forward(Const(fwdunion), Duplicated(Float64[2.0], Float64[0.0]), Const(true))
    @test primal == Base._InitialValue()
    @test shadow == Base._InitialValue()
    @test pullback0 == pullback1

    forward, pullback2 = Enzyme.autodiff_thunk(ReverseSplitModified(ReverseSplitNoPrimal, Val((true, true, false))), Const{typeof(fwdunion)}, Duplicated, Duplicated{Vector{Float64}}, Const{Bool})
    tape, primal, shadow = forward(Const(fwdunion), Duplicated(Float64[2.0], Float64[0.0]), Const(false))
    @test primal == nothing
    @test shadow[] ≈ 0.0
    @test pullback0 != pullback2

    forward, pullback3 = Enzyme.autodiff_thunk(ReverseSplitModified(ReverseSplitNoPrimal, Val((true, true, false))), Const{typeof(fwdunion)}, Duplicated, Duplicated{Vector{Float64}}, Const{Bool})
    tape, primal, shadow = forward(Const(fwdunion), Duplicated(Float64[2.0], Float64[0.0]), Const(true))
    @test primal == nothing
    @test shadow == Base._InitialValue()
    @test pullback2 == pullback3
end

@testset "Callable ABI" begin
    function method(f, x)
        return f(x)
    end

    struct AFoo
        x::Float64
    end

    function (f::AFoo)(x::Float64)
        return f.x * x
    end

    @test Enzyme.autodiff(Reverse, method, Active, Const(AFoo(2.0)), Active(3.0))[1][2] ≈ 2.0
    @test Enzyme.autodiff(Reverse, AFoo(2.0), Active, Active(3.0))[1][1] ≈ 2.0

    @test Enzyme.autodiff(Forward, method, Duplicated, Const(AFoo(2.0)), Duplicated(3.0, 1.0))[1] ≈ 2.0
    @test Enzyme.autodiff(Forward, AFoo(2.0), Duplicated, Duplicated(3.0, 1.0))[1] ≈ 2.0

    struct ABar
    end

    function (f::ABar)(x::Float64)
        return 2.0 * x
    end

    @test Enzyme.autodiff(Reverse, method, Active, Const(ABar()), Active(3.0))[1][2] ≈ 2.0
    @test Enzyme.autodiff(Reverse, ABar(), Active, Active(3.0))[1][1] ≈ 2.0

    @test Enzyme.autodiff(Forward, method, Duplicated, Const(ABar()), Duplicated(3.0, 1.0))[1] ≈ 2.0
    @test Enzyme.autodiff(Forward, ABar(), Duplicated, Duplicated(3.0, 1.0))[1] ≈ 2.0

    struct RWClos
        x::Vector{Float64}
    end

    function (c::RWClos)(y)
        c.x[1] *= y
        return y
    end

    c = RWClos([4.0])

    @test_throws Enzyme.Compiler.EnzymeMutabilityException autodiff(Reverse, c, Active(3.0))

    @test autodiff(Reverse, Const(c), Active(3.0))[1][1] ≈ 1.0
    @test autodiff(Reverse, Duplicated(c, RWClos([2.7])), Active(3.0))[1][1] ≈ (1.0 + 2.7 * 4 * 3)

    # A write that cannot throw otherwise leaves the closure `nounwind` (#3786)
    xs = [1.0, 2.0, 3.0]
    scale_loop = g -> begin
        for i in eachindex(xs)
            xs[i] *= g
        end
        return sum(xs)
    end
    @test_throws Enzyme.Compiler.EnzymeMutabilityException autodiff(ReverseWithPrimal, scale_loop, Active, Active(2.0))
    @test_throws Enzyme.Compiler.EnzymeMutabilityException autodiff(ForwardWithPrimal, scale_loop, Duplicated(2.0, 1.0))
    scale_fill = g -> (fill!(xs, g); sum(xs))
    @test_throws Enzyme.Compiler.EnzymeMutabilityException autodiff(Reverse, scale_fill, Active, Active(2.0))
    @test_throws Enzyme.Compiler.EnzymeMutabilityException autodiff(Forward, scale_fill, Duplicated(2.0, 1.0))
    @test xs == [1.0, 2.0, 3.0]

    struct RWClos2
        x::Vector{Float64}
    end

    function (c::RWClos2)(y)
        return y + c.x[1]
    end

    c2 = RWClos2([4.0])

    @test autodiff(Reverse, c2, Active(3.0))[1][1] ≈ 1.0
    @test autodiff(Reverse, Const(c2), Active(3.0))[1][1] ≈ 1.0
    @test autodiff(Reverse, Duplicated(c2, RWClos2([2.7])), Active(3.0))[1][1] ≈ 1.0

    # Readonly callable / closure capturing an immutable struct with multiple pointer fields
    # (stores each extracted field into a local stack alloca without mutating `func`).
    struct TwoFieldClos
        a::Vector{Float64}
        b::Vector{Float64}
    end
    (c::TwoFieldClos)(x) = c.a[1] * x[1] + c.b[1] * x[1]^2

    tf = TwoFieldClos([2.0], [3.0])
    x = [4.0]
    dx = zero(x)
    autodiff(Reverse, tf, Active, Duplicated(x, dx))
    @test dx ≈ [2.0 + 6.0 * 4.0]

    tf_clos = v -> tf(v)
    fill!(dx, 0.0)
    autodiff(Reverse, tf_clos, Active, Duplicated(x, dx))
    @test dx ≈ [2.0 + 6.0 * 4.0]

    @test autodiff(Forward, tf_clos, Duplicated, Duplicated(x, [1.0]))[1] ≈ 2.0 + 6.0 * 4.0

    # Writing through one of the fields of a multi-field struct must still be rejected.
    tf_mut = v -> (tf.a[1] *= v[1]; tf.a[1] + tf.b[1])
    @test_throws Enzyme.Compiler.EnzymeMutabilityException autodiff(Reverse, tf_mut, Active, Duplicated(x, zero(x)))
    @test tf.a == [2.0]

    # Readonly closure calling a multi-use / recursive `sret`-returning callee (`ComplexF64`).
    @noinline function _sret_col_dot(V::Matrix{ComplexF64}, q::Matrix{ComplexF64}, c::Int)
        z = zero(ComplexF64)
        for i in axes(q, 1)
            z += conj(V[i, c]) * q[i, c]
        end
        return z
    end
    function _sret_col_sumsq(q::Matrix{ComplexF64}, V::Matrix{ComplexF64})
        k = size(q, 2)
        z = sum(c -> _sret_col_dot(V, q, c), 1:k)
        return 1 - abs2(z) / k^2
    end
    V_ro = ComplexF64[1 0; 0 1]
    Q_ro = ComplexF64[0.6 + 0.2im 0.1 - 0.3im; -0.2 + 0.4im 0.8 - 0.1im]
    dQ_ro = zero(Q_ro)
    dQ_const = zero(Q_ro)
    let V = V_ro
        f_sret_ro(q) = _sret_col_sumsq(q, V)
        autodiff(set_runtime_activity(Reverse), f_sret_ro, Active, Duplicated(Q_ro, dQ_ro))
        autodiff(set_runtime_activity(Reverse), Const(f_sret_ro), Active, Duplicated(Q_ro, dQ_const))
        @test dQ_ro ≈ dQ_const

        # Readonly closure that calls an `sret`-returning callee and mutates a separate argument.
        @noinline function _mut_out!(out::Vector{Float64}, z::ComplexF64)
            out[1] += real(z)
            return nothing
        end
        function f_sret_mut_arg!(out, q)
            z = _sret_col_dot(V, q, 1) + _sret_col_dot(V, q, 2)
            _mut_out!(out, z)
            return nothing
        end
        out = [0.0]
        dout = [1.0]
        dQ_arg = zero(Q_ro)
        dQ_arg_const = zero(Q_ro)
        autodiff(set_runtime_activity(Reverse), f_sret_mut_arg!, Const, Duplicated(out, dout), Duplicated(Q_ro, dQ_arg))
        out .= 0.0
        dout .= 1.0
        autodiff(set_runtime_activity(Reverse), Const(f_sret_mut_arg!), Const, Duplicated(out, dout), Duplicated(Q_ro, dQ_arg_const))
        @test dQ_arg ≈ dQ_arg_const
    end

    # A multi-use `sret`-returning callee that DOES mutate a captured array must still throw.
    @noinline function _sret_mut_col_dot(V::Matrix{ComplexF64}, q::Matrix{ComplexF64}, c::Int)
        V[1, c] += q[1, c]
        return V[1, c] * q[1, c]
    end
    V_mut = copy(V_ro)
    let V = V_mut
        f_sret_mut(q) = real(_sret_mut_col_dot(V, q, 1) + _sret_mut_col_dot(V, q, 2))
        @test_throws Enzyme.Compiler.EnzymeMutabilityException autodiff(
            set_runtime_activity(Reverse), f_sret_mut, Active, Duplicated(Q_ro, zero(Q_ro))
        )
    end
    @test V_mut == V_ro

    # A callee returning a captured array via `sret` whose result is then mutated must still throw.
    @noinline _sret_return_pair(a::Vector{Float64}, b::Vector{Float64}) = (a, b)
    a_esc = [2.0]
    let a = a_esc
        f_esc(z) = begin
            p1, _ = _sret_return_pair(a, z)
            p2, _ = _sret_return_pair(a, z)
            p1[1] += z[1]
            return p2[1]
        end
        @test_throws Enzyme.Compiler.EnzymeMutabilityException autodiff(
            Reverse, f_esc, Active, Duplicated([3.0], [0.0])
        )
    end
    @test a_esc == [2.0]
end


@testset "Promotion" begin
    x = [1.0, 2.0]; dx_1 = [1.0, 0.0]; dx_2 = [0.0, 1.0]
    rosenbrock_inp(x) = (1.0 - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2
    r = autodiff(ForwardWithPrimal, rosenbrock_inp, Duplicated, BatchDuplicated(x, (dx_1, dx_2)))
    @test r[2] ≈ 100.0
    @test r[1][1] ≈ -400.0
    @test r[1][2] ≈ 200.0
    r = autodiff_deferred(ForwardWithPrimal, Const(rosenbrock_inp), Duplicated, BatchDuplicated(x, (dx_1, dx_2)))
    @test r[2] ≈ 100.0
    @test r[1][1] ≈ -400.0
    @test r[1][2] ≈ 200.0
end

abssum(x) = sum(abs2, x);

mulsin(x) = sin(x[1] * x[2])

@testset "within_autodiff" begin
    @test !Enzyme.within_autodiff()
    @test_broken Enzyme.autodiff(ForwardWithPrimal, Enzyme.within_autodiff)[1]
    @test Enzyme.autodiff(ForwardWithPrimal, () -> Enzyme.within_autodiff())[1]
end

@testset "Type inference" begin
    x = ones(10)
    @inferred autodiff(Enzyme.Reverse, abssum, Duplicated(x, x))
    @inferred autodiff(Enzyme.ReverseWithPrimal, abssum, Duplicated(x, x))
    @inferred autodiff(Enzyme.ReverseHolomorphic, abssum, Duplicated(x, x))
    @inferred autodiff(Enzyme.ReverseHolomorphicWithPrimal, abssum, Duplicated(x, x))
    @inferred autodiff(Enzyme.Forward, abssum, Duplicated(x, x))
    @inferred autodiff(Enzyme.ForwardWithPrimal, abssum, Duplicated, Duplicated(x, x))
    @inferred autodiff(Enzyme.Forward, abssum, Duplicated, Duplicated(x, x))

    @inferred gradient(Reverse, abssum, x)
    @inferred gradient!(Reverse, x, abssum, x)

    @inferred gradient(ReverseWithPrimal, abssum, x)
    @inferred gradient!(ReverseWithPrimal, x, abssum, x)

    cx = ones(10)
    @inferred autodiff(Enzyme.ReverseHolomorphic, sum, Duplicated(cx, cx))
    @inferred autodiff(Enzyme.ReverseHolomorphicWithPrimal, sum, Duplicated(cx, cx))
    @inferred autodiff(Enzyme.Forward, sum, Duplicated(cx, cx))

    @inferred Enzyme.make_zero(x)
    @inferred Enzyme.make_zero(cx)

    tx = (1.0, 2.0, 3.0)

    @inferred Enzyme.make_zero(tx)

    @inferred gradient(Reverse, abssum, tx)
    @inferred gradient(Forward, abssum, tx)

    @inferred gradient(ReverseWithPrimal, abssum, tx)
    @inferred gradient(ForwardWithPrimal, abssum, tx)

    @inferred hvp(mulsin, [2.0, 3.0], [5.0, 2.7])

    @inferred hvp!(zeros(2), mulsin, [2.0, 3.0], [5.0, 2.7])

    @inferred hvp_and_gradient!(zeros(2), zeros(2), mulsin, [2.0, 3.0], [5.0, 2.7])

    @inferred hessian(mulsin, [2.0, 3.0])

    @inferred hessian!(zeros(2, 2), mulsin, [2.0, 3.0]; chunk = Val(2))
end

function ulogistic(x)
    return x > 36 ? one(x) : 1 / (one(x) + 1 / x)
end

@noinline function u_transform_tuple(x)
    yfirst = ulogistic(@inbounds x[1])
    return yfirst, 2
end


@noinline function mytransform(ts, x)
    yfirst = ulogistic(@inbounds x[1])
    yrest, _ = u_transform_tuple(x)
    return (yfirst, yrest)
end

function undefsret(trf, x)
    p = mytransform(trf, x)
    return 1 / (p[2])
end

@testset "Undef sret" begin
    trf = 0.1

    x = randn(3)
    dx = zero(x)
    undefsret(trf, x)
    autodiff(Reverse, undefsret, Active, Const(trf), Duplicated(x, dx))
end

struct ByRefStruct
    x::Vector{Float64}
    v::Vector{Float64}
end

@noinline function byrefg(bref)
    return bref.x[1] .+ bref.v[1]
end
function byrefs(x, v)
    return byrefg(ByRefStruct(x, v))
end

@testset "Batched byref struct" begin

    Enzyme.autodiff(Forward, byrefs, BatchDuplicated([1.0], ([1.0], [1.0])), BatchDuplicated([1.0], ([1.0], [1.0])))
end

function myunique0()
    return Vector{Float64}(undef, 0)
end
@static if VERSION < v"1.11-"
    @testset "Forward mode array construct" begin
        autodiff(Forward, myunique0, Duplicated)
    end
else
    function myunique()
        m = Memory{Float64}.instance
        return Core.memoryref(m)
    end
    @testset "Forward mode array construct" begin
        autodiff(Forward, myunique, Duplicated)
        autodiff(Forward, myunique0, Duplicated)
    end
end

mutable struct EmptyStruct end

function (uf::EmptyStruct)(du, u, v)
    @inbounds du[1] = @inbounds u[1]
    return nothing
end

@testset "Batch Duplicated Fn" begin

    a = EmptyStruct()
    u0 = [1.0 0.5; 0.5 1.0]
    du = similar(u0)

    batched_result = ([0.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 0.0])
    batched_seed = ([1.0 0.0; 0.0 0.0], [2.0 0.0; 1.0 0.0])

    f!_and_df! = BatchDuplicated(a, ntuple(_ -> Enzyme.make_zero(a), Val(length(batched_result))))
    x_and_tx = BatchDuplicated(u0, batched_seed)
    y_and_ty = BatchDuplicated(du, batched_result)

    autodiff(Forward, f!_and_df!, Const, y_and_ty, x_and_tx, f!_and_df!)

    @test batched_result[1][1] ≈ 1.0
    @test batched_result[2][1] ≈ 2.0
end

function f_wb!(c)
    @inbounds c.a[1] = @inbounds c.b[1] .+ 1
    return nothing
end

@testset "Batched Writebarrier" begin
    c = (; a = [ones(4)], b = [3.1 * ones(4)])
    dc = ntuple(_ -> make_zero(c), Val(2))

    autodiff(
        Forward, f_wb!, BatchDuplicated(c, dc)
    )
end

import LLVM
@testset "Enzyme.Compiler.tape_type" begin
    LLVM.@dispose ctx = LLVM.Context() begin
        opaque = LLVM.StructType(LLVM.LLVMType[])

        ty = LLVM.StructType(
            [
                LLVM.StructType(
                    [
                        LLVM.PointerType(opaque, 10),
                        LLVM.PointerType(opaque, 10),
                        LLVM.PointerType(opaque, 10),
                        LLVM.PointerType(opaque, 10),
                        LLVM.PointerType(LLVM.Int8Type(), 0),
                        LLVM.PointerType(opaque, 10),
                        LLVM.PointerType(opaque, 10),
                        LLVM.PointerType(LLVM.Int8Type(), 0),
                        LLVM.PointerType(LLVM.Int64Type(), 0),
                        LLVM.Int64Type(),
                        LLVM.Int64Type(),
                        LLVM.Int64Type(),
                        LLVM.Int64Type(),
                        LLVM.Int64Type(),
                        LLVM.Int64Type(),
                        LLVM.PointerType(opaque, 10),
                        LLVM.PointerType(LLVM.Int8Type(), 0),
                        LLVM.PointerType(LLVM.PointerType(LLVM.FloatType(), 0), 0),
                        LLVM.PointerType(LLVM.VectorType(LLVM.FloatType(), 4), 0),
                        LLVM.PointerType(LLVM.VectorType(LLVM.FloatType(), 4), 0),
                        LLVM.PointerType(LLVM.VectorType(LLVM.FloatType(), 4), 0),
                        LLVM.PointerType(LLVM.VectorType(LLVM.FloatType(), 4), 0),
                        LLVM.Int64Type(),
                        LLVM.PointerType(LLVM.VectorType(LLVM.FloatType(), 4), 0),
                        LLVM.VectorType(LLVM.FloatType(), 4),
                        LLVM.PointerType(LLVM.FloatType(), 0),
                        LLVM.VectorType(LLVM.FloatType(), 4),
                        LLVM.VectorType(LLVM.FloatType(), 4),
                        LLVM.PointerType(LLVM.FloatType(), 0),
                        LLVM.VectorType(LLVM.FloatType(), 4),
                        LLVM.VectorType(LLVM.FloatType(), 4),
                        LLVM.VectorType(LLVM.FloatType(), 4),
                        LLVM.Int64Type(),
                    ]
                ),
            ]
        )
        TT = Enzyme.Compiler.tape_type(ty)
        DL = LLVM.DataLayout(LLVM.JITTargetMachine())
        @test sizeof(TT) == LLVM.storage_size(DL, ty)
    end
end


struct UnionStruct
    x::Union{Float32, Nothing}
    y::Any
end

function fsq(x)
    return x.x::Float32
end

function make_fsq(x)
    y = UnionStruct(x, [])
    return Base.inferencebarrier(fsq)(y)
end

@testset "UnionStruct" begin
    res = Enzyme.autodiff(Forward, fsq, Duplicated(UnionStruct(3.1, nothing), UnionStruct(1.0, nothing)))
    @test res[1] ≈ 1.0f0

    res = Enzyme.autodiff(Forward, make_fsq, Duplicated(3.1, 1.0))
    @test res[1] ≈ 1.0f0
end

@testset "get_return_info on non-concrete tuple returns" begin
    # A callee invoked through its specialized signature can infer a UnionAll
    # tuple return type, e.g. `convert(Type{T}, Tuple{Vararg{Any, N}})` returns
    # `Tuple{Vararg{Any, N}} where N`. Such a value comes back boxed.
    @test Enzyme.Compiler.get_return_info(Tuple{Vararg{Any, N}} where {N}) == (Any, nothing, nothing)
    @test Enzyme.Compiler.get_return_info(Tuple{Vector{T}, T} where {T}) == (Any, nothing, nothing)
end

@testset "ReverseSplitWithPrimal non-concrete inferred return unboxing" begin
    # Non-concrete inferred return (`Any`) returning a boxed concrete `Vector{Float64}`:
    # `create_abi_wrapper` must keep the boxed `jl_value_t*` without attempting `convert(LLVMType, Vector{Float64})`.
    f_vec(x) = Base.inferencebarrier(Float64[x[1]^2, x[2]^2, x[3]^2])

    x = [2.0, 3.0, 4.0]
    dx = zeros(3)
    fwd1, rev1 = autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(f_vec)},
        Duplicated{Vector{Float64}},
        Duplicated{Vector{Float64}},
    )
    tape1, primal1, shadow1 = fwd1(Const(f_vec), Duplicated(x, dx))
    @test primal1 == [4.0, 9.0, 16.0]
    shadow1 .= [1.0, 2.0, 3.0]
    rev1(Const(f_vec), Duplicated(x, dx), tape1)
    @test dx ≈ [4.0, 12.0, 24.0]

    dx1, dx2 = zeros(3), zeros(3)
    fwd2, rev2 = autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(f_vec)},
        BatchDuplicated{Vector{Float64}, 2},
        BatchDuplicated{Vector{Float64}, 2},
    )
    tape2, primal2, shadow2 = fwd2(Const(f_vec), BatchDuplicated(x, (dx1, dx2)))
    @test primal2 == [4.0, 9.0, 16.0]
    shadow2[1] .= [1.0, 0.0, 0.0]
    shadow2[2] .= [0.0, 1.0, 1.0]
    rev2(Const(f_vec), BatchDuplicated(x, (dx1, dx2)), tape2)
    @test dx1 ≈ [4.0, 0.0, 0.0]
    @test dx2 ≈ [0.0, 6.0, 8.0]

    # Non-concrete Union return returning a boxed concrete `Vector{Float64}`
    @noinline function f_union_vec(z::Vector{Float64}, flag::Bool)
        return flag ? Float64[z[1]^2, z[2]^2, z[3]^2] : Int[1, 2, 3]
    end
    dx_u1, dx_u2 = zeros(3), zeros(3)
    fwd_u, rev_u = autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(f_union_vec)},
        BatchDuplicated{Vector{Float64}, 2},
        BatchDuplicated{Vector{Float64}, 2},
        Const{Bool},
    )
    tape_u, primal_u, shadow_u = fwd_u(Const(f_union_vec), BatchDuplicated(x, (dx_u1, dx_u2)), Const(true))
    @test primal_u == [4.0, 9.0, 16.0]
    shadow_u[1] .= [1.0, 0.0, 0.0]
    shadow_u[2] .= [0.0, 1.0, 1.0]
    rev_u(Const(f_union_vec), BatchDuplicated(x, (dx_u1, dx_u2)), Const(true), tape_u)
    @test dx_u1 ≈ [4.0, 0.0, 0.0]
    @test dx_u2 ≈ [0.0, 6.0, 8.0]

    # Non-concrete inferred return (`Any`) returning an unboxed concrete aggregate
    # with width > 1: each shadow lane `pv` must be unboxed independently without
    # clobbering `eval`.
    @noinline f_any_unboxed(z::Vector{Float64}) = Base.inferencebarrier((Float64[z[1]^2, z[2]^2], z[3]^2))
    dx_s1, dx_s2 = zeros(3), zeros(3)
    fwd_s, rev_s = autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(f_any_unboxed)},
        BatchDuplicated{Tuple{Vector{Float64}, Float64}, 2},
        BatchDuplicated{Vector{Float64}, 2},
    )
    tape_s, primal_s, shadow_s = fwd_s(Const(f_any_unboxed), BatchDuplicated(x, (dx_s1, dx_s2)))
    @test primal_s == ([4.0, 9.0], 16.0)
    @test length(shadow_s) == 2
    shadow_s[1][1] .= [1.0, 0.0]
    shadow_s[2][1] .= [0.0, 2.0]
    rev_s(Const(f_any_unboxed), BatchDuplicated(x, (dx_s1, dx_s2)), tape_s)
    @test dx_s1 ≈ [4.0, 0.0, 0.0]
    @test dx_s2 ≈ [0.0, 12.0, 0.0]
end
