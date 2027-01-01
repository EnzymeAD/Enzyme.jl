using Enzyme
using Test

struct ImmutPairFwd
    x::Float64
    y::Float64
end

struct MixedPairFwd
    x::Float64
    v::Vector{Float64}
end

# The field after `v` can be undefined.
struct MixedUndefFwd
    x::Float64
    v::Vector{Float64}
    tail::Any
    MixedUndefFwd(x, v) = new(x, v)
end

# No differentiable data of its own: the `Float64` is behind a reference.
struct AnyBoxFwd
    a::Any
end

# A `Float64` stored inline, as a field of an isbits `Union` type is, in a struct that
# otherwise only refers to differentiable data.
struct InlineUnionFwd
    u::Union{Float64, Nothing}
    v::Vector{Float64}
end

mutable struct UnionRefFwd
    u::Union{Float64, Vector{Float64}}
end

mutable struct MutPairFwd
    x::Float64
    v::Vector{Float64}
end

mutable struct MutParamFwd{T}
    x::T
    v::Vector{Float64}
end

# Active data that cannot be zeroed.
struct NoMakeZeroFwd
    x::Float64
end
Enzyme.EnzymeCore.make_zero(
    ::Type{NoMakeZeroFwd}, ::IdDict, ::NoMakeZeroFwd, ::Val{C} = Val(false),
) where {C} = error("make_zero of an inactive NoMakeZeroFwd")

@eval _fwd_new(T, a, b) = $(Expr(:new, :T, :a, :b))
@eval _fwd_new_param(T, a, b) = $(Expr(:new, :(MutParamFwd{T}), :a, :b))
@eval _fwd_splatnew(T, fields) = $(Expr(:splatnew, :T, :fields))

# A box of its own for `v`: the boxes of literals can be shared.
@noinline fwd_box(v::Float64) = Ref{Any}(v)

# What is constructed reaches its users through a dynamic call, so that the tuple or struct
# exists, and its shadow is the one the forward rule of the construction makes.
@noinline use2_fwd(t) = 2.0 * t[1] + 3.0 * t[2]
@noinline usepair_fwd(s) = 2.0 * s.x + 3.0 * s.y
@noinline usemixed_fwd(t) = 2.0 * t[1] + 3.0 * t[2].x + 5.0 * t[2].v[1]
@noinline useanybox_fwd(t) = 2.0 * t[1] + 3.0 * (t[2].a::Float64)
@noinline useunion_fwd(t) = 2.0 * t[1] + 3.0 * (t[2].u::Float64)
@noinline usevec_fwd(t) = 2.0 * t[1] + 3.0 * t[2][1]
@noinline usenested_fwd(t) = 2.0 * t[1] + 3.0 * t[2][1] + 5.0 * t[2][2][1]
@noinline usekw_fwd(x, kw) = sum(abs2, x) + kw.val + kw.abstol + kw.tspan[2]
@noinline usekwrange_fwd(x, kw) = sum(abs2, x) + sum(kw.saveat) + kw.abstol + kw.tspan[2]
@noinline usenmz_fwd(x, t) = 2.0 * x + t[1].x + t[2]
@noinline usekwmixed_fwd(kw) = 2.0 * kw.abstol + 3.0 * kw.val

# jl_f_tuple, with operands of a type that is only known when the code runs,
fwd_tuple(x::Float64, r::Base.RefValue{Any}) = use2_fwd((x, r[]))
fwd_tuple_mixed(x::Float64, r::Base.RefValue{Any}) = usemixed_fwd((x, r[]))
fwd_tuple_anybox(x::Float64, r::Base.RefValue{Any}) = useanybox_fwd((x, r[]))
fwd_tuple_inlineunion(x::Float64, r::Base.RefValue{Any}) = useunion_fwd((x, r[]))
fwd_tuple_nested(x::Float64, r::Base.RefValue{Any}) = usenested_fwd((x, r[]))
# and with operands of a known type (`a[]` is not, which is what leaves the tuple to jl_f_tuple).
fwd_tuple_union(x::Float64, b::UnionRefFwd) = use2_fwd((x, b.u))
fwd_tuple_typed_vec(a::Base.RefValue{Any}, c::Base.RefValue{Vector{Float64}}) = usevec_fwd((a[], c[]))
const g_fwd_inline = InlineUnionFwd(5.0, [1.0])
fwd_tuple_const_inlineunion(a::Base.RefValue{Any}) = useunion_fwd((a[], g_fwd_inline))
# jl_new_structv and jl_new_structt, of a type that is only known when the code runs.
fwd_new(tref::Base.RefValue{Any}, x::Float64, r::Base.RefValue{Any}) = usepair_fwd(_fwd_new(tref[], x, r[]))
fwd_splatnew(tref::Base.RefValue{Any}, r::Base.RefValue{Any}, x::Float64) = 2.0 * x + usepair_fwd(_fwd_splatnew(tref[], r[]))

# With two operands whose activity is only known when the code runs.
fwd_tuple2(r1::Base.RefValue{Any}, r2::Base.RefValue{Any}) = use2_fwd((r1[], r2[]))
fwd_new2(tref::Base.RefValue{Any}, r1::Base.RefValue{Any}, r2::Base.RefValue{Any}) = usepair_fwd(_fwd_new(tref[], r1[], r2[]))
# The struct is used where it is constructed, without a call in between.
function fwd_new2_inline(tref::Base.RefValue{Any}, r1::Base.RefValue{Any}, r2::Base.RefValue{Any})
    s = _fwd_new(tref[], r1[], r2[])::ImmutPairFwd
    return 2.0 * s.x + 3.0 * s.y
end
# What is stored into a mutable struct is read back through a call, so that it is read from the struct.
@noinline setx_fwd!(s, x) = (s.x = x; nothing)
@noinline getx_fwd(s) = s.x
# A mutable struct, whose type is only known when the code runs,
function fwd_new_mutable(tref::Base.RefValue{Any}, r1::Base.RefValue{Any}, r2::Base.RefValue{Any}, x::Float64)
    s = _fwd_new(tref[], r1[], r2[])
    setx_fwd!(s, 4.0 * x)
    return getx_fwd(s)::Float64
end
# and one whose type is known but for its parameter.
function fwd_new_mutable_param(tref::Base.RefValue{Any}, r1::Base.RefValue{Any}, r2::Base.RefValue{Any}, x::Float64)
    s = _fwd_new_param(tref[], r1[], r2[])
    setx_fwd!(s, 4.0 * x)
    return getx_fwd(s)::Float64
end

# Globals that are not `const`: the keyword arguments of a call are then put together by
# jl_f_tuple and jl_new_structv, from operands Enzyme knows to be constant.
g_fwd_val = 7.0
g_fwd_tspan = (0.0, 0.5)
function fwd_kw(x)
    kw = (val = g_fwd_val, abstol = 1.0e-9, tspan = g_fwd_tspan)
    return usekw_fwd(x, kw)
end
# Under runtime activity `kw` is inactive, and neither the range it holds
g_fwd_tsteps = range(0.0, 0.5, length = 6)
function fwd_kw_range(x)
    kw = (saveat = g_fwd_tsteps, abstol = 1.0e-9, tspan = g_fwd_tspan)
    return usekwrange_fwd(x, kw)
end
# nor a value that cannot be zeroed gets in the way,
g_fwd_nmz = NoMakeZeroFwd(5.0)
function fwd_kw_nmz(x::Float64)
    kw = (a = g_fwd_nmz, b = g_fwd_val)
    return usenmz_fwd(x, kw)
end
# also in a tuple of operands that are only known to be inactive when the code runs.
fwd_tuple_nmz(x::Float64, r1::Base.RefValue{Any}, r2::Base.RefValue{Any}) = usenmz_fwd(x, (r1[], r2[]))
# Keyword arguments of which one is active and the other is only known to be inactive when the code runs.
function fwd_kw_mixed(x::Float64, r::Base.RefValue{Any})
    kw = (val = r[], abstol = x)
    return usekwmixed_fwd(kw)
end

function f_dup_tref_fwd(tref::Base.RefValue{Any}, x::Float64)
    T = tref[]
    s = _fwd_new(T, x, 0.0)::ImmutPairFwd
    return 2.0 * s.x + 3.0 * s.y
end

function f_ccall_newstructv_fwd(x::Float64)
    v = Any[x, 2.0]
    p = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), ImmutPairFwd, v, 2)::ImmutPairFwd
    return p.x + p.y
end

@testset "Forward-mode correctness for jl_f_tuple, jl_new_structv, jl_new_structt" begin
    RTA = set_runtime_activity(Forward)

    @testset "non-const type operand and C-ABI jl_new_structv" begin
        tref = Ref{Any}(ImmutPairFwd)
        @test autodiff(Forward, f_dup_tref_fwd, Duplicated(tref, tref), Duplicated(3.0, 1.0))[1] ≈ 2.0
        @test autodiff(RTA, f_dup_tref_fwd, Duplicated(tref, tref), Duplicated(3.0, 1.0))[1] ≈ 2.0

        @test autodiff(Forward, f_ccall_newstructv_fwd, Duplicated(3.0, 1.0))[1] ≈ 1.0
        @test autodiff(RTA, f_ccall_newstructv_fwd, Duplicated(3.0, 1.0))[1] ≈ 1.0
        res_cb = autodiff(Forward, f_ccall_newstructv_fwd, BatchDuplicated(3.0, (1.0, 2.0)))[1]
        @test res_cb[1] ≈ 1.0
        @test res_cb[2] ≈ 2.0
        res_cbr = autodiff(RTA, f_ccall_newstructv_fwd, BatchDuplicated(3.0, (1.0, 2.0)))[1]
        @test res_cbr[1] ≈ 1.0
        @test res_cbr[2] ≈ 2.0
    end

    @testset "the shadow of an inactive value" begin
        shadow = Enzyme.Compiler.fwd_inactive_field
        v = [20.0]
        for rta in (false, true)
            # The differentiable data it stores inline is zeroed.
            @test shadow(5.0, rta) === 0.0
            @test shadow((5.0, 2, :a), rta) === (0.0, 2, :a)
            @test shadow(ImmutPairFwd(1.0, 2.0), rta) === ImmutPairFwd(0.0, 0.0)
        end
        # What it refers to is its own shadow, which takes runtime activity.
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError shadow(v, false)
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError shadow((5.0, v), false)
        @test shadow(v, true) === v
        @test shadow(pointer(v), true) === pointer(v)
        @test shadow((5.0, (5.0, v)), true) === (0.0, (0.0, v))
        @test shadow(MixedPairFwd(5.0, v), true) === MixedPairFwd(0.0, v)
        @test shadow(InlineUnionFwd(5.0, v), true) === InlineUnionFwd(0.0, v)
        @test shadow(InlineUnionFwd(nothing, v), true) === InlineUnionFwd(nothing, v)
        @test shadow(AnyBoxFwd(5.0), true) === AnyBoxFwd(5.0)
        undef_tail = shadow(MixedUndefFwd(5.0, v), true)
        @test undef_tail.x === 0.0 && undef_tail.v === v && !isdefined(undef_tail, :tail)
    end

    @testset "a constant operand does not carry its value as a derivative ($mode)" for (mode, M) in
        (("Forward", Forward), ("runtime activity", RTA))
        @test autodiff(M, fwd_tuple, Duplicated(3.0, 1.0), Const(fwd_box(5.0)))[1] ≈ 2.0
        res = autodiff(M, fwd_tuple, BatchDuplicated(3.0, (1.0, 2.0)), Const(fwd_box(5.0)))[1]
        @test res[1] ≈ 2.0
        @test res[2] ≈ 4.0

        tref = Ref{Any}(ImmutPairFwd)
        @test autodiff(M, fwd_new, Const(tref), Duplicated(3.0, 1.0), Const(fwd_box(5.0)))[1] ≈ 2.0
        # The type is loaded from active memory, so that the struct is not constant though the tuple is.
        @test autodiff(M, fwd_splatnew, Duplicated(tref, tref), Const(Ref{Any}((2.0, 5.0))), Duplicated(3.0, 1.0))[1] ≈ 2.0

        x = [1.0, 2.0]
        @test autodiff(M, fwd_kw, Duplicated(x, [1.0, 0.0]))[1] ≈ 2.0
        fwd_over_fwd(y) = autodiff(M, fwd_kw, Duplicated(y, [1.0, 0.0]))[1]
        @test autodiff(M, fwd_over_fwd, Duplicated(x, [1.0, 0.0]))[1] ≈ 2.0

        # A value of a type that is only known to be a `Union`.
        @test autodiff(M, fwd_tuple_union, Duplicated(3.0, 1.0), Const(UnionRefFwd(5.0)))[1] ≈ 2.0
    end

    @testset "a constant operand that refers to differentiable data" begin
        mixed = MixedPairFwd(10.0, [20.0])
        # Without runtime activity the data it refers to cannot be told apart from active data.
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
            Forward, fwd_tuple_mixed, Duplicated(3.0, 1.0), Const(Ref{Any}(mixed))
        )
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
            Forward, fwd_tuple_typed_vec, Duplicated(fwd_box(3.0), fwd_box(1.0)), Const(Ref([20.0]))
        )
        # With it, the data it stores inline is zeroed and what it refers to is left alone.
        @test autodiff(RTA, fwd_tuple_mixed, Duplicated(3.0, 1.0), Const(Ref{Any}(mixed)))[1] ≈ 2.0
        @test mixed.v == [20.0]
        @test autodiff(RTA, fwd_tuple_typed_vec, Duplicated(fwd_box(3.0), fwd_box(1.0)), Const(Ref([20.0])))[1] ≈ 2.0
        undef_tail = MixedUndefFwd(10.0, [20.0])
        @test autodiff(RTA, fwd_tuple_mixed, Duplicated(3.0, 1.0), Const(Ref{Any}(undef_tail)))[1] ≈ 2.0
        @test autodiff(RTA, fwd_tuple_nested, Duplicated(3.0, 1.0), Const(Ref{Any}((10.0, [20.0]))))[1] ≈ 2.0
        @test autodiff(RTA, fwd_tuple_anybox, Duplicated(3.0, 1.0), Const(Ref{Any}(AnyBoxFwd(5.0))))[1] ≈ 2.0
        inline = InlineUnionFwd(5.0, [1.0])
        @test autodiff(RTA, fwd_tuple_inlineunion, Duplicated(3.0, 1.0), Const(Ref{Any}(inline)))[1] ≈ 2.0
        @test autodiff(RTA, fwd_tuple_const_inlineunion, Duplicated(fwd_box(3.0), fwd_box(1.0)))[1] ≈ 2.0
    end

    @testset "runtime activity: an operand whose shadow is its primal is inactive" begin
        tref = Ref{Any}(ImmutPairFwd)
        a, b = fwd_box(5.0), fwd_box(5.0)
        # One operand is active, the other is not.
        @test autodiff(RTA, fwd_tuple, Duplicated(3.0, 1.0), Duplicated(a, a))[1] ≈ 2.0
        @test autodiff(RTA, fwd_new, Const(tref), Duplicated(3.0, 1.0), Duplicated(a, a))[1] ≈ 2.0
        @test autodiff(RTA, fwd_kw_mixed, Duplicated(3.0, 1.0), Duplicated(a, a))[1] ≈ 2.0
        # None is.
        @test autodiff(RTA, fwd_tuple2, Duplicated(a, a), Duplicated(b, b))[1] ≈ 0.0
        @test autodiff(RTA, fwd_new2, Const(tref), Duplicated(a, a), Duplicated(b, b))[1] ≈ 0.0
        @test autodiff(RTA, fwd_new2_inline, Const(tref), Duplicated(a, a), Duplicated(b, b))[1] ≈ 0.0
        # A shadow in a box of its own is active, also when it holds the value of the primal.
        @test autodiff(RTA, fwd_tuple2, Duplicated(a, fwd_box(5.0)), Duplicated(b, b))[1] ≈ 10.0
        @test autodiff(RTA, fwd_new2, Const(tref), Duplicated(a, fwd_box(5.0)), Duplicated(b, b))[1] ≈ 10.0
        @test autodiff(RTA, fwd_new2_inline, Const(tref), Duplicated(a, fwd_box(5.0)), Duplicated(b, b))[1] ≈ 10.0

        tup = Ref{Any}((2.0, 5.0))
        @test autodiff(RTA, fwd_splatnew, Const(tref), Duplicated(tup, tup), Duplicated(3.0, 1.0))[1] ≈ 2.0
        @test autodiff(RTA, fwd_splatnew, Const(tref), Duplicated(tup, Ref{Any}((1.0, 0.0))), Duplicated(3.0, 1.0))[1] ≈ 4.0

        # Operands that also refer to differentiable data.
        mixed = Ref{Any}(MixedPairFwd(10.0, [20.0]))
        @test autodiff(RTA, fwd_tuple_mixed, Duplicated(3.0, 1.0), Duplicated(mixed, mixed))[1] ≈ 2.0
        @test mixed[].v == [20.0]
        inline = Ref{Any}(InlineUnionFwd(5.0, [1.0]))
        @test autodiff(RTA, fwd_tuple_inlineunion, Duplicated(3.0, 1.0), Duplicated(inline, inline))[1] ≈ 2.0
        u = UnionRefFwd(5.0)
        @test autodiff(RTA, fwd_tuple_union, Duplicated(3.0, 1.0), Duplicated(u, u))[1] ≈ 2.0
    end

    @testset "runtime activity: lanes" begin
        tref = Ref{Any}(ImmutPairFwd)
        a, b = fwd_box(5.0), fwd_box(5.0)
        for (f, args) in ((fwd_tuple2, ()), (fwd_new2, (Const(tref),)))
            # One lane is inactive, the other is active.
            res = autodiff(RTA, f, args..., BatchDuplicated(a, (a, fwd_box(1.0))), BatchDuplicated(b, (b, b)))[1]
            @test res[1] ≈ 0.0
            @test res[2] ≈ 2.0
            res = autodiff(RTA, f, args..., BatchDuplicated(a, (fwd_box(1.0), a)), BatchDuplicated(b, (b, b)))[1]
            @test res[1] ≈ 2.0
            @test res[2] ≈ 0.0
            # Both are inactive.
            res = autodiff(RTA, f, args..., BatchDuplicated(a, (a, a)), BatchDuplicated(b, (b, b)))[1]
            @test res[1] ≈ 0.0
            @test res[2] ≈ 0.0
        end
    end

    @testset "runtime activity: an immutable made of inactive operands is inactive" begin
        x = [1.0, 2.0]
        @test autodiff(RTA, fwd_kw_range, Duplicated(x, [1.0, 0.0]))[1] ≈ 2.0
        res = autodiff(RTA, fwd_kw_range, BatchDuplicated(x, ([1.0, 0.0], [0.0, 1.0])))[1]
        @test res[1] ≈ 2.0
        @test res[2] ≈ 4.0
        @test autodiff(RTA, fwd_kw_nmz, Duplicated(3.0, 1.0))[1] ≈ 2.0
        nmz, b = Ref{Any}(NoMakeZeroFwd(5.0)), fwd_box(5.0)
        @test autodiff(RTA, fwd_tuple_nmz, Duplicated(3.0, 1.0), Duplicated(nmz, nmz), Duplicated(b, b))[1] ≈ 2.0
    end

    @testset "runtime activity: a mutable struct has a shadow of its own" begin
        a, v = fwd_box(7.0), Ref{Any}([20.0])
        for (f, tref) in ((fwd_new_mutable, Ref{Any}(MutPairFwd)), (fwd_new_mutable_param, Ref{Any}(Float64)))
            # Its operands are inactive, what is stored into it later is not.
            @test autodiff(RTA, f, Const(tref), Duplicated(a, a), Duplicated(v, v), Duplicated(3.0, 1.0))[1] ≈ 4.0
            @test autodiff(RTA, f, Const(tref), Const(a), Const(v), Duplicated(3.0, 1.0))[1] ≈ 4.0
            @test a[] == 7.0
            @test v[] == [20.0]
        end
    end
end
