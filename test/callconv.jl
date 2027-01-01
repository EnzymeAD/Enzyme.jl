using Enzyme, Test, InteractiveUtils
using Enzyme: EnzymeRules

@noinline function force_stup(A)
    A11 = A[]
    return (A11, 0.0)
end

@noinline function mul2x2(y, x)
    Aelements = force_stup(x)

    A11 = Aelements[1]

    unsafe_store!(y, A11 * A11)

    return nothing
end

function f_exc(x)
    y = Base.reinterpret(Ptr{Float64}, Libc.malloc(8))

    mul2x2(y, x)

    ld = unsafe_load(y)

    return ld * ld
end

@testset "No JLValueT Calling Conv" begin
    y = Ref(1.0)
    f_x = make_zero(y)
    Enzyme.autodiff(Reverse, f_exc, Duplicated(y, f_x))

    @test f_x[] ≈ 4.0
end

struct Inner
    a::Float64
    b::Float64
end

struct Outer
    inner::Inner
    c::Float64
end

@noinline function force_stup_multi(A)
    return (A.inner, 0.0)
end

@noinline function process_multi(x)
    Aelements = force_stup_multi(x)
    val = Aelements[1].a
    return val * val
end

function wrapper_multi(x)
    return process_multi(x)
end

@testset "Multi-index ExtractValue" begin
    x = Outer(Inner(2.0, 3.0), 4.0)
    dx = Enzyme.gradient(Reverse, wrapper_multi, x)
    @test dx[1].inner.a ≈ 4.0
end

struct StructWithPtr
    p::Vector{Float64}
    x::Float64
end

@noinline function f_unboxed_rooted(x, y)
    return x.p[1] * x.x * y
end

@testset "Unboxed aggregate with rooted param" begin
    x = StructWithPtr([2.0], 3.0)
    y = 4.0
    dx, dy = Enzyme.gradient(Reverse, f_unboxed_rooted, x, y)
    @test dx.x ≈ 8.0
    @test dy ≈ 6.0
end

struct MyFill{T, A}
    val::T
    axes::A
end
struct MyTrnc
    tp::Float64
    logtp::Float64
end
@noinline function trnc(l::Float64)
    # Call a C function from libc that takes a double and returns a double to block constprop
    lcdf = ccall("extern sin", llvmcall, Float64, (Float64,), l)
    return MyTrnc(lcdf, lcdf)
end
@noinline function lpdf(dists::MyFill, x::Vector{Float64})
    sz = length(dists.axes)
    return @inbounds x[1] + sz
end
function f_sret_nested(x)
    dists = MyFill(trnc(0.0), 1:2)
    return lpdf(dists, x)
end

# This test is required because the sret alloca from trnc is actually an alloca of the MyFill, and just
# fills the first sizeof(MyTrnc) bytes rather than exclusively being an alloca for MyTrnc. As a result,
# we need to make sure the type propagation up from the sret return doesn't assume [-1, -1]:Pointer.
@testset "Sret Nested Struct Type Analysis" begin
    x = [0.5, 0.3]
    dx = Enzyme.gradient(Reverse, f_sret_nested, x)
    @test dx[1] == [1.0, 0.0]
end

@noinline function rec(x, ps)
    if length(ps) == 0
        return (x,), x, 1
    end
    rest, lj2, idx2 = rec(x, Base.tail(ps))
    return (x, rest...), x, idx2
end

function objective(y, ps)
    res = rec(y, ps)
    return res[2]
end

@testset "Recursive Struct Sret" begin
    y0 = [1.0]
    ps = ((1.0, 1.0), (2.0, 2.0))
    dx = Enzyme.gradient(Reverse, objective, y0[1], ps)
    @test dx == (1.0, ((0.0, 0.0), (0.0, 0.0)))
end

struct ResultOk{A <: AbstractArray}
    x::A
    ok::Bool
end
@noinline scale_ok(v::Vector{Float64}) = ResultOk(v .* 2, true)
f_sret_roots_struct(v) = sum(scale_ok(v).x)

@noinline scale_sum(v::Vector{Float64}) = (v .* 2, sum(v))
f_sret_roots_tuple(v) = last(scale_sum(v))
f_sret_roots_tuple_arr(v) = sum(first(scale_sum(v)))

struct TwoRooted{A, B}
    a::A
    b::B
    n::Int
    s::Float64
end
@noinline two_rooted(v::Vector{Float64}) = TwoRooted(v .* 2, v .* 3, length(v), sum(v))
f_sret_roots_two(v) = sum(two_rooted(v).a) + sum(two_rooted(v).b)

# A return value that needs both an `sret` buffer and a `returnRoots` array: Julia 1.12+
# leaves the GC-tracked slots of the buffer undefined and passes those pointers through
# the roots array only, spelling the write of the remaining inline data as one untyped
# memcpy. `fixup_1p12_sret!` has to split that memcpy so the undefined bytes never reach
# the tracked slots (#3566).
@testset "Sret With ReturnRoots" begin
    for (f, expected) in (
            (f_sret_roots_struct, [2.0, 2.0, 2.0]),
            (f_sret_roots_tuple, [1.0, 1.0, 1.0]),
            (f_sret_roots_tuple_arr, [2.0, 2.0, 2.0]),
            (f_sret_roots_two, [5.0, 5.0, 5.0]),
        )
        v = [1.0, 2.0, 3.0]
        dv = zero(v)
        Enzyme.autodiff(Reverse, f, Active, Duplicated(v, dv))
        @test dv ≈ expected
        @test Enzyme.autodiff(Forward, f, Duplicated(v, [1.0, 0.0, 0.0]))[1] ≈ expected[1]
    end
end

struct SearchProblem{S <: Real, W <: AbstractVector, H <: Real}
    scale::S
    weights::W
    high::H
end
struct SearchSolution{R <: Real, E <: Real, P <: SearchProblem, N <: Integer}
    root::R
    residual::E
    problem::P
    steps::N
end
@noinline search_height(problem::SearchProblem, x::Real) = sum(problem.weights) * x * problem.scale - 1
@noinline function search_root(problem::SearchProblem)
    high = problem.high
    low = zero(high)
    for step in 1:60
        x = (low + high) / 2
        residual = search_height(problem, x)
        iszero(residual) && return SearchSolution(x, residual, problem, Int32(step))
        residual > 0 ? (high = x) : (low = x)
    end
    return SearchSolution(low, search_height(problem, low), problem, Int32(60))
end
search_collect() = (GC.gc(true); GC.gc(false); nothing)
@noinline stack_numbers(x::Real) = ntuple(Base.Fix1(/, x), Val(256))
@noinline fill_stack(x::Real) = stack_numbers(x)[Int(x > 0) + 3]
@noinline function ignored_roots(scale::Real, weights::AbstractVector)
    solution = search_root(SearchProblem(scale, weights, oftype(scale, 10)))
    search_collect()
    return solution.root
end
inactive_search(scale, weights) = 0 * fill_stack(6.0e-22) + ignored_roots(scale, weights)
EnzymeRules.inactive(::typeof(inactive_search), args...) = nothing
f_ignored_roots(x, scale, weights) = x^2 * inactive_search(scale, weights)

@testset "Sret with ignored ReturnRoots" begin
    # The caller ignores the array of the returned struct, so `returnRoots` looks dead. Without it
    # the collector follows a slot that holds numbers which `fill_stack` left on the stack.
    for _ in 1:20
        dx = Enzyme.autodiff(Reverse, f_ignored_roots, Active, Active(2.0), Const(1.0), Const([0.3, 0.4, 0.5]))[1][1]
        @test dx ≈ 4 / 1.2
    end
    weights = view(Float32[0.3, 0.4, 0.5, 1.0], 1:3)
    @test ignored_roots(1.0f0, weights) ≈ 1.0f0 / sum(weights)
end

EnzymeRules.inactive(::typeof(search_collect), args...) = nothing
EnzymeRules.inactive(::typeof(fill_stack), args...) = nothing
@noinline function weighted_solution(x::Real, weights::AbstractVector)
    return SearchSolution(x * sum(weights), x, SearchProblem(x, weights, one(x)), Int32(1))
end
function f_ignored_shadow_roots(x, weights, stack_seed)
    stack_term = fill_stack(stack_seed)
    solution = weighted_solution(x, weights)
    search_collect()
    return (solution.root + stack_term) * x
end

# The differentiated function returns the struct, and the caller ignores the array and its
# shadow, which both leave through `returnRoots` arguments.
@testset "Sret with ignored shadow ReturnRoots" begin
    weights = [0.3, 0.4, 0.5]
    stack_seed = 6.0e-22
    expected_dx = 4 * sum(weights) + stack_seed / 4
    for _ in 1:20
        dx = Enzyme.autodiff(Forward, f_ignored_shadow_roots, Duplicated(2.0, 1.0), Duplicated(weights, [1.0, 0.0, 0.0]), Const(stack_seed))[1]
        @test dx ≈ expected_dx + 4
        dweights = zero(weights)
        dx = Enzyme.autodiff(Reverse, f_ignored_shadow_roots, Active, Active(2.0), Duplicated(weights, dweights), Const(stack_seed))[1][1]
        @test dx ≈ expected_dx
        @test dweights ≈ fill(2.0^2, 3)
    end
    dx, dw = Enzyme.autodiff(
        Forward, f_ignored_shadow_roots, BatchDuplicated(2.0, (1.0, 0.0)),
        BatchDuplicated(weights, (zero(weights), [1.0, 0.0, 0.0])), Const(8.0),
    )[1]
    @test dx ≈ 4 * sum(weights) + 2
    @test dw ≈ 4
end

@noinline maybe_solution(x, weights) = x > 1 ? weighted_solution(x, weights) : nothing
function f_union_roots(x, weights)
    solution = maybe_solution(x, weights)
    search_collect()
    return solution === nothing ? zero(x) : solution.root
end

# The reverse half gets the shadow of the union buffer with `undef` as the primal roots, so it
# has to lose the roots argument.
@testset "Union return with ignored ReturnRoots" begin
    weights = [0.3, 0.4, 0.5]
    @test Enzyme.autodiff(Forward, f_union_roots, Duplicated(2.0, 1.0), Duplicated(weights, zero(weights)))[1] ≈ sum(weights)
    dweights = zero(weights)
    @test Enzyme.autodiff(Reverse, f_union_roots, Active, Active(2.0), Duplicated(weights, dweights))[1][1] ≈ sum(weights)
    @test dweights ≈ fill(2.0, 3)
end

# A layout whose GC-tracked pointers sit at its very end. Since Julia 1.13.1
# (JuliaLang/julia#60388) the data half of such a value -- the buffer behind the
# by-reference argument pointer, or the `sret` buffer next to `returnRoots` -- is
# shrink-wrapped to the bytes before the trailing pointers. Enzyme's type trees,
# and the loads and stores it emits for those buffers, must stop there too.
struct TrailingRoots
    x::Float64
    v::Vector{Float64}
end
@noinline trailing_arg(s::TrailingRoots, y) = s.x * s.v[1] * y
f_trailing_arg(v, y) = trailing_arg(TrailingRoots(2.0 * y, v), y)

@noinline trailing_nt_arg(t) = t.a * t.b[1]
f_trailing_nt_arg(v, a) = trailing_nt_arg((a = a, b = v, c = "str"))

@noinline trailing_ret(v) = TrailingRoots(sum(v), v .* 2)
f_trailing_ret(v) = trailing_ret(v).x + sum(trailing_ret(v).v)

@noinline function rec_trailing_ret(v, n)
    n == 0 && return TrailingRoots(sum(v), v .* 2)
    r = rec_trailing_ret(v, n - 1)
    return TrailingRoots(2 * r.x, r.v)
end

@testset "Split layout with trailing roots" begin
    v = [1.0, 2.0, 3.0]
    dv = zero(v)
    _, dy = Enzyme.autodiff(Reverse, f_trailing_arg, Active, Duplicated(v, dv), Active(3.0))[1]
    @test dv ≈ [18.0, 0.0, 0.0]
    @test dy ≈ 12.0
    @test Enzyme.autodiff(Forward, f_trailing_arg, Duplicated(v, [1.0, 0.0, 0.0]), Const(3.0))[1] ≈ 18.0

    dv = zero(v)
    _, da = Enzyme.autodiff(Reverse, f_trailing_nt_arg, Active, Duplicated(v, dv), Active(3.0))[1]
    @test dv ≈ [3.0, 0.0, 0.0]
    @test da ≈ 1.0

    dv = zero(v)
    Enzyme.autodiff(Reverse, f_trailing_ret, Active, Duplicated(v, dv))
    @test dv ≈ [3.0, 3.0, 3.0]
    @test Enzyme.autodiff(Forward, f_trailing_ret, Duplicated(v, [1.0, 0.0, 0.0]))[1] ≈ 3.0

    # The differentiated function itself returns through `sret`/`returnRoots` and
    # calls itself, so its own call sites go through the recombined convention.
    res = Enzyme.autodiff(Forward, rec_trailing_ret, Duplicated(v, [1.0, 0.0, 0.0]), Const(2))[1]
    @test res.x ≈ 4.0
    @test res.v ≈ [2.0, 0.0, 0.0]
end

const M_test = [1.0 0.2 0.0; 0.0 1.0 0.1; 0.3 0.0 1.0]
inner_test(t) = sum((M_test * t) .^ 2)
g_test(p) = sum(Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), inner_test, p)[1])

@testset "Nested BLAS AD calling convention / GC preserve inlining" begin
    dp = [0.0, 0.0, 0.0]
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(g_test), Enzyme.Active, Enzyme.Duplicated([1.0, 2.0, 3.0], dp))
    @test dp ≈ [3.18, 2.68, 2.82]
end

abstract type AbstractDomainCallConv end

mutable struct InnerPlanCallConv
    b::Float64
end

struct MyPlanCallConv
    a::Int64
    b::Float64
    c::Int32
    d::Int32
    plan::InnerPlanCallConv
    phases::Vector{Float64}
    indices::Tuple{Vector{Int64}, Vector{Int64}}
    h::Int64
end

struct MyDomainCallConv <: AbstractDomainCallConv
    plan::MyPlanCallConv
end

@noinline forward_plan_callconv(g::AbstractDomainCallConv) = getfield(g, :plan)
EnzymeRules.inactive(::typeof(forward_plan_callconv), args...) = nothing

@noinline getplan_callconv(p::MyPlanCallConv) = getfield(p, :plan)
EnzymeRules.inactive(::typeof(getplan_callconv), args...) = nothing

@noinline getindices_callconv(p::MyPlanCallConv) = getfield(p, :indices)
EnzymeRules.inactive(::typeof(getindices_callconv), args...) = nothing

@noinline function my_nuft_callconv!(out, A, b)
    out .= b .* A.b
    return nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth,
        func::Const{typeof(my_nuft_callconv!)},
        ::Type{<:Const},
        out::EnzymeRules.Annotation,
        A::EnzymeRules.Annotation,
        b::EnzymeRules.Annotation,
    )
    primal = EnzymeRules.needs_primal(config) ? out.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? out.dval : nothing
    func.val(out.val, A.val, b.val)
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth,
        ::Const{typeof(my_nuft_callconv!)},
        ::Type{RT},
        tape,
        out::EnzymeRules.Annotation,
        A::EnzymeRules.Annotation,
        b::EnzymeRules.Annotation,
    ) where {RT}
    b.dval .+= out.dval .* A.val.b
    fill!(out.dval, 0)
    return (nothing, nothing, nothing)
end

function applyphases_callconv!(vis, phases)
    for i in eachindex(vis, phases)
        vis[i] *= phases[i]
    end
    return vis
end

@inline function applyft_callconv(p, img)
    vis = similar(img)
    plan = getplan_callconv(p)
    iminds, visinds = getindices_callconv(p)
    for i in eachindex(iminds, visinds)
        imind = iminds[i]
        visind = visinds[i]
        vis_view = @view(vis[visind:visind])
        img_view = @view(img[imind:imind])
        my_nuft_callconv!(vis_view, plan, img_view)
    end
    applyphases_callconv!(vis, p.phases)
    return vis
end

@noinline function visibilitymap_numeric_callconv(grid::AbstractDomainCallConv, img::Vector{Float64})
    return applyft_callconv(forward_plan_callconv(grid), img)
end

@noinline function foo_callconv(grid::AbstractDomainCallConv, img)
    return sum(visibilitymap_numeric_callconv(grid, img))
end

@testset "Custom rule calling conv rewrite" begin
    inner = InnerPlanCallConv(2.0)
    plan = MyPlanCallConv(1, 2.0, 3, 4, inner, [2.0, 3.0, 4.0], ([1, 2, 3], [1, 2, 3]), 7)
    grid = MyDomainCallConv(plan)
    img = [1.0, 2.0, 3.0]
    dimg = zeros(3)

    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse),
        foo_callconv,
        Active,
        Const(grid),
        Duplicated(img, dimg),
    )

    @test dimg == [4.0, 6.0, 8.0]
end

struct MyBufferCallConv{A}
    data::A
    count::Int32
    datatype::Float64
end

mutable struct MyRequestCallConv
    buffer::Any
end

@inline function my_isend_callconv(x, req)
    buf = MyBufferCallConv(x, Int32(1), 1.0)
    req.buffer = buf
    return req
end

function f_my_request_callconv(x)
    req = MyRequestCallConv(nothing)
    my_isend_callconv(x, req)
    buf = req.buffer::MyBufferCallConv{Vector{Float64}}
    return buf.data[1] * buf.data[1]
end

@testset "Typed Alloca restore_alloca_type! with Any field" begin
    x = [3.0]
    dx = zeros(1)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse),
        f_my_request_callconv,
        Active,
        Duplicated(x, dx),
    )
    @test dx ≈ [6.0]
end

mutable struct MutableUnion
    u::Vector{Float64}
    conv::Union{Nothing, Bool}     # Union{Nothing,Int} triggers it too; a plain Bool does NOT
end
@noinline dispatch(x)::MutableUnion = Base.inferencebarrier(MutableUnion([x], nothing))   # runtime dispatch required

f_mutunion(x) = (m = dispatch(x); m.u[1]^2)

@testset "Typed Alloca restore_alloca_type! with Any field" begin
    @test Enzyme.gradient(Enzyme.Reverse, f_mutunion, 3.0)[1] ≈ 6.0
end

f_pgcstack_marker(x) = x[1] * x[1]

function caller_pgcstack_marker(x)
    dx = zero(x)
    Enzyme.autodiff(Enzyme.Reverse, f_pgcstack_marker, Active, Duplicated(x, dx))
    return dx
end

function caller_pgcstack_marker_inline(x)
    dx = zero(x)
    Enzyme.autodiff(
        Enzyme.set_abi(Enzyme.Reverse, Enzyme.InlineABI),
        f_pgcstack_marker,
        Active,
        Duplicated(x, dx),
    )
    return dx
end

caller_pgcstack_marker_onehot(x) = Enzyme.onehot(x)

@testset "No pgcstack marker in the llvmcalls" begin
    # Julia inlines an llvmcall into its caller. On 1.13 a `julia.get_pgcstack` call in
    # the caller's entry block delays the push of its GC frame until after that call,
    # which left `dx` unrooted during the preceding safepoints.
    for caller in (caller_pgcstack_marker, caller_pgcstack_marker_inline, caller_pgcstack_marker_onehot)
        ir = sprint() do io
            InteractiveUtils.code_llvm(
                io, caller, Tuple{Vector{Float64}};
                raw = true, optimize = false, dump_module = true
            )
        end
        # Enzyme names the `julia.get_pgcstack` calls it emits `newly_emitted_pgc_stack`.
        @test !occursin(r"newly_emitted_pgc_stack\S* = call", ir)
    end
    @test caller_pgcstack_marker([3.0]) ≈ [6.0]
    @test caller_pgcstack_marker_inline([3.0]) ≈ [6.0]
    @test caller_pgcstack_marker_onehot([3.0]) == ([1.0],)
end

f_gcframe_alloc(x) = sum(abs2, x .* 2.0)

@noinline zero_gcframe(x) = zero(x)

# Collect, then hand the freed cells to arrays of the same size.
@noinline function gc_and_refill(x)
    GC.gc(true)
    keep = Vector{Float64}[]
    for _ in 1:10_000
        push!(keep, fill(NaN, length(x)))
    end
    return keep
end

function caller_gcframe(x)
    dx = zero_gcframe(x)
    keep = gc_and_refill(x)
    Enzyme.autodiff(Enzyme.Reverse, f_gcframe_alloc, Active, Duplicated(x, dx))
    return dx, keep
end

function caller_gcframe_inline(x)
    dx = zero_gcframe(x)
    keep = gc_and_refill(x)
    Enzyme.autodiff(
        Enzyme.set_abi(Enzyme.Reverse, Enzyme.InlineABI),
        f_gcframe_alloc,
        Active,
        Duplicated(x, dx),
    )
    return dx, keep
end

@noinline copy_gcframe(x) = copy(x)

function caller_gcframe_onehot(x)
    y = copy_gcframe(x)
    keep = gc_and_refill(x)
    return y, keep, Enzyme.onehot(x)
end

@testset "Caller roots survive a GC before the llvmcall" begin
    # The callers are a single block, so the code that Julia inlines from the llvmcall
    # lands in their entry block. With `InlineABI` that code allocates with the pgcstack
    # the caller passes to the llvmcall.
    for caller in (caller_gcframe, caller_gcframe_inline)
        for _ in 1:5
            dx, keep = caller([1.0, 2.0])
            @test dx == [8.0, 16.0]
            @test all(k -> all(isnan, k), keep)
        end
    end
    # `onehot` allocates its result in an llvmcall of its own.
    for _ in 1:5
        y, keep, oh = caller_gcframe_onehot([1.0, 2.0])
        @test y == [1.0, 2.0]
        @test all(k -> all(isnan, k), keep)
        @test oh == ([1.0, 0.0], [0.0, 1.0])
    end
end

const libm_inline_ccall = Base.Math.libm

# Julia's codegen caches the library handle of a `ccall` in a `ccalllib_*` global.
f_inline_ccall(x) = ccall((:erfc, libm_inline_ccall), Float64, (Float64,), x)

const ForwardInline = Enzyme.set_abi(Forward, Enzyme.InlineABI)

d1_inline_ccall(x) = only(autodiff(ForwardInline, f_inline_ccall, Duplicated(x, 1.0)))
d2_inline_ccall(x) = only(autodiff(ForwardInline, d1_inline_ccall, Duplicated(x, 1.0)))
d3_inline_ccall(x) = only(autodiff(ForwardInline, d2_inline_ccall, Duplicated(x, 1.0)))

function sum_d1_inline_ccall(xs)
    s = 0.0
    for x in xs
        s += only(autodiff(ForwardInline, f_inline_ccall, Duplicated(x, 1.0)))
    end
    return s
end

d1_default_ccall(x) = only(autodiff(Forward, f_inline_ccall, Duplicated(x, 1.0)))
d2_default_ccall(x) = only(autodiff(Forward, d1_default_ccall, Duplicated(x, 1.0)))
d3_default_ccall(x) = only(autodiff(Forward, d2_default_ccall, Duplicated(x, 1.0)))

@testset "InlineABI derivative of a ccall in several callers" begin
    # With `InlineABI` every caller links in the module of the derivative. A definition
    # of the `ccalllib_*` global in each of them made the JIT abort with a duplicate symbol.
    x = 0.3
    @test d1_inline_ccall(x) ≈ -2 / sqrt(pi) * exp(-x^2)
    @test d1_inline_ccall(x) ≈ d1_default_ccall(x)
    @test d2_inline_ccall(x) ≈ d2_default_ccall(x)
    # Before julia#65684 (on release-1.14 since 1.14.0-beta2.148) the compile of an `llvmcall`
    # adds the stack protector module flags a second time, and the third derivative does not verify.
    @test d3_inline_ccall(x) ≈ d3_default_ccall(x) broken = (v"1.14-" <= VERSION < v"1.14.0-beta2.148")
    @test sum_d1_inline_ccall([x, x]) ≈ 2 * d1_default_ccall(x)
end

# A pointer-free struct that is not `isbits`: in a union it sorts after `Type{Union{}}`.
struct UnionAfterBottom
    a::Union{Float64, Nothing}
end

@noinline function bottom_union_ret(x::Float64, c::Int)
    c == 0 && return Union{}
    c == 1 && return x * x
    return UnionAfterBottom(x * x)
end

@noinline function bottom_ghost_union_ret(c::Int)
    c == 0 && return Union{}
    return nothing
end

bottom_ghost_union_caller(x, c) = bottom_ghost_union_ret(c) === Union{} ? x * x : x

@testset "Union return with a typeof(Union{}) member" begin
    # Julia 1.12 and later give `Type{Union{}}` a selector index in a split union return,
    # so the index of `UnionAfterBottom` is 3, not 2.
    for c in 0:2
        res = autodiff(ForwardWithPrimal, bottom_union_ret, Const, Duplicated(3.0, 1.0), Const(c))
        @test res[1] === bottom_union_ret(3.0, c)
    end
    # Julia 1.14 returns `Union{Nothing, typeof(Union{})}` boxed, not as a selector byte.
    # Julia 1.12 and later hold that union inline in a struct, with a selector byte, so the
    # box cannot be stored as is in the result.
    for c in 0:1
        res = autodiff(ForwardWithPrimal, bottom_ghost_union_ret, Const, Const(c))
        @test res[1] === bottom_ghost_union_ret(c)
        res = autodiff(ReverseWithPrimal, bottom_ghost_union_ret, Const, Const(c))
        @test res[2] === bottom_ghost_union_ret(c)
        res = autodiff(ReverseWithPrimal, bottom_ghost_union_caller, Active, Active(3.0), Const(c))
        @test res[1][1] ≈ (c == 0 ? 6.0 : 1.0)
        @test res[2] ≈ (c == 0 ? 9.0 : 3.0)
    end
end

struct RootedSretLifetime
    v::Vector{Float64}
    t::NTuple{2, Int}
end

@noinline rooted_sret_lifetime(x) = RootedSretLifetime(x, (length(x), 2))
# The caller's sret buffer has an `llvm.lifetime.start` marker.
@noinline rooted_sret_lifetime_caller(x, i) = rooted_sret_lifetime(x).t[i] == 2
rooted_sret_lifetime_branch(x, i) = rooted_sret_lifetime_caller(x, i) ? sum(x) : 2 * sum(x)

@testset "Lifetime markers of an sret buffer replaced by enzyme-fixup-julia" begin
    # Since LLVM 22 the pass turns the markers of a buffer it replaces into calls of the
    # `llvm.enzyme.lifetime_start/end` placeholders, which must not reach the JIT.
    x = ones(4)
    for i in 1:2
        dx = zero(x)
        autodiff(Reverse, rooted_sret_lifetime_branch, Active, Duplicated(x, dx), Const(i))
        @test dx == fill(i == 2 ? 1.0 : 2.0, 4)
        res = autodiff(Forward, rooted_sret_lifetime_branch, Duplicated(x, ones(4)), Const(i))
        @test res[1] ≈ (i == 2 ? 4.0 : 8.0)
    end
end

# `LongName{Val{Symbol("x"^1200)}}` has a name of more than the 1024 characters LLVM keeps
# of a local value name. The type is spelled out at the use, since Julia prints an alias of
# a type by the name of the alias.
struct LongName{T}
    x::Float64
end

f_longname(a::LongName{T}, b::LongName{T}) where {T} = a.x * b.x

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(f_longname)}, ::Type{<:DuplicatedNoNeed},
        a::Duplicated{LongName{T}}, b::Duplicated{LongName{T}}
    ) where {T}
    return a.dval.x * b.val.x + a.val.x * b.dval.x
end

@testset "InlineABI custom rule with long argument type names" begin
    # The rule boxes every argument into an alloca. Named after the argument type, the two
    # allocas got names that agree on the first 1024 characters. The text round trip of
    # `InlineABI` resolved the uses of the second one to the first, so the rule saw `b`
    # twice, or it failed with "multiple definition of local value".
    T = LongName{Val{Symbol("x"^1200)}}
    a = T(2.0)
    b = T(3.0)
    da = T(1.0)
    db = T(0.5)
    @test only(autodiff(ForwardInline, f_longname, Duplicated(a, da), Duplicated(b, db))) ≈ 1.0 * 3.0 + 2.0 * 0.5
    @test only(autodiff(Forward, f_longname, Duplicated(a, da), Duplicated(b, db))) ≈ 1.0 * 3.0 + 2.0 * 0.5
end

@testset "InlineABI pgcstack in a package image" begin
    # The AOT compiler partitions a package image and compiles the `InlineABI` llvmcall
    # wrapper as a standalone function. Without `"gcstack"` on 1.13+ or a `julia.get_pgcstack`
    # call in the entry block on < 1.13, GC lowering skips the function and leaves
    # `julia.safepoint` unlowered, failing to link the image.
    pkg_src = """
    module EnzymeInlineABIGCStackAOT
    using Enzyme

    function iter_step(x::Float64, n::Int)
        y = x
        for _ in 1:n
            y = y / (1.0 + y * y)
        end
        return y
    end

    d_iter(x::Float64, n::Int) = Enzyme.autodiff(set_abi(Forward, InlineABI), iter_step, Duplicated(x, 1.0), Const(n))[1]

    # Force compilation during precompilation so the package image compiles the wrapper AOT.
    const AT_BUILD = d_iter(0.5, 3)
    end
    """
    build_relevant(arg::AbstractString) = !(
        startswith(arg, "--check-bounds") || startswith(arg, "--code-coverage") ||
            startswith(arg, "--track-allocation") || startswith(arg, "--inline") ||
            startswith(arg, "--pkgimages") || startswith(arg, "--depwarn")
    )
    exec = String[arg for arg in Base.julia_cmd().exec if build_relevant(arg)]
    push!(exec, "--pkgimages=yes")
    mktempdir() do load_path
        try
            write(joinpath(load_path, "EnzymeInlineABIGCStackAOT.jl"), pkg_src)
            code = """
            using Enzyme, EnzymeInlineABIGCStackAOT
            print(EnzymeInlineABIGCStackAOT.d_iter(0.5, 4))
            """
            expected = begin
                y = 0.5
                dy = 1.0
                for _ in 1:4
                    denom = 1.0 + y * y
                    dy = dy * (1.0 - y * y) / (denom * denom)
                    y = y / denom
                end
                dy
            end
            for _ in 1:2
                out = IOBuffer()
                err = IOBuffer()
                cmd = addenv(
                    `$(Cmd(exec)) --project=$(Base.active_project()) --startup-file=no -e $code`,
                    "JULIA_LOAD_PATH" => join([load_path, "@", "@v#.#", "@stdlib"], Sys.iswindows() ? ";" : ":"),
                )
                ok = success(pipeline(cmd; stdout = out, stderr = err))
                ok || println(stderr, "InlineABI pgcstack pkgimage child failed:\n", String(take!(err)))
                @test ok
                ok && @test parse(Float64, String(take!(out))) ≈ expected
            end
        finally
            try
                rm(load_path; recursive = true, force = true)
            catch
            end
        end
    end
end
