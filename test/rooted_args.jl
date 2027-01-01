using Enzyme, Test
using StaticArrays

struct T{A, B, C}
    eval_sol::A
    a::B
    stage::C
end

function (c::T)()
    @inbounds c.eval_sol[1][1][1] = 2.1
    return nothing
end
@testset "Nested Struct Ordering" begin
    stage = 1
    a = zeros(2)
    eval_sol = ([zeros(2)],)

    loss! = T(eval_sol, a, stage)

    Enzyme.autodiff(Forward, Duplicated(loss!, deepcopy(loss!)))
end

struct Outer{B}
    M::Int
    inner::Tuple{Vector{Float64}}
    y::B
end

function work!(u, cache)
    y_ = [cache.y[] for _ in 1:cache.M]
    copyto!(y_[1], u)
    return nothing
end

function (o::Outer)(u)
    work!(u, o)
    return nothing
end

@testset "Nested Struct Ordering 2" begin
    cache = Outer(1, (rand(0),), Ref(zeros(2)))
    Enzyme.autodiff(Forward, Duplicated(cache, cache), Duplicated(zeros(2), zeros(2)))
end


struct MyCache
    M::Int
    kwargs::NamedTuple       # abstract NamedTuple — UnionAll, not DataType
    data::Vector{Float64}    # needed so closure is not ghost/constant
end

function (c::MyCache)(resid, u)
    resid[1] = u[1] * c.data[1]
    return nothing
end

@testset "Abstract struct arg" begin
    nt = (a = 1,)
    cache = MyCache(2, nt, [1.0, 2.0])

    Enzyme.autodiff(
        Enzyme.Forward,
        Enzyme.Duplicated(cache, cache),
        Enzyme.Duplicated(zeros(1), zeros(1)),
        Enzyme.Duplicated(zeros(2), zeros(2))
    )
end


# On Julia 1.13 (LLVM 20) a loop over an SVector argument is strength-reduced into a
# pointer induction variable over the addrspace(11) argument; `nodecayed_phis!` used
# to fail on the resulting phi ("Could not analyze garbage collection behavior").
# Reduced from OrdinaryDiffEqCore.initialize_saveat (SciML integration test).
function saveat_times(saveat, tspan)
    out = Float64[]
    t0, tf = tspan
    tdir = sign(tf - t0)
    tdir_t0 = tdir * t0
    tdir_tf = tdir * tf
    for t in saveat
        tdir_t = tdir * t
        tdir_t0 < tdir_t ≤ tdir_tf && push!(out, tdir_t)
    end
    return out
end
saveat_count(x, saveat, tspan) = sum(x) * length(saveat_times(saveat, tspan))

# Same failure iterating a `zip` of NTuples (an addrspace(11) `Iterators.Zip`
# argument of `_foldl_impl`). Reduced from Molly's periodic torsion force.
struct Force4{T}
    fi::SVector{3, T}
    fj::SVector{3, T}
    fk::SVector{3, T}
    fl::SVector{3, T}
end
Base.:+(a::Force4, b::Force4) = Force4(a.fi + b.fi, a.fj + b.fj, a.fk + b.fk, a.fl + b.fl)
struct TorsionForce{V}
    ab::V
    bc::V
end
function (t::TorsionForce)((periodicity, phase, k))
    d = -k * periodicity * sin(periodicity * phase)
    fi = d * t.ab
    fl = -d * t.bc
    v = (d / 2) * fi - (d / 3) * fl
    return Force4(fi, v - fi, -v - fl, fl)
end
function torsion_sum(ab, bc, periodicities::NTuple{6, Int}, phases::NTuple{6, Float64}, ks::NTuple{6, Float64})
    return sum(TorsionForce(ab, bc), zip(periodicities, phases, ks))
end
function torsion_total(x, periodicities, phases, ks)
    fs = torsion_sum(SVector(x[1], x[2], x[3]), SVector(x[3], x[2], x[1]), periodicities, phases, ks)
    return sum(fs.fi) + 2 * sum(fs.fj) + 3 * sum(fs.fk) + 4 * sum(fs.fl)
end

function central_difference_gradient(x, periodicities, phases, ks)
    h = 1.0e-6
    g = similar(x)
    for i in eachindex(x)
        xp = copy(x)
        xm = copy(x)
        xp[i] += h
        xm[i] -= h
        g[i] = (torsion_total(xp, periodicities, phases, ks) - torsion_total(xm, periodicities, phases, ks)) / (2h)
    end
    return g
end

@testset "Pointer phis over addrspace(11) arguments" begin
    saveat = SA[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]
    tspan = (0.0, 3.0)
    x = [1.0, 2.0, 3.0]
    dx = zeros(3)
    autodiff(Reverse, saveat_count, Active, Duplicated(x, dx), Const(saveat), Const(tspan))
    @test dx ≈ fill(Float64(length(saveat_times(saveat, tspan))), 3)

    periodicities = ntuple(identity, 6)
    phases = ntuple(i -> i / 2, 6)
    ks = ntuple(i -> i / 3, 6)
    x = [1.0, 2.0, 3.0]
    dx = zeros(3)
    autodiff(Reverse, torsion_total, Active, Duplicated(x, dx), Const(periodicities), Const(phases), Const(ks))
    fd = central_difference_gradient(x, periodicities, phases, ks)
    @test dx ≈ fd rtol = 1.0e-6
end

# A phi joins the by-reference argument with a GC object copied from it
# (SciMLSensitivity.jl#1696). When the phi is only used by plain scalar loads
# in the merge block (`unrooted_phi_sum`), `unfold_decayed_phi_loads!` unfolds
# the loads into the predecessors so differentiation succeeds. When the load is
# deferred to another block (`unrooted_phi_deferred_sum`), the phi remains
# unrootable and reaching its block throws at runtime while paths that skip it
# still work.
struct UnrootedPhiArg
    x::Float64
    flag::Bool
end

const _UNROOTED_PHI_COUNTER = Ref(0)
@noinline _box_copy(@nospecialize(x)) = x
@noinline function _unrooted_phi_bump()
    _UNROOTED_PHI_COUNTER[] += 1
    return nothing
end

@noinline function unrooted_phi_sum(s::UnrootedPhiArg, n::Int)
    acc = 0.0
    for i in 1:n
        t = s.flag ? _box_copy(s)::UnrootedPhiArg : s
        acc += t.x
    end
    return acc + 2 * s.x
end

@noinline function unrooted_phi_deferred_sum(s::UnrootedPhiArg, n::Int, k::Int)
    acc = 0.0
    for i in 1:n
        t = s.flag ? _box_copy(s)::UnrootedPhiArg : s
        if i == k
            _unrooted_phi_bump()
            acc += t.x
        end
    end
    return acc + 2 * s.x
end

unrooted_phi_loss(x, n) = unrooted_phi_sum(UnrootedPhiArg(x, true), n)
unrooted_phi_deferred_loss(x, n, k) = unrooted_phi_deferred_sum(UnrootedPhiArg(x, true), n, k)

@testset "Unrootable phi load unfolding and runtime error" begin
    @test autodiff(Reverse, unrooted_phi_loss, Active, Active(2.0), Const(0))[1][1] == 2.0
    @test autodiff(Forward, unrooted_phi_loss, Duplicated(2.0, 1.0), Const(0))[1] == 2.0
    @test autodiff(Reverse, unrooted_phi_loss, Active, Active(2.0), Const(1))[1][1] == 3.0
    @test autodiff(Forward, unrooted_phi_loss, Duplicated(2.0, 1.0), Const(1))[1] == 3.0
    @test autodiff(Reverse, unrooted_phi_loss, Active, Active(2.0), Const(3))[1][1] == 5.0

    @test autodiff(Reverse, unrooted_phi_deferred_loss, Active, Active(2.0), Const(0), Const(1))[1][1] == 2.0
    @test autodiff(Forward, unrooted_phi_deferred_loss, Duplicated(2.0, 1.0), Const(0), Const(1))[1] == 2.0
    @test_throws Enzyme.Compiler.EnzymeRuntimeExceptionMI autodiff(Reverse, unrooted_phi_deferred_loss, Active, Active(2.0), Const(1), Const(1))
end

# Reduced from gpena/Bramble.jl#1694: sequential `cond ? arg : opaque_copy(arg)` over a
# tuple of immutable structs containing scalar fields and a GC-tracked vector causes
# InstCombine to sink the scalar field loads across mixed addrspace(11) argument /
# addrspace(10) heap phis (both directly and through constant-offset GEPs).
struct MixedArgHeapMat
    m::Int
    n::Int
    v::Vector{Float64}
end

@noinline _opaque_transpose_mat(@nospecialize(x)) = MixedArgHeapMat(x.n, x.m, copy(x.v))
_pick_mat(F::MixedArgHeapMat, sym::Bool) = sym ? F : _opaque_transpose_mat(F)::MixedArgHeapMat

@noinline function build_mixed_mats(scale::Float64, fs::NTuple{3, MixedArgHeapMat}, syms::NTuple{3, Bool})
    rows = map(_pick_mat, fs, syms)
    return (scale, rows)
end

function mixed_mats_loss(q, fs, syms)
    s, rows = build_mixed_mats(q[1], fs, syms)
    return s * (rows[1].m + rows[1].n + rows[2].m + rows[3].m)
end

@testset "Mixed addrspace(11) arg and heap scalar loads (Bramble#1694)" begin
    fs = ntuple(i -> MixedArgHeapMat(i + 2, i + 10, [1.0, 2.0]), 3)
    for s1 in (false, true), s2 in (false, true), s3 in (false, true)
        syms = (s1, s2, s3)
        expected = Float64(
            (s1 ? fs[1].m : fs[1].n) + (s1 ? fs[1].n : fs[1].m) +
                (s2 ? fs[2].m : fs[2].n) + (s3 ? fs[3].m : fs[3].n),
        )
        q = [0.4]
        dq = zero(q)
        autodiff(set_runtime_activity(Reverse), mixed_mats_loss, Active, Duplicated(q, dq), Const(fs), Const(syms))
        @test dq[1] == expected
        @test autodiff(set_runtime_activity(Forward), mixed_mats_loss, Duplicated(q, [1.0]), Const(fs), Const(syms))[1] == expected
    end
end

# EnzymeAD/Enzyme.jl#4093: broadcast `copy` merges field addresses at different offsets
# of `Array` and `Memory` objects into an addrspace(11) phi before loading the data pointer.
function bcast_copy_nested_sum(us)
    vs = copy.(us)
    return sum(sum, vs)
end

@testset "Heterogeneous offset addrspace(11) phi loads (#4093)" begin
    us = [[1.0, 2.0], [3.0, 4.0]]
    dus = [zeros(2), zeros(2)]
    autodiff(Reverse, bcast_copy_nested_sum, Active, Duplicated(us, dus))
    @test dus == [[1.0, 1.0], [1.0, 1.0]]
    d_fwd = autodiff(Forward, bcast_copy_nested_sum, Duplicated(us, [[1.0, 0.0], [0.0, 0.0]]))[1]
    @test d_fwd == 1.0
end

# The second unrootable phi's block is reached only through the first's, so it
# is dead code once the first block throws (#3856). Loading the field in a
# separate guarded block keeps both phis unrootable even when same-block scalar
# loads are unfolded.
const _UNROOTED_PHI_COUNTER2 = Ref(0)
@noinline function _unrooted_phi_bump2()
    _UNROOTED_PHI_COUNTER2[] += 1
    return nothing
end

@noinline function unrooted_phi_sum2(s::UnrootedPhiArg, n::Int, k::Int)
    acc = 0.0
    for i in 1:n
        t = s.flag ? _box_copy(s)::UnrootedPhiArg : s
        if i == k
            _unrooted_phi_bump2()
            acc += t.x
        end
        u = s.flag ? _box_copy(t)::UnrootedPhiArg : s
        if i == k
            _unrooted_phi_bump2()
            acc += u.x
        end
    end
    return acc + 2 * s.x
end

unrooted_phi_loss2(x, n, k) = unrooted_phi_sum2(UnrootedPhiArg(x, true), n, k)

@testset "Unrootable phi reached only through another" begin
    @test autodiff(Reverse, unrooted_phi_loss2, Active, Active(2.0), Const(0), Const(1))[1][1] == 2.0
    @test autodiff(Forward, unrooted_phi_loss2, Duplicated(2.0, 1.0), Const(0), Const(1))[1] == 2.0
    @test_throws Enzyme.Compiler.EnzymeRuntimeExceptionMI autodiff(Reverse, unrooted_phi_loss2, Active, Active(2.0), Const(1), Const(1))
end
