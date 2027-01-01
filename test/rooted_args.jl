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

# A phi joins the by-reference argument with a GC object copied from it, which
# nodecayed_phis! cannot yet root (SciMLSensitivity.jl#1696). Reaching the phi's
# block throws at runtime instead, so paths that skip it still work.
# Once such phis are supported, the throwing case needs another trigger.
struct UnrootedPhiArg
    x::Float64
    flag::Bool
end

@noinline _box_copy(@nospecialize(x)) = x

@noinline function unrooted_phi_sum(s::UnrootedPhiArg, n::Int)
    acc = 0.0
    for i in 1:n
        t = s.flag ? _box_copy(s)::UnrootedPhiArg : s
        acc += t.x
    end
    return acc + 2 * s.x
end

unrooted_phi_loss(x, n) = unrooted_phi_sum(UnrootedPhiArg(x, true), n)

@testset "Unrootable phi becomes a runtime error" begin
    @test autodiff(Reverse, unrooted_phi_loss, Active, Active(2.0), Const(0))[1][1] == 2.0
    @test autodiff(Forward, unrooted_phi_loss, Duplicated(2.0, 1.0), Const(0))[1] == 2.0
    @test_throws Enzyme.Compiler.EnzymeRuntimeExceptionMI autodiff(Reverse, unrooted_phi_loss, Active, Active(2.0), Const(1))
end

# Issue #4401: static activity analysis for split-ABI roots containing both
# active and constant tracked pointers (e.g., `map` over `eachcol(Const(batch))`).
function map_eachcol_loss(θ, batch)
    return sum(map(x -> sum(θ .* x), eachcol(batch)))
end

function map_eachcol_nonlinear(θ, batch)
    return sum(map(x -> sum(abs2, θ .* x), eachcol(batch)))
end

function map_eachrow_loss(θ, batch)
    return sum(map(x -> sum(θ .* x), eachrow(batch)))
end

struct MixedRootsPair
    a::Vector{Float64}
    b::Vector{Float64}
    n::Int
end

@noinline function eval_mixed_roots_pair(p::MixedRootsPair)
    s = 0.0
    for i in 1:p.n
        s += p.a[i] * p.b[i]
    end
    return s
end

mixed_roots_caller(a, b) = eval_mixed_roots_pair(MixedRootsPair(a, b, length(a)))

@testset "Mixed-activity split roots (#4401)" begin
    θ = Float32[0.3, 0.5]
    batch = Float32[1 2 3; 4 5 6]

    # Active θ, Const batch (Reverse)
    dθ = zeros(Float32, 2)
    autodiff(Reverse, Const(map_eachcol_loss), Active, Duplicated(θ, dθ), Const(batch))
    @test dθ ≈ Float32[6.0, 15.0]

    # Const θ, Active batch (Reverse)
    dbatch = zeros(Float32, size(batch))
    autodiff(Reverse, Const(map_eachcol_loss), Active, Const(θ), Duplicated(batch, dbatch))
    @test dbatch ≈ repeat(θ, 1, 3)

    # Both active (Reverse)
    dθ = zeros(Float32, 2)
    dbatch = zeros(Float32, size(batch))
    autodiff(Reverse, Const(map_eachcol_loss), Active, Duplicated(θ, dθ), Duplicated(batch, dbatch))
    @test dθ ≈ Float32[6.0, 15.0]
    @test dbatch ≈ repeat(θ, 1, 3)

    # Forward mode with Const batch
    fwd = autodiff(Forward, Const(map_eachcol_loss), Duplicated(θ, Float32[1.0, 0.0]), Const(batch))
    @test fwd[1] ≈ 6.0f0

    # BatchDuplicated reverse mode with Const batch
    dθ1 = zeros(Float32, 2)
    dθ2 = zeros(Float32, 2)
    autodiff(
        Reverse,
        Const(map_eachcol_loss),
        BatchDuplicated(θ, (dθ1, dθ2)),
        Const(batch),
    )
    @test dθ1 ≈ Float32[6.0, 15.0]
    @test dθ2 ≈ Float32[6.0, 15.0]

    # Nonlinear map over eachcol
    dθ = zeros(Float32, 2)
    autodiff(Reverse, Const(map_eachcol_nonlinear), Active, Duplicated(θ, dθ), Const(batch))
    @test dθ ≈ Float32[2 * θ[1] * (1 + 4 + 9), 2 * θ[2] * (16 + 25 + 36)]

    # map over eachrow
    θ3 = Float32[0.2, 0.4, 0.6]
    dθ3 = zeros(Float32, 3)
    autodiff(Reverse, Const(map_eachrow_loss), Active, Duplicated(θ3, dθ3), Const(batch))
    @test dθ3 ≈ Float32[5.0, 7.0, 9.0]

    # General noinline struct with mixed-activity roots
    a = [1.0, 2.0, 3.0]
    b = [4.0, 5.0, 6.0]
    da = zeros(3)
    autodiff(Reverse, Const(mixed_roots_caller), Active, Duplicated(a, da), Const(b))
    @test da ≈ b

    db = zeros(3)
    autodiff(Reverse, Const(mixed_roots_caller), Active, Const(a), Duplicated(b, db))
    @test db ≈ a
end
