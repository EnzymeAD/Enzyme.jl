using Enzyme, Test, LinearAlgebra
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

@noinline function unrooted_phi_sum(s::UnrootedPhiArg, n::Int)
    acc = 0.0
    for i in 1:n
        t = s.flag ? deepcopy(s) : s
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

# A struct with one GC pointer and bits fields is passed to a call as a stack
# buffer holding the bits fields and a separate roots array. Under runtime
# activity Enzyme can report the buffer as active while the roots are constant,
# and the shadow of the buffer then lacks the bits fields (Enzyme.jl#4286).
struct RootedDimsArg{N}
    data::Vector{ComplexF64}
    dims::NTuple{N, Int}
end

rooted_dims_dot(a::RootedDimsArg, b::RootedDimsArg) = dot(a.data, b.data)

const ROOTED_DIMS_SEEN = Any[]

function Enzyme.EnzymeRules.augmented_primal(
        config::Enzyme.EnzymeRules.RevConfig,
        ::Const{typeof(rooted_dims_dot)},
        ::Type,
        a::Annotation{<:RootedDimsArg},
        b::Annotation{<:RootedDimsArg},
    )
    for arg in (a, b)
        push!(ROOTED_DIMS_SEEN, arg isa Const ? (arg.val.dims, arg.val.dims) : (arg.val.dims, arg.dval.dims))
    end
    primal = Enzyme.EnzymeRules.needs_primal(config) ? rooted_dims_dot(a.val, b.val) : nothing
    return Enzyme.EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function Enzyme.EnzymeRules.reverse(
        config::Enzyme.EnzymeRules.RevConfig,
        ::Const{typeof(rooted_dims_dot)},
        dret,
        tape,
        a::Annotation{<:RootedDimsArg},
        b::Annotation{<:RootedDimsArg},
    )
    return (nothing, nothing)
end

rooted_dims_phases(x, r) = (rooted_dims_dot.(r[1], x[1]), rooted_dims_dot.(r[2], x[2]))
function rooted_dims_total(x, r)
    p1, p2 = rooted_dims_phases(x, r)
    return real(sum(p1) + sum(p2))
end

@testset "Rule shadow of rooted argument keeps bits fields" begin
    r = ([RootedDimsArg(randn(ComplexF64, 4), (2, 2))], [RootedDimsArg(randn(ComplexF64, 8), (2, 2, 2))])
    x = ([RootedDimsArg(randn(ComplexF64, 4), (2, 2))], [RootedDimsArg(randn(ComplexF64, 8), (2, 2, 2))])
    empty!(ROOTED_DIMS_SEEN)
    autodiff(set_runtime_activity(Reverse), rooted_dims_total, Active, Duplicated(x, Enzyme.make_zero(x)), Const(r))
    @test length(ROOTED_DIMS_SEEN) == 4
    for (dims, ddims) in ROOTED_DIMS_SEEN
        @test dims == ddims
    end
end

# The stack buffer of a rooted argument can be constant while its roots are
# active, also if the struct has a field of active type: here the pointer of the
# argument is from the active `x`, and its `scale` and `dims` are from the
# constant `r`. The shadow then is made from the primal buffer and the shadow
# roots, with a zero for `scale`.
struct RootedScaleArg{N}
    data::Vector{ComplexF64}
    scale::Float64
    dims::NTuple{N, Int}
end

rooted_scale_dot(a::RootedScaleArg, b::RootedScaleArg) = dot(a.data, b.data)

const ROOTED_SCALE_SEEN = Any[]

function Enzyme.EnzymeRules.forward(
        config::Enzyme.EnzymeRules.FwdConfig,
        ::Const{typeof(rooted_scale_dot)},
        ::Type,
        a::Annotation{<:RootedScaleArg},
        b::Annotation{<:RootedScaleArg},
    )
    a isa Const || push!(ROOTED_SCALE_SEEN, (a.val.dims, a.dval.dims, a.val.scale, a.dval.scale))
    da = a isa Const ? zero(a.val.data) : a.dval.data
    db = b isa Const ? zero(b.val.data) : b.dval.data
    d = dot(da, b.val.data) + dot(a.val.data, db)
    if Enzyme.EnzymeRules.needs_primal(config) && Enzyme.EnzymeRules.needs_shadow(config)
        return Duplicated(rooted_scale_dot(a.val, b.val), d)
    elseif Enzyme.EnzymeRules.needs_shadow(config)
        return d
    elseif Enzyme.EnzymeRules.needs_primal(config)
        return rooted_scale_dot(a.val, b.val)
    else
        return nothing
    end
end

rooted_scale_mix(xe, re) = RootedScaleArg(xe.data, re.scale, re.dims)
@noinline rooted_scale_products(x, r) = rooted_scale_dot.(rooted_scale_mix.(x, r), x)
rooted_scale_total(x, r) = real(sum(rooted_scale_products(x, r)))

@testset "Rule shadow of rooted argument with constant active field" begin
    r = [RootedScaleArg(randn(ComplexF64, 8), 3.0, (2, 2, 2))]
    x = [RootedScaleArg(randn(ComplexF64, 8), 5.0, (2, 2, 2))]
    dx = [RootedScaleArg(randn(ComplexF64, 8), 0.0, (2, 2, 2))]
    empty!(ROOTED_SCALE_SEEN)
    res = autodiff(Forward, rooted_scale_total, Duplicated(x, dx), Const(r))
    @test res[1] ≈ real(dot(dx[1].data, x[1].data) + dot(x[1].data, dx[1].data))
    for (dims, ddims, scale, dscale) in ROOTED_SCALE_SEEN
        @test dims == ddims
        @test scale == 3.0
        @test dscale == 0.0
    end
end
