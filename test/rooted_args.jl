using Enzyme, LLVM, Test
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

# Static activity analysis for immutable by-ref structs (`BITS_REF`,
# `enzymejl_parmtype_ref="1"`) containing mixed-activity GC-tracked pointers
# (e.g. multi-field structs and closures capturing both active and constant
# arrays passed through `_mapreduce` / recursive `mapreduce_impl`).
struct SplitByRefTriple{X, V}
    a::X
    b::X
    c::V
end

@noinline function _use_split_triple(t::SplitByRefTriple)
    return real(sum(t.b)) * t.c[1] + real(t.a[1]) * 0.0
end

function _call_split_triple(b, c, a)
    t = SplitByRefTriple(a, b, c)
    return _use_split_triple(t)
end

@noinline function _split_byref_col_dot(V::Matrix{ComplexF64}, q::Matrix{ComplexF64}, c::Int)
    z = zero(ComplexF64)
    for i in axes(q, 1)
        z += conj(V[i, c]) * q[i, c]
    end
    return z
end

function _split_byref_sum_closure(q::Matrix{ComplexF64}, V::Matrix{ComplexF64})
    k = size(q, 2)
    z = sum(c -> _split_byref_col_dot(V, q, c), 1:k)
    return 1 - abs2(z) / k^2
end

@noinline function _split_byref_rec_sum(t::SplitByRefTriple, i::Int)
    if i <= 1
        return real(t.b[1]) * t.c[1] + real(t.a[1]) * 0.0
    end
    return real(t.b[i]) * t.c[1] + _split_byref_rec_sum(t, i - 1)
end

function _call_split_triple_rec(b, c, a)
    t = SplitByRefTriple(a, b, c)
    return _split_byref_rec_sum(t, length(b))
end

mutable struct _MutByRefPair
    a::Vector{Float64}
    b::Vector{Float64}
end

@testset "Split readonly by-ref immutable structs for static activity" begin
    a = ComplexF64[1.0 + 2im, 3.0 + 4im]
    b = ComplexF64[2.0 + 1im, 5.0 - 1im]
    c = [3.0]
    db = zero(b)
    dc = zero(c)
    autodiff(Reverse, Const(_call_split_triple), Active, Duplicated(b, db), Duplicated(c, dc), Const(a))
    @test db ≈ fill(3.0 + 0im, 2)
    @test dc ≈ [7.0]

    # Forward mode on the same mixed-activity by-ref struct
    dfwd = autodiff(
        Forward,
        Const(_call_split_triple),
        Duplicated(b, ComplexF64[1.0 + 0im, 1.0 + 0im]),
        Duplicated(c, [2.0]),
        Const(a),
    )[1]
    @test dfwd ≈ 2.0 * 3.0 + 7.0 * 2.0

    # Self-recursive callee with mixed-activity by-ref struct (all Julia versions)
    db_rec = zero(b)
    dc_rec = zero(c)
    autodiff(Reverse, Const(_call_split_triple_rec), Active, Duplicated(b, db_rec), Duplicated(c, dc_rec), Const(a))
    @test db_rec ≈ fill(3.0 + 0im, 2)
    @test dc_rec ≈ [7.0]

    # Mixed-activity closure through Base._mapreduce (k=4) and recursive mapreduce_impl (k=20)
    # (Julia 1.10's Base._mapreduce isempty cold path boxes the closure via llvm.memcpy)
    if VERSION >= v"1.11-"
        for k in (4, 20)
            V = [i == j ? 1.0 + 0im : 0.0 + 0im for i in 1:k, j in 1:k]
            Q = [i == j ? 2.0 + 0im : 0.0 + 0im for i in 1:k, j in 1:k]
            dQ = zero(Q)
            autodiff(Reverse, Const(_split_byref_sum_closure), Active, Duplicated(Q, dQ), Const(V))
            expected = -4.0 / k
            @test [dQ[i, i] for i in 1:k] ≈ fill(expected + 0im, k)
        end
    end

    # IR-level unit tests: splitting + GC invariant + soundness guards
    triple_ty = string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(SplitByRefTriple{Vector{Float64}, Vector{Float64}})))
    mut_ty = string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(_MutByRefPair)))
    LLVM.Context() do ctx
        if LLVM.supports_typed_pointers(ctx)
            return
        end
        mod = parse(
            LLVM.Module,
            """
            source_filename = "start"
            target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
            target triple = "x86_64-linux-gnu"

            declare void @use_ptr(ptr addrspace(10))

            define private void @callee_rec(ptr addrspace(11) nocapture readonly align 8 dereferenceable(24) "enzymejl_parmtype"="$triple_ty" "enzymejl_parmtype_ref"="1" %t, i64 %n) {
            entry:
              %p1 = getelementptr inbounds i8, ptr addrspace(11) %t, i64 8
              %b = load atomic ptr addrspace(10), ptr addrspace(11) %p1 unordered, align 8
              %p2 = getelementptr inbounds i8, ptr addrspace(11) %t, i64 16
              %c = load atomic ptr addrspace(10), ptr addrspace(11) %p2 unordered, align 8
              call void @use_ptr(ptr addrspace(10) %b)
              call void @use_ptr(ptr addrspace(10) %c)
              %cond = icmp sgt i64 %n, 0
              br i1 %cond, label %rec, label %done
            rec:
              %n1 = sub i64 %n, 1
              call void @callee_rec(ptr addrspace(11) nocapture readonly %t, i64 %n1)
              ret void
            done:
              ret void
            }

            define private void @callee_mut(ptr addrspace(11) nocapture readonly align 8 dereferenceable(16) "enzymejl_parmtype"="$mut_ty" "enzymejl_parmtype_ref"="1" %m) {
            entry:
              %a = load ptr addrspace(10), ptr addrspace(11) %m, align 8
              call void @use_ptr(ptr addrspace(10) %a)
              ret void
            }

            define private void @callee_acquire(ptr addrspace(11) nocapture readonly align 8 dereferenceable(24) "enzymejl_parmtype"="$triple_ty" "enzymejl_parmtype_ref"="1" %t) {
            entry:
              %a = load atomic ptr addrspace(10), ptr addrspace(11) %t acquire, align 8
              call void @use_ptr(ptr addrspace(10) %a)
              ret void
            }

            define void @caller(ptr addrspace(10) %a, ptr addrspace(10) %b, ptr addrspace(10) %c, ptr addrspace(11) dereferenceable(16) %m) {
            entry:
              %slot = alloca [3 x ptr addrspace(10)], align 8
              store ptr addrspace(10) %a, ptr %slot, align 8
              %s1 = getelementptr inbounds i8, ptr %slot, i64 8
              store ptr addrspace(10) %b, ptr %s1, align 8
              %s2 = getelementptr inbounds i8, ptr %slot, i64 16
              store ptr addrspace(10) %c, ptr %s2, align 8
              %cast = addrspacecast ptr %slot to ptr addrspace(11)
              call void @callee_rec(ptr addrspace(11) nocapture readonly %cast, i64 2)
              call void @callee_mut(ptr addrspace(11) nocapture readonly %m)
              call void @callee_acquire(ptr addrspace(11) nocapture readonly %cast)
              ret void
            }
            """,
        )
        changed = Enzyme.Compiler.split_readonly_byref_structs!(mod)
        @test changed
        LLVM.run!(Enzyme.Compiler.GCInvariantVerifierPass(strong = true), mod)
        # Recursive immutable BITS_REF callee was split into the two used tracked-pointer fields + i64
        # and marked with `enzyme_lowered_convention` so nested AD does not re-parse its old signature.
        @test length(mod.functions["callee_rec"].parameters) == 3
        @test haskey(mod.functions["callee_rec"].function_attributes, Enzyme.Compiler.LOWERED_CONVENTION_ATTR_KIND)
        # Mutable struct and acquire atomic load must NOT be split.
        @test length(mod.functions["callee_mut"].parameters) == 1
        @test length(mod.functions["callee_acquire"].parameters) == 1
    end
end
