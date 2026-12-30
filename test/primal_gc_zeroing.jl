using Enzyme, Test

function scale_norm(x)
    s = sum(abs2, x)
    return x ./ sqrt(s)
end

mutable struct PrimalGCBox
    a::Float64
    b::Vector{Float64}
end

@noinline make_primal_gc_box(v) = PrimalGCBox(v[1]^2, v)

@noinline function make_primal_gc_box_phi(v, cond)
    f = cond ? PrimalGCBox(0.0, v) : PrimalGCBox(1.0, v)
    f.a = v[1]^2
    return f
end

@noinline make_primal_gc_svec(v) = Core.svec(v, v)

function pollute_gc_pools()
    acc = 0
    for i in 1:50_000
        # 24-byte and 32-byte allocations to fill pools with non-zero bytes.
        t3 = Base.inferencebarrier((i, i + 1, i + 2))
        acc += (t3::Tuple{Int, Int, Int})[1]
        t2 = Base.inferencebarrier((i, i + 1))
        acc += (t2::Tuple{Int, Int})[1]
    end
    return acc
end

@testset "Primal GC-safe allocation zeroing under NoPrimal + runtime activity" begin
    # Issue #4403: In reverse mode with ReturnPrimal=false and runtime activity,
    # Enzyme may erase primal initializing stores (`isNoNeed`) while keeping
    # the primal `julia.gc_alloc_obj` alive (e.g. cached on the tape).
    # `shadow_alloc_rewrite` must zero GC-tracked fields (and `svec->length`)
    # of the kept primal allocation as well as its shadow.
    x = [1.0, 2.0, 3.0]
    J_ref = Enzyme.jacobian(Reverse, scale_norm, x)[1]

    pollute_gc_pools()
    GC.gc(true)
    for _ in 1:50
        J = Enzyme.jacobian(set_runtime_activity(Reverse), scale_norm, x)[1]
        @test J ≈ J_ref
    end

    mode = set_runtime_activity(ReverseSplitNoPrimal)

    fwd_box, rev_box = autodiff_thunk(
        mode,
        Const{typeof(make_primal_gc_box)},
        DuplicatedNoNeed,
        Duplicated{Vector{Float64}},
    )
    pollute_gc_pools()
    GC.gc(true)
    for _ in 1:50
        v = [3.0]
        dv = [0.0]
        tape, _, dret = fwd_box(Const(make_primal_gc_box), Duplicated(v, dv))
        GC.gc(false)
        dret.a = 1.0
        rev_box(Const(make_primal_gc_box), Duplicated(v, dv), tape)
        @test dv ≈ [6.0]
    end

    # PHINode of two allocations written with a Float64 store: primal object is
    # genuinely needed in reverse for runtime-activity `icmp ne` checks even
    # when Enzyme drops primal allocations for direct allocation stores.
    fwd_phi, rev_phi = autodiff_thunk(
        mode,
        Const{typeof(make_primal_gc_box_phi)},
        DuplicatedNoNeed,
        Duplicated{Vector{Float64}},
        Const{Bool},
    )
    pollute_gc_pools()
    GC.gc(true)
    for _ in 1:25, cond in (true, false)
        v = [3.0]
        dv = [0.0]
        tape, _, dret = fwd_phi(Const(make_primal_gc_box_phi), Duplicated(v, dv), Const(cond))
        GC.gc(true)
        dret.a = 1.0
        rev_phi(Const(make_primal_gc_box_phi), Duplicated(v, dv), Const(cond), tape)
        @test dv ≈ [6.0]
    end

    # Batch reverse mode (width=2) with DuplicatedNoNeed return.
    fwd_batch, rev_batch = autodiff_thunk(
        mode,
        Const{typeof(make_primal_gc_box_phi)},
        BatchDuplicatedNoNeed{PrimalGCBox, 2},
        BatchDuplicated{Vector{Float64}, 2},
        Const{Bool},
    )
    pollute_gc_pools()
    GC.gc(true)
    for _ in 1:10
        v = [3.0]
        dv1 = [0.0]
        dv2 = [0.0]
        tape, _, dret = fwd_batch(
            Const(make_primal_gc_box_phi),
            BatchDuplicated(v, (dv1, dv2)),
            Const(true),
        )
        GC.gc(true)
        dret[1].a = 1.0
        dret[2].a = 2.0
        rev_batch(
            Const(make_primal_gc_box_phi),
            BatchDuplicated(v, (dv1, dv2)),
            Const(true),
            tape,
        )
        @test dv1 ≈ [6.0]
        @test dv2 ≈ [12.0]
    end

    # Core.SimpleVector: Julia < 1.12 lowers `Core.svec` to a runtime
    # `@jl_f_svec` call rather than an inline `julia.gc_alloc_obj`. On Julia
    # 1.13.4+/1.14, `julia.gc_alloc_zeroinit` zeroes data slots but leaves
    # `svec->length` at offset 0 uninitialized.
    @static if VERSION >= v"1.12"
        fwd_svec, rev_svec = autodiff_thunk(
            mode,
            Const{typeof(make_primal_gc_svec)},
            DuplicatedNoNeed,
            Duplicated{Vector{Float64}},
        )
        pollute_gc_pools()
        GC.gc(true)
        for _ in 1:50
            v = [3.0]
            dv = [0.0]
            tape, _, _ = fwd_svec(Const(make_primal_gc_svec), Duplicated(v, dv))
            GC.gc(true)
            rev_svec(Const(make_primal_gc_svec), Duplicated(v, dv), tape)
            @test dv == [0.0]
        end
    end
end
