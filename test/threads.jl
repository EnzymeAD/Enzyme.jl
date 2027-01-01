using Enzyme
using Test

function task_square!(x)
    return Task() do
        x[1] = x[1] * x[1]
        nothing
    end
end

@testset "Task creation $(Threads.nthreads())" begin
    # Make the task in forward mode and run it outside of `autodiff`.
    # The forward rule gives the same task as primal and shadow.
    x = [3.0]
    dx = [1.0]
    task = Enzyme.autodiff(Forward, task_square!, Duplicated, Duplicated(x, dx))[1]
    @test task isa Task
    schedule(task)
    wait(task)
    @test x ≈ [9.0]
    @test dx ≈ [6.0]

    # Batched forward mode: shadow is a tuple of the same task.
    xb = [3.0]
    dxb1 = [1.0]
    dxb2 = [2.0]
    dxb3 = [-0.5]
    dts, tb = Enzyme.autodiff(
        ForwardWithPrimal, task_square!, BatchDuplicated,
        BatchDuplicated(xb, (dxb1, dxb2, dxb3))
    )
    @test tb isa Task
    @test all(dt -> dt === tb, values(dts))
    schedule(tb)
    wait(tb)
    @test xb ≈ [9.0]
    @test dxb1 ≈ [6.0]
    @test dxb2 ≈ [12.0]
    @test dxb3 ≈ [-3.0]
end

@testset "Threads $(Threads.nthreads())" begin
    function tasktest(M, x)
        xr = Ref(x)
        task = Threads.@spawn begin
            @inbounds M[1] = xr[]
        end
        @inbounds M[2] = x
        wait(task)
        nothing
    end

    R = Float64[0.0, 0.0]
    dR = Float64[2.0, 3.0]

    # We define the local variable `autodiff` as a `Ref` wrapper only to be able to capture
    # and test the warning emitted by the `@generated` function `Enzyme.autodiff`.
    autodiff = Ref{Any}(Enzyme.autodiff)
    @test 5.0 ≈ @test_warn r"active variables passed by value to jl_new_task are not yet supported" autodiff[](Reverse, tasktest, Duplicated(R, dR), Active(2.0))[1][2]
    @test Float64[2.0, 2.0] ≈ R
    @test Float64[0.0, 0.0] ≈ dR

    Enzyme.autodiff(Forward, tasktest, Duplicated(R, dR), Duplicated(2.0, 1.0))
    @test Float64[1.0, 1.0] ≈ dR

    function tasktest2(M, x)
        task = Threads.@spawn begin
            return
        end
        Base.wait(task)
        nothing
    end
    # The empty return previously resulted in an illegal instruction error
    @test 0.0 ≈ @test_warn r"active variables passed by value to jl_new_task are not yet supported" autodiff[](Reverse, tasktest2, Duplicated(R, dR), Active(2.0))[1][2]
    @test () === Enzyme.autodiff(Forward, tasktest, Duplicated(R, dR), Duplicated(2.0, 1.0))
end

@testset "Advanced Threads $(Threads.nthreads())" begin
    function foo(y)
        Threads.@threads for i in 1:3
            y[i] *= 2
        end
        nothing
    end

    x = [1.0, 2.0, 3.0]
    dx = [1.0, 1.0, 1.0]
    Enzyme.autodiff(Reverse, foo, Duplicated(x, dx))
    @test 2.0 ≈ x[1]
    @test 4.0 ≈ x[2]
    @test 6.0 ≈ x[3]
    @test 2.0 ≈ dx[1]
    @test 2.0 ≈ dx[2]
    @test 2.0 ≈ dx[3]

    x = [1.0, 2.0, 3.0]
    dx = [1.0, 1.0, 1.0]
    Enzyme.autodiff(Forward, foo, Duplicated(x, dx))
    @test 2.0 ≈ x[1]
    @test 4.0 ≈ x[2]
    @test 6.0 ≈ x[3]
    @test 2.0 ≈ dx[1]
    @test 2.0 ≈ dx[2]
    @test 2.0 ≈ dx[3]
end

@testset "Advanced, Active-var Threads $(Threads.nthreads())" begin
    function f_multi(out, in)
        Threads.@threads for idx in 1:length(out)
            out[idx] = in
        end
        return nothing
    end

    out = [1.0, 2.0]
    dout = [1.0, 1.0]
    res = autodiff(Reverse, f_multi, Const, Duplicated(out, dout), Active(2.0))
    @test res[1][2] ≈ 2.0
end

@testset "Closure-less threads $(Threads.nthreads())" begin
    function bf(i, x)
        x[i] *= x[i]
        nothing
    end

    function psquare0(x)
        Enzyme.pmap(bf, 10, x)
    end

    xs = Float64[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    dxs = ones(10)

    Enzyme.autodiff(Reverse, psquare0, Duplicated(xs, dxs))
    @test Float64[2, 4, 6, 8, 10, 12, 14, 16, 18, 20] ≈ dxs

    function psquare1(x)
        Enzyme.@parallel x for i in 1:10
            @inbounds x[i] *= x[i]
        end
    end

    xs = Float64[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    dxs = ones(10)

    Enzyme.autodiff(Reverse, psquare1, Duplicated(xs, dxs))
    @test Float64[2, 4, 6, 8, 10, 12, 14, 16, 18, 20] ≈ dxs

    function psquare2(x, y)
        Enzyme.@parallel x y for i in 1:10
            @inbounds x[i] *= y[i]
        end
    end

    xs = Float64[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    dxs = ones(10)

    Enzyme.autodiff(Reverse, psquare2, Duplicated(xs, dxs), Duplicated(xs, dxs))
    @test Float64[2, 4, 6, 8, 10, 12, 14, 16, 18, 20] ≈ dxs
end

# TODO on 1.8 having `Inactive threads` after `UndefVar` in the main `runtest.jl` leads to a GC verification bug
@testset "Inactive threads" begin
    function thr_inactive(x, y)
        if x
            Threads.@threads for N in 1:5:20
                println("The number of this iteration is $N")
            end
        end
        y
    end
    @test 1.0 ≈ autodiff(Reverse, thr_inactive, Const(false), Active(2.14))[1][2]
    @test 1.0 ≈ autodiff(Forward, thr_inactive, Const(false), Duplicated(2.14, 1.0))[1]

    @test 1.0 ≈ autodiff(Reverse, thr_inactive, Const(true), Active(2.14))[1][2]
    @test 1.0 ≈ autodiff(Forward, thr_inactive, Const(true), Duplicated(2.14, 1.0))[1]
end

@testset "Batched Forward" begin
    function f2(du)
        Threads.@threads for i in eachindex(du)
            du[i] *= 2
        end
        return nothing
    end
    du = zeros(2)
    ty = ntuple(i -> (i + 1) * ones(2), Val(4))
    y_and_ty = BatchDuplicated(du, ty)
    autodiff(Forward, f2, Const, y_and_ty)
    @test ty[1] ≈ [4.0, 4.0]
    @test ty[2] ≈ [6.0, 6.0]
    @test ty[3] ≈ [8.0, 8.0]
    @test ty[4] ≈ [10.0, 10.0]
end

@testset "GEP non-inline type analysis" begin
    function spread_no_broadcast!(bufs, q, ::Val{N}) where {N}
        Threads.@threads for t in 1:N
            for i in t:N:length(q)
                @inbounds bufs[t][i, i + 1, i + 2] += q[i]
            end
        end
        return sum(sum, bufs)
    end

    q = [1.0, 2.0]
    dq = [0.0, 0.0]
    bufs = [zeros(4, 4, 4) for _ in 1:2]
    dbufs = [zeros(4, 4, 4) for _ in 1:2]

    autodiff(
        ReverseWithPrimal, spread_no_broadcast!, Active, Duplicated(bufs, dbufs),
        Duplicated(q, dq), Const(Val(2))
    )
    @test dq ≈ [1.0, 1.0]
end


@testset "Forward constant captured by threads closure" begin
    function thr_const_capture(x, a)
        y = zeros(length(x))
        Threads.@threads for i in eachindex(x)
            y[i] = a * x[i]
        end
        return sum(y)
    end
    thr_const_local(x) = thr_const_capture(x, 2.0)

    x = [1.0, 2.0, 3.0, 4.0]
    @test 8.0 ≈ autodiff(Forward, thr_const_local, Duplicated(copy(x), ones(4)))[1]
    @test 0.0 ≈ autodiff(Forward, thr_const_local, Duplicated(copy(x), zeros(4)))[1]
    @test 8.0 ≈ autodiff(Forward, thr_const_capture, Duplicated(copy(x), ones(4)), Const(2.0))[1]
    @test 10.0 ≈ autodiff(Forward, thr_const_capture, Duplicated(copy(x), zeros(4)), Duplicated(2.0, 1.0))[1]
    res = autodiff(Forward, thr_const_local, BatchDuplicated(copy(x), (ones(4), 2 .* ones(4))))[1]
    @test 8.0 ≈ res[1]
    @test 16.0 ≈ res[2]
end

@testset "Threads.@spawn with active-by-value closure capture (#3226)" begin
    function f_spawn_unused(x)
        y = (x, 2.0)
        t = Threads.@spawn y[1]^2
        wait(t)
        return y[1]
    end
    function f_spawn_active(x)
        r = Ref(0.0)
        y = (x, 2.0)
        t = Threads.@spawn begin
            r[] = y[1]^2 * y[2]
            nothing
        end
        wait(t)
        return r[]
    end
    @test only(only(autodiff(set_runtime_activity(Reverse), f_spawn_unused, Active, Active(2.0)))) ≈ 1.0
    @test only(only(autodiff(set_runtime_activity(Reverse), f_spawn_active, Active, Active(3.0)))) ≈ 12.0
end

@testset "Constant Task in reverse mode (enq_work / wait)" begin
    function f_const_schedule_wait(x::Float64, t::Task)
        schedule(t)
        wait(t)
        return x^2
    end
    t1 = Task(() -> nothing)
    @test autodiff(Reverse, f_const_schedule_wait, Active, Active(3.0), Const(t1))[1][1] ≈ 6.0

    function f_const_wait_only(x::Float64, t::Task)
        wait(t)
        return x^2
    end
    t2 = Threads.@spawn nothing
    wait(t2)
    @test autodiff(Reverse, f_const_wait_only, Active, Active(3.0), Const(t2))[1][1] ≈ 6.0
end

@testset "Threads.@spawn with post-task mutation of captured array" begin
    function f_spawn_mutate_after(p)
        local buf = copy(p)
        local acc = zeros(eltype(p), length(p))
        t = Threads.@spawn begin
            for i in eachindex(buf)
                acc[i] = buf[i]^2
            end
            nothing
        end
        wait(t)
        buf .= 0.0
        return sum(acc)
    end
    p = [1.0, 2.0, 3.0]
    @test Enzyme.gradient(Reverse, f_spawn_mutate_after, p)[1] ≈ [2.0, 4.0, 6.0]
end

@testset "Batched Threads.@spawn (#4190)" begin
    function f_spawn_wait(p)
        local buf = zeros(eltype(p), length(p))
        t = Threads.@spawn begin
            for i in eachindex(p)
                buf[i] = p[i]^2
            end
            nothing
        end
        wait(t)
        return sum(buf)
    end
    p0 = [1.0, 2.0, 3.0, 4.0]
    @test Enzyme.gradient(Forward, Const(f_spawn_wait), p0)[1] ≈ 2 .* p0
    @test Enzyme.gradient(set_runtime_activity(Forward), Const(f_spawn_wait), p0)[1] ≈ 2 .* p0

    # Active-by-value closure capture in batched forward mode
    function f_spawn_fwd_val(p)
        a, b, c, d = p[1], p[2], p[3], p[4]
        local acc = Ref(0.0)
        t = Threads.@spawn begin
            acc[] = a * b + c * d^2
            nothing
        end
        wait(t)
        return acc[]
    end
    pv = [2.0, 3.0, 4.0, 5.0]
    @test Enzyme.gradient(Forward, Const(f_spawn_fwd_val), pv)[1] ≈ [3.0, 2.0, 25.0, 40.0]
    @test Enzyme.gradient(set_runtime_activity(Forward), Const(f_spawn_fwd_val), pv)[1] ≈ [3.0, 2.0, 25.0, 40.0]

    # Constant mutable vector captured in closure under runtime activity
    function f_spawn_const_vec(v, c)
        t = Threads.@spawn begin
            for i in eachindex(c)
                c[i] += 1.0
            end
            nothing
        end
        wait(t)
        return sum(v) + sum(c)
    end
    v = [3.0, 4.0]
    dv1 = [1.0, 0.0]
    dv2 = [0.0, 1.0]
    c1 = [1.0, 2.0]
    dres = Enzyme.autodiff(
        set_runtime_activity(Forward), f_spawn_const_vec,
        BatchDuplicated(v, (dv1, dv2)), Const(c1)
    )[1]
    @test dres[1] ≈ 1.0
    @test dres[2] ≈ 1.0
    @test c1 ≈ [2.0, 3.0]

    c2 = [1.0, 2.0]
    dv_rev = zeros(2)
    Enzyme.autodiff(
        set_runtime_activity(Reverse), f_spawn_const_vec,
        Active, Duplicated(v, dv_rev), Const(c2)
    )
    @test dv_rev ≈ [1.0, 1.0]
    @test c2 ≈ [2.0, 3.0]

    # Batched reverse mode with Threads.@spawn
    function f_spawn_rev!(dst, p)
        t = Threads.@spawn begin
            for i in eachindex(p)
                dst[i] = p[i]^2
            end
            nothing
        end
        wait(t)
        return nothing
    end
    pr = [1.0, 2.0, 3.0]
    dp1 = zeros(3)
    dp2 = zeros(3)
    dst = zeros(3)
    ddst1 = [1.0, 0.0, 2.0]
    ddst2 = [0.0, 3.0, -1.0]
    Enzyme.autodiff(
        Reverse, f_spawn_rev!, Const,
        BatchDuplicated(dst, (ddst1, ddst2)), BatchDuplicated(pr, (dp1, dp2))
    )
    @test dst ≈ [1.0, 4.0, 9.0]
    @test dp1 ≈ [2.0, 0.0, 12.0]
    @test dp2 ≈ [0.0, 12.0, -6.0]

    # Batched reverse mode with mixed-activity closure (BatchMixedDuplicated)
    function f_spawn_mixed_batch!(dst, a::Float64, p)
        t = Threads.@spawn begin
            for i in eachindex(p)
                dst[i] = a * p[i]^2
            end
            nothing
        end
        wait(t)
        return nothing
    end
    pm = [1.0, 2.0, 3.0]
    dpm1 = zeros(3)
    dpm2 = zeros(3)
    dstm = zeros(3)
    ddstm1 = [1.0, 0.0, 2.0]
    ddstm2 = [0.0, 3.0, -1.0]
    res_m = Enzyme.autodiff(
        Reverse, f_spawn_mixed_batch!, Const,
        BatchDuplicated(dstm, (ddstm1, ddstm2)), Active(2.0), BatchDuplicated(pm, (dpm1, dpm2))
    )
    @test dstm ≈ [2.0, 8.0, 18.0]
    @test res_m[1][2][1] ≈ 19.0
    @test res_m[1][2][2] ≈ 3.0
    @test dpm1 ≈ [4.0, 0.0, 24.0]
    @test dpm2 ≈ [0.0, 24.0, -12.0]

    # Jacobian in batched forward and reverse modes
    function f_spawn_jac(p)
        local res = zeros(eltype(p), 2)
        t1 = Threads.@spawn begin
            res[1] = p[1]^2 + 3.0 * p[2]
            nothing
        end
        t2 = Threads.@spawn begin
            res[2] = p[1] * p[2]^2
            nothing
        end
        wait(t1)
        wait(t2)
        return res
    end
    @test Enzyme.jacobian(set_runtime_activity(Forward), f_spawn_jac, [2.0, 3.0])[1] ≈ [4.0 3.0; 9.0 12.0]
    @test Enzyme.jacobian(set_runtime_activity(Reverse), f_spawn_jac, [2.0, 3.0])[1] ≈ [4.0 3.0; 9.0 12.0]
end

@testset "Runtime Bool argument to threading_run in reverse mode" begin
    function f_runtime_flag!(out, x, c, flags::Vector{Bool})
        y = zero(x)
        for k in eachindex(flags)
            flag = flags[k]
            function body(tid)
                if tid == 1
                    for i in eachindex(x)
                        y[i] += c * x[i]^2
                    end
                end
                return nothing
            end
            Base.Threads.threading_run(body, flag)
        end
        out[1] = sum(y)
        return nothing
    end

    x = [1.0, 2.0, 3.0]
    flags = [true, false]
    for mode in (Reverse, set_runtime_activity(Reverse))
        dx = zero(x)
        autodiff(
            mode, Const(f_runtime_flag!), Const,
            Duplicated(zeros(1), [1.0]),
            Duplicated(copy(x), dx),
            Const(2.0),
            Const(flags),
        )
        @test dx ≈ 8.0 .* x

        dx2 = zero(x)
        res = autodiff(
            mode, Const(f_runtime_flag!), Const,
            Duplicated(zeros(1), [1.0]),
            Duplicated(copy(x), dx2),
            Active(2.0),
            Const(flags),
        )[1]
        @test dx2 ≈ 8.0 .* x
        @test res[3] ≈ 2 * sum(x .^ 2)
    end
end

@testset "Base.sync_end / @sync ($(Threads.nthreads()))" begin
    function f_sync(x)
        y = zeros(eltype(x), length(x))
        @sync begin
            for i in eachindex(x)
                Threads.@spawn begin
                    y[i] = x[i]^2
                    nothing
                end
            end
        end
        return sum(y)
    end

    x = [1.0, 2.0, 3.0, 4.0]
    @test Enzyme.gradient(Forward, f_sync, x)[1] ≈ 2 .* x
    @test Enzyme.gradient(Reverse, f_sync, x)[1] ≈ 2 .* x
    @test Enzyme.gradient(set_runtime_activity(Forward), f_sync, x)[1] ≈ 2 .* x
    @test Enzyme.gradient(set_runtime_activity(Reverse), f_sync, x)[1] ≈ 2 .* x

    dx_primal = zero(x)
    _, primal = autodiff(ReverseWithPrimal, f_sync, Active, Duplicated(copy(x), dx_primal))
    @test primal ≈ sum(abs2, x)
    @test dx_primal ≈ 2 .* x

    # Batched forward and reverse mode
    function f_sync!(dst, p)
        @sync begin
            for i in eachindex(p)
                Threads.@spawn begin
                    dst[i] = p[i]^2
                    nothing
                end
            end
        end
        return nothing
    end

    p = [1.0, 2.0, 3.0]
    dst = zeros(3)
    ddst1 = [1.0, 0.0, 2.0]
    ddst2 = [0.0, 3.0, -1.0]
    dp1 = zeros(3)
    dp2 = zeros(3)
    autodiff(
        Reverse, f_sync!, Const,
        BatchDuplicated(dst, (ddst1, ddst2)),
        BatchDuplicated(p, (dp1, dp2)),
    )
    @test dst ≈ [1.0, 4.0, 9.0]
    @test dp1 ≈ [2.0, 0.0, 12.0]
    @test dp2 ≈ [0.0, 12.0, -6.0]

    dstf = zeros(3)
    ddstf1 = zeros(3)
    ddstf2 = zeros(3)
    autodiff(
        Forward, f_sync!, Const,
        BatchDuplicated(dstf, (ddstf1, ddstf2)),
        BatchDuplicated(p, ([1.0, 0.0, 2.0], [0.0, 3.0, -1.0])),
    )
    @test dstf ≈ [1.0, 4.0, 9.0]
    @test ddstf1 ≈ [2.0, 0.0, 12.0]
    @test ddstf2 ≈ [0.0, 12.0, -6.0]

    # Jacobians (batched forward and reverse with and without runtime activity)
    function f_sync_vec(p)
        out = zeros(eltype(p), 2)
        @sync begin
            Threads.@spawn begin
                out[1] = p[1]^2 + 3.0 * p[2]
                nothing
            end
            Threads.@spawn begin
                out[2] = p[1] * p[2]^2
                nothing
            end
        end
        return out
    end
    @test Enzyme.jacobian(Forward, f_sync_vec, [2.0, 3.0])[1] ≈ [4.0 3.0; 9.0 12.0]
    @test Enzyme.jacobian(Reverse, f_sync_vec, [2.0, 3.0])[1] ≈ [4.0 3.0; 9.0 12.0]
    @test Enzyme.jacobian(set_runtime_activity(Forward), f_sync_vec, [2.0, 3.0])[1] ≈ [4.0 3.0; 9.0 12.0]
    @test Enzyme.jacobian(set_runtime_activity(Reverse), f_sync_vec, [2.0, 3.0])[1] ≈ [4.0 3.0; 9.0 12.0]

    # Mixed active and constant tasks in the same @sync
    function f_sync_mixed(x, logvec)
        y = zeros(eltype(x), length(x))
        @sync begin
            Threads.@spawn begin
                logvec[1] += 1
                nothing
            end
            for i in eachindex(x)
                Threads.@spawn begin
                    y[i] = x[i]^3
                    nothing
                end
            end
        end
        return sum(y)
    end
    for mode in (Reverse, set_runtime_activity(Reverse))
        logvec = [0]
        dx = zeros(3)
        autodiff(mode, f_sync_mixed, Active, Duplicated([1.0, 2.0, 3.0], dx), Const(logvec))
        @test dx ≈ [3.0, 12.0, 27.0]
        @test logvec == [1]
    end

    # All-constant @sync (Const channel)
    function f_sync_const(x, logvec)
        @sync begin
            Threads.@spawn begin
                logvec[1] += 1
                nothing
            end
        end
        return sum(abs2, x)
    end
    for mode in (Forward, Reverse)
        logvec = [0]
        if mode === Forward
            @test autodiff(Forward, f_sync_const, Duplicated([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]), Const(logvec))[1] ≈ 12.0
        else
            dx = zeros(3)
            autodiff(Reverse, f_sync_const, Active, Duplicated([1.0, 2.0, 3.0], dx), Const(logvec))
            @test dx ≈ [2.0, 4.0, 6.0]
        end
        @test logvec == [1]
    end

    # @sync with @async (sticky tasks)
    function f_sync_async(x)
        y = zeros(eltype(x), length(x))
        @sync begin
            for i in eachindex(x)
                @async begin
                    y[i] = x[i]^2
                    nothing
                end
            end
        end
        return sum(y)
    end
    @test Enzyme.gradient(Forward, f_sync_async, x)[1] ≈ 2 .* x
    @test Enzyme.gradient(Reverse, f_sync_async, x)[1] ≈ 2 .* x

    # Nested @sync inside Threads.@spawn
    function f_nested_sync(x)
        y = zeros(eltype(x), length(x))
        @sync begin
            Threads.@spawn begin
                @sync begin
                    for i in eachindex(x)
                        Threads.@spawn begin
                            y[i] = x[i]^2
                            nothing
                        end
                    end
                end
                nothing
            end
        end
        return sum(y)
    end
    @test Enzyme.gradient(Forward, f_nested_sync, x)[1] ≈ 2 .* x
    @test Enzyme.gradient(Reverse, f_nested_sync, x)[1] ≈ 2 .* x

    # Dead-branch @sync
    function f_dead_sync(x, do_sync::Bool)
        y = zeros(eltype(x), length(x))
        if do_sync
            @sync begin
                for i in eachindex(x)
                    Threads.@spawn begin
                        y[i] = x[i]^2
                        nothing
                    end
                end
            end
        else
            for i in eachindex(x)
                y[i] = x[i]^2
            end
        end
        return sum(y)
    end
    for flag in (false, true)
        dx = zero(x)
        autodiff(Reverse, f_dead_sync, Active, Duplicated(copy(x), dx), Const(flag))
        @test dx ≈ 2 .* x
    end

    # Exception propagation inside @sync
    function f_sync_throw(x)
        @sync begin
            Threads.@spawn begin
                if x[1] < 0
                    error("boom")
                end
                nothing
            end
        end
        return sum(abs2, x)
    end
    @test_throws CompositeException Enzyme.gradient(Forward, f_sync_throw, [-1.0, 2.0])
    @test_throws CompositeException Enzyme.gradient(Reverse, f_sync_throw, [-1.0, 2.0])

    # Runtime-inactive channel (dc === c) and non-Task waitables
    function f_sync_chan(c, x)
        Base.sync_end(c)
        return x^2
    end
    for mode in (set_runtime_activity(Forward), set_runtime_activity(Reverse))
        c_rt = Channel(Inf)
        put!(c_rt, Threads.@spawn nothing)
        if mode isa ForwardMode
            @test autodiff(mode, f_sync_chan, Duplicated(c_rt, c_rt), Duplicated(3.0, 1.0))[1] ≈ 6.0
        else
            @test autodiff(mode, f_sync_chan, Active, Duplicated(c_rt, c_rt), Active(3.0))[1][2] ≈ 6.0
        end
        @test !isopen(c_rt)
    end

    c_ev = Channel(Inf)
    dc_ev = Channel(Inf)
    ev = Base.Event()
    notify(ev)
    put!(c_ev, ev)
    put!(dc_ev, ev)
    @test autodiff(Reverse, f_sync_chan, Active, Duplicated(c_ev, dc_ev), Active(3.0))[1][2] ≈ 6.0
    @test !isopen(c_ev)
end

@testset "Threads.@threads loop body of unknown type ($(Threads.nthreads()))" begin
    # The loop body is a closure. `x` is assigned after it is captured, so it is boxed, and
    # the type of `eachindex(x)`, which the body captures too, is not inferred. The body is
    # then made at runtime, and its type is not known where `threading_run` is called.
    # Since JuliaLang/julia#63184 that call is a direct one, which has a rule of its own.
    # On earlier versions of Julia it is a dynamic dispatch like any other.
    function boxed_threads_sum(x, a, flag::Bool)
        y = zeros(length(x))
        Threads.@threads for i in eachindex(x)
            y[i] = a * x[i]^2
        end
        if flag
            x = copy(x)
        end
        return sum(y)
    end

    function boxed_static_threads_sum(x, flag::Bool)
        y = zeros(length(x))
        Threads.@threads :static for i in eachindex(x)
            y[i] = x[i]^3
        end
        if flag
            x = copy(x)
        end
        return sum(y)
    end

    function boxed_threads!(y, x, flag::Bool)
        Threads.@threads for i in eachindex(x)
            y[i] = x[i]^2
        end
        if flag
            x = copy(x)
        end
        return nothing
    end

    # One of two loop bodies. Their types are known, but not which of them is run.
    function square_or_double!(y, x, square::Bool, static::Bool)
        body::Any = if square
            tid -> begin
                if tid == 1
                    for i in eachindex(x)
                        y[i] = x[i]^2
                    end
                end
                return nothing
            end
        else
            tid -> begin
                if tid == 1
                    for i in eachindex(x)
                        y[i] = 2 * x[i]
                    end
                end
                return nothing
            end
        end
        Base.Threads.threading_run(body, static)
        return nothing
    end

    x = [1.0, 2.0, 3.0, 4.0]
    for rta in (false, true)
        # The body has an active scalar and a duplicated array.
        dx = zero(x)
        res = autodiff(set_runtime_activity(Reverse, rta), boxed_threads_sum, Active, Duplicated(copy(x), dx), Active(3.0), Const(false))[1]
        @test dx ≈ 6 .* x
        @test res[2] ≈ sum(abs2, x)

        dx = zero(x)
        _, val = autodiff(set_runtime_activity(ReverseWithPrimal, rta), boxed_threads_sum, Active, Duplicated(copy(x), dx), Const(3.0), Const(false))
        @test val ≈ 3 * sum(abs2, x)
        @test dx ≈ 6 .* x

        res = autodiff(set_runtime_activity(Forward, rta), boxed_threads_sum, Duplicated, Duplicated(copy(x), ones(4)), Duplicated(3.0, 1.0), Const(false))[1]
        @test res ≈ sum(6 .* x) + sum(abs2, x)

        d1 = [1.0, 0.0, 0.0, 0.0]
        d2 = [0.0, 1.0, 2.0, 3.0]
        res = autodiff(set_runtime_activity(Forward, rta), boxed_threads_sum, BatchDuplicated, BatchDuplicated(copy(x), (d1, d2)), Const(3.0), Const(false))[1]
        @test res[1] ≈ 6 * x[1]
        @test res[2] ≈ sum(6 .* x .* d2)

        dx = zero(x)
        autodiff(set_runtime_activity(Reverse, rta), boxed_static_threads_sum, Active, Duplicated(copy(x), dx), Const(false))
        @test dx ≈ 3 .* x .^ 2
        res = autodiff(set_runtime_activity(Forward, rta), boxed_static_threads_sum, Duplicated, Duplicated(copy(x), ones(4)), Const(false))[1]
        @test res ≈ sum(3 .* x .^ 2)

        # Batched reverse mode, where the schedule is only known at runtime too.
        for square in (false, true), static in (false, true)
            y = zeros(4)
            dy1, dy2 = [1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]
            dx1, dx2 = zeros(4), zeros(4)
            autodiff(
                set_runtime_activity(Reverse, rta), square_or_double!, Const,
                BatchDuplicated(y, (dy1, dy2)), BatchDuplicated(copy(x), (dx1, dx2)), Const(square), Const(static),
            )
            dydx = square ? 2 .* x : fill(2.0, 4)
            @test y ≈ (square ? x .^ 2 : 2 .* x)
            @test dx1 ≈ dydx .* [1.0, 2.0, 3.0, 4.0]
            @test dx2 ≈ dydx .* [4.0, 3.0, 2.0, 1.0]
        end
    end

    # Batched reverse mode over the loop itself fails in the rule of `jl_new_structv`, which
    # makes the body.
    @test_broken begin
        dx1, dx2 = zeros(4), zeros(4)
        autodiff(
            Reverse, boxed_threads!, Const,
            BatchDuplicated(zeros(4), ([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])), BatchDuplicated(copy(x), (dx1, dx2)), Const(false),
        )
        dx1 ≈ 2 .* x .* [1.0, 2.0, 3.0, 4.0] && dx2 ≈ 2 .* x .* [4.0, 3.0, 2.0, 1.0]
    end

    # Split reverse mode
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(boxed_threads_sum)}, Active{Float64}, Duplicated{Vector{Float64}}, Const{Float64}, Const{Bool})
    dx = zero(x)
    args = (Const(boxed_threads_sum), Duplicated(copy(x), dx), Const(3.0), Const(false))
    tape, primal, _ = fwd(args...)
    @test primal ≈ 3 * sum(abs2, x)
    rev(args..., 1.0, tape)
    @test dx ≈ 6 .* x

    # With runtime activity, an argument that is its own shadow is constant.
    x_same = copy(x)
    @test autodiff(set_runtime_activity(Forward), boxed_threads_sum, Duplicated, Duplicated(x_same, x_same), Const(3.0), Const(false))[1] == 0.0
    @test autodiff(set_runtime_activity(Reverse), boxed_threads_sum, Active, Duplicated(x_same, x_same), Const(3.0), Const(false))[1] == (nothing, nothing, nothing)
    @test x_same == x
    @test autodiff(set_runtime_activity(Forward), boxed_threads_sum, Const, Const(copy(x)), Const(3.0), Const(false)) === ()
    @test autodiff(set_runtime_activity(Reverse), boxed_threads_sum, Const, Const(copy(x)), Const(3.0), Const(false)) === ((nothing, nothing, nothing),)

    # Only a body of unknown type is dispatched on, and only where `threading_run` does not
    # specialize on it.
    function typed_threads!(y, x)
        Threads.@threads for i in eachindex(x)
            y[i] = x[i]^2
        end
        return nothing
    end
    function dispatches_on_body(f, TT, mode)
        ir = sprint() do io
            Enzyme.Compiler.enzyme_code_llvm(io, f, Const, TT; mode, dump_module = true)
        end
        return occursin("typed_threading_run", ir)
    end
    unspecialized = only(methods(Base.Threads.threading_run)).nospecialize != 0
    TT = Tuple{Duplicated{Vector{Float64}}, Duplicated{Vector{Float64}}}
    for mode in (Enzyme.API.DEM_ForwardMode, Enzyme.API.DEM_ReverseModeCombined)
        @test !dispatches_on_body(typed_threads!, TT, mode)
        @test dispatches_on_body(boxed_threads!, Tuple{TT.parameters..., Const{Bool}}, mode) == unspecialized
    end
end

@testset "Concurrent GC across readonly/math safepoint callees (#4348, #4054)" begin
    @noinline function gc_sp_check_valid(v::Vector{Float64}, k::Int)
        s = true
        GC.@preserve v begin
            p = pointer(v)
            for i in 1:8
                s &= isfinite(unsafe_load(p, i + (k & 7)))
            end
        end
        return s
    end

    @noinline function gc_sp_make_and_check(x::Vector{Float64})
        v = similar(x)
        @inbounds for i in eachindex(x)
            v[i] = x[i] * 2.0 + 1.0
        end
        ok = true
        for k in 1:100_000
            ok &= gc_sp_check_valid(v, k)
        end
        return v, ok
    end

    sink = Ref{Any}(nothing)
    @noinline function gc_sp_clobber_pool(r)
        for _ in 1:256
            r[] = Ref((0xdeadbeef00000001, 0xdeadbeef00000002, 0xdeadbeef00000003))
        end
        return nothing
    end

    function gc_sp_outer(x::Vector{Float64}, r)
        v, ok = gc_sp_make_and_check(x)
        gc_sp_clobber_pool(r)
        return ok ? sum(v) : 0.0
    end

    @noinline function gc_sp_math_loc(x::Vector{Float64}, k::Int, c::Float64)
        k == 1 && return 0.0
        work = Vector{Float64}(undef, k - 1)
        m = 0.0
        @inbounds for i in 1:k
            m = 0.0
            stick = 1.0
            for j in 1:(i - 1)
                z = tanh(x[7 + j])
                m += stick * z * work[j]
                stick *= sqrt(1.0 - z * z)
            end
            if i < k
                work[i] = (x[i] - c * m) / stick^c
            end
        end
        return m
    end

    function gc_sp_math_obj(x::Vector{Float64})
        s = 0.0
        for p in 1:40
            m = gc_sp_math_loc(x, mod1(p, 7), 0.3 + 0.01 * p)
            s += m * m
        end
        return s
    end

    x = fill(1.5, 50_000)
    dx = zeros(50_000)
    expected = 4.0 * length(x)
    _, val = autodiff(ReverseWithPrimal, gc_sp_outer, Active, Duplicated(x, dx), Const(sink))
    @test val == expected
    @test dx[1] == 2.0

    xm = [0.1 * sin(i) for i in 1:14]
    ref_m = Enzyme.gradient(Reverse, gc_sp_math_obj, xm)[1]

    if Threads.nthreads() >= 2
        running = Threads.Atomic{Bool}(true)
        collector = Threads.@spawn begin
            while running[]
                sleep(0.001)
                GC.gc(true)
            end
        end
        try
            for _ in 1:30
                fill!(dx, 0.0)
                _, v2 = autodiff(ReverseWithPrimal, gc_sp_outer, Active, Duplicated(x, dx), Const(sink))
                @test v2 == expected && dx[1] == 2.0
            end
            for _ in 1:1000
                @test isequal(Enzyme.gradient(Reverse, gc_sp_math_obj, xm)[1], ref_m)
            end
        finally
            running[] = false
            wait(collector)
        end
    end
end

@noinline function _threads_noinline_sq!(y, x)
    Threads.@threads for i in eachindex(x)
        @inbounds y[i] = x[i]^2
    end
    return nothing
end

@testset "Batched reverse @noinline @threads helper $(Threads.nthreads())" begin
    function call_noinline_threads(x)
        y = similar(x)
        _threads_noinline_sq!(y, x)
        return sum(y)
    end
    x = collect(range(0.1, 1.0, length = 32))
    dx1, dx2 = zero(x), zero(x)
    Enzyme.autodiff(Reverse, call_noinline_threads, Active, BatchDuplicated(x, (dx1, dx2)))
    @test dx1 ≈ 2.0 .* x
    @test dx2 ≈ 2.0 .* x
end

@testset "Multiple @threads loops in one function $(Threads.nthreads())" begin
    function threads_two_inplace(x)
        y = copy(x)
        Threads.@threads for i in eachindex(y)
            @inbounds y[i] = sin(y[i])
        end
        Threads.@threads for i in eachindex(y)
            @inbounds y[i] = y[i]^2
        end
        return sum(y)
    end
    x = collect(range(0.1, 1.0, length = 32))
    dx = zero(x)
    Enzyme.autodiff(Reverse, threads_two_inplace, Active, Duplicated(x, dx))
    @test dx ≈ 2.0 .* sin.(x) .* cos.(x)
end

# Shared @noinline helper called with mixed modifiedBetween (first mutated after, second read-only)
function _threads_mixed_mod(x)
    buf = copy(x)
    y1 = similar(x)
    y2 = similar(x)
    _threads_noinline_sq!(y1, buf)
    buf .= 3.0 .* x
    _threads_noinline_sq!(y2, buf)
    return sum(y1) + sum(y2)
end

@testset "Threads modifiedBetween $(Threads.nthreads())" begin
    # Read-only captured input not modified after @threads should not allocate an O(n) tape
    function threads_readonly_reduce(x)
        n = length(x)
        nt = Threads.nthreads()
        partial = zeros(eltype(x), nt)
        chunk = cld(n, nt)
        Threads.@threads for t in 1:nt
            lo = (t - 1) * chunk + 1
            hi = min(t * chunk, n)
            s = zero(eltype(x))
            for i in lo:hi
                @inbounds s += sin(x[i])
            end
            @inbounds partial[t] = s
        end
        return sum(partial)
    end

    # Captured array mutated after @threads must still be cached
    function threads_post_mutate(x)
        buf = copy(x)
        y = similar(x)
        Threads.@threads for i in eachindex(buf)
            @inbounds y[i] = buf[i]^2
        end
        buf .= 0.0
        return sum(y)
    end

    # Direct scalar mutation of captured array / Ref after @threads without a trailing call
    function threads_post_mutate_scalar(x)
        buf = copy(x)
        y = similar(x)
        Threads.@threads for i in eachindex(buf)
            @inbounds y[i] = buf[i]^2
        end
        @inbounds buf[1] = 0.0
        s = zero(eltype(y))
        for i in eachindex(y)
            @inbounds s += y[i]
        end
        return s
    end

    function threads_post_mutate_ref(x)
        r = Ref(x[1])
        y = similar(x)
        Threads.@threads for i in eachindex(x)
            @inbounds y[i] = r[] * x[i]
        end
        r[] = 0.0
        s = zero(eltype(y))
        for i in eachindex(y)
            @inbounds s += y[i]
        end
        return s
    end

    function threads_in_loop(x, n)
        y = copy(x)
        for _ in 1:n
            Threads.@threads for i in eachindex(y)
                @inbounds y[i] = y[i] * y[i] + 0.5
            end
        end
        return sum(y)
    end

    x = collect(range(0.1, 1.0, length = 1024))
    dx = zero(x)

    call_readonly!(dx, x) = (Enzyme.autodiff(Reverse, threads_readonly_reduce, Active, Duplicated(x, dx)); nothing)
    call_readonly!(dx, x)
    @test dx ≈ cos.(x)
    # Tape allocation must stay O(1) w.r.t. length(x) (no per-element tape)
    x_big = collect(range(0.1, 1.0, length = 65536))
    dx_big = zero(x_big)
    call_readonly!(dx_big, x_big)
    @test dx_big ≈ cos.(x_big)
    fill!(dx_big, 0.0)
    @test (@allocated call_readonly!(dx_big, x_big)) < sizeof(x_big) ÷ 4

    fill!(dx, 0.0)
    Enzyme.autodiff(Reverse, threads_post_mutate, Active, Duplicated(x, dx))
    @test dx ≈ 2.0 .* x

    fill!(dx, 0.0)
    Enzyme.autodiff(Reverse, threads_post_mutate_scalar, Active, Duplicated(x, dx))
    @test dx ≈ 2.0 .* x

    fill!(dx, 0.0)
    Enzyme.autodiff(Reverse, threads_post_mutate_ref, Active, Duplicated(x, dx))
    expected_ref = fill(x[1], length(x))
    expected_ref[1] += sum(x)
    @test dx ≈ expected_ref

    fill!(dx, 0.0)
    Enzyme.autodiff(Reverse, threads_in_loop, Active, Duplicated(x, dx), Const(3))
    y1 = x .^ 2 .+ 0.5
    y2 = y1 .^ 2 .+ 0.5
    @test dx ≈ 8.0 .* x .* y1 .* y2

    fill!(dx, 0.0)
    Enzyme.autodiff(Reverse, _threads_mixed_mod, Active, Duplicated(x, dx))
    @test dx ≈ 20.0 .* x

    dx1, dx2 = zero(x), zero(x)
    Enzyme.autodiff(Reverse, _threads_mixed_mod, Active, BatchDuplicated(x, (dx1, dx2)))
    @test dx1 ≈ 20.0 .* x
    @test dx2 ≈ 20.0 .* x
end

# Julia compiles the code of this module without optimization, as it compiles all code while
# it generates an image. Its GC lowering then gets the code of an `InlineABI` thunk as Enzyme
# wrote it.
module UnoptimizedThreads
    using Enzyme
    Base.Experimental.@optlevel 0

    function squares(x::Vector{Float64})
        y = zero(x)
        Threads.@threads for i in eachindex(x)
            # The collection runs while the rule of `Threads.@threads` waits for the loop.
            GC.gc()
            y[i] = x[i] * x[i]
        end
        return sum(y)
    end

    function reverse(x::Vector{Float64})
        dx = zero(x)
        Enzyme.autodiff(set_abi(Reverse, InlineABI), squares, Active, Duplicated(x, dx))
        return dx
    end

    forward(x::Vector{Float64}, dx::Vector{Float64}) =
        Enzyme.autodiff(set_abi(Forward, InlineABI), squares, Duplicated, Duplicated(x, dx))[1]
end

@testset "Threads.@threads in unoptimized InlineABI code ($(Threads.nthreads()))" begin
    @test UnoptimizedThreads.reverse([1.0, 2.0, 3.0]) ≈ [2.0, 4.0, 6.0]
    @test UnoptimizedThreads.forward([1.0, 2.0, 3.0], [1.0, 0.0, 1.0]) ≈ 8.0
end

struct DeepcopyBuffer{T}
    storage::Vector{T}
end

struct DeepcopyProblem{T}
    state::DeepcopyBuffer{T}
    aliases::Tuple{Vector{T}}
end
DeepcopyProblem(x::Vector) = DeepcopyProblem(DeepcopyBuffer(x), (x,))

struct DeepcopyMixWrap
    v::Vector{Float32}
    a::Float64
end

mutable struct DeepcopyMutWrap
    v::Vector{Float32}
    a::Float64
end

mutable struct DeepcopyMutMixWrap
    w::DeepcopyMixWrap
    b::Float64
end

_dc_total(x::AbstractArray) = sum(x)
_dc_total(x::Vector{Float16}) = sum(Float32, x)
_dc_total(x::Vector{ComplexF64}) = real(sum(x)) + 2.0 * imag(sum(x))
_dc_total(x::Vector{Tuple{Float64, Int, Tuple{Float32, ComplexF64}}}) =
    sum(t -> t[1] + 2.0 * Float64(t[3][1]) + 3.0 * real(t[3][2]) + 4.0 * imag(t[3][2]), x)
function _dc_total(x::AbstractVector{DeepcopyMixWrap})
    s = 0.0
    for j in eachindex(x)
        if isassigned(x, j)
            el = x[j]
            s += Float64(sum(el.v)) + el.a
        end
    end
    return s
end
_dc_total(x::DeepcopyProblem) = sum(x.state.storage) + sum(only(x.aliases))
_dc_total(x::Base.RefValue) = x[]
_dc_total(x::DeepcopyMutWrap) = Float64(sum(x.v)) + x.a
_dc_total(x::DeepcopyMutMixWrap) = Float64(sum(x.w.v)) + x.w.a + 2.0 * x.b

function _threaded_deepcopy_total(x, ::Type{T}) where {T}
    y = zeros(T, 2)
    Threads.@threads for i in eachindex(y)
        y[i] = i * _dc_total(deepcopy(x))
    end
    return sum(y)
end

function _threaded_deepcopy_repeat(x, n)
    y = zeros(Float64, 8)
    Threads.@threads for i in eachindex(y)
        s = 0.0
        for _ in 1:n
            s += _dc_total(deepcopy(x))
        end
        y[i] = s
    end
    return sum(y)
end

function _spawned_deepcopy_total(x)
    y = zeros(Float32, 2)
    t1 = Threads.@spawn begin
        y[1] = 1.0f0 * sum(deepcopy(x))
        nothing
    end
    t2 = Threads.@spawn begin
        y[2] = 2.0f0 * sum(deepcopy(x))
        nothing
    end
    wait(t1)
    wait(t2)
    return sum(y)
end

_single_deepcopy_weighted(x, w) = w * sum(deepcopy(x))

@testset "Reverse of concurrent deepcopy ($(Threads.nthreads()) threads)" begin
    mode = Enzyme.set_runtime_activity(ReverseWithPrimal)
    for T in (Float32, Float64), wrap in (identity, DeepcopyProblem)
        @testset "$T $wrap" begin
            x = ones(T, 2^15)
            dx = zero(x)
            input = wrap(x)
            shadow = wrap(dx)
            weight = wrap === identity ? T(3) : T(6)
            for _ in 1:8
                fill!(dx, zero(T))
                _, primal = autodiff(
                    mode, _threaded_deepcopy_total, Active, Duplicated(input, shadow), Const(T)
                )
                @test primal === weight * length(x)
                @test all(==(one(T)), x)
                @test all(==(weight), dx)
            end
            if shadow isa DeepcopyProblem
                @test shadow.state.storage === dx
                @test only(shadow.aliases) === dx
            end
        end
    end

    @testset "Matrix, empty, and BatchDuplicated" begin
        xm = ones(Float32, 128, 128)
        dxm = zero(xm)
        for _ in 1:6
            fill!(dxm, 0.0f0)
            _, primal = autodiff(mode, _threaded_deepcopy_total, Active, Duplicated(xm, dxm), Const(Float32))
            @test primal === 3.0f0 * length(xm)
            @test all(==(3.0f0), dxm)
        end

        xe = Float64[]
        dxe = Float64[]
        _, primal_e = autodiff(mode, _threaded_deepcopy_total, Active, Duplicated(xe, dxe), Const(Float64))
        @test primal_e === 0.0

        x = ones(Float32, 2^14)
        dx1, dx2 = zero(x), zero(x)
        for _ in 1:6
            fill!(dx1, 0.0f0)
            fill!(dx2, 0.0f0)
            _, primal = autodiff(
                mode, _threaded_deepcopy_total, Active, BatchDuplicated(x, (dx1, dx2)), Const(Float32)
            )
            @test primal === 3.0f0 * length(x)
            @test all(==(3.0f0), dx1)
            @test all(==(3.0f0), dx2)
        end
    end

    @testset "ComplexF64, nested Tuple, and Float16 arrays" begin
        xc = fill(1.0 + 2.0im, 2^14)
        dxc = zero(xc)
        for _ in 1:6
            fill!(dxc, 0.0 + 0.0im)
            autodiff(mode, _threaded_deepcopy_total, Active, Duplicated(xc, dxc), Const(Float64))
            @test all(==(3.0 + 6.0im), dxc)
        end

        xt = fill((1.0, 7, (1.0f0, 1.0 + 1.0im)), 2^13)
        for _ in 1:6
            dxt = Enzyme.make_zero(xt)
            autodiff(mode, _threaded_deepcopy_total, Active, Duplicated(xt, dxt), Const(Float64))
            @test all(==((3.0, 7, (6.0f0, 9.0 + 12.0im))), dxt)
        end

        x16 = fill(Float16(1.0), 2^11)
        dx16 = zero(x16)
        for _ in 1:6
            fill!(dx16, Float16(0.0))
            autodiff(mode, _threaded_deepcopy_total, Active, Duplicated(x16, dx16), Const(Float32))
            @test all(==(Float16(3.0)), dx16)
        end
    end

    @testset "Mutable structs, Ref, and inline mixed structs" begin
        for _ in 1:4
            r = Ref(1.0)
            dr = Ref(0.0)
            autodiff(mode, _threaded_deepcopy_repeat, Active, Duplicated(r, dr), Const(250))
            @test dr[] == 2000.0

            mm = DeepcopyMutMixWrap(DeepcopyMixWrap(ones(Float32, 8), 1.0), 1.0)
            dmm = Enzyme.make_zero(mm)
            autodiff(mode, _threaded_deepcopy_repeat, Active, Duplicated(mm, dmm), Const(100))
            @test all(==(800.0f0), dmm.w.v)
            @test dmm.w.a == 800.0
            @test dmm.b == 1600.0
        end

        for _ in 1:6
            w = DeepcopyMutWrap(ones(Float32, 2^14), 1.0)
            dw = DeepcopyMutWrap(zeros(Float32, 2^14), 0.0)
            vref = dw.v
            autodiff(mode, _threaded_deepcopy_total, Active, Duplicated(w, dw), Const(Float64))
            @test dw.v === vref
            @test all(==(3.0f0), dw.v)
            @test dw.a == 3.0

            arr = Vector{DeepcopyMixWrap}(undef, 513)
            for j in 1:512
                arr[j] = DeepcopyMixWrap(ones(Float32, 8), 1.0)
            end
            # Leave final slot #undef to exercise unassigned inline mixed elements
            darr = Enzyme.make_zero(arr)
            autodiff(mode, _threaded_deepcopy_total, Active, Duplicated(arr, darr), Const(Float64))
            @test !isassigned(darr, 513)
            @test all(j -> all(==(3.0f0), darr[j].v) && darr[j].a == 3.0, 1:512)
        end
    end

    @testset "Threads.@spawn and concurrent autodiff" begin
        x = ones(Float32, 2^15)
        dx = zero(x)
        for _ in 1:8
            fill!(dx, 0.0f0)
            _, primal = autodiff(mode, _spawned_deepcopy_total, Active, Duplicated(x, dx))
            @test primal === 3.0f0 * length(x)
            @test all(==(3.0f0), dx)
        end

        # Warm up so threads execute concurrently rather than serializing on compilation
        fill!(dx, 0.0f0)
        autodiff(mode, Const(_single_deepcopy_weighted), Active, Duplicated(x, dx), Const(1.0f0))
        for _ in 1:8
            fill!(dx, 0.0f0)
            Threads.@threads for i in 1:2
                autodiff(mode, Const(_single_deepcopy_weighted), Active, Duplicated(x, dx), Const(Float32(i)))
            end
            @test all(==(3.0f0), dx)
        end
    end

    @static if VERSION >= v"1.11-"
        @testset "Memory" begin
            m = Memory{Float64}(undef, 2^14)
            fill!(m, 1.0)
            dm = Memory{Float64}(undef, 2^14)
            for _ in 1:6
                fill!(dm, 0.0)
                autodiff(mode, _threaded_deepcopy_total, Active, Duplicated(m, dm), Const(Float64))
                @test all(==(3.0), dm)
            end

            mmix = Memory{DeepcopyMixWrap}(undef, 33)
            for j in 1:32
                mmix[j] = DeepcopyMixWrap(ones(Float32, 8), 1.0)
            end
            dmmix = Enzyme.make_zero(mmix)
            autodiff(mode, _threaded_deepcopy_total, Active, Duplicated(mmix, dmmix), Const(Float64))
            @test !isassigned(dmmix, 33)
            @test all(j -> all(==(3.0f0), dmmix[j].v) && dmmix[j].a == 3.0, 1:32)
        end
    end

    @testset "Runtime-inactive shadow untouched" begin
        x = fill(2.0f0, 1024)
        autodiff(mode, _threaded_deepcopy_total, Active, Duplicated(x, x), Const(Float32))
        @test all(==(2.0f0), x)
    end
end
