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

@testset "Batched Reverse through Threads.@threads :static (#4192)" begin
    @noinline function run_static!(y, x, c)
        Threads.@threads :static for i in eachindex(x)
            y[i] = c * x[i]^2 + sin(x[i])
        end
        return nothing
    end
    function g_static!(out, x, c)
        y = similar(x)
        run_static!(y, x, c)
        out[1] = sum(y)
        return nothing
    end
    function g_static_loop!(out, x, c)
        y = similar(x)
        s = 0.0
        for _ in 1:3
            Threads.@threads :static for i in eachindex(x)
                y[i] = c * x[i]^2 + sin(x[i])
            end
            s += sum(y)
        end
        out[1] = s
        return nothing
    end
    @noinline function run_static_nofloat!(y, x)
        Threads.@threads :static for i in eachindex(x)
            y[i] = x[i]^2 + sin(x[i])
        end
        return nothing
    end
    function g_static_nofloat!(out, x)
        y = similar(x)
        run_static_nofloat!(y, x)
        out[1] = sum(y)
        return nothing
    end
    @noinline function run_reused_closure!(y, x, c)
        function body(tid)
            if tid == 1
                for i in eachindex(x)
                    y[i] += c * x[i]^2
                end
            end
            return nothing
        end
        Base.Threads.threading_run(body, true)
        body(1)
        return nothing
    end
    function g_reused_closure!(out, x, c)
        y = zero(x)
        run_reused_closure!(y, x, c)
        out[1] = sum(y)
        return nothing
    end

    x = collect(range(0.1, 1.0; length = 16))
    c = 1.5
    ref_x = 2c .* x .+ cos.(x)
    ref_c = sum(x .^ 2)

    for mode in (Reverse, set_runtime_activity(Reverse))
        dxs = (zero(x), zero(x))
        autodiff(
            mode, Const(g_static!), Const,
            BatchDuplicated(zeros(1), ([1.0], [2.0])),
            BatchDuplicated(copy(x), dxs),
            Const(c),
        )
        @test dxs[1] ≈ ref_x
        @test dxs[2] ≈ 2 .* ref_x

        dxs_a = (zero(x), zero(x))
        res_a = autodiff(
            mode, Const(g_static!), Const,
            BatchDuplicated(zeros(1), ([1.0], [2.0])),
            BatchDuplicated(copy(x), dxs_a),
            Active(c),
        )[1]
        @test dxs_a[1] ≈ ref_x
        @test dxs_a[2] ≈ 2 .* ref_x
        @test res_a[3][1] ≈ ref_c
        @test res_a[3][2] ≈ 2 * ref_c

        dxs_l = (zero(x), zero(x))
        res_l = autodiff(
            mode, Const(g_static_loop!), Const,
            BatchDuplicated(zeros(1), ([1.0], [2.0])),
            BatchDuplicated(copy(x), dxs_l),
            Active(c),
        )[1]
        @test dxs_l[1] ≈ 3 .* ref_x
        @test dxs_l[2] ≈ 6 .* ref_x
        @test res_l[3][1] ≈ 3 * ref_c
        @test res_l[3][2] ≈ 6 * ref_c

        dxs_lc = (zero(x), zero(x))
        autodiff(
            mode, Const(g_static_loop!), Const,
            BatchDuplicated(zeros(1), ([1.0], [2.0])),
            BatchDuplicated(copy(x), dxs_lc),
            Const(c),
        )
        @test dxs_lc[1] ≈ 3 .* ref_x
        @test dxs_lc[2] ≈ 6 .* ref_x

        dxs_nf = (zero(x), zero(x))
        autodiff(
            mode, Const(g_static_nofloat!), Const,
            BatchDuplicated(zeros(1), ([1.0], [2.0])),
            BatchDuplicated(copy(x), dxs_nf),
        )
        ref_nf = 2 .* x .+ cos.(x)
        @test dxs_nf[1] ≈ ref_nf
        @test dxs_nf[2] ≈ 2 .* ref_nf

        dxs_r = (zero(x), zero(x))
        res_r = autodiff(
            mode, Const(g_reused_closure!), Const,
            BatchDuplicated(zeros(1), ([1.0], [2.0])),
            BatchDuplicated(copy(x), dxs_r),
            Active(c),
        )[1]
        @test dxs_r[1] ≈ 4c .* x
        @test dxs_r[2] ≈ 8c .* x
        @test res_r[3][1] ≈ 2 * ref_c
        @test res_r[3][2] ≈ 4 * ref_c
    end
end
