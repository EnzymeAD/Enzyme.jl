using Enzyme, Test

function alloc_svec_arr(v)
    s = Core.svec(v, v)
    return Base.inferencebarrier(s)
end

function alloc_svec_use(v)
    s = alloc_svec_arr(v)
    return (s[1]::Vector{Float64})[1] + (s[2]::Vector{Float64})[1]
end

function alloc_svec_boxed(x::Float64)
    s = Core.svec(x + 1.0, x * 2.0)
    s = Base.inferencebarrier(s)::Core.SimpleVector
    return (s[1]::Float64) + (s[2]::Float64)
end

function pollute_svec_pool()
    acc = 0
    for i in 1:100_000
        t = Base.inferencebarrier((i, i + 1, i + 2))
        acc += (t::Tuple{Int, Int, Int})[1]
    end
    return acc
end

function run_svec_gc_stress_fwd(n::Int)
    v = [3.0]
    dv = [1.0]
    acc = 0.0
    for _ in 1:n
        acc += autodiff(Forward, alloc_svec_use, Duplicated(v, dv))[1]
    end
    return acc
end

function run_svec_gc_stress_rev(n::Int)
    v = [3.0]
    dv = [0.0]
    acc = 0.0
    for _ in 1:n
        dv[1] = 0.0
        autodiff(Reverse, alloc_svec_use, Active, Duplicated(v, dv))
        acc += dv[1]
    end
    return acc
end

function run_svec_boxed_stress(n::Int)
    acc_f = 0.0
    acc_r = 0.0
    for _ in 1:n
        acc_f += autodiff(Forward, alloc_svec_boxed, Duplicated(3.0, 1.0))[1]
        acc_r += autodiff(Reverse, alloc_svec_boxed, Active, Active(3.0))[1][1]
    end
    return (acc_f, acc_r)
end

@testset "SimpleVector GC-safe allocation zeroing" begin
    # Julia < 1.12 lowers `Core.svec` to a runtime `@jl_f_svec` call rather
    # than an inline `julia.gc_alloc_obj`.
    @static if VERSION >= v"1.12"
        @test autodiff(Forward, alloc_svec_use, Duplicated([3.0], [1.0])) == (2.0,)

        dv = [0.0]
        autodiff(Reverse, alloc_svec_use, Active, Duplicated([3.0], dv))
        @test dv == [2.0]

        @test autodiff(Forward, alloc_svec_boxed, Duplicated(3.0, 1.0)) == (3.0,)
        @test autodiff(Reverse, alloc_svec_boxed, Active, Active(3.0)) == ((3.0,),)

        # Pollute the 32-byte GC pool with non-zero bytes, then trigger GC
        # between the primal and shadow Core.SimpleVector allocations.
        # Previously `create_recursive_stores` passed `prev` instead of `gep`
        # to `zero_allocation`, writing `@ejl_jl_nothing` into `svec->length`
        # (and leaving `svec->length` uninitialized would also read stale pool
        # memory), causing `gc_mark_objarray` to segfault.
        pollute_svec_pool()
        GC.gc(true)
        pollute_svec_pool()
        @test run_svec_gc_stress_fwd(200_000) == 400_000.0

        pollute_svec_pool()
        GC.gc(true)
        pollute_svec_pool()
        @test run_svec_gc_stress_rev(200_000) == 400_000.0

        pollute_svec_pool()
        GC.gc(true)
        pollute_svec_pool()
        @test run_svec_boxed_stress(50_000) == (150_000.0, 150_000.0)
    end
end
