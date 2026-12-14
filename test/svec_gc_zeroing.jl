using Enzyme, Test

function alloc_svec_arr(v)
    s = Core.svec(v, v)
    return Base.inferencebarrier(s)
end

function alloc_svec_use(v)
    s = alloc_svec_arr(v)
    return (s[1]::Vector{Float64})[1] + (s[2]::Vector{Float64})[1]
end

function run_svec_gc_stress(n::Int)
    v = [3.0]
    dv = [1.0]
    acc = 0.0
    for _ in 1:n
        acc += autodiff(Forward, alloc_svec_use, Duplicated(v, dv))[1]
    end
    return acc
end

@testset "SimpleVector GC-safe allocation zeroing" begin
    @test autodiff(Forward, alloc_svec_use, Duplicated([3.0], [1.0])) == (2.0,)

    dv = [0.0]
    autodiff(Reverse, alloc_svec_use, Active, Duplicated([3.0], dv))
    @test dv == [2.0]

    # Trigger GC between the primal and shadow Core.SimpleVector allocations.
    # Previously `create_recursive_stores` passed `prev` instead of `gep` to
    # `zero_allocation`, writing `@ejl_jl_nothing` into `svec->length` and
    # causing `gc_mark_objarray` to segfault when GC ran on the shadow allocation.
    @test run_svec_gc_stress(1_000_000) == 2_000_000.0
end
