using Enzyme, Test

@noinline function fill_a_mem!(A, p)
    A[1] = p[1] * p[2] + p[3]
    return nothing
end

function alloc_float_vec(x::Vector{Float64}, A::Matrix{Float64})::Float64
    p = [x[1], 1.45, x[2], 0.1, x[3], 0.32, x[4], 0.04, x[5]]
    fill_a_mem!(A, p)
    return A[1]
end

function alloc_float_vec_loop(x::Vector{Float64}, A::Matrix{Float64}, n::Int)::Float64
    s = 0.0
    for _ in 1:n
        p = [x[1], 1.45, x[2], 0.1, x[3], 0.32, x[4], 0.04, x[5]]
        fill_a_mem!(A, p)
        s += A[1]
    end
    return s
end

@noinline function use_vecs_mem(vs)
    return vs[1][1] * 2.0 + vs[2][2] * 3.0
end

function alloc_boxed_vec(x::Vector{Float64})::Float64
    vs = [x, x]
    return use_vecs_mem(vs)
end

function alloc_dyn_boxed_vec(x::Vector{Float64}, n::Int)::Float64
    vs = Vector{Vector{Float64}}(undef, n)
    vs[1] = x
    vs[2] = x
    return use_vecs_mem(vs)
end

@noinline function use_pairs_mem(ps)
    return ps[1][1] * ps[1][2][1] + ps[2][1] * ps[2][2][2]
end

function alloc_struct_ptr_vec(x::Vector{Float64})::Float64
    ps = [(x[1], x), (x[2], x)]
    return use_pairs_mem(ps)
end

function pollute_memory_pools()
    acc = 0.0
    for i in 1:50_000
        # Pollute 96-byte pool (same size class as 9-element Memory{Float64})
        # and 48-byte pool (same size class as 2-element Memory{Vector{Float64}})
        # with non-zero float bit patterns that look like invalid pointers if
        # read as `jl_genericmemory_data_owner_field` or `m->ptr`/`m->length`.
        t1 = Base.inferencebarrier((Float64(i), 1.45, 2.35, 3.14, 4.2, 5.5, 6.6, 7.7, 8.8, 9.9, 10.1))
        t2 = Base.inferencebarrier((Float64(i), 1.45, 2.35, 3.14, 4.2))
        acc += (t1::NTuple{11, Float64})[1] + (t2::NTuple{5, Float64})[1]
    end
    return acc
end

function run_fwd_batch_float_stress(n::Int)
    x = [2.0, 0.42, 0.32, 0.2, 0.4]
    seeds = ntuple(i -> (s = zeros(5); s[i] = 1.0; s), 5)
    A = zeros(4, 4)
    dA = ntuple(_ -> zeros(4, 4), 5)
    acc = 0.0
    for _ in 1:n
        res = autodiff(
            WithPrimal(Forward), alloc_float_vec, BatchDuplicated,
            BatchDuplicated(x, seeds), BatchDuplicated(A, dA),
        )
        acc += res[1][1] + res[1][2]
    end
    return acc
end

function run_rev_boxed_stress(n::Int)
    x = [2.0, 0.42, 0.32, 0.2, 0.4]
    dx = zeros(5)
    acc = 0.0
    for _ in 1:n
        fill!(dx, 0.0)
        autodiff(Reverse, alloc_boxed_vec, Active, Duplicated(x, dx))
        acc += dx[1] + dx[2]
    end
    return acc
end

function run_fwd_dyn_boxed_stress(n::Int)
    x = [2.0, 0.42, 0.32, 0.2, 0.4]
    seeds = ntuple(i -> (s = zeros(5); s[i] = 1.0; s), 5)
    acc = 0.0
    for _ in 1:n
        res = autodiff(
            WithPrimal(Forward), alloc_dyn_boxed_vec, BatchDuplicated,
            BatchDuplicated(x, seeds), Const(4),
        )
        acc += res[1][1] + res[1][2]
    end
    return acc
end

@testset "GenericMemory GC-safe allocation header initialization" begin
    @static if VERSION >= v"1.11"
        x0 = [2.0, 0.42, 0.32, 0.2, 0.4]
        seeds5 = ntuple(i -> (s = zeros(5); s[i] = 1.0; s), 5)

        # Functional correctness across forward, batched forward, reverse, batched reverse,
        # loop reverse, dynamic unchecked allocation, and struct-with-pointer elements.
        let A = zeros(4, 4), dA = ntuple(_ -> zeros(4, 4), 5)
            res = autodiff(
                WithPrimal(Forward), alloc_float_vec, BatchDuplicated,
                BatchDuplicated(copy(x0), seeds5), BatchDuplicated(A, dA),
            )
            @test res[2] ≈ x0[1] * 1.45 + x0[2]
            @test values(res[1]) == (1.45, 1.0, 0.0, 0.0, 0.0)
        end

        let A = zeros(4, 4), dA = zeros(4, 4), dx = [1.0, 0.0, 0.0, 0.0, 0.0]
            res = autodiff(
                WithPrimal(Forward), alloc_float_vec, Duplicated,
                Duplicated(copy(x0), dx), Duplicated(A, dA),
            )
            @test res[2] ≈ x0[1] * 1.45 + x0[2]
            @test res[1] ≈ 1.45
        end

        let dx = zeros(5)
            autodiff(Reverse, alloc_boxed_vec, Active, Duplicated(copy(x0), dx))
            @test dx == [2.0, 3.0, 0.0, 0.0, 0.0]
        end

        let res = autodiff(
                WithPrimal(Forward), alloc_boxed_vec, BatchDuplicated,
                BatchDuplicated(copy(x0), seeds5),
            )
            @test res[2] ≈ x0[1] * 2.0 + x0[2] * 3.0
            @test values(res[1]) == (2.0, 3.0, 0.0, 0.0, 0.0)
        end

        let dx = ntuple(_ -> zeros(5), 5), A = zeros(4, 4), dA = ntuple(_ -> zeros(4, 4), 5)
            autodiff(
                Reverse, alloc_float_vec, Active,
                BatchDuplicated(copy(x0), dx), BatchDuplicated(A, dA),
            )
            for i in 1:5
                @test dx[i] ≈ [1.45, 1.0, 0.0, 0.0, 0.0]
            end
        end

        let dx = zeros(5), A = zeros(4, 4), dA = zeros(4, 4)
            autodiff(
                Reverse, alloc_float_vec_loop, Active,
                Duplicated(copy(x0), dx), Duplicated(A, dA), Const(3),
            )
            @test dx ≈ [3 * 1.45, 3.0, 0.0, 0.0, 0.0]
        end

        let res = autodiff(
                WithPrimal(Forward), alloc_dyn_boxed_vec, BatchDuplicated,
                BatchDuplicated(copy(x0), seeds5), Const(4),
            )
            @test res[2] ≈ x0[1] * 2.0 + x0[2] * 3.0
            @test values(res[1]) == (2.0, 3.0, 0.0, 0.0, 0.0)
        end

        let dx = zeros(5)
            autodiff(Reverse, alloc_struct_ptr_vec, Active, Duplicated(copy(x0), dx))
            @test dx ≈ [2 * x0[1], 2 * x0[2], 0.0, 0.0, 0.0]
            res = autodiff(
                WithPrimal(Forward), alloc_struct_ptr_vec, BatchDuplicated,
                BatchDuplicated(copy(x0), seeds5),
            )
            @test collect(values(res[1])) ≈ [2 * x0[1], 2 * x0[2], 0.0, 0.0, 0.0]
        end

        # Deterministic IR checks: verify `m->length = 0` and `m->ptr = m + 16`
        # are written between consecutive pooled `GenericMemory` allocations,
        # and `m->length = 0` between consecutive `jl_alloc_genericmemory_unchecked` calls.
        let io = IOBuffer()
            Enzyme.Compiler.enzyme_code_llvm(
                io, alloc_float_vec, BatchDuplicated,
                Tuple{BatchDuplicated{Vector{Float64}, 5}, BatchDuplicated{Matrix{Float64}, 5}};
                mode = Enzyme.API.DEM_ForwardMode, width = 5, returnPrimal = true,
                dump_module = true, debuginfo = :none,
            )
            ir = String(take!(io))
            # Extract lines between the first and second pooled Memory{Float64} small_alloc
            lines = split(ir, '\n')
            mem_tag = string(UInt(pointer_from_objref(Memory{Float64})))
            alloc_lines = findall(l -> occursin("@ijl_gc_small_alloc", l) && occursin(mem_tag, l), lines)
            @test length(alloc_lines) == 6
            for k in 1:5
                seg = join(lines[alloc_lines[k]:alloc_lines[k + 1]], '\n')
                @test occursin(r"store .*i(32|64) 0,", seg)
                @test occursin(r"getelementptr inbounds .*i8, .*, i(32|64) 16", seg)
            end
        end

        let io = IOBuffer()
            Enzyme.Compiler.enzyme_code_llvm(
                io, alloc_boxed_vec, Active,
                Tuple{Duplicated{Vector{Float64}}};
                mode = Enzyme.API.DEM_ReverseModeCombined,
                dump_module = true, debuginfo = :none,
            )
            ir = String(take!(io))
            lines = split(ir, '\n')
            mem_tag = string(UInt(pointer_from_objref(Memory{Vector{Float64}})))
            alloc_lines = findall(l -> occursin("@ijl_gc_small_alloc", l) && occursin(mem_tag, l), lines)
            @test length(alloc_lines) == 2
            seg = join(lines[alloc_lines[1]:alloc_lines[2]], '\n')
            # Header initialization must appear AFTER any zeroing memset and BEFORE the second alloc
            memset_idx = findlast(l -> occursin("@llvm.memset", l), lines[alloc_lines[1]:alloc_lines[2]])
            len_idx = findlast(l -> occursin(r"store .*i(32|64) 0,", l), lines[alloc_lines[1]:alloc_lines[2]])
            ptr_idx = findlast(l -> occursin(r"store .*ptr ", l) && !occursin("gc_slot_addr", l), lines[alloc_lines[1]:alloc_lines[2]])
            @test len_idx !== nothing
            @test ptr_idx !== nothing
            if memset_idx !== nothing
                @test len_idx > memset_idx
                @test ptr_idx > memset_idx
            end
        end

        let io = IOBuffer()
            Enzyme.Compiler.enzyme_code_llvm(
                io, alloc_dyn_boxed_vec, BatchDuplicated,
                Tuple{BatchDuplicated{Vector{Float64}, 5}, Const{Int}};
                mode = Enzyme.API.DEM_ForwardMode, width = 5, returnPrimal = true,
                dump_module = true, debuginfo = :none,
            )
            ir = String(take!(io))
            lines = split(ir, '\n')
            alloc_lines = findall(l -> occursin("call ", l) && occursin("alloc_genericmemory_unchecked(", l), lines)
            if length(alloc_lines) >= 2
                for k in 1:(length(alloc_lines) - 1)
                    seg = join(lines[alloc_lines[k]:alloc_lines[k + 1]], '\n')
                    @test occursin(r"store .*i(32|64) 0,", seg)
                end
            end
        end

        # Pool-pollution GC stress tests (work on both single-threaded and multi-threaded runs).
        pollute_memory_pools()
        GC.gc(true)
        pollute_memory_pools()
        @test run_fwd_batch_float_stress(50_000) ≈ 50_000 * 2.45

        pollute_memory_pools()
        GC.gc(true)
        pollute_memory_pools()
        @test run_rev_boxed_stress(50_000) ≈ 50_000 * 5.0

        pollute_memory_pools()
        GC.gc(true)
        pollute_memory_pools()
        @test run_fwd_dyn_boxed_stress(50_000) ≈ 50_000 * 5.0
    end
end
