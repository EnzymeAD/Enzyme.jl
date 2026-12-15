using Enzyme, Test
using Enzyme.Compiler: EnzymeTarget, EnzymeCompilerParams, PrimalCompilerParams, UnknownTapeType
using Enzyme: API, FFIABI
const GPUCompiler = Enzyme.Compiler.GPUCompiler
using .GPUCompiler: CompilerJob, CompilerConfig

# A pretend backend that, like CUDA.jl, defines its method table only for its own job type.
struct MTTestTarget <: GPUCompiler.AbstractCompilerTarget end
struct MTTestParams <: GPUCompiler.AbstractCompilerParams end
Base.Experimental.@MethodTable(mt_test_table)
GPUCompiler.method_table(@nospecialize(job::CompilerJob{MTTestTarget, MTTestParams})) = mt_test_table

mt_test_fn(x::Float64) = x
Base.Experimental.@overlay mt_test_table mt_test_fn(x::Float64) = "overlaid"
# The overlay is picked up at call sites, so infer a caller. Use a separate caller per
# job: before Julia 1.11 Enzyme keeps one global code cache per mode, shared across method
# tables, so inferring the same method instance under both tables would reuse the first
# result.
mt_test_native_caller(x::Float64) = mt_test_fn(x)
mt_test_overlay_caller(x::Float64) = mt_test_fn(x)

function enzyme_job(caller, inner_target, inner_params, mode, world)
    mi = Enzyme.Compiler.my_methodinstance(Reverse, typeof(caller), Tuple{Float64}, world)
    params = EnzymeCompilerParams(
        Tuple{Const{typeof(caller)}, Active{Float64}}, mode, 1, Active{Float64},
        true, true, (false, false), false, false, UnknownTapeType, FFIABI, false, false, false,
    )
    target = GPUCompiler.nest_target(EnzymeTarget(), inner_target)
    params = GPUCompiler.nest_params(params, inner_params)
    return mi, CompilerJob(mi, CompilerConfig(target, params; kernel = false), world)
end

@testset "method_table forwards through EnzymeTarget" begin
    world = Base.get_world_counter()
    mode = API.DEM_ReverseModeCombined

    mi, native_job = enzyme_job(mt_test_native_caller, GPUCompiler.NativeCompilerTarget(), PrimalCompilerParams(mode), mode, world)
    @test GPUCompiler.method_table(native_job) === GPUCompiler.GLOBAL_METHOD_TABLE
    @test Enzyme.Compiler.return_type(GPUCompiler.get_interpreter(native_job), mi) === Float64

    mi, backend_job = enzyme_job(mt_test_overlay_caller, MTTestTarget(), MTTestParams(), mode, world)
    @test backend_job.config.target isa EnzymeTarget{MTTestTarget}
    @test backend_job.config.params isa EnzymeCompilerParams{MTTestParams}
    @test GPUCompiler.method_table(backend_job) === mt_test_table

    interp = GPUCompiler.get_interpreter(backend_job)
    # The view type depends on the GPUCompiler version (`MethodTableStack` from 2.22 on).
    @test first(Enzyme.Compiler.method_tables(Core.Compiler.method_table(interp))) === mt_test_table
    # Inference under the Enzyme job now sees the backend's overlay, as the primal job does.
    @test Enzyme.Compiler.return_type(interp, mi) === String
    @static if VERSION >= v"1.11.0-DEV.1552"
        # GPUCompiler 2 adds its shared method table below the method table of the backend.
        expected = if isdefined(GPUCompiler, :SHARED_METHOD_TABLE)
            (mt_test_table, GPUCompiler.SHARED_METHOD_TABLE)
        else
            (mt_test_table,)
        end
        @test Enzyme.Compiler.enzyme_cache_owner(backend_job).method_tables === expected
    end
end

# A pretend backend that, like OpenCL.jl, stacks a shared method table underneath its own,
# by defining `method_table_view`.
struct MTStackTarget <: GPUCompiler.AbstractCompilerTarget end
struct MTStackParams <: GPUCompiler.AbstractCompilerParams end
Base.Experimental.@MethodTable(mt_shared_table)
GPUCompiler.method_table(@nospecialize(job::CompilerJob{MTStackTarget, MTStackParams})) = mt_test_table
GPUCompiler.method_table_view(@nospecialize(job::CompilerJob{MTStackTarget, MTStackParams})) =
    GPUCompiler.StackedMethodTable(job.world, mt_test_table, mt_shared_table)

mt_shared_fn(x::Float64) = x
Base.Experimental.@overlay mt_shared_table mt_shared_fn(x::Float64) = "shared"
mt_test_stacked_caller(x::Float64) = (mt_test_fn(x), mt_shared_fn(x))

@testset "method_table_view forwards through EnzymeTarget" begin
    world = Base.get_world_counter()
    mode = API.DEM_ReverseModeCombined

    mi, job = enzyme_job(mt_test_stacked_caller, MTStackTarget(), MTStackParams(), mode, world)
    @test GPUCompiler.method_table_view(job) isa GPUCompiler.StackedMethodTable

    # Inference under the Enzyme job sees both the backend's and the shared overlay.
    interp = GPUCompiler.get_interpreter(job)
    @test Core.Compiler.method_table(interp) isa GPUCompiler.StackedMethodTable
    @test Enzyme.Compiler.return_type(interp, mi) === Tuple{String, String}

    # Method lookups (e.g. for the primal of a kernel) go through every table in the stack.
    view = Core.Compiler.method_table(interp)
    shared_mi = Enzyme.my_methodinstance(view, typeof(mt_shared_fn), Tuple{Float64}, world)
    @test shared_mi.def !== which(mt_shared_fn, Tuple{Float64})
    caller_mi = Enzyme.my_methodinstance(view, typeof(mt_test_stacked_caller), Tuple{Float64}, world)
    @test caller_mi.def === which(mt_test_stacked_caller, Tuple{Float64})

    @static if VERSION >= v"1.11.0-DEV.1552"
        # The cache token covers the whole stack, so it differs from that of a backend that
        # only uses the same main table.
        token = Enzyme.Compiler.enzyme_cache_owner(job)
        @test token.method_tables === (mt_test_table, mt_shared_table)
        @test Core.Compiler.cache_owner(interp) === token
        _, other_job = enzyme_job(mt_test_overlay_caller, MTTestTarget(), MTTestParams(), mode, world)
        @test token !== Enzyme.Compiler.enzyme_cache_owner(other_job)
    end
end

Base.Experimental.@MethodTable(issue3962_device_table)
struct Issue3962CUDAJobParams <: GPUCompiler.AbstractCompilerParams end
GPUCompiler.method_table(::CompilerJob{<:Any, Issue3962CUDAJobParams}) = issue3962_device_table

@noinline function issue3962_dev_only(x::Float64)
    x < 0.0 && error("Host fallback called instead of @overlay!")
    return x
end
Base.Experimental.@overlay issue3962_device_table @inline issue3962_dev_only(x::Float64) = 42.5 - x * x

@noinline issue3962_g(x::Float64) = issue3962_dev_only(x)
@noinline issue3962_g_noinline(x::Float64) = issue3962_dev_only(x)

function Enzyme.EnzymeRules.forward(
        config::Enzyme.EnzymeRules.FwdConfig,
        ::Const{typeof(issue3962_g)},
        ::Type{<:Annotation},
        x::Duplicated{Float64},
    )
    y = issue3962_g(x.val)
    dy = (y - 2.0 * x.val) * x.dval
    Enzyme.EnzymeRules.needs_primal(config) && Enzyme.EnzymeRules.needs_shadow(config) && return Duplicated(y, dy)
    Enzyme.EnzymeRules.needs_shadow(config) && return dy
    return y
end

@noinline function Enzyme.EnzymeRules.forward(
        config::Enzyme.EnzymeRules.FwdConfig,
        ::Const{typeof(issue3962_g_noinline)},
        ::Type{<:Annotation},
        x::Duplicated{Float64},
    )
    y = issue3962_g_noinline(x.val)
    dy = (y - 2.0 * x.val) * x.dval
    Enzyme.EnzymeRules.needs_primal(config) && Enzyme.EnzymeRules.needs_shadow(config) && return Duplicated(y, dy)
    Enzyme.EnzymeRules.needs_shadow(config) && return dy
    return y
end

function Enzyme.EnzymeRules.augmented_primal(
        config::Enzyme.EnzymeRules.RevConfig,
        ::Const{typeof(issue3962_g)},
        ::Type{<:Annotation},
        x::Active{Float64},
    )
    primal = Enzyme.EnzymeRules.needs_primal(config) ? issue3962_g(x.val) : nothing
    return Enzyme.EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function Enzyme.EnzymeRules.reverse(
        config::Enzyme.EnzymeRules.RevConfig,
        ::Const{typeof(issue3962_g)},
        dret::Active{Float64},
        tape,
        x::Active{Float64},
    )
    scale = issue3962_dev_only(x.val)
    return (scale * dret.val,)
end

@noinline function Enzyme.EnzymeRules.augmented_primal(
        config::Enzyme.EnzymeRules.RevConfig,
        ::Const{typeof(issue3962_g_noinline)},
        ::Type{<:Annotation},
        x::Active{Float64},
    )
    primal = Enzyme.EnzymeRules.needs_primal(config) ? issue3962_g_noinline(x.val) : nothing
    return Enzyme.EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

@noinline function Enzyme.EnzymeRules.reverse(
        config::Enzyme.EnzymeRules.RevConfig,
        ::Const{typeof(issue3962_g_noinline)},
        dret::Active{Float64},
        tape,
        x::Active{Float64},
    )
    scale = issue3962_dev_only(x.val)
    return (scale * dret.val,)
end

issue3962_f(x::Float64) = issue3962_g(x) + x
issue3962_f_noinline(x::Float64) = issue3962_g_noinline(x) + x
issue3962_h(x::Float64) = issue3962_dev_only(x) + x

function issue3962_kern_no_rule(out::Ptr{Float64}, x::Ptr{Float64})
    v = unsafe_load(x, 1)
    d = Enzyme.autodiff_deferred(Enzyme.Forward, Const(issue3962_h), Duplicated, Duplicated(v, 1.0))[1]
    unsafe_store!(out, d, 1)
    return nothing
end

function issue3962_kern_fwd_rule(out::Ptr{Float64}, x::Ptr{Float64})
    v = unsafe_load(x, 1)
    d = Enzyme.autodiff_deferred(Enzyme.Forward, Const(issue3962_f), Duplicated, Duplicated(v, 1.0))[1]
    unsafe_store!(out, d, 1)
    return nothing
end

function issue3962_kern_fwd_noinline_rule(out::Ptr{Float64}, x::Ptr{Float64})
    v = unsafe_load(x, 1)
    d = Enzyme.autodiff_deferred(Enzyme.Forward, Const(issue3962_f_noinline), Duplicated, Duplicated(v, 1.0))[1]
    unsafe_store!(out, d, 1)
    return nothing
end

function issue3962_kern_rev_rule(out::Ptr{Float64}, x::Ptr{Float64})
    v = unsafe_load(x, 1)
    d = Enzyme.autodiff_deferred(Enzyme.Reverse, Const(issue3962_f), Active, Active(v))[1][1]
    unsafe_store!(out, d, 1)
    return nothing
end

function issue3962_kern_rev_noinline_rule(out::Ptr{Float64}, x::Ptr{Float64})
    v = unsafe_load(x, 1)
    d = Enzyme.autodiff_deferred(Enzyme.Reverse, Const(issue3962_f_noinline), Active, Active(v))[1][1]
    unsafe_store!(out, d, 1)
    return nothing
end

@testset "Custom rule in GPU CompilerJob nested_codegen! (#3962)" begin
    world = Base.get_world_counter()
    ptx_target = GPUCompiler.PTXCompilerTarget(; cap = v"7.5")
    params = Issue3962CUDAJobParams()
    sig = Tuple{Ptr{Float64}, Ptr{Float64}}

    # Verify nested_compiler_job preserves both target (e.g. PTXCompilerTarget) and params,
    # including when wrapped in one or more EnzymeTarget/EnzymeCompilerParams layers.
    _, wrapped_ptx_job = enzyme_job(issue3962_f, ptx_target, params, API.DEM_ForwardMode, world)
    rule_mi = GPUCompiler.methodinstance(typeof(issue3962_g), Tuple{Float64})
    for outer_job in (
            CompilerJob(GPUCompiler.methodinstance(typeof(issue3962_kern_fwd_rule), sig), CompilerConfig(ptx_target, params; kernel = true), world),
            wrapped_ptx_job,
        )
        nested_ptx_job = Enzyme.Compiler.@with Enzyme.Compiler.ENZYME_CONTEXT => Enzyme.Compiler.EnzymeContext(world, outer_job) begin
            Enzyme.Compiler.nested_compiler_job(rule_mi, API.DEM_ForwardMode, world)
        end
        @test nested_ptx_job.config.target === ptx_target
        @test nested_ptx_job.config.params === params
        @test nested_ptx_job.config.kernel === false
        @test GPUCompiler.method_table(nested_ptx_job) === issue3962_device_table
    end

    # Verify full nested_codegen! compilation through GPUCompiler.compile(:llvm, job)
    host_target = Enzyme.Compiler.DefaultCompilerTarget()
    for fn in (
            issue3962_kern_no_rule,
            issue3962_kern_fwd_rule,
            issue3962_kern_fwd_noinline_rule,
            issue3962_kern_rev_rule,
            issue3962_kern_rev_noinline_rule,
        )
        source = GPUCompiler.methodinstance(typeof(fn), sig)
        # This checks what Enzyme emits, not that the host runtime is usable
        # from a kernel: off Linux, GPUCompiler's validation rejects the call
        # that fetches the task (`ijl_get_pgcstack`, `pthread_getspecific`).
        config = CompilerConfig(host_target, params; kernel = false, validate = false)
        job = CompilerJob(source, config, world)
        ir_str = GPUCompiler.JuliaContext() do ctx
            ir, _ = GPUCompiler.compile(:llvm, job)
            string(ir)
        end
        @test !occursin("Host fallback called", ir_str)
        @test !occursin("ejl_enzyme_", ir_str)
        if fn !== issue3962_kern_no_rule
            @test occursin("4.250000e+01", ir_str) || occursin("4.350000e+01", ir_str)
        end
    end
end
