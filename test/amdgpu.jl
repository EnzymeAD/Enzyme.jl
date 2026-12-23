using AMDGPU
using Enzyme
using Test

function mul_kernel(A)
    i = workitemIdx().x
    if i <= length(A)
        A[i] *= A[i]
    end
    return nothing
end

function grad_mul_kernel(A, dA)
    autodiff_deferred(Reverse, Const(mul_kernel), Const, Duplicated(A, dA))
    return nothing
end

@testset "mul_kernel" begin
    A = AMDGPU.ones(64)
    @roc groupsize = length(A) mul_kernel(A)
    A = AMDGPU.ones(64)
    dA = similar(A)
    dA .= 1
    @roc groupsize = length(A) grad_mul_kernel(A, dA)
    @test all(dA .== 2)
end

function exp_kernel(A)
    i = workitemIdx().x
    if i <= length(A)
        A[i] = exp(A[i])
    end
    return nothing
end

function grad_exp_kernel(A, dA)
    autodiff_deferred(Reverse, Const(exp_kernel), Const, Duplicated(A, dA))
    return nothing
end

@testset "exp_kernel" begin
    A = AMDGPU.ones(64)
    @roc groupsize = length(A)  exp_kernel(A)
    A = AMDGPU.ones(64)
    dA = similar(A)
    dA .= 1
    @roc groupsize = length(A)  grad_exp_kernel(A, dA)
    @test all(dA .== exp(1.0f0))
end

function cos_kernel(A)
    i = workitemIdx().x
    if i <= length(A)
        A[i] = cos(A[i])
    end
    return nothing
end

function grad_cos_kernel(A, dA)
    autodiff_deferred(Reverse, Const(cos_kernel), Const, Duplicated(A, dA))
    return nothing
end

@testset "cos_kernel" begin
    A = AMDGPU.ones(64)
    @roc groupsize = length(A) cos_kernel(A)
    A = AMDGPU.ones(64)
    dA = similar(A)
    dA .= 1
    @roc groupsize = length(A) grad_cos_kernel(A, dA)
    @test all(dA .≈ -sin(1.0f0))
end

@testset "frozen compiler world" begin
    ext = Base.get_extension(Enzyme, :EnzymeAMDGPUExt)
    @test ext !== nothing
    GPUCompiler = Enzyme.Compiler.GPUCompiler
    @static if isdefined(Enzyme.Compiler.GPUCompiler, :FrozenWorld)
        w_ext = Base.@atomic :acquire ext.initialization_world.world
        w_cpu = Base.@atomic :acquire Enzyme.Compiler.initialization_world.world
        @test w_ext != 0
        @test w_ext >= w_cpu
        f = () -> return
        mi = GPUCompiler.methodinstance(typeof(f), Tuple{})
        cfg = (isdefined(AMDGPU, :compiler_config) ? AMDGPU.compiler_config : AMDGPU.Compiler.compiler_config)(AMDGPU.device())
        parent_job = GPUCompiler.CompilerJob(mi, cfg)
        target = GPUCompiler.nest_target(Enzyme.Compiler.EnzymeTarget(), parent_job.config.target)
        params = GPUCompiler.nest_params(
            Enzyme.Compiler.EnzymeCompilerParams(
                Tuple{Const{typeof(f)}},
                Enzyme.API.DEM_ReverseModeCombined,
                1, Const{Nothing}, true, true, (false,), false, false,
                Enzyme.Compiler.UnknownTapeType, Enzyme.FFIABI, false, false, false,
            ),
            parent_job.config.params,
        )
        job = GPUCompiler.CompilerJob(
            parent_job.source,
            GPUCompiler.CompilerConfig(target, params; kernel = false, toplevel = false),
        )
        @test GPUCompiler.compiler_world(job) === ext.initialization_world
    end
end
