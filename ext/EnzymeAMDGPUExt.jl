module EnzymeAMDGPUExt

using AMDGPU
using Enzyme
using GPUCompiler
using LLVM
using PrecompileTools: @setup_workload, @compile_workload

const HIPCompilerParams = AMDGPU.Compiler.HIPCompilerParams

# Run Enzyme's nested AMDGPU compiler jobs in the world captured once both Enzyme and AMDGPU
# (plus this extension) have initialized, so methods defined later do not invalidate the
# precompiled GPU compiler pipeline.
@static if isdefined(GPUCompiler, :FrozenWorld)
    const initialization_world = GPUCompiler.FrozenWorld()

    GPUCompiler.compiler_world(
        @nospecialize(
            job::GPUCompiler.CompilerJob{
                Enzyme.Compiler.EnzymeTarget{GPUCompiler.GCNCompilerTarget},
                Enzyme.Compiler.EnzymeCompilerParams{HIPCompilerParams},
            }
        )
    ) = initialization_world

    function __init__()
        GPUCompiler.freeze!(initialization_world)
        return nothing
    end
end

# On Julia < 1.12, GPU compilation during precompilation leaks foreign MethodInstances
# into native compilation (matching AMDGPU.jl/src/precompile.jl).
@static if VERSION >= v"1.12-"
    if :AMDGPU in LLVM.backends()
        @setup_workload begin
            params = if applicable(HIPCompilerParams, false, true, true)
                HIPCompilerParams(false, true, true)
            elseif applicable(HIPCompilerParams, false, true)
                HIPCompilerParams(false, true)
            else
                nothing
            end
            if params !== nothing
                target = GPUCompiler.GCNCompilerTarget(;
                    dev_isa = "gfx1030", features = "+wavefrontsize32,-wavefrontsize64"
                )
                config = GPUCompiler.CompilerConfig(
                    target, params; kernel = true, always_inline = true
                )
                @compile_workload begin
                    Enzyme.Compiler.precompile_gpu_compiler(config)
                end
            end
        end
    end
end

end # module
