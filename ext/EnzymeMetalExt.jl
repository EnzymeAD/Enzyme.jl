module EnzymeMetalExt

using Metal
using Enzyme
using GPUCompiler
using PrecompileTools: @setup_workload, @compile_workload

const MetalCompilerParams = Metal.MetalCompilerParams

# Run Enzyme's nested Metal compiler jobs in the world captured once both Enzyme and Metal
# (plus this extension) have initialized, so methods defined later do not invalidate the
# precompiled GPU compiler pipeline.
@static if isdefined(GPUCompiler, :FrozenWorld)
    const initialization_world = GPUCompiler.FrozenWorld()

    GPUCompiler.compiler_world(
        @nospecialize(
            job::GPUCompiler.CompilerJob{
                Enzyme.Compiler.EnzymeTarget{GPUCompiler.MetalCompilerTarget},
                Enzyme.Compiler.EnzymeCompilerParams{MetalCompilerParams},
            }
        )
    ) = initialization_world

    function __init__()
        GPUCompiler.freeze!(initialization_world)
        return nothing
    end
end

# On Julia < 1.12, GPU compilation during precompilation leaks foreign MethodInstances
# into native compilation.
@static if VERSION >= v"1.12-"
    @setup_workload begin
        params = applicable(MetalCompilerParams) ? MetalCompilerParams() : nothing
        if params !== nothing
            target = GPUCompiler.MetalCompilerTarget(;
                macos = v"15.0", air = v"2.7", metal = v"3.2"
            )
            config = GPUCompiler.CompilerConfig(
                target, params; kernel = true, always_inline = false
            )
            @compile_workload begin
                Enzyme.Compiler.precompile_gpu_compiler(config)
            end
        end
    end
end

end # module
