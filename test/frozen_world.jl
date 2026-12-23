module FrozenWorldTests

using Enzyme
using Test

const GPUCompiler = Enzyme.Compiler.GPUCompiler

@testset "frozen compiler world" begin
    f(x) = x^2 + 3.0 * x

    @static if isdefined(GPUCompiler, :FrozenWorld)
        @testset "compiler_world is frozen for CPU jobs" begin
            job = Enzyme.Compiler.get_job(f, Active, Tuple{Active{Float64}})
            @test GPUCompiler.compiler_world(job) === Enzyme.Compiler.initialization_world
            @test (@atomic :acquire Enzyme.Compiler.initialization_world.world) != 0
        end

        @testset "late compiler hook ignored while frozen, visible when unfrozen" begin
            # Run in subprocesses because `GPUCompiler.unfreeze_compiler!()` is
            # irreversible and overriding a GPUCompiler hook mutates the global method table.
            code = raw"""
                using Enzyme, Test
                const GPUCompiler = Enzyme.Compiler.GPUCompiler
                const CALLS = Ref(0)
                const CPUJob = GPUCompiler.CompilerJob{
                    Enzyme.Compiler.EnzymeTarget{GPUCompiler.NativeCompilerTarget},
                    Enzyme.Compiler.EnzymeCompilerParams{Enzyme.Compiler.PrimalCompilerParams},
                }
                function Enzyme.Compiler._thunk(job::CPUJob)
                    CALLS[] += 1
                    return @invoke Enzyme.Compiler._thunk(job::GPUCompiler.CompilerJob)
                end
                if ARGS[1] == "unfreeze"
                    GPUCompiler.unfreeze_compiler!()
                end
                g(x) = x^3 + 2.0 * x
                job = Enzyme.Compiler.get_job(g, Active, Tuple{Active{Float64}})
                res = Enzyme.Compiler.JuliaContext() do _
                    Enzyme.Compiler.cached_compilation(job)
                end
                @test res isa Enzyme.Compiler.CompileResult
                if ARGS[1] == "frozen"
                    @test CALLS[] == 0
                else
                    @test CALLS[] > 0
                end
            """
            cmd_base = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
            @test success(`$cmd_base frozen`)
            @test success(`$cmd_base unfreeze`)
        end
    end
end

end # module FrozenWorldTests
