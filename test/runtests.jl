import Enzyme
import Enzyme_jll
using ParallelTestRunner: addworker, filter_tests!, find_tests, parse_args, runtests

# Start with autodiscovered tests
testsuite = find_tests(@__DIR__)
# Add threads tests to be run with multiple Julia threads (will be configured in
# `test_worker`).
testsuite["threads/2"] = :(include($(joinpath(@__DIR__, "threads.jl"))))
# Exclude integration tests, they're handled differently (they each run in their
# own environment)
for (k, _) in testsuite
    startswith(k, "integration/") && delete!(testsuite, k)
end

# Parse arguments
args = parse_args(ARGS)

if filter_tests!(testsuite, args)
    # Skip GPU-specific tests by default.
    delete!(testsuite, "metal")
    delete!(testsuite, "cuda")
    delete!(testsuite, "amdgpu")
    delete!(testsuite, "common")

    # Skipped until https://github.com/EnzymeAD/Enzyme.jl/issues/2620 is fixed.
    if Sys.iswindows()
        delete!(testsuite, "ext/specialfunctions")
    end

    # On a 32-bit platform, each kernel of JLArrays fails in GPUCompiler with "Invalid
    # return type for runtime function 'unbox_int64'". The failure occurs without Enzyme.
    # Skipped until https://github.com/JuliaGPU/GPUCompiler.jl/issues/1085 is fixed.
    if Sys.WORD_SIZE == 32
        delete!(testsuite, "ext/jlarrays")
    end

    # Before Julia 1.14.0-beta3, LLVM loses the debug location of the `threadid` call in
    # `wait`. The module does not verify, and an assertions build of Julia aborts, so
    # these files cannot run. Julia fixed that with the LLVM build of
    # https://github.com/JuliaLang/julia/pull/65588.
    if v"1.14-" <= VERSION < v"1.14.0-beta3"
        for name in ("threads", "threads/2", "locks", "ext/jlarrays")
            haskey(testsuite, name) || continue
            testsuite[name] = quote
                using Test
                @test_broken false
            end
        end
    end
end

function test_worker(name)
    if name == "threads/2"
        # Run the `threads/2` testset, with multiple threads.
        return addworker(; exeflags = ["--threads=2"])
    end
end

# On LLVM.jl 9, route test files referencing `LLVM` through `LLVMCompat.include_compat`
# so tests written in LLVM.jl 10's API run unmodified on both LLVM majors.
if !Enzyme.HAS_LLVM_10
    for (k, ex) in testsuite
        if Meta.isexpr(ex, :call, 2) && ex.args[1] === :include
            path = ex.args[2]
            if occursin("LLVM", read(path, String))
                testsuite[k] = quote
                    import Enzyme
                    Enzyme.LLVMCompat.include_compat(@__MODULE__, $path)
                end
            end
        end
    end
end

const init_code = quote end

@info "Testing against" Enzyme_jll.libEnzyme
runtests(Enzyme, args; testsuite, init_code, test_worker)
