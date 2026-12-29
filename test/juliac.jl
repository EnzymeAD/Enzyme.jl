using Enzyme, Test

# Enzyme in a program compiled by `juliac --trim`.
# A trimmed program runs without Julia's compiler, so Enzyme generates every derivative while
# `juliac` builds the program, and Julia compiles it into the caller: the `InlineABI` stands in
# for the `FFIABI` while a system image is generated, and its code holds no address of the
# process that builds the program (see `prepare_aot_inline_values!`).

# Options the test process may run under that disable package images or add instrumentation.
function build_relevant(arg::AbstractString)
    return !(
        startswith(arg, "--check-bounds") || startswith(arg, "--code-coverage") ||
            startswith(arg, "--track-allocation") || startswith(arg, "--inline") ||
            startswith(arg, "--pkgimages") || startswith(arg, "--depwarn")
    )
end

driver_julia_cmd() = Cmd(String[arg for arg in Base.julia_cmd().exec if build_relevant(arg)])

const JULIAC = joinpath(Sys.BINDIR, Base.DATAROOTDIR, "julia", "juliac", "juliac.jl")

# `juliac` compiles with the default compiler of the system; `JULIA_CC` overrides it.
function c_compiler()
    haskey(ENV, "JULIA_CC") && return ENV["JULIA_CC"]
    for c in ("gcc", "clang", "cc")
        Sys.which(c) === nothing || return c
    end
    return nothing
end

# `juliac` links the image against libjulia alone. A derivative calls into the C math
# library (the derivative of `sin` calls `cos`), which the linker of Linux wants named on the
# command line, before the image at that, so keep it needed.
function build_env()
    cc = c_compiler()
    Sys.islinux() || return ()
    return ("JULIA_CC" => "$cc -Wl,--no-as-needed -lm",)
end

# `juliac.jl` ships in Julia 1.12; Windows builds want a compiler artifact this test does not
# provide for. Relocating AOT `InlineABI` thunks into the image requires GPUCompiler 2.x with
# relocatable IR support (see `Enzyme.Compiler.generating_relocatable_output`).
const RELOCATABLE_THUNKS = Enzyme.Compiler.HAS_GPUCOMPILER_2 &&
    Enzyme.Compiler.GPUCompiler.supports_relocatable_ir()
const CAN_RUN = VERSION >= v"1.12" && isfile(JULIAC) && !Sys.iswindows() &&
    c_compiler() !== nothing && RELOCATABLE_THUNKS

const APP = """
using Enzyme, LinearAlgebra
import Enzyme: EnzymeRules

# Not yet `--trim`-clean in released versions: the `__init__` of Pkg's REPL extension (loaded
# because LazyArtifacts depends on Pkg and GPUCompiler on REPL), that of GPUCompiler, which
# asks `stderr` whether it has color, and from Julia 1.13 on that of `REPL.History`. They are
# replaced the way `juliac-trim-stdlib.jl` replaces the `__init__` of Pkg itself.
let
    Pkg = Base.maybe_root_module(Base.PkgId(Base.UUID("44cfe95a-1eb2-52ea-b672-e2afdf69b78f"), "Pkg"))
    if Pkg !== nothing
        REPLExt = Base.get_extension(Pkg, :REPLExt)
        REPLExt === nothing || @eval REPLExt __init__() = Base.time_ns()
    end
    GPUCompiler = Base.maybe_root_module(Base.PkgId(Base.UUID("61eb1bfa-7361-4325-ad38-22787b887f55"), "GPUCompiler"))
    GPUCompiler === nothing || @eval GPUCompiler __init__() = Base.time_ns()
    REPL = Base.maybe_root_module(Base.PkgId(Base.UUID("3fa0cd96-eef1-5676-8a61-b3b8758bbffb"), "REPL"))
    if REPL !== nothing && isdefined(REPL, :History)
        @eval REPL.History __init__() = Base.time_ns()
    end
end

cubic(x) = x * x * x
harmonic(x) = sin(x) / x

# Reverse mode over an array, through a `Duplicated` shadow.
function grad_sum_cubic!(g::Vector{Float64}, x::Vector{Float64})
    fill!(g, 0.0)
    Enzyme.autodiff(Reverse, x -> sum(cubic, x), Duplicated(x, g))
    return nothing
end

# Reverse mode with an allocation and a tape: the type of the array is a Julia value.
function alloc_fn(x::Vector{Float64})
    y = similar(x)
    @inbounds for i in eachindex(x)
        y[i] = sin(x[i]) * x[i]
    end
    s = 0.0
    @inbounds for i in eachindex(y)
        s += y[i] * y[i]
    end
    return s
end

function grad_alloc!(g::Vector{Float64}, x::Vector{Float64})
    fill!(g, 0.0)
    Enzyme.autodiff(Reverse, alloc_fn, Active, Duplicated(x, g))
    return nothing
end

# Reverse mode through a `ccall` into a library (BLAS), which the program looks up when it
# runs, and through one whose derivative rule makes a call of its own.
blas_fn(x::Vector{Float64}) = dot(x, x)
function grad_blas!(g::Vector{Float64}, x::Vector{Float64})
    fill!(g, 0.0)
    Enzyme.autodiff(Reverse, blas_fn, Active, Duplicated(x, g))
    return nothing
end

const A = [1.0 2.0 3.0; 4.0 5.0 6.0]
gemv_fn(x::Vector{Float64}) = sum(A * x)
function grad_gemv!(g::Vector{Float64}, x::Vector{Float64})
    fill!(g, 0.0)
    Enzyme.autodiff(Reverse, gemv_fn, Active, Duplicated(x, g))
    return nothing
end

# An array that grows.
function push_fn(x::Vector{Float64})
    v = Float64[]
    for xi in x
        push!(v, xi * xi)
    end
    return sum(v)
end
function grad_push!(g::Vector{Float64}, x::Vector{Float64})
    fill!(g, 0.0)
    Enzyme.autodiff(Reverse, push_fn, Active, Duplicated(x, g))
    return nothing
end

# A lock, which reads globals of Julia's runtime.
function lock_fn(x)
    l = ReentrantLock()
    lock(l)
    y = x * x
    unlock(l)
    return y
end
d_lock(x::Float64) = Enzyme.autodiff(Reverse, lock_fn, Active(x))[1][1]

# A custom rule. It is not the derivative, to tell the two apart.
ruled(x) = x * x
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1}, func::Const{typeof(ruled)}, ::Type{<:Active}, x::Active)
    primal = EnzymeRules.needs_primal(config) ? func.val(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end
function EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1}, func::Const{typeof(ruled)}, dret::Active, tape, x::Active)
    return (3 * x.val * dret.val,)
end
use_rule(x) = ruled(x) + x
d_rule(x::Float64) = Enzyme.autodiff(Reverse, use_rule, Active(x))[1][1]

# Reverse mode of a scalar, returned as a value.
d_cubic(x::Float64) = Enzyme.autodiff(Reverse, cubic, Active(x))[1][1]

# Split reverse mode (`autodiff_thunk`).
function split_cubic(x::Float64)
    fwd, rev = Enzyme.autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(cubic)}, Active, Active{Float64})
    tape, primal = fwd(Const(cubic), Active(x))
    return primal, rev(Const(cubic), Active(x), 1.0, tape)[1][1]
end

# Forward mode (and batched forward mode).
d_harmonic(x::Float64) = Enzyme.autodiff(Forward, harmonic, Duplicated(x, 1.0))[1]
d_harmonic_batch(x::Float64) = Enzyme.autodiff(Forward, harmonic, BatchDuplicated(x, (1.0, 2.0)))[1]

Base.@ccallable function main()::Cint
    x = [1.0, 2.0, 3.0]
    g = zeros(3)
    grad_sum_cubic!(g, x)
    for v in g
        print(Core.stdout, v, " ")
    end
    grad_alloc!(g, x)
    for v in g
        print(Core.stdout, v, " ")
    end
    grad_blas!(g, x)
    for v in g
        print(Core.stdout, v, " ")
    end
    grad_gemv!(g, x)
    for v in g
        print(Core.stdout, v, " ")
    end
    grad_push!(g, x)
    for v in g
        print(Core.stdout, v, " ")
    end
    print(Core.stdout, d_lock(2.0), " ", d_rule(2.0), " ")
    print(Core.stdout, d_cubic(2.0), " ")
    p, d = split_cubic(2.0)
    print(Core.stdout, p, " ", d, " ")
    print(Core.stdout, d_harmonic(3.0), " ")
    b = d_harmonic_batch(3.0)
    print(Core.stdout, b[1], " ", b[2], " ")
    caught = try
        d_harmonic(Inf)
        0.0
    catch e
        e isa DomainError ? 1.0 : 0.0
    end
    println(Core.stdout, caught)
    return 0
end
"""

const EXPECTED = Float64[
    3 * 1.0^2, 3 * 2.0^2, 3 * 3.0^2,
    (2 * x * sin(x) * (sin(x) + x * cos(x)) for x in (1.0, 2.0, 3.0))...,
    2 * 1.0, 2 * 2.0, 2 * 3.0,
    5.0, 7.0, 9.0,
    2 * 1.0, 2 * 2.0, 2 * 3.0,
    2 * 2.0, 3 * 2.0 + 1,
    3 * 2.0^2,
    2.0^3, 3 * 2.0^2,
    (cos(3.0) * 3.0 - sin(3.0)) / 3.0^2,
    (cos(3.0) * 3.0 - sin(3.0)) / 3.0^2, 2 * (cos(3.0) * 3.0 - sin(3.0)) / 3.0^2,
    1.0,
]

@testset "a program compiled by juliac --trim" begin
    if !CAN_RUN
        @info "juliac test skipped" VERSION isfile(JULIAC) Sys.iswindows() c_compiler() RELOCATABLE_THUNKS
    else
        mktempdir() do dir
            app = joinpath(dir, "app.jl")
            write(app, APP)
            exe = joinpath(dir, "app")
            build = addenv(
                `$(driver_julia_cmd()) --project=$(Base.active_project()) --startup-file=no $JULIAC --output-exe $exe --experimental --trim=safe --compile-ccallable $app`,
                "JULIA_LOAD_PATH" => join([Base.active_project(), "@stdlib"], Sys.iswindows() ? ";" : ":"),
                build_env()...,
            )
            build_out = IOBuffer()
            build_err = IOBuffer()
            built = success(pipeline(build; stdout = build_out, stderr = build_err))
            if !built
                println(stderr, "juliac failed:\n", String(take!(build_out)), String(take!(build_err)))
            end
            @test built
            if built
                out = IOBuffer()
                err = IOBuffer()
                ran = success(pipeline(`$exe`; stdout = out, stderr = err))
                ran || println(stderr, "the trimmed program failed:\n", String(take!(err)))
                @test ran
                if ran
                    values = parse.(Float64, split(String(take!(out))))
                    @test length(values) == length(EXPECTED)
                    if length(values) == length(EXPECTED)
                        @test values ≈ EXPECTED
                    end
                end
            end
        end
    end
end
