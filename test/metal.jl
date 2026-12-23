using Metal
using Enzyme
using Test

function fun_cpu!(A, B, a)
    for ix in axes(A, 1)
        A[ix] += a * B[ix] * Float32(100.65)
    end
    return nothing
end

function fun_gpu!(A, B, a)
    ix = Metal.thread_position_in_grid_1d()
    A[ix] += a * B[ix] * Float32(100.65)
    return nothing
end

# `tape_type` with a Metal parent job gives the tape of the derivative that a kernel then compiles with
# `autodiff_deferred_thunk` (KernelAbstractions' pattern; the twin of "tape_type with a CUDA parent job,
# as the kernel's derivative" in cuda.jl). The parent job is built from Metal.jl's compiler config.
function exp_store!(x, y)
    x[1] = exp(y[1]) * y[1]
    return nothing
end
const exp_tape_mode = ReverseSplitModified(ReverseSplitWithPrimal, Val((true, true, true)))
function exp_aug!(tape, x, dx, y, dy, ::Val{TT}) where {TT}
    fwd, _ = autodiff_deferred_thunk(
        exp_tape_mode, TT, Const{typeof(exp_store!)}, Const{Nothing},
        Duplicated{typeof(x)}, Duplicated{typeof(y)}
    )
    tape[1] = fwd(Const(exp_store!), Duplicated(x, dx), Duplicated(y, dy))[1]
    return nothing
end
function exp_rev!(tape, x, dx, y, dy, ::Val{TT}) where {TT}
    _, rev = autodiff_deferred_thunk(
        exp_tape_mode, TT, Const{typeof(exp_store!)}, Const{Nothing},
        Duplicated{typeof(x)}, Duplicated{typeof(y)}
    )
    rev(Const(exp_store!), Duplicated(x, dx), Duplicated(y, dy), tape[1])
    return nothing
end
@testset "tape_type with a Metal parent job, as the kernel's derivative" begin
    GPUCompiler = Enzyme.Compiler.GPUCompiler
    mi = GPUCompiler.methodinstance(typeof(() -> return), Tuple{})
    job = GPUCompiler.CompilerJob(mi, Metal.compiler_config(Metal.device()))
    TT = Enzyme.tape_type(
        job, exp_tape_mode, Const{typeof(exp_store!)}, Const{Nothing},
        Duplicated{MtlDeviceVector{Float32, 1}}, Duplicated{MtlDeviceVector{Float32, 1}}
    )
    x = Metal.zeros(Float32, 1); dx = Metal.ones(Float32, 1); y = MtlArray(Float32[0.7]); dy = Metal.zeros(Float32, 1)
    tape = MtlArray{TT}(undef, 1)
    Metal.@sync @metal exp_aug!(tape, x, dx, y, dy, Val(TT))
    Metal.@sync @metal exp_rev!(tape, x, dx, y, dy, Val(TT))
    @test Array(dy)[1] ≈ exp(0.7f0) * 1.7f0
end

function ∇_fun_cpu!(A, Ā, B, B̄, a)
    Enzyme.autodiff_deferred(Reverse, Const(fun_cpu!), Const, DuplicatedNoNeed(A, Ā), DuplicatedNoNeed(B, B̄), Const(a))
    return nothing
end

function ∇_fun_gpu!(A_d, Ā_d, B_d, B̄_d, a)
    Enzyme.autodiff_deferred(Reverse, Const(fun_gpu!), Const, Duplicated(A_d, Ā_d), Duplicated(B_d, B̄_d), Const(a))
    return nothing
end

@testset "Metal autodiff" begin
    N = 16

    A = rand(Float32, N)
    B = rand(Float32, N)
    a = Float32(6.5)

    A_d = MtlArray(copy(A))
    B_d = MtlArray(copy(B))

    Ā = ones(Float32, size(A))
    B̄ = ones(Float32, size(B))
    Ā_d = Metal.ones(Float32, size(A_d))
    B̄_d = Metal.ones(Float32, size(B_d))

    ∇_fun_cpu!(A, Ā, B, B̄, a)

    @sync @metal threads = N groups = 1 ∇_fun_gpu!(A_d, Ā_d, B_d, B̄_d, a)

    @test Array(Ā_d) ≈ Ā
    @test Array(B̄_d) ≈ B̄

end

@testset "frozen compiler world" begin
    ext = Base.get_extension(Enzyme, :EnzymeMetalExt)
    @test ext !== nothing
    GPUCompiler = Enzyme.Compiler.GPUCompiler
    @static if isdefined(Enzyme.Compiler.GPUCompiler, :FrozenWorld)
        w_ext = Base.@atomic :acquire ext.initialization_world.world
        w_cpu = Base.@atomic :acquire Enzyme.Compiler.initialization_world.world
        @test w_ext != 0
        @test w_ext >= w_cpu
        f = () -> return
        mi = GPUCompiler.methodinstance(typeof(f), Tuple{})
        parent_job = GPUCompiler.CompilerJob(mi, Metal.compiler_config(Metal.device()))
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
