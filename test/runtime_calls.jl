using Enzyme, Test, Logging

@testset "jl_typeof" begin
    # https://github.com/EnzymeAD/Enzyme.jl/issues/2405
    function foo(x)
        @ccall jl_typeof(Ref(x)::Ref{Float64})::Any
        x + 1
    end
    @test autodiff(Reverse, foo, Active(1.0))[1][1] == 1.0
end

# https://github.com/EnzymeAD/Enzyme.jl/issues/3284
cfunc_target(x) = x * x

# Heap allocation forces GC frame/rooting code in the callee, so it reads
# pgcstack: on 1.12+ a dispatch site handed a raw native specsig pointer takes
# that pgcstack out of the swiftself register, which GPUCompiler-emitted
# modules (gcstack_arg = false) do not set.
function cfunc_callback(val::Float64)::Float64
    arr = [val]
    return arr[1] + 1.0
end

@noinline function run_cfunction_3284(x::Float64)
    cfunc = @cfunction(cfunc_callback, Float64, (Float64,))
    return ccall(cfunc, Float64, (Float64,), x)
end

function Enzyme.EnzymeRules.augmented_primal(
        config::Enzyme.EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(cfunc_target)},
        ::Type{<:Active},
        x::Active,
    )
    val = run_cfunction_3284(x.val)
    primal = Enzyme.EnzymeRules.needs_primal(config) ? val : nothing
    return Enzyme.EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function Enzyme.EnzymeRules.reverse(
        config::Enzyme.EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(cfunc_target)},
        ::Active,
        tape,
        x::Active,
    )
    return (1.0,)
end

@testset "cfunction from custom rule (#3284)" begin
    # native execution, so the runtime converter caches the native target
    @test run_cfunction_3284(2.0) == 3.0
    # the rule executes the GPUCompiler-compiled copy of run_cfunction_3284
    @test Enzyme.autodiff(Reverse, cfunc_target, Active(2.0))[1][1] == 1.0
end

@testset "jl_f_current_scope" begin
    function foo_logger(p)
        sol = Logging.with_logger(Logging.current_logger()) do
            p[1] * p[2]
        end
        return sol
    end
    g = Enzyme.gradient(set_runtime_activity(Reverse), foo_logger, [2.0, 3.0])[1]
    @test g ≈ [3.0, 2.0]
end

# https://github.com/EnzymeAD/Enzyme.jl/issues/3858
donotdelete_f(x) = (y = x .^ 2; Base.donotdelete(y); sum(y))

@testset "jl_f_donotdelete" begin
    x = [1.0, 2.0]
    dx = zero(x)
    autodiff(Reverse, donotdelete_f, Active, Duplicated(x, dx))
    @test dx ≈ [2.0, 4.0]
    @test autodiff(Forward, donotdelete_f, Duplicated(x, [1.0, 0.0]))[1] ≈ 2.0
end


# A deprecated method warns through `Base.depwarn`, which on Julia 1.13 reaches
# `jl_eval_globalref` (via `invokelatest_gr`).
depwarn_new_scale(x) = 2x
Base.@deprecate depwarn_old_scale(x) depwarn_new_scale(x)
depwarn_f(x) = depwarn_old_scale(x[1]) * x[1]

@testset "Deprecated call" begin
    if Base.JLOptions().depwarn != 2
        x = [3.0]
        dx = zero(x)
        autodiff(set_runtime_activity(Reverse), depwarn_f, Active, Duplicated(x, dx))
        @test dx ≈ [12.0]
    end
end

# https://github.com/EnzymeAD/Enzyme.jl/issues/3821
struct CFuncParams3821
    a::Float64
    cache::Vector{Float64}
end

function cfunc_callback_3821(
        du::Vector{Float64},
        u::Vector{Float64},
        p::CFuncParams3821,
        t::Float64,
    )::Cvoid
    p.cache .= p.a .* u
    du .= .-p.cache
    return nothing
end

mutable struct MiniFuncWrapper3821{P}
    ptr::Ptr{Cvoid}
    u0::Vector{Float64}
    p::P
end

function make_wrapper_3821(u0::Vector{Float64}, p::CFuncParams3821)
    ptr = @cfunction(
        cfunc_callback_3821,
        Cvoid,
        (Ref{Vector{Float64}}, Ref{Vector{Float64}}, Ref{CFuncParams3821}, Float64)
    )
    return MiniFuncWrapper3821(ptr, u0, p)
end

function step_wrapper_3821!(
        du::Vector{Float64},
        w::MiniFuncWrapper3821{CFuncParams3821},
    )
    ccall(
        w.ptr,
        Cvoid,
        (Ref{Vector{Float64}}, Ref{Vector{Float64}}, Ref{CFuncParams3821}, Float64),
        du,
        w.u0,
        w.p,
        0.0,
    )
    return nothing
end

function loss_3821(u0::Vector{Float64}, p::CFuncParams3821)
    w = make_wrapper_3821(u0, p)
    du = similar(u0)
    for _ in 1:2
        step_wrapper_3821!(du, w)
    end
    return sum(abs2, du)
end

@testset "Augmented cfunction wrapper with julia.get_pgcstack_or_new (#3821)" begin
    u0 = [1.0, 2.0]
    p = CFuncParams3821(1.5, zeros(2))
    du0 = zero(u0)
    dp = Ref(Enzyme.make_zero(p))
    autodiff(Reverse, loss_3821, Active, Duplicated(u0, du0), MixedDuplicated(p, dp))
    @test du0 ≈ [4.5, 9.0]
    @test dp[].a ≈ 15.0
end

function iddict_vec_sum(x::Vector{Float64})
    cache = IdDict{Any, Any}()
    k = :val
    v = get!(cache, k) do
        x .^ 2
    end
    return sum(cache[k]::Vector{Float64}) + sum(v::Vector{Float64})
end

function iddict_scalar_sum(x::Float64, y::Float64)
    cache = IdDict{Any, Any}()
    cache[:a] = x^2
    cache[:b] = y^3
    return (get(cache, :a, 0.0)::Float64) + (get(cache, :b, 0.0)::Float64) + (get(cache, :missing, 0.0)::Float64)
end

# The default is `nothing`: a freshly allocated array would be constant memory that is
# returned to a differentiable variable, which is an error on Julia 1.10 and 1.11.
function iddict_existing_lookup(d::IdDict{Any, Any}, k::Symbol)
    v = get(d, k, nothing)
    return v === nothing ? 0.0 : sum(v::Vector{Float64})
end

@testset "Forward-mode jl_eqtable_get and jl_eqtable_put (IdDict)" begin
    x = [1.0, 2.0, 3.0]
    dx = [1.0, 0.5, -1.0]
    for rta in (false, true)
        @test autodiff(set_runtime_activity(Forward, rta), iddict_vec_sum, Duplicated, Duplicated(x, dx))[1] ≈ sum(4 .* x .* dx)

        d1 = [1.0, 0.0, 0.0]
        d2 = [0.0, 1.0, 2.0]
        bres = autodiff(set_runtime_activity(Forward, rta), iddict_vec_sum, BatchDuplicated, BatchDuplicated(x, (d1, d2)))[1]
        @test bres[1] ≈ 4 * x[1]
        @test bres[2] ≈ sum(4 .* x .* d2)

        @test autodiff(set_runtime_activity(Forward, rta), iddict_scalar_sum, Duplicated, Duplicated(3.0, 1.0), Duplicated(2.0, 0.5))[1] ≈ 6.0 + 12.0 * 0.5
        sres = autodiff(set_runtime_activity(Forward, rta), iddict_scalar_sum, BatchDuplicated, BatchDuplicated(3.0, (1.0, 0.0)), BatchDuplicated(2.0, (0.0, 1.0)))[1]
        @test sres[1] ≈ 6.0
        @test sres[2] ≈ 12.0
    end

    # Existing IdDict passed in: active and runtime-inactive
    v = [2.0, 5.0]
    dv = [1.0, 3.0]
    d = IdDict{Any, Any}(:k => v)
    dd = IdDict{Any, Any}(:k => dv)
    @test autodiff(set_runtime_activity(Forward, true), iddict_existing_lookup, Duplicated, Duplicated(d, dd), Const(:k))[1] ≈ 4.0
    @test autodiff(set_runtime_activity(Forward, true), iddict_existing_lookup, Duplicated, Duplicated(d, d), Const(:k))[1] == 0.0
    @test autodiff(set_runtime_activity(Forward, true), iddict_existing_lookup, Duplicated, Duplicated(d, dd), Const(:other))[1] == 0.0

    # Reverse mode still works for mutable values in IdDict
    dxr = zero(x)
    autodiff(Reverse, iddict_vec_sum, Active, Duplicated(x, dxr))
    @test dxr ≈ 4 .* x
end
