using Enzyme, Test, Logging, SparseArrays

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

# https://github.com/EnzymeAD/Enzyme.jl/issues/4328
@noinline function invoke_base_4328(xs::Number...)
    s = zero(xs[1])
    for x in xs
        s += x * x
    end
    return s
end
invoke_base_4328(x::Float64, xs::Float64...) =
    invoke(invoke_base_4328, Tuple{Vararg{Number}}, x, xs...)

invoke_caller_4328(x) = invoke_base_4328(x, 2x, 3x, 4x)

@static if VERSION >= v"1.12"
    @noinline function invoke_method_base_4328(xs::Number...)
        s = zero(xs[1])
        for x in xs
            s += x * x
        end
        return s
    end
    const INVOKE_METHOD_BASE_4328 = which(invoke_method_base_4328, Tuple{Vararg{Number}})
    invoke_method_base_4328(x::Float64, xs::Float64...) =
        invoke(invoke_method_base_4328, INVOKE_METHOD_BASE_4328, x, xs...)
    invoke_method_caller_4328(x) = invoke_method_base_4328(x, 2x, 3x, 4x)
end

@noinline function invoke_mut_base_4328!(out::AbstractVector, xs::Number...)
    s = zero(xs[1])
    for x in xs
        s += x * x
    end
    out[1] += s
    return nothing
end
invoke_mut_base_4328!(out::Vector{Float64}, x::Float64, xs::Float64...) =
    invoke(invoke_mut_base_4328!, Tuple{AbstractVector, Vararg{Number}}, out, x, xs...)

function invoke_loop_4328(x::Vector{Float64})
    buf = [x[1]]
    out = [0.0]
    for _ in 1:2
        invoke_mut_base_4328!(out, buf[1], 2 * buf[1])
        buf[1] = buf[1] * 2.0
    end
    return out[1]
end

struct InvokeClosure4328
    w::Float64
end
@noinline function (c::InvokeClosure4328)(xs::Number...)
    s = zero(xs[1])
    for x in xs
        s += c.w * x * x
    end
    return s
end
(c::InvokeClosure4328)(x::Float64, xs::Float64...) =
    invoke(c, Tuple{Vararg{Number}}, x, xs...)

@testset "jl_invoke preserves MethodInstance (#4328)" begin
    # k(x) = x^2 + (2x)^2 + (3x)^2 + (4x)^2 = 30 x^2, k'(2) = 120
    @test invoke_caller_4328(2.0) == 120.0
    @test autodiff(Reverse, invoke_caller_4328, Active, Active(2.0)) == ((120.0,),)
    @test autodiff(ReverseWithPrimal, invoke_caller_4328, Active, Active(2.0)) == ((120.0,), 120.0)
    @test autodiff(Forward, invoke_caller_4328, Duplicated(2.0, 1.0)) == (120.0,)
    @test collect(autodiff(Forward, invoke_caller_4328, BatchDuplicated(2.0, (1.0, 2.0)))[1]) == [120.0, 240.0]
    @test autodiff(set_runtime_activity(Reverse), invoke_caller_4328, Active, Active(2.0)) == ((120.0,),)
    @test autodiff(set_runtime_activity(Forward), invoke_caller_4328, Duplicated(2.0, 1.0)) == (120.0,)
    @test autodiff(set_strong_zero(Reverse), invoke_caller_4328, Active, Active(2.0)) == ((120.0,),)
    @test autodiff(set_strong_zero(Forward), invoke_caller_4328, Duplicated(2.0, 1.0)) == (120.0,)

    # Split reverse mode
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(invoke_caller_4328)}, Active, Active{Float64})
    tape, primal, _ = fwd(Const(invoke_caller_4328), Active(2.0))
    @test primal == 120.0
    @test rev(Const(invoke_caller_4328), Active(2.0), 1.0, tape) == ((120.0,),)

    # Batched reverse mode
    function invoke_batch_rev(out, x)
        out[1] = invoke_base_4328(x[1], 2x[1], 3x[1], 4x[1])
        out[2] = 2 * out[1]
        return nothing
    end
    y = [0.0, 0.0]
    dy1, dy2 = [1.0, 0.0], [0.0, 1.0]
    dx1, dx2 = [0.0], [0.0]
    autodiff(Reverse, invoke_batch_rev, Const, BatchDuplicated(y, (dy1, dy2)), BatchDuplicated([2.0], (dx1, dx2)))
    @test dx1[1] ≈ 120.0
    @test dx2[1] ≈ 240.0

    # Mutating invoke inside a loop (checks ModifiedBetween alignment)
    # iter 1: 5 x^2, iter 2: 5 (2x)^2 = 20 x^2 -> total 25 x^2, deriv at x=3 is 150
    x = [3.0]
    dx = [0.0]
    @test invoke_loop_4328(x) == 225.0
    autodiff(Reverse, invoke_loop_4328, Active, Duplicated(x, dx))
    @test dx[1] ≈ 150.0
    @test autodiff(Forward, invoke_loop_4328, Duplicated(x, [1.0]))[1] ≈ 150.0

    # Active callable struct
    c = InvokeClosure4328(3.0)
    dc = Ref(InvokeClosure4328(0.0))
    # w * (x^2 + (2x)^2) = 5 w x^2 -> d/dw = 5 x^2 = 20, d/dx = 10 w x = 60 at w=3, x=2
    @test autodiff(Forward, Duplicated(c, InvokeClosure4328(1.0)), Duplicated(2.0, 0.0), Duplicated(4.0, 0.0)) == (20.0,)
    @test autodiff(Forward, Duplicated(c, InvokeClosure4328(0.0)), Duplicated(2.0, 1.0), Duplicated(4.0, 2.0)) == (60.0,)
    res = autodiff(Reverse, MixedDuplicated(c, dc), Active, Active(2.0), Active(4.0))
    @test dc[].w == 20.0
    @test res[1][1] == 12.0
    @test res[1][2] == 24.0

    @static if VERSION >= v"1.12"
        @test autodiff(Reverse, invoke_method_caller_4328, Active, Active(2.0)) == ((120.0,),)
        @test autodiff(Forward, invoke_method_caller_4328, Duplicated(2.0, 1.0)) == (120.0,)
    end

    # SparseArrays hvcat uses `invoke(hvcat, _base_number_cat.hvcat[2], ...)` on Julia 1.14+
    hvcat_loss(x) = sum([x x^2; 2x 3x])
    @test autodiff(Reverse, hvcat_loss, Active, Active(2.0)) == ((10.0,),)
    @test autodiff(Forward, hvcat_loss, Duplicated(2.0, 1.0)) == (10.0,)
end
