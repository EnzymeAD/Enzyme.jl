module PrimalStubTests

using Enzyme
using Enzyme.EnzymeRules
using Test

# Helper called only from the primal body of `stub_primal_scalar`. When primal stubbing
# is active on Julia 1.12+, Enzyme's interpreter should not infer or emit this helper.
@noinline _primal_only_sentinel(x::Float64) = sin(x) + cos(x) + 1.0

@noinline function stub_primal_scalar(x::Float64)
    return x * x + 0.0 * _primal_only_sentinel(x)
end
EnzymeRules.has_readonly_rule(::typeof(stub_primal_scalar), ::Float64) = true

@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(stub_primal_scalar)},
        ::Type{<:Active},
        x::Active{Float64},
    )
    primal = EnzymeRules.needs_primal(config) ? func.val(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, x.val)
end

@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(stub_primal_scalar)},
        dret::Active{Float64},
        tape::Float64,
        ::Active{Float64},
    )
    return (10.0 * 2.0 * tape * dret.val,)
end

@noinline function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(stub_primal_scalar)},
        RT::Type{<:Union{Duplicated, DuplicatedNoNeed}},
        x::Duplicated{Float64},
    )
    dval = 10.0 * 2.0 * x.val * x.dval
    return RT <: DuplicatedNoNeed ? dval : Duplicated(func.val(x.val), dval)
end

call_active_scalar(x) = stub_primal_scalar(x) + 1.0
call_inactive_scalar(x, c) = x * stub_primal_scalar(c)

# Return-ABI shapes for inactive calls through stubbed custom-ruled primals:
# boxed Vector, sret+returnRoots Tuple, and small Union.
@noinline function stub_primal_boxed(c::Float64)
    return Float64[c, 2.0 * c]
end
@noinline function stub_primal_sret_roots(c::Float64)
    return (c * c, Float64[c + 1.0])
end
@noinline function stub_primal_union(c::Float64)
    return c > 0.0 ? c * 3.0 : nothing
end

for fn in (stub_primal_boxed, stub_primal_sret_roots, stub_primal_union)
    @eval begin
        EnzymeRules.has_readonly_rule(::typeof($fn), ::Float64) = true
        @noinline function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfig,
                func::Const{typeof($fn)},
                ::Type{RT},
                args::Annotation...,
            ) where {RT}
            error("active custom rule should not be invoked for inactive call to ", $fn)
        end
        @noinline function EnzymeRules.reverse(
                config::EnzymeRules.RevConfig,
                ::Const{typeof($fn)},
                dret,
                tape,
                args::Annotation...,
            )
            error("active reverse rule should not be invoked for inactive call to ", $fn)
        end
    end
end

# Void/mutating custom-ruled primal (active call exercises Void return ABI, and a
# `Const` return `autodiff` exercises stubbing directly through GPUCompiler's
# interpreter without `primal_return_type_world` pre-populating the cache).
@noinline _const_ret_sentinel(x::Float64) = cos(x) + 2.0
@noinline function stub_primal_void!(out::Vector{Float64}, x::Vector{Float64})
    out[1] = 2.0 * x[1] + 0.0 * _const_ret_sentinel(x[1])
    return nothing
end
@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(stub_primal_void!)},
        ::Type{Const{Nothing}},
        out::Duplicated{Vector{Float64}},
        x::Duplicated{Vector{Float64}},
    )
    func.val(out.val, x.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end
@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(stub_primal_void!)},
        ::Type{Const{Nothing}},
        tape,
        out::Duplicated{Vector{Float64}},
        x::Duplicated{Vector{Float64}},
    )
    x.dval[1] += 10.0 * 2.0 * out.dval[1]
    out.dval[1] = 0.0
    return (nothing, nothing)
end

function use_active_void(x)
    out = zeros(1)
    stub_primal_void!(out, x)
    return out[1]
end
function use_active_void_const!(out, x)
    stub_primal_void!(out, x)
    return nothing
end
function use_inactive_boxed(x, c)
    v = stub_primal_boxed(c)
    return x * (v[1] + v[2])
end
function use_inactive_sret_roots(x, c)
    a, v = stub_primal_sret_roots(c)
    return x * (a + v[1])
end
# Promote the stubbed `sret`+`returnRoots` stack slot to heap (`malloc` for the
# untracked half on Julia 1.12+) by passing the returned aggregate by-ref to a
# `@noinline` inactive helper across an active reverse-mode loop.
@noinline _read_sret_plan_scalar(p::Tuple{Float64, Vector{Float64}}) = p[1]
@noinline _read_sret_plan_vec(p::Tuple{Float64, Vector{Float64}}) = p[2]
EnzymeRules.inactive(::typeof(_read_sret_plan_scalar), args...) = nothing
EnzymeRules.inactive(::typeof(_read_sret_plan_vec), args...) = nothing
@noinline function use_inactive_sret_roots_cached_inner(x::Vector{Float64}, c::Float64)
    p = stub_primal_sret_roots(c)
    y = similar(x)
    s = _read_sret_plan_scalar(p)
    v = _read_sret_plan_vec(p)
    for i in eachindex(y, x)
        y[i] = x[i] * s + v[1]
    end
    return y
end
@noinline use_inactive_sret_roots_cached(x, c) = sum(use_inactive_sret_roots_cached_inner(x, c))
function use_inactive_union(x, c)
    u = stub_primal_union(c)
    return u === nothing ? -x : x * u
end

# Nested differentiation (Forward over Reverse) through a surviving inactive call to an
# rrule-only function: inner Reverse leaves the call inactive (binding to native specptr),
# and outer Forward must materialize its real body via `materialize_native_invokes!`.
@noinline function rrule_only_inactive_inner(c::Float64)
    return c * c * c
end
EnzymeRules.has_readonly_rule(::typeof(rrule_only_inactive_inner), ::Float64) = true
@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(rrule_only_inactive_inner)},
        ::Type{<:Active},
        c::Active{Float64},
    )
    primal = EnzymeRules.needs_primal(config) ? func.val(c.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, c.val)
end
@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(rrule_only_inactive_inner)},
        dret::Active{Float64},
        tape::Float64,
        ::Active{Float64},
    )
    return (3.0 * tape * tape * dret.val,)
end

inner_uses_const_c(x, c) = x * rrule_only_inactive_inner(c)
# Inner reverse differentiates wrt `x` while `c` is Const, returning `rrule_only_inactive_inner(c)`.
outer_grad_wrt_c(c) = autodiff_deferred(Reverse, Const(inner_uses_const_c), Active, Active(1.0), Const(c))[1][1]
# Nested Forward-over-Reverse where the inner inactive call also has a forward rule
# (exercises `materialize_native_invokes!` + `handleCustom` stripping `:alwaysinline`).
outer_grad_with_frule(c) = autodiff(Reverse, call_inactive_scalar, Active, Active(1.0), Const(c))[1][1]

# Method redefinition invalidation test for stubbed custom-ruled primals.
@noinline stub_redef_target(c::Float64) = 2.0 * c
EnzymeRules.has_readonly_rule(::typeof(stub_redef_target), ::Float64) = true
@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(stub_redef_target)},
        ::Type{<:Active},
        c::Active{Float64},
    )
    primal = EnzymeRules.needs_primal(config) ? func.val(c.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end
@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(stub_redef_target)},
        dret::Active{Float64},
        tape,
        ::Active{Float64},
    )
    return (2.0 * dret.val,)
end
use_redef_inactive(x, c) = x * stub_redef_target(c)

# All-boxed arguments + boxed return ABI (active and inactive).
@noinline stub_primal_all_boxed(v::Vector{Float64})::Vector{Float64} = 2.0 .* v
EnzymeRules.has_readonly_rule(::typeof(stub_primal_all_boxed), ::Vector{Float64}) = true
@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(stub_primal_all_boxed)},
        ::Type{Duplicated{Vector{Float64}}},
        v::Duplicated{Vector{Float64}},
    )
    primal = func.val(v.val)
    dret = zero(primal)
    return EnzymeRules.AugmentedReturn(primal, dret, dret)
end
@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(stub_primal_all_boxed)},
        ::Type{Duplicated{Vector{Float64}}},
        dret::Vector{Float64},
        v::Duplicated{Vector{Float64}},
    )
    v.dval .+= 10.0 .* dret
    return (nothing,)
end
use_all_boxed_active(v) = sum(stub_primal_all_boxed(v))
use_all_boxed_inactive(x, v) = x * sum(stub_primal_all_boxed(v))

# Const-prop / semi-concrete-eval bailout on pure custom-ruled function with a constant arg.
@noinline stub_semi_const(x::Float64, flag::Bool) = flag ? x * x : x + 1.0
@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(stub_semi_const)},
        ::Type{<:Active},
        x::Active{Float64},
        flag::Const{Bool},
    )
    primal = EnzymeRules.needs_primal(config) ? func.val(x.val, flag.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, (x.val, flag.val))
end
@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(stub_semi_const)},
        dret::Active{Float64},
        tape::Tuple{Float64, Bool},
        ::Active{Float64},
        ::Const{Bool},
    )
    xv, fv = tape
    return (fv ? 10.0 * 2.0 * xv * dret.val : 10.0 * dret.val, nothing)
end
@noinline function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(stub_semi_const)},
        ::Type{<:Duplicated},
        x::Duplicated{Float64},
        flag::Const{Bool},
    )
    primal = func.val(x.val, flag.val)
    dval = flag.val ? 10.0 * 2.0 * x.val * x.dval : 10.0 * x.dval
    return Duplicated(primal, dval)
end
call_semi_const(x) = stub_semi_const(x, true) + stub_semi_const(x, false)
# Constants can also reach a stubbed call through a foldable wrapper: a default argument,
# a keyword default, or a literal forwarded by a helper. Semi-concrete interpretation of
# the wrapper must not descend into the stub's placeholder source via `concrete_eval_invoke`.
semi_default(x, flag = true) = stub_semi_const(x, flag) + 1.0
semi_keyword(x; flag = true) = stub_semi_const(x, flag) + 1.0
semi_wrapper(x, flag) = stub_semi_const(x, flag) + 1.0
semi_literal(x) = semi_wrapper(x, true)
# An `invoke` call site gets no `NoInlineCallInfo`, and a call-site `@inline` overrides
# the stub's inlining cost; `src_inlining_policy` must still refuse to inline the stub.
semi_inline_invoke(x, flag) = (@inline @invoke stub_semi_const(x::Float64, flag::Bool)) + 1.0
semi_inline_invoke_const(x) = (@inline @invoke stub_semi_const(x::Float64, true::Bool)) + 1.0

# Callee redefinition changing the inferred return type of an active top-level stubbed function.
@noinline stub_rt_callee(x::Float64) = 2.0 * x
@noinline stub_rt_outer(x::Float64) = stub_rt_callee(x)
@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(stub_rt_outer)},
        ::Type{RT},
        x::Active{Float64},
    ) where {RT <: Active}
    primal = EnzymeRules.needs_primal(config) ? func.val(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, x.val)
end
@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(stub_rt_outer)},
        dret::Active,
        tape::Float64,
        ::Active{Float64},
    )
    return (Float64(7.0 * dret.val),)
end

@testset "Custom-rule primal stubbing" begin
    # Active calls (callee and top-level root, Reverse and Forward, scalar and Void)
    @test autodiff(Reverse, call_active_scalar, Active, Active(3.0))[1][1] == 60.0
    @test autodiff(ForwardWithPrimal, call_active_scalar, Duplicated(3.0, 1.0)) == (60.0, 10.0)
    @test autodiff(Reverse, stub_primal_scalar, Active, Active(3.0))[1][1] == 60.0
    @test autodiff(ForwardWithPrimal, stub_primal_scalar, Duplicated(3.0, 1.0)) == (60.0, 9.0)
    # Const-return autodiff skips `primal_return_type_world`, exercising stubbing directly
    # through GPUCompiler's interpreter (whose default view wraps `GLOBAL_METHOD_TABLE`).
    out_c, dout_c, dx_c = [0.0], [1.0], [0.0]
    autodiff(Reverse, use_active_void_const!, Const, Duplicated(out_c, dout_c), Duplicated([3.0], dx_c))
    @test dx_c[1] == 20.0
    if Enzyme.Compiler.host_stub_custom_rules()
        w_c = Base.get_world_counter()
        interp_c = Enzyme.Compiler.primal_interp_world(Reverse, w_c)
        mi_void = first(Base.method_instances(stub_primal_void!, Tuple{Vector{Float64}, Vector{Float64}}, w_c))
        ci_void = Core.Compiler.get(Core.Compiler.code_cache(interp_c), mi_void, nothing)
        @test ci_void isa Core.CodeInstance && Enzyme.Compiler.Interpreter.is_custom_rule_stub_ci(ci_void)
        mi_cs = first(Base.method_instances(_const_ret_sentinel, Tuple{Float64}, w_c))
        @test Core.Compiler.get(Core.Compiler.code_cache(interp_c), mi_cs, nothing) === nothing
    end
    dx = [0.0]
    autodiff(Reverse, use_active_void, Active, Duplicated([3.0], dx))
    @test dx[1] == 20.0

    # Verify the primal body was actually stubbed where Enzyme stubs (Julia 1.12+ with
    # GPUCompiler 2): `stub_primal_scalar` has a stub CodeInstance in Enzyme's cache and
    # `_primal_only_sentinel` was never inferred or emitted into the pre-Enzyme module.
    if Enzyme.Compiler.host_stub_custom_rules()
        w = Base.get_world_counter()
        interp = Enzyme.Compiler.primal_interp_world(Reverse, w)
        mi_stub = first(Base.method_instances(stub_primal_scalar, Tuple{Float64}, w))
        ci_stub = Core.Compiler.get(Core.Compiler.code_cache(interp), mi_stub, nothing)
        @test ci_stub isa Core.CodeInstance && Enzyme.Compiler.Interpreter.is_custom_rule_stub_ci(ci_stub)
        mi_sent = first(Base.method_instances(_primal_only_sentinel, Tuple{Float64}, w))
        @test Core.Compiler.get(Core.Compiler.code_cache(interp), mi_sent, nothing) === nothing

        pre_ir = sprint() do io
            Enzyme.Compiler.enzyme_code_llvm(
                io, call_active_scalar, Active, Tuple{Active{Float64}};
                run_enzyme = false, raw = true, dump_module = true,
            )
        end
        @test !occursin("_primal_only_sentinel", pre_ir)
    end

    # Inactive calls across ABI shapes execute native specptr directly.
    @test autodiff(Reverse, call_inactive_scalar, Active, Active(2.0), Const(3.0))[1][1] == 9.0
    @test autodiff(ForwardWithPrimal, call_inactive_scalar, Duplicated(2.0, 1.0), Const(3.0)) == (9.0, 18.0)
    @test autodiff(Reverse, use_inactive_boxed, Active, Active(5.0), Const(4.0))[1][1] == 12.0
    @test autodiff(Reverse, use_inactive_sret_roots, Active, Active(5.0), Const(4.0))[1][1] == 21.0
    dx_cached = zeros(2)
    autodiff(Reverse, use_inactive_sret_roots_cached, Active, Duplicated([2.0, 3.0], dx_cached), Const(4.0))
    @test dx_cached == [16.0, 16.0]
    @test autodiff(Reverse, use_inactive_union, Active, Active(5.0), Const(4.0))[1][1] == 12.0
    @test autodiff(Reverse, use_inactive_union, Active, Active(5.0), Const(-1.0))[1][1] == -1.0

    # Nested Forward-over-Reverse through a surviving inactive stubbed call (both when the
    # outer mode differentiates through the materialized primal and when it hits an frule).
    @test outer_grad_wrt_c(2.0) == 8.0
    @test autodiff(Forward, outer_grad_wrt_c, Duplicated(2.0, 1.0))[1] ≈ 12.0
    @test outer_grad_with_frule(3.0) == 9.0
    @test autodiff(Forward, outer_grad_with_frule, Duplicated(3.0, 1.0))[1] ≈ 60.0

    # All-boxed arguments + boxed return (both active and inactive).
    dv_boxed = zeros(2)
    autodiff(Reverse, use_all_boxed_active, Active, Duplicated([1.0, 2.0], dv_boxed))
    @test dv_boxed == [10.0, 10.0]
    @test autodiff(Reverse, use_all_boxed_inactive, Active, Active(3.0), Const([1.0, 2.0]))[1][1] == 6.0

    # Const-prop / semi-concrete-eval bailout keeps custom rule active for constant args.
    @test autodiff(Reverse, call_semi_const, Active, Active(3.0))[1][1] == 70.0

    # Constants reaching a stubbed call through foldable wrappers (default arg, keyword
    # default, literal wrapper): pre-check inferred return type first so a regression fails
    # cleanly instead of trapping on `unreachable`.
    for mode in (Reverse, Forward)
        semi_inferred = Any[
            Enzyme.Compiler.primal_return_type_world(mode, Base.get_world_counter(), typeof(f), Tuple{Float64})
                for f in (semi_default, semi_keyword, semi_literal)
        ]
        @test all(==(Float64), semi_inferred)
        if all(==(Float64), semi_inferred)
            if mode === Reverse
                @test autodiff(Reverse, semi_default, Active, Active(3.0))[1][1] == 60.0
                @test autodiff(ReverseWithPrimal, semi_default, Active, Active(3.0)) == ((60.0,), 10.0)
                @test autodiff(Reverse, semi_keyword, Active, Active(3.0))[1][1] == 60.0
                @test autodiff(Reverse, semi_literal, Active, Active(3.0))[1][1] == 60.0
            else
                @test autodiff(ForwardWithPrimal, semi_default, Duplicated(3.0, 1.0)) == (60.0, 10.0)
                @test autodiff(ForwardWithPrimal, semi_keyword, Duplicated(3.0, 1.0)) == (60.0, 10.0)
                @test autodiff(ForwardWithPrimal, semi_literal, Duplicated(3.0, 1.0)) == (60.0, 10.0)
            end
        end
    end

    # Forced inline of `@invoke` must not inline the stub placeholder (keeps the call and
    # applies the custom rule where stubbing is enabled).
    if Enzyme.Compiler.host_stub_custom_rules()
        @test autodiff(Reverse, semi_inline_invoke, Active, Active(3.0), Const(true))[1][1] == 60.0
        @test autodiff(Reverse, semi_inline_invoke_const, Active, Active(3.0))[1][1] == 60.0
    end

    # Redefining the primal method (or a callee that changes its return type) invalidates the
    # stubbed CodeInstance (Julia 1.12+ integrated cache; 1.10's private GPUCompiler CodeCache
    # does not track method redefs).
    @static if VERSION >= v"1.12-"
        @test autodiff(Reverse, use_redef_inactive, Active, Active(1.0), Const(3.0))[1][1] == 6.0
        @eval @noinline stub_redef_target(c::Float64) = 5.0 * c
        @test Base.invokelatest(() -> autodiff(Reverse, use_redef_inactive, Active, Active(1.0), Const(3.0))[1][1]) == 15.0

        @test autodiff(ReverseWithPrimal, stub_rt_outer, Active, Active(3.0)) === ((7.0,), 6.0)
        @eval @noinline stub_rt_callee(x::Float64) = Float32(5.0 * x)
        @test Base.invokelatest(() -> autodiff(ReverseWithPrimal, stub_rt_outer, Active, Active(3.0))) === ((7.0,), 15.0f0)
    end
end

# --- Inactive and inactive_noinl stubbing fixtures ---

@noinline _inactive_only_sentinel(x::Float64) = 3.0 * x + 2.0
@noinline _inactive_noinl_sentinel(x::Float64) = 4.0 * x + 1.0

@noinline stub_inactive_scalar(x::Float64) = _inactive_only_sentinel(x)
EnzymeRules.inactive(::typeof(stub_inactive_scalar), ::Float64) = nothing

@noinline stub_inactive_boxed(x::Float64) = Float64[x + 1.0, 2.0 * x]
EnzymeRules.inactive(::typeof(stub_inactive_boxed), ::Float64) = nothing

@noinline stub_inactive_sret_roots(x::Float64) = (2.0 * x, Float64[x + 3.0])
EnzymeRules.inactive(::typeof(stub_inactive_sret_roots), ::Float64) = nothing

@noinline stub_inactive_union(x::Float64) = x > 0 ? 3.0 * x : nothing
EnzymeRules.inactive(::typeof(stub_inactive_union), ::Float64) = nothing

const _INACTIVE_VOID_SINK = Ref{Float64}(0.0)
@noinline function stub_inactive_void!(x::Float64)
    _INACTIVE_VOID_SINK[] = _inactive_only_sentinel(x)
    return nothing
end
EnzymeRules.inactive(::typeof(stub_inactive_void!), ::Float64) = nothing

@noinline stub_inactive_noinl_scalar(x::Float64) = _inactive_noinl_sentinel(x)
EnzymeRules.inactive_noinl(::typeof(stub_inactive_noinl_scalar), ::Float64) = nothing

# Small inlineable `inactive_noinl` function: must stay `:inline` (not stubbed).
stub_inactive_noinl_small(x::Float64) = floor(Int, 2.0 * x + 5.0)
EnzymeRules.inactive_noinl(::typeof(stub_inactive_noinl_small), ::Float64) = nothing

call_stub_inactive_scalar(x) = x + stub_inactive_scalar(x)
call_stub_inactive_boxed(x) = x * sum(stub_inactive_boxed(x))
function call_stub_inactive_sret_roots(x)
    a, v = stub_inactive_sret_roots(x)
    return x * (a + v[1])
end
function call_stub_inactive_union(x)
    r = stub_inactive_union(x)
    return r === nothing ? -x : x * r
end
function call_stub_inactive_void(x)
    stub_inactive_void!(x)
    return 5.0 * x
end
call_stub_inactive_noinl(x) = x + stub_inactive_noinl_scalar(x)
call_stub_inactive_noinl_small(x) = x + Float64(stub_inactive_noinl_small(x))

# Foldable wrappers and call-site `@inline @invoke` over stubbed inactive functions.
semi_inactive_default(x, y = 2.0) = x + stub_inactive_scalar(y)
semi_inactive_inline_invoke(x, flag) = x + (flag ? @inline(@invoke stub_inactive_scalar(x::Float64)) : 0.0)
semi_inactive_noinl_default(x, y = 2.0) = x + stub_inactive_noinl_scalar(y)

# Nested Forward-over-Reverse through stubbed `inactive` and `inactive_noinl` callees.
nested_inactive_inner(x, c) = x * stub_inactive_scalar(c)
nested_inactive_outer(c) = autodiff(Reverse, nested_inactive_inner, Active, Active(1.0), Const(c))[1][1]
nested_inactive_noinl_inner(x, c) = x * stub_inactive_noinl_scalar(c)
nested_inactive_noinl_outer(c) = autodiff(Reverse, nested_inactive_noinl_inner, Active, Active(1.0), Const(c))[1][1]

# Targets for `inactive_noinl` rule addition invalidation and method redefinition.
@noinline stub_late_inactive_noinl(x::Float64) = 3.0 * x
call_late_inactive_noinl(x) = x + stub_late_inactive_noinl(x)

@noinline stub_inactive_redef(x::Float64) = 2.0 * x
EnzymeRules.inactive(::typeof(stub_inactive_redef), ::Float64) = nothing
call_inactive_redef(x) = x * stub_inactive_redef(x)

@testset "Inactive and inactive_noinl stubbing" begin
    # Callee and top-level root (Reverse & ForwardWithPrimal)
    @test autodiff(ReverseWithPrimal, call_stub_inactive_scalar, Active, Active(3.0)) == ((1.0,), 14.0)
    @test autodiff(ForwardWithPrimal, call_stub_inactive_scalar, Duplicated(3.0, 1.0)) == (1.0, 14.0)
    @test autodiff(ReverseWithPrimal, stub_inactive_scalar, Active, Active(3.0)) == ((0.0,), 11.0)
    @test autodiff(ForwardWithPrimal, stub_inactive_scalar, Duplicated(3.0, 1.0)) == (0.0, 11.0)

    @test autodiff(ReverseWithPrimal, call_stub_inactive_noinl, Active, Active(3.0)) == ((1.0,), 16.0)
    @test autodiff(ForwardWithPrimal, call_stub_inactive_noinl, Duplicated(3.0, 1.0)) == (1.0, 16.0)
    @test autodiff(ReverseWithPrimal, stub_inactive_noinl_scalar, Active, Active(3.0)) == ((0.0,), 13.0)
    @test autodiff(ForwardWithPrimal, stub_inactive_noinl_scalar, Duplicated(3.0, 1.0)) == (0.0, 13.0)

    # Inlineable `inactive_noinl` still works and stays `:inline` (not stubbed).
    @test autodiff(ReverseWithPrimal, call_stub_inactive_noinl_small, Active, Active(3.0)) == ((1.0,), 14.0)
    @test autodiff(ForwardWithPrimal, call_stub_inactive_noinl_small, Duplicated(3.0, 1.0)) == (1.0, 14.0)

    # Return ABI shapes & void side-effect
    @test autodiff(ReverseWithPrimal, call_stub_inactive_boxed, Active, Active(2.0)) == ((7.0,), 14.0)
    @test autodiff(ReverseWithPrimal, call_stub_inactive_sret_roots, Active, Active(2.0)) == ((9.0,), 18.0)
    @test autodiff(ReverseWithPrimal, call_stub_inactive_union, Active, Active(2.0)) == ((6.0,), 12.0)
    @test autodiff(ReverseWithPrimal, call_stub_inactive_union, Active, Active(-2.0)) == ((-1.0,), 2.0)
    _INACTIVE_VOID_SINK[] = 0.0
    @test autodiff(ReverseWithPrimal, call_stub_inactive_void, Active, Active(4.0)) == ((5.0,), 20.0)
    @test _INACTIVE_VOID_SINK[] == 14.0

    # Verify bodies were stubbed where host stubbing is enabled, while small `inactive_noinl` was not.
    if Enzyme.Compiler.host_stub_custom_rules()
        w = Base.get_world_counter()
        interp = Enzyme.Compiler.primal_interp_world(Reverse, w)
        for fn in (stub_inactive_scalar, stub_inactive_noinl_scalar)
            mi = first(Base.method_instances(fn, Tuple{Float64}, w))
            ci = Core.Compiler.get(Core.Compiler.code_cache(interp), mi, nothing)
            @test ci isa Core.CodeInstance && Enzyme.Compiler.Interpreter.is_custom_rule_stub_ci(ci)
        end
        for sent in (_inactive_only_sentinel, _inactive_noinl_sentinel)
            mi_s = first(Base.method_instances(sent, Tuple{Float64}, w))
            @test Core.Compiler.get(Core.Compiler.code_cache(interp), mi_s, nothing) === nothing
        end

        mi_small = first(Base.method_instances(stub_inactive_noinl_small, Tuple{Float64}, w))
        ci_small_native = Enzyme.Compiler.codeinst(mi_small, w)
        @test Enzyme.Compiler.call_convention(mi_small, ci_small_native) === :inline
        ci_small = Core.Compiler.get(Core.Compiler.code_cache(interp), mi_small, nothing)
        @test !(ci_small isa Core.CodeInstance && Enzyme.Compiler.Interpreter.is_custom_rule_stub_ci(ci_small))

        pre_ir_ina = sprint() do io
            Enzyme.Compiler.enzyme_code_llvm(
                io, call_stub_inactive_scalar, Active, Tuple{Active{Float64}};
                run_enzyme = false, raw = true, dump_module = true,
            )
        end
        @test !occursin("_inactive_only_sentinel", pre_ir_ina)

        pre_ir_noinl = sprint() do io
            Enzyme.Compiler.enzyme_code_llvm(
                io, call_stub_inactive_noinl, Active, Tuple{Active{Float64}};
                run_enzyme = false, raw = true, dump_module = true,
            )
        end
        @test !occursin("_inactive_noinl_sentinel", pre_ir_noinl)
    end

    # Foldable wrappers & call-site `@inline @invoke`
    @test autodiff(ReverseWithPrimal, semi_inactive_default, Active, Active(3.0)) == ((1.0,), 11.0)
    @test autodiff(ForwardWithPrimal, semi_inactive_default, Duplicated(3.0, 1.0)) == (1.0, 11.0)
    @test autodiff(ReverseWithPrimal, semi_inactive_noinl_default, Active, Active(3.0)) == ((1.0,), 12.0)
    if Enzyme.Compiler.host_stub_custom_rules()
        @test autodiff(ReverseWithPrimal, semi_inactive_inline_invoke, Active, Active(3.0), Const(true)) == ((1.0, nothing), 14.0)
    end

    # Nested Forward-over-Reverse stays inactive in outer AD too.
    @test nested_inactive_outer(2.0) == 8.0
    @test autodiff(Forward, nested_inactive_outer, Duplicated(2.0, 1.0))[1] == 0.0
    @test nested_inactive_noinl_outer(2.0) == 9.0
    @test autodiff(Forward, nested_inactive_noinl_outer, Duplicated(2.0, 1.0))[1] == 0.0

    # Adding an `inactive_noinl` rule later invalidates the cache partition (`EnzymeCacheToken`),
    # and redefining a stubbed `inactive` method invalidates the stubbed CodeInstance.
    @static if VERSION >= v"1.12-"
        @test autodiff(Reverse, call_late_inactive_noinl, Active, Active(2.0))[1][1] == 4.0
        @eval EnzymeRules.inactive_noinl(::typeof(stub_late_inactive_noinl), ::Float64) = nothing
        @test Base.invokelatest(() -> autodiff(Reverse, call_late_inactive_noinl, Active, Active(2.0))[1][1]) == 1.0
        if Enzyme.Compiler.host_stub_custom_rules()
            w_late = Base.get_world_counter()
            interp_late = Enzyme.Compiler.primal_interp_world(Reverse, w_late)
            mi_late = first(Base.method_instances(stub_late_inactive_noinl, Tuple{Float64}, w_late))
            ci_late = Core.Compiler.get(Core.Compiler.code_cache(interp_late), mi_late, nothing)
            @test ci_late isa Core.CodeInstance && Enzyme.Compiler.Interpreter.is_custom_rule_stub_ci(ci_late)
        end

        @test autodiff(Reverse, call_inactive_redef, Active, Active(3.0))[1][1] == 6.0
        @eval @noinline stub_inactive_redef(x::Float64) = 5.0 * x
        @test Base.invokelatest(() -> autodiff(Reverse, call_inactive_redef, Active, Active(3.0))[1][1]) == 15.0
    end
end

end # module
