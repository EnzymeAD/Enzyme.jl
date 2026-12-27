module ReverseRules

using Enzyme
using Enzyme: EnzymeRules
using LinearAlgebra
using Test

f(x) = x^2

function f_ip(x)
    x[1] *= x[1]
    return nothing
end

import .EnzymeRules: augmented_primal, reverse, Annotation, has_rrule_from_sig
using .EnzymeRules

function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(f)}, ::Type{<:Active}, x::Active)
    if needs_primal(config)
        return AugmentedReturn(func.val(x.val), nothing, nothing)
    else
        return AugmentedReturn(nothing, nothing, nothing)
    end
end

function reverse(config::RevConfigWidth{1}, ::Const{typeof(f)}, dret::Active, tape, x::Active)
    if needs_primal(config)
        return (10 + 2 * x.val * dret.val,)
    else
        return (100 + 2 * x.val * dret.val,)
    end
end

function augmented_primal(::RevConfig{false, false, 1}, func::Const{typeof(f_ip)}, ::Type{<:Const}, x::Duplicated)
    v = x.val[1]
    x.val[1] *= v
    return AugmentedReturn(nothing, nothing, v)
end

function reverse(::RevConfig{false, false, 1}, ::Const{typeof(f_ip)}, ::Type{<:Const}, tape, x::Duplicated)
    x.dval[1] = 100 + x.dval[1] * tape
    return (nothing,)
end

@testset "has_rrule" begin
    @test has_rrule_from_sig(Base.signature_type(f, Tuple{Float64}))
    @test has_rrule_from_sig(Base.signature_type(f_ip, Tuple{Vector{Float64}}))
end


@testset "Custom Reverse Rules" begin
    @test Enzyme.autodiff(Enzyme.Reverse, f, Active(2.0))[1][1] ≈ 104.0
    @test Enzyme.autodiff(Enzyme.Reverse, x -> f(x)^2, Active(2.0))[1][1] ≈ 42.0

    x = [2.0]
    dx = [1.0]

    Enzyme.autodiff(Enzyme.Reverse, f_ip, Duplicated(x, dx))

    @test x ≈ [4.0]
    @test dx ≈ [102.0]
end

function augmented_primal(config::RevConfigWidth{2}, func::Const{typeof(f)}, ::Type{<:Active}, x::Active)
    if needs_primal(config)
        return AugmentedReturn(func.val(x.val), nothing, nothing)
    else
        return AugmentedReturn(nothing, nothing, nothing)
    end
end

function reverse(config::RevConfigWidth{2}, ::Const{typeof(f)}, dret::NTuple{2, Active}, tape, x::Active)
    return ((10 + 2 * x.val * dret[1].val, 100 + 2 * x.val * dret[2].val),)
end

function fip_2(out, in)
    out[] = f(in[])
    return nothing
end

@testset "Batch ActiveReverse Rules" begin
    out = BatchDuplicated(Ref(0.0), (Ref(1.0), Ref(3.0)))
    in = BatchDuplicated(Ref(2.0), (Ref(0.0), Ref(0.0)))
    Enzyme.autodiff(Enzyme.Reverse, fip_2, out, in)
    @test in.dval[1][] ≈ 10 + 2 * 2 * 1
    @test in.dval[2][] ≈ 100 + 2 * 2 * 3
end

function alloc_sq(x)
    return Ref(x * x)
end

function h(x)
    return alloc_sq(x)[]
end

function h2(x)
    y = alloc_sq(x)[]
    return y * y
end

function augmented_primal(config, func::Const{typeof(alloc_sq)}, ::Type{<:Annotation}, x::Active{T}) where {T}
    primal = nothing
    # primal
    if needs_primal(config)
        primal = func.val(x.val)
    end

    shadref = Ref{T}(0)

    shadow = nothing
    # shadow
    if needs_shadow(config)
        shadow = shadref
    end

    return AugmentedReturn(primal, shadow, shadref)
end

function reverse(config, ::Const{typeof(alloc_sq)}, ::Type{<:Annotation}, tape, x::Active)
    if needs_primal(config)
        return (10 * 2 * x.val * tape[],)
    else
        return (1000 * 2 * x.val * tape[],)
    end
end

@testset "Shadow" begin
    @test Enzyme.autodiff(Reverse, h, Active(3.0)) == ((6000.0,),)
    @test Enzyme.autodiff(ReverseWithPrimal, h, Active(3.0)) == ((60.0,), 9.0)
    @test Enzyme.autodiff(Reverse, h2, Active(3.0)) == ((1080.0,),)
end

q(x) = x^2
function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(q)}, ::Type{<:Active}, x::Active)
    tape = (Ref(2.0), Ref(3.4))
    if needs_primal(config)
        return AugmentedReturn(func.val(x.val), nothing, tape)
    else
        return AugmentedReturn(nothing, nothing, tape)
    end
end

function reverse(config::RevConfigWidth{1}, ::Const{typeof(q)}, dret::Active, tape, x::Active)
    @test tape[1][] == 2.0
    @test tape[2][] == 3.4
    if needs_primal(config)
        return (10 + 2 * x.val * dret.val,)
    else
        return (100 + 2 * x.val * dret.val,)
    end
end

@testset "Byref Tape" begin
    @test Enzyme.autodiff(Enzyme.Reverse, q, Active(2.0))[1][1] ≈ 104.0
end

foo(x::Complex) = 2x

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(foo)},
        ::Type{<:Active},
        x
    )
    r = func.val(x.val)
    if EnzymeRules.needs_primal(config)
        primal = func.val(x.val)
    else
        primal = nothing
    end
    if EnzymeRules.needs_shadow(config)
        shadow = zero(r)
    else
        shadow = nothing
    end
    tape = nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(foo)},
        dret,
        tape,
        y
    )
    return (dret.val + 13.0im,)
end

@testset "Complex values" begin
    fwd, rev = Enzyme.autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(foo)}, Active, Active{ComplexF64})
    z = 1.0 + 3im
    grad_u = rev(Const(foo), Active(z), 1.0 + 0.0im, fwd(Const(foo), Active(z))[1])[1][1]
    @test grad_u ≈ 1.0 + 13.0im
end

_scalar_dot(x, y) = conj(x) * y

function _dot(X::StridedArray{T}, Y::StridedArray{T}) where {T <: Union{Real, Complex}}
    return mapreduce(_scalar_dot, +, X, Y)
end

function augmented_primal(
        config::RevConfigWidth{1},
        func::Const{typeof(_dot)},
        ::Type{<:Union{Const, Active}},
        X::Duplicated{<:StridedArray{T}},
        Y::Duplicated{<:StridedArray{T}},
    ) where {T <: Union{Real, Complex}}
    r = func.val(X.val, Y.val)
    primal = needs_primal(config) ? r : nothing
    shadow = needs_shadow(config) ? zero(r) : nothing
    tape = (copy(X.val), copy(Y.val))
    return AugmentedReturn(primal, shadow, tape)
end

function reverse(
        ::RevConfigWidth{1},
        ::Const{typeof(_dot)},
        dret::Union{Active, Type{<:Const}},
        tape,
        X::Duplicated{<:StridedArray{T}},
        Y::Duplicated{<:StridedArray{T}},
    ) where {T <: Union{Real, Complex}}
    if !(dret isa Type{<:Const})
        Xtape, Ytape = tape
        X.dval .+= dret.val .* Ytape
        Y.dval .+= dret.val .* Xtape
    end
    return (nothing, nothing)
end

# https://github.com/EnzymeAD/Enzyme.jl/issues/761
@testset "Correct primal computation for custom `dot`" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        n = 10
        x, y = randn(T, n), randn(T, n)
        ∂x, ∂y = map(zero, (x, y))
        val_exp = _dot(x, y)
        _, val = autodiff(
            ReverseWithPrimal, _dot, Const, Duplicated(x, ∂x), Duplicated(y, ∂y),
        )
        @test val ≈ val_exp
    end
end

function cmyfunc!(y, x)
    y .= x
    return nothing
end

function cprimal(x0, y0)
    x = copy(x0)
    y = copy(y0)
    for j in 1:2
        cmyfunc!(y, x)
        x .+= y
    end
    return @inbounds x[1]
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, func::Const{typeof(cmyfunc!)}, ::Type{<:Const},
        y::Duplicated, x::Duplicated
    )
    cmyfunc!(y.val, x.val)
    tape = (copy(x.val), 3)
    return AugmentedReturn(nothing, nothing, tape)
end

const seen = Set()
function EnzymeRules.reverse(
        config::RevConfigWidth{1}, func::Const{typeof(cmyfunc!)}, ::Type{<:Const}, tape,
        y::Duplicated, x::Duplicated
    )
    xval = tape[1]
    p = pointer(xval)
    @assert !in(p, seen)
    push!(seen, p)
    return (nothing, nothing)
end

@testset "Force caching on sret primal" begin
    x = fill(2.0, 3)
    y = fill(2.0, 3)
    dx = zero(x)
    dy = zero(y)
    autodiff(Reverse, Const(cprimal), Active, Duplicated(x, dx), Duplicated(y, dy))
end

function remultr(arg)
    return arg * arg
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, func::Const{typeof(remultr)},
        ::Type{<:Active}, args::Vararg{Active, N}
    ) where {N}
    primal = if EnzymeRules.needs_primal(config)
        func.val(args[1].val)
    else
        nothing
    end
    return AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config::RevConfigWidth{1}, func::Const{typeof(remultr)},
        dret::Active, tape, args::Vararg{Active, N}
    ) where {N}

    dargs = ntuple(Val(N)) do i
        7 * args[1].val * dret.val
    end
    return dargs
end

function plaquette_sum(U)
    p = eltype(U)(0)

    for site in 1:length(U)
        p += remultr(@inbounds U[site])
    end

    return real(p)
end


@testset "No caching byref julia" begin
    U = Complex{Float64}[3.0 + 4.0im]
    dU = Complex{Float64}[0.0]

    autodiff(Reverse, plaquette_sum, Active, Duplicated(U, dU))

    @test dU[1] ≈ 7 * (3.0 + 4.0im)
end

struct Closure
    v::Vector{Float64}
end

function (cl::Closure)(x)
    val = cl.v[1] * x
    cl.v[1] = 0.0
    return val
end


function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, func::Const{Closure},
        ::Type{<:Active}, args::Vararg{Active, N}
    ) where {N}
    vec = copy(func.val.v)
    pval = func.val(args[1].val)
    primal = if EnzymeRules.needs_primal(config)
        pval
    else
        nothing
    end
    return AugmentedReturn(primal, nothing, vec)
end

function EnzymeRules.reverse(
        config::RevConfigWidth{1}, func::Const{Closure},
        dret::Active, tape, args::Vararg{Active, N}
    ) where {N}
    dargs = ntuple(Val(N)) do i
        7 * args[1].val * dret.val + tape[1] * 1000
    end
    return dargs
end

@testset "Closure rule" begin
    cl = Closure([3.14])
    res = autodiff(Reverse, Const(cl), Active, Active(2.7))[1][1]
    @test res ≈ 7 * 2.7 + 3.14 * 1000
    @test cl.v[1] ≈ 0.0
end


function times2(wt_y)
    return wt_y * 2
end
function EnzymeRules.augmented_primal(config, ::Const{typeof(times2)}, FA, x)
    return EnzymeRules.AugmentedReturn(2 * x.val, nothing, nothing)
end
function EnzymeRules.reverse(config, ::Const{typeof(times2)}, FA, tape, arg)
    return (46.7 * FA.val,)
end


function times2_ar(x)
    n = length(x)
    res = Vector{Float64}(undef, n)
    i = 1
    while true
        @inbounds res[i] = @inbounds times2(@inbounds x[i])
        if i == n
            break
        end
        i += 1
    end
    return res[3]::Float64
end

@testset "Zero diffe result" begin
    vals = [2.7, 5.6, 7.8, 12.2]
    dvals = zero(vals)
    Enzyme.autodiff(Reverse, times2_ar, Duplicated(vals, dvals))
    @test dvals ≈ [0.0, 0.0, 46.7, 0.0]
end

unstabletape(x) = x^2

function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(unstabletape)}, ::Type{<:Active}, x::Active)
    tape = if x.val < 3
        400
    else
        (x.val + 7) * 10
    end
    if needs_primal(config)
        return AugmentedReturn{eltype(x), Nothing, typeof(tape)}(func.val(x.val), nothing, tape)
    else
        return AugmentedReturn{Nothing, Nothing, typeof(tape)}(nothing, nothing, tape)
    end
end

function reverse(config::RevConfigWidth{1}, ::Const{typeof(unstabletape)}, dret, tape, x::Active{T}) where {T}
    return (T(tape)::T,)
end

unstabletapesq(x) = unstabletape(x)^2

@testset "Unstable Tape" begin
    @test Enzyme.autodiff(Enzyme.Reverse, unstabletape, Active(2.0))[1][1] ≈ 400.0
    @test Enzyme.autodiff(Enzyme.ReverseWithPrimal, unstabletape, Active(2.0))[1][1] ≈ 400.0
    @test Enzyme.autodiff(Enzyme.Reverse, unstabletape, Active(5.0))[1][1] ≈ (5.0 + 7) * 10
    @test Enzyme.autodiff(Enzyme.ReverseWithPrimal, unstabletape, Active(5.0))[1][1] ≈ (5.0 + 7) * 10

    @test Enzyme.autodiff(Enzyme.Reverse, unstabletapesq, Active(2.0))[1][1] ≈ (400.0)
    @test Enzyme.autodiff(Enzyme.ReverseWithPrimal, unstabletapesq, Active(2.0))[1][1] ≈ (400.0)
    @test Enzyme.autodiff(Enzyme.Reverse, unstabletapesq, Active(5.0))[1][1] ≈ ((5.0 + 7) * 10)
    @test Enzyme.autodiff(Enzyme.ReverseWithPrimal, unstabletapesq, Active(5.0))[1][1] ≈ ((5.0 + 7) * 10)
end

struct MyExtractedAlg
    linesearch
    trustregion
    descent
    forcing
    max_shrink_times::Int
    autodiff
    vjp_autodiff
    jvp_autodiff
    concrete_jac
    name::Symbol
end

@noinline function rule_func_inner(s::MyExtractedAlg, z::Float64)
    # Nested AD!
    f_dummy(x) = x[1] * 2.0 + (s.max_shrink_times === nothing ? 0.0 : Float64(s.max_shrink_times))
    grad = Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), f_dummy, [z])
    return grad[1][1] + (s.name === :NewtonRaphson ? 1.0 : 0.0)
end

@noinline function rule_func_const(z::Float64, args...)
    return rule_func_inner(args[1], z)
end

# Define custom rule to trigger rule wrapper processing
function EnzymeRules.augmented_primal(config, func::Const{typeof(rule_func_const)}, ::Type{<:Annotation}, z::Active, args...)
    primal = EnzymeRules.needs_primal(config) ? rule_func_const(z.val, map(x -> x.val, args)...) : nothing
    return AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(config, func::Const{typeof(rule_func_const)}, dret::Active, tape, z::Active, args...)
    return (dret.val, ntuple(_ -> nothing, Val(length(args)))...)
end

function loss_inplace(p)
    alg = MyExtractedAlg(
        nothing, nothing, nothing, nothing, 10,
        nothing, nothing, nothing,
        nothing, :NewtonRaphson
    )
    return rule_func_const(p[1], alg)
end

@testset "Unboxed struct custom rule with nested AD" begin
    p = [2.0]
    Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), loss_inplace, p)
    @test true
end
# Define a function on Tuples
function my_nonlin(t::Tuple)
    return t[1] * t[2] + t[3] * t[4]
end

# Define PROPER custom rule for it
# Here we use Active for the Tuple argument
function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(my_nonlin)}, ::Type{<:Active}, t::Active)
    primal = needs_primal(config) ? func.val(t.val) : nothing
    # We intentionally do NOT save t.val in the tape to trigger the bug!
    return AugmentedReturn(primal, nothing, nothing)
end

function reverse(config::RevConfigWidth{1}, func::Const{typeof(my_nonlin)}, dret::Active, tape, t::Active)
    tval = t.val
    dt = (tval[2] * dret.val, tval[1] * dret.val, tval[4] * dret.val, tval[3] * dret.val)
    return (dt,)
end

function f_loop(X, N)
    total = 0.0
    for k in 1:N
        idx = (k - 1) * 4
        t = (X[idx + 1], X[idx + 2], X[idx + 3], X[idx + 4])
        total += my_nonlin(t)
    end
    return total
end

@testset "Loop-carried tuple argument caching" begin
    X = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    N = 2
    grad_expected = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0]
    dX = zeros(size(X))

    Enzyme.autodiff(Reverse, f_loop, Active, Duplicated(X, dX), Const(N))

    @test dX ≈ grad_expected
end

uninferred_fun(p) = Base.inferencebarrier((p[1], p[2]))

function augmented_primal(
        config::RevConfig, ::Const{typeof(uninferred_fun)}, ::Type{RT},
        p::Annotation
    ) where {RT}
    res = uninferred_fun(p.val)
    shadow = if !needs_shadow(config)
        nothing
    elseif width(config) == 1
        Ref(zero.(res))
    else
        ntuple(_ -> Ref(zero.(res)), Val(width(config)))
    end
    tape = shadow
    return augmented_rule_return_type(config, RT){typeof(tape)}(
        needs_primal(config) ? res : nothing, shadow, tape
    )
end

function reverse(
        config::RevConfig, ::Const{typeof(uninferred_fun)}, dret, tape,
        p::Annotation
    )
    w = width(config)
    for b in 1:w
        seed = if dret isa Active
            dret.val
        elseif dret isa Tuple
            dret[b].val
        else
            s = w == 1 ? tape : tape[b]
            s isa Base.RefValue ? s[] : s
        end
        tgt = w == 1 ? p.dval : p.dval[b]
        tgt[1] += seed[1]
        tgt[2] += seed[2]
    end
    return (nothing,)
end

uninferred_outer(p) = (y = uninferred_fun(p); y[1]^2 + y[2]^2)

@testset "BatchDuplicated with custom reverse rule and Any return type" begin
    p = [1.0, 2.0]
    d1, d2 = zero(p), zero(p)
    Enzyme.autodiff(Enzyme.Reverse, uninferred_outer, Enzyme.Active, Enzyme.BatchDuplicated(p, (d1, d2)))
    @test d1 ≈ [2.0, 4.0]
    @test d2 ≈ [2.0, 4.0]
end

# A rule reached through a dynamic call runs in split mode, where the augmented
# forward and the reverse pass are separate compilations. They must agree on
# the rule's config and return activity, which select the rule method and the
# tape layout. Here only the augmented function returns the primal.
struct SplitModeArg
    x::Float64
    v::Vector{Float64}
end

@noinline split_scale(s::SplitModeArg) = s.v .* s.x

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(split_scale)},
        RTA::Type{<:Duplicated}, s
    )
    res = split_scale(s.val)
    dres = zero(res)
    return EnzymeRules.augmented_rule_return_type(config, RTA)(res, dres, dres)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(split_scale)},
        ::Type{<:Duplicated}, dres, s
    )
    s.dval[].v .+= dres .* s.val.x
    return (nothing,)
end

split_scale_loss(v) = sum(Base.inferencebarrier(s -> split_scale(s))(SplitModeArg(2.0, v)))

@testset "Custom rule in split mode through a dynamic call" begin
    @test Enzyme.gradient(Reverse, split_scale_loss, [1.0, 2.0])[1] ≈ [2.0, 2.0]
end

# A hand-written rule whose primal only reads inline fields of a struct argument
# while the custom rule also inspects its GC-tracked fields (as in
# `DiffEqBase.solve_up`) declares `has_readonly_rule` rather than
# `has_attribute_preserving_rule`, keeping `enzyme_LocalReadOnlyOrThrow` and
# constant-call skipping without allowing DSE/readnone inference to drop unread
# GC-tracked struct fields.
struct ReadonlyRuleArg
    mode::Int
    weights::Vector{Float64}
end

const readonly_rule_calls = Ref(0)

@noinline function readonly_rule_partial(p::ReadonlyRuleArg, u::Vector{Float64})
    return p.mode .* u
end

EnzymeRules.has_readonly_rule(::typeof(readonly_rule_partial), ::ReadonlyRuleArg, ::Vector{Float64}) = nothing

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(readonly_rule_partial)},
        ::Type{RT}, p::Annotation{ReadonlyRuleArg}, u::Annotation{Vector{Float64}}
    ) where {RT}
    readonly_rule_calls[] += 1
    res = p.val.weights .* (p.val.mode .* u.val)
    dp = p isa Const ? zero(res) : (p.dval.weights .* (p.val.mode .* u.val))
    du = u isa Const ? zero(res) : p.val.weights .* (p.val.mode .* u.dval)
    dres = dp .+ du
    if EnzymeRules.needs_primal(config)
        return EnzymeRules.needs_shadow(config) ? Duplicated(res, dres) : res
    else
        return EnzymeRules.needs_shadow(config) ? dres : nothing
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(readonly_rule_partial)},
        RTA::Type{<:Duplicated}, p::Annotation{ReadonlyRuleArg}, u::Annotation{Vector{Float64}}
    )
    readonly_rule_calls[] += 1
    res = p.val.weights .* (p.val.mode .* u.val)
    dres = EnzymeRules.needs_shadow(config) ? zero(res) : nothing
    tape = (dres, copy(p.val.weights), copy(u.val))
    return EnzymeRules.augmented_rule_return_type(config, RTA)(
        EnzymeRules.needs_primal(config) ? res : nothing, dres, tape
    )
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1}, ::Const{typeof(readonly_rule_partial)},
        ::Type{<:Duplicated}, tape, p::Annotation{ReadonlyRuleArg}, u::Annotation{Vector{Float64}}
    )
    dres, w, uval = tape
    rta = EnzymeRules.runtime_activity(config)
    if p isa Duplicated && !(rta && p.dval.weights === p.val.weights)
        p.dval.weights .+= dres .* (p.val.mode .* uval)
    end
    if !(u isa Const) && !(rta && u.dval === u.val)
        u.dval .+= dres .* (p.val.mode .* w)
    end
    fill!(dres, 0.0)
    return (nothing, nothing)
end

readonly_rule_const_prob_loss(u) = sum(readonly_rule_partial(ReadonlyRuleArg(2, [3.0, 5.0]), u))
readonly_rule_active_prob_loss(w, u) = sum(readonly_rule_partial(ReadonlyRuleArg(2, w), u))
readonly_rule_split_loss(u) = sum(Base.inferencebarrier((p, x) -> readonly_rule_partial(p, x))(ReadonlyRuleArg(2, [3.0, 5.0]), u))
function readonly_rule_const_call(u)
    _ = readonly_rule_partial(ReadonlyRuleArg(2, [3.0, 5.0]), [1.0, 1.0])
    return sum(u)
end

@testset "has_readonly_rule preserves unread GC-tracked struct fields" begin
    @test EnzymeRules.has_readonly_rule_from_sig(Tuple{typeof(readonly_rule_partial), ReadonlyRuleArg, Vector{Float64}})
    @test !EnzymeRules.has_attribute_preserving_rule_from_sig(Tuple{typeof(readonly_rule_partial), ReadonlyRuleArg, Vector{Float64}})
    ir = sprint(
        io -> Enzyme.Compiler.enzyme_code_llvm(
            io, readonly_rule_const_prob_loss, Active, Tuple{Duplicated{Vector{Float64}}};
            run_enzyme = false, raw = true, dump_module = true
        )
    )
    @test occursin("enzyme_ReadOnlyOrThrow", ir) || occursin("enzyme_LocalReadOnlyOrThrow", ir)
    @test !occursin("enzyme_custom_full_attributes", ir)

    @test Enzyme.gradient(Reverse, readonly_rule_const_prob_loss, [1.0, 2.0])[1] ≈ [6.0, 10.0]
    @test Enzyme.gradient(Enzyme.set_runtime_activity(Reverse), readonly_rule_const_prob_loss, [1.0, 2.0])[1] ≈ [6.0, 10.0]
    @test Enzyme.gradient(Enzyme.set_runtime_activity(Reverse), readonly_rule_split_loss, [1.0, 2.0])[1] ≈ [6.0, 10.0]

    w = [3.0, 5.0]
    dw = zeros(2)
    u = [4.0, 7.0]
    du = zeros(2)
    Enzyme.autodiff(
        Reverse, readonly_rule_active_prob_loss, Active,
        Duplicated(w, dw), Duplicated(u, du)
    )
    @test dw ≈ [8.0, 14.0]
    @test du ≈ [6.0, 10.0]

    fill!(dw, 0.0)
    fill!(du, 0.0)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Reverse), readonly_rule_active_prob_loss, Active,
        Duplicated(w, dw), Duplicated(u, du)
    )
    @test dw ≈ [8.0, 14.0]
    @test du ≈ [6.0, 10.0]

    fwd_d = Enzyme.autodiff(
        Forward, readonly_rule_active_prob_loss, Duplicated,
        Duplicated([3.0, 5.0], [1.0, -1.0]), Duplicated([4.0, 7.0], [0.5, 2.0])
    )
    @test fwd_d[1] ≈ 17.0

    # Constant calls still bypass a `has_readonly_rule` custom rule in both Reverse and Forward.
    readonly_rule_calls[] = 0
    @test Enzyme.gradient(Reverse, readonly_rule_const_call, [1.0, 2.0])[1] ≈ [1.0, 1.0]
    @test readonly_rule_calls[] == 0
    @test Enzyme.gradient(Forward, readonly_rule_const_call, [1.0, 2.0])[1] ≈ [1.0, 1.0]
    @test readonly_rule_calls[] == 0
end

function rrule_only_op!(y::Vector{Float64}, w::Vector{Float64}, x::Vector{Float64}, save_x::Bool)
    @inbounds for i in eachindex(y, w, x)
        y[i] = tanh(w[i] * x[i])
    end
    return nothing
end

function augmented_primal(
        cfg::RevConfigWidth{1},
        ::Const{typeof(rrule_only_op!)},
        ::Type{Const{Nothing}},
        y::Annotation{Vector{Float64}},
        w::Annotation{Vector{Float64}},
        x::Annotation{Vector{Float64}},
        save_x::Const{Bool},
    )
    rrule_only_op!(y.val, w.val, x.val, save_x.val)
    cache = save_x.val ? (2, copy(x.val)) : (1, nothing)
    return AugmentedReturn(nothing, nothing, cache)
end

function reverse(
        cfg::RevConfigWidth{1},
        ::Const{typeof(rrule_only_op!)},
        ::Type{Const{Nothing}},
        cache,
        y::Annotation{Vector{Float64}},
        w::Annotation{Vector{Float64}},
        x::Annotation{Vector{Float64}},
        ::Const{Bool},
    )
    if !(y isa Const)
        dy = y.dval
        @inbounds for i in eachindex(dy)
            sech2 = 1.0 - y.val[i]^2
            dl = dy[i] * sech2
            if !(w isa Const) && w.dval !== w.val
                w.dval[i] += dl * x.val[i]
            end
            if !(x isa Const) && x.dval !== x.val
                x.dval[i] += dl * w.val[i]
            end
            dy[i] = 0.0
        end
    end
    return (nothing, nothing, nothing, nothing)
end

function _apply_rrule_only_chain(w::Vector{Float64}, x::Vector{Float64})
    y = similar(x)
    rrule_only_op!(y, w, x, false)
    return sum(abs2, y)
end

# TODO: re-enable on Julia 1.10 / 1.11 once
# https://github.com/EnzymeAD/Enzyme.jl/issues/3959 is fixed (LLVM verifier
# failure storing the boxed tape into the `{ i64 }` tape slot).
@static if VERSION >= v"1.12-"
    @testset "Forward-over-Reverse through rrule without frule" begin
        @test EnzymeRules.has_rrule_from_sig(
            Tuple{typeof(rrule_only_op!), Vector{Float64}, Vector{Float64}, Vector{Float64}, Bool}
        )
        @test !EnzymeRules.has_frule_from_sig(
            Tuple{typeof(rrule_only_op!), Vector{Float64}, Vector{Float64}, Vector{Float64}, Bool}
        )

        w0 = [0.6, -0.4]
        x0 = [1.2, 0.8]
        vw = [0.3, -0.7]

        # Exact HVP of f(w) = sum_i tanh(w_i * x_i)^2:
        # df/dw_i = 2 * tanh(z_i) * sech^2(z_i) * x_i
        # d2f/dw_i^2 = 2 * x_i^2 * sech^2(z_i) * (sech^2(z_i) - 2 * tanh^2(z_i))
        g_exact = [
            let z = w0[i] * x0[i], t = tanh(z), s2 = 1.0 - t^2
                2.0 * t * s2 * x0[i]
            end for i in eachindex(w0)
        ]
        hv_exact = [
            let z = w0[i] * x0[i], t = tanh(z), s2 = 1.0 - t^2
                2.0 * x0[i]^2 * s2 * (s2 - 2.0 * t^2) * vw[i]
            end for i in eachindex(w0)
        ]

        loss_fn = w -> _apply_rrule_only_chain(w, x0)
        g = zeros(2)
        hv = zeros(2)
        Enzyme.autodiff(
            Enzyme.set_runtime_activity(Forward),
            Const(
                (g_out, w_in) -> begin
                    fill!(g_out, 0.0)
                    Enzyme.autodiff(
                        Enzyme.set_runtime_activity(Reverse),
                        Const(loss_fn),
                        Active,
                        Duplicated(w_in, g_out),
                    )
                    return nothing
                end
            ),
            Const,
            Duplicated(g, hv),
            Duplicated(copy(w0), copy(vw)),
        )
        @test g ≈ g_exact rtol = 1.0e-12
        @test hv ≈ hv_exact rtol = 1.0e-12
    end
end

struct DiffCache4005
    du::Vector{Float64}
end
get_tmp_4005(dc::DiffCache4005, x::Float64) = dc.du

function EnzymeRules.forward(
        config::RevOrFwd,
        ::Const{typeof(get_tmp_4005)},
        ::Type{<:Annotation},
        dc::Duplicated{DiffCache4005},
        x::Annotation{Float64},
    ) where {RevOrFwd <: EnzymeRules.FwdConfigWidth{1}}
    primal = get_tmp_4005(dc.val, x.val)
    shadow = dc.dval.du
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(primal, shadow)
    elseif EnzymeRules.needs_shadow(config)
        return shadow
    elseif EnzymeRules.needs_primal(config)
        return primal
    else
        return nothing
    end
end

function augmented_primal(
        config::RevConfigWidth{1},
        ::Const{typeof(get_tmp_4005)},
        ::Type{<:Annotation},
        dc::Duplicated{DiffCache4005},
        x::Annotation{Float64},
    )
    primal = EnzymeRules.needs_primal(config) ? get_tmp_4005(dc.val, x.val) : nothing
    shadow = EnzymeRules.needs_shadow(config) ? dc.dval.du : nothing
    return AugmentedReturn(primal, shadow, nothing)
end

function reverse(
        config::RevConfigWidth{1},
        ::Const{typeof(get_tmp_4005)},
        ::Type{<:Annotation},
        tape,
        dc::Duplicated{DiffCache4005},
        x::Annotation{Float64},
    )
    return (nothing, x isa Active ? 0.0 : nothing)
end

function loss_dc_4005(x, dc)
    b = get_tmp_4005(dc, x)
    b[1] = x^3
    return b[1]
end

dloss_dc_4005_fwd(x, dc) = only(Enzyme.autodiff(Forward, loss_dc_4005, Duplicated(x, 1.0), dc))
function dloss_dc_4005_rev(x, dc, ddc)
    fill!(ddc.du, 0.0)
    return Enzyme.autodiff(Reverse, loss_dc_4005, Active, Active(x), Duplicated(dc, ddc))[1][1]
end

@noinline f_frule_only_4005(a::Float64, b::Float64) = a
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(f_frule_only_4005)},
        ::Type{<:Annotation},
        a::Annotation{Float64},
        b::Annotation{Float64},
    )
    primal = f_frule_only_4005(a.val, b.val)
    da = a isa Const ? 0.0 : a.dval
    db = b isa Const ? 0.0 : b.dval
    dval = da + 5.0 * db
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(primal, dval)
    elseif EnzymeRules.needs_shadow(config)
        return dval
    elseif EnzymeRules.needs_primal(config)
        return primal
    else
        return nothing
    end
end
loss_frule_only_4005(x, y) = x * f_frule_only_4005(2.0, y)
dloss_frule_only_4005(x, y) = Enzyme.autodiff(Reverse, loss_frule_only_4005, Active, Active(x), Const(y))[1][1]

@noinline f_rrule_only_4005(a::Float64, b::Float64) = a
function augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(f_rrule_only_4005)},
        ::Type{<:Annotation},
        a::Annotation{Float64},
        b::Annotation{Float64},
    )
    primal = EnzymeRules.needs_primal(config) ? f_rrule_only_4005(a.val, b.val) : nothing
    return AugmentedReturn(primal, nothing, nothing)
end
function reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(f_rrule_only_4005)},
        dret::Active{Float64},
        tape,
        a::Annotation{Float64},
        b::Annotation{Float64},
    )
    return (a isa Active ? dret.val : nothing, b isa Active ? 7.0 * dret.val : nothing)
end
loss_rrule_only_4005(x, y) = x * f_rrule_only_4005(2.0, y)
dloss_rrule_only_4005(x, y) = only(Enzyme.autodiff(Forward, loss_rrule_only_4005, Duplicated(x, 1.0), Const(y)))

lit_const_rev_4005(a::Float64, n::Int) = a^3 + n
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(lit_const_rev_4005)},
        ::Type{<:Annotation},
        a::Annotation{Float64},
        n::Annotation{Int},
    )
    y = lit_const_rev_4005(a.val, n.val)
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? y : nothing
    dy = 3.0 * a.val^2 * (a isa Const ? 0.0 : a.dval)
    return EnzymeRules.needs_primal(config) ? Duplicated(y, dy) : dy
end
function augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(lit_const_rev_4005)},
        ::Type{<:Active},
        a::Annotation{Float64},
        n::Annotation{Int},
    )
    return AugmentedReturn(EnzymeRules.needs_primal(config) ? lit_const_rev_4005(a.val, n.val) : nothing, nothing, nothing)
end
function reverse(
        ::EnzymeRules.RevConfig,
        ::Const{typeof(lit_const_rev_4005)},
        dret::Active,
        tape,
        a::Annotation{Float64},
        n::Annotation{Int},
    )
    return (a isa Active ? dret.val * 3.0 * a.val^2 : nothing, nothing)
end
loss_lit_const_rev_4005(y) = lit_const_rev_4005(y, 10)^2

struct PartialArg4005
    mode::Int
    weights::Vector{Float64}
end

@noinline g_partial_4005(p::PartialArg4005, x::Float64) = p.mode * x^2
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(g_partial_4005)},
        ::Type{<:Annotation},
        p::Annotation{PartialArg4005},
        x::Annotation{Float64},
    )
    primal = g_partial_4005(p.val, x.val)
    dx = x isa Const ? 0.0 : x.dval
    dval = 2.0 * p.val.mode * x.val * dx + p.val.weights[1] * dx
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(primal, dval)
    elseif EnzymeRules.needs_shadow(config)
        return dval
    elseif EnzymeRules.needs_primal(config)
        return primal
    else
        return nothing
    end
end
function augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(g_partial_4005)},
        ::Type{<:Active},
        p::Annotation{PartialArg4005},
        x::Annotation{Float64},
    )
    return AugmentedReturn(EnzymeRules.needs_primal(config) ? g_partial_4005(p.val, x.val) : nothing, nothing, (p.val.mode, x.val))
end
function reverse(
        ::EnzymeRules.RevConfig,
        ::Const{typeof(g_partial_4005)},
        dret::Active{Float64},
        tape,
        p::Annotation{PartialArg4005},
        x::Annotation{Float64},
    )
    mode, xval = tape
    return (nothing, x isa Active ? dret.val * 2.0 * mode * xval : nothing)
end
function loss_partial_4005(x::Float64, w::Vector{Float64})
    p = PartialArg4005(2, w)
    return g_partial_4005(p, x) * x
end
dloss_partial_4005(x, w) = Enzyme.autodiff(Reverse, Const(loss_partial_4005), Active, Active(x), Const(w))[1][1]

@noinline g_partial_fonly_4005(p::PartialArg4005, x::Float64) = p.mode * x^2
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(g_partial_fonly_4005)},
        ::Type{<:Annotation},
        p::Annotation{PartialArg4005},
        x::Annotation{Float64},
    )
    primal = g_partial_fonly_4005(p.val, x.val)
    dx = x isa Const ? 0.0 : x.dval
    dval = 2.0 * p.val.mode * x.val * dx + p.val.weights[1] * dx
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(primal, dval)
    elseif EnzymeRules.needs_shadow(config)
        return dval
    elseif EnzymeRules.needs_primal(config)
        return primal
    else
        return nothing
    end
end
function loss_partial_fonly_4005(x::Float64, y::Float64, w::Vector{Float64})
    p = PartialArg4005(2, w)
    return x * g_partial_fonly_4005(p, y)
end
dloss_partial_fonly_4005(x, y, w) = Enzyme.autodiff(Reverse, Const(loss_partial_fonly_4005), Active, Active(x), Const(y), Const(w))[1][1]

@testset "Nested Fwd/Rev through custom rules with unused/constant primal args (#4005)" begin
    x0 = 2.0
    c1 = DiffCache4005(zeros(1))
    dc1 = DiffCache4005(zeros(1))
    @test dloss_dc_4005_fwd(x0, Duplicated(c1, dc1)) ≈ 12.0

    res_ff = Enzyme.autodiff(
        Forward,
        Const((x, c, dc) -> dloss_dc_4005_fwd(x, Duplicated(c, dc))),
        Duplicated(x0, 1.0),
        Duplicated(DiffCache4005(zeros(1)), DiffCache4005(zeros(1))),
        Duplicated(DiffCache4005(zeros(1)), DiffCache4005(zeros(1))),
    )
    @test res_ff[1] ≈ 12.0

    res_rf = Enzyme.autodiff(
        Reverse,
        Const((x, c, dc) -> dloss_dc_4005_fwd(x, Duplicated(c, dc))),
        Active,
        Active(x0),
        Duplicated(DiffCache4005(zeros(1)), DiffCache4005(zeros(1))),
        Duplicated(DiffCache4005(zeros(1)), DiffCache4005(zeros(1))),
    )
    @test res_rf[1][1] ≈ 12.0

    res_fr = Enzyme.autodiff(
        Forward,
        Const(dloss_dc_4005_rev),
        Duplicated(x0, 1.0),
        Duplicated(DiffCache4005(zeros(1)), DiffCache4005(zeros(1))),
        Duplicated(DiffCache4005(zeros(1)), DiffCache4005(zeros(1))),
    )
    @test res_fr[1] ≈ 12.0

    res_rr = Enzyme.autodiff(
        Reverse,
        Const(dloss_dc_4005_rev),
        Active,
        Active(x0),
        Duplicated(DiffCache4005(zeros(1)), DiffCache4005(zeros(1))),
        Duplicated(DiffCache4005(zeros(1)), DiffCache4005(zeros(1))),
    )
    @test res_rr[1][1] ≈ 12.0

    @test dloss_frule_only_4005(3.0, 4.0) ≈ 2.0
    @test Enzyme.autodiff(Forward, Const(dloss_frule_only_4005), Const(3.0), Duplicated(4.0, 1.0)) == (5.0,)

    @test dloss_rrule_only_4005(3.0, 4.0) ≈ 2.0
    @test Enzyme.autodiff(Reverse, Const(dloss_rrule_only_4005), Active, Const(3.0), Active(4.0))[1] == (nothing, 7.0)

    # Literal constant argument in forward-over-reverse and forward-over-forward
    @test Enzyme.autodiff(Reverse, Const(loss_lit_const_rev_4005), Active, Active(2.0))[1][1] ≈ 432.0
    @test Enzyme.autodiff(
        Forward,
        Const(z -> Enzyme.autodiff(Reverse, Const(loss_lit_const_rev_4005), Active, Active(z))[1][1]),
        Duplicated(2.0, 1.0),
    )[1] ≈ 720.0
    @test Enzyme.autodiff(
        Forward,
        Const(z -> Enzyme.autodiff(Forward, Const(loss_lit_const_rev_4005), Duplicated(z, 1.0))[1]),
        Duplicated(2.0, 1.0),
    )[1] ≈ 720.0

    # Unread GC-tracked struct fields must not be inferred `readnone` in cached bitcode
    @test dloss_partial_4005(3.0, [100.0]) ≈ 54.0
    @test Enzyme.autodiff(Forward, Const(dloss_partial_4005), Duplicated(3.0, 1.0), Const([100.0]))[1] ≈ 136.0
    @test dloss_partial_fonly_4005(5.0, 3.0, [100.0]) ≈ 18.0
    @test Enzyme.autodiff(Forward, Const(dloss_partial_fonly_4005), Const(5.0), Duplicated(3.0, 1.0), Const([100.0]))[1] ≈ 112.0
end

end # ReverseRules
