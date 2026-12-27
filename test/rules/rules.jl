module ForwardRules

using Enzyme
using Enzyme: EnzymeRules
using Test

import .EnzymeRules: forward, Annotation, has_frule_from_sig, FwdConfig

f(x) = x^2

function f_ip(x)
    x[1] *= x[1]
    return nothing
end

function forward(config, ::Const{typeof(f)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated)
    return 10 + 2 * x.val * x.dval
end

function forward(config, ::Const{typeof(f)}, ::Type{<:BatchDuplicatedNoNeed}, x::BatchDuplicated{T, N}) where {T, N}
    return NTuple{N, T}(1000 + 2 * x.val * dv for dv in x.dval)
end

function forward(config, func::Const{typeof(f)}, ::Type{<:Duplicated}, x::Duplicated)
    return Duplicated(func.val(x.val), 100 + 2 * x.val * x.dval)
end

function forward(config, func::Const{typeof(f)}, ::Type{<:BatchDuplicated}, x::BatchDuplicated{T, N}) where {T, N}
    return BatchDuplicated(func.val(x.val), NTuple{N, T}(10000 + 2 * x.val * dv for dv in x.dval))
end

function forward(config, ::Const{Core.typeof(f_ip)}, ::Type{<:Const}, x::Duplicated)
    ld = x.val[1]
    x.val[1] *= ld
    x.dval[1] *= 2 * ld + 10
    return nothing
end

function has_frule(f, @nospecialize(RT), @nospecialize(TT::Type{<:Tuple}); world = Base.get_world_counter())
    # Rewrap, so the signature has no free type variables.
    sig = Base.rewrap_unionall(
        Tuple{<:FwdConfig, <:Annotation{Core.typeof(f)}, Type{<:RT}, Base.unwrap_unionall(TT).parameters...},
        TT,
    )
    return EnzymeRules.isapplicable(forward, sig; world)
end

@testset "has_frule" begin
    @test has_frule_from_sig(Base.signature_type(f, Tuple{Float64}))
    @test has_frule_from_sig(Base.signature_type(f_ip, Tuple{Vector{Float64}}))

    @test has_frule(f, Duplicated, Tuple{<:Duplicated})
    @test has_frule(f, DuplicatedNoNeed, Tuple{<:Duplicated})
    @test has_frule(f, BatchDuplicated, Tuple{<:BatchDuplicated})
    @test has_frule(f, BatchDuplicatedNoNeed, Tuple{<:BatchDuplicated})

    @test !has_frule(f, Duplicated, Tuple{<:BatchDuplicated})
    @test !has_frule(f, DuplicatedNoNeed, Tuple{<:BatchDuplicated})
    @test !has_frule(f, BatchDuplicated, Tuple{<:Duplicated})
    @test !has_frule(f, BatchDuplicatedNoNeed, Tuple{<:Duplicated})
end

@testset "autodiff(Forward, ...) custom rules" begin
    @test autodiff(Forward, f, Duplicated(2.0, 1.0))[1] ≈ 14.0
    @test autodiff(Forward, x -> f(x)^2, Duplicated(2.0, 1.0))[1] ≈ 832.0

    res = autodiff(Forward, f, BatchDuplicated, BatchDuplicated(2.0, (1.0, 3.0)))[1]
    @test res[1] ≈ 1004.0
    @test res[2] ≈ 1012.0

    res = Enzyme.autodiff(Forward, x -> f(x)^2, BatchDuplicated, BatchDuplicated(2.0, (1.0, 3.0)))[1]

    @test res[1] ≈ 80032.0
    @test res[2] ≈ 80096.0
end

@testset "In place" begin
    vec = [2.0]
    dvec = [1.0]

    Enzyme.autodiff(Forward, f_ip, Duplicated(vec, dvec))

    @test vec ≈ [4.0]
    @test dvec ≈ [14.0]
end

g(x) = x^2
function forward(config, func::Const{typeof(g)}, ::Type{<:Const}, x::Const)
    return Const(g(x.val))
end

@testset "Registry" begin
    @test_throws MethodError Enzyme.autodiff(Forward, g, Duplicated(1.0, 1.0))

    rh(cond, x) = cond ? g(x) : x
    @test Enzyme.autodiff(Forward, rh, Const(false), Duplicated(1.0, 1.0)) == (1.0,)
    @test_throws MethodError Enzyme.autodiff(Forward, rh, Const(true), Duplicated(1.0, 1.0))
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

function forward(config, func::Const{typeof(alloc_sq)}, ::Type{<:Duplicated}, x::Duplicated)
    return Duplicated(Ref(x.val * x.val), Ref(10 * 2 * x.val * x.dval))
end

function forward(config, func::Const{typeof(alloc_sq)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated)
    return Ref(1000 * 2 * x.val * x.dval)
end

function alloc_sq2(x)
    return Ref(x * x)
end

function h3(x)
    return alloc_sq2(x)[]
end

function forward(config, func::Const{typeof(alloc_sq2)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated)
    return Duplicated(Ref(0.0), Ref(1000 * 2 * x.val * x.dval))
end

@testset "Shadow" begin
    @test Enzyme.autodiff(Forward, h, Duplicated(3.0, 1.0)) == (6000.0,)
    @test Enzyme.autodiff(ForwardWithPrimal, h, Duplicated(3.0, 1.0)) == (60.0, 9.0)
    @test Enzyme.autodiff(Forward, h2, Duplicated(3.0, 1.0)) == (1080.0,)
    @test_throws Enzyme.Compiler.ForwardRuleReturnError Enzyme.autodiff(Forward, h3, Duplicated(3.0, 1.0))
end

foo(x) = 2x;

function EnzymeRules.forward(
        config,
        func::Const{typeof(foo)},
        RT::Type{<:Union{Duplicated, BatchDuplicated}},
        x::Union{Duplicated, BatchDuplicated},
    )
    if RT <: BatchDuplicated
        return BatchDuplicated(func.val(x.val), map(func.val, x.dval))
    else
        return Duplicated(func.val(x.val), func.val(x.dval))
    end
end

@testset "Batch complex" begin
    res = autodiff(ForwardWithPrimal, foo, BatchDuplicated(0.1 + 0im, (0.2 + 0im, 0.3 + 0im)))
    @test res[2] ≈ 0.2 + 0.0im
    @test res[1][1] ≈ 0.4 + 0.0im
    @test res[1][2] ≈ 0.6 + 0.0im
end

struct TestSpace
    dim::Int64
    flag::Bool
end

struct TestTensor
    space::TestSpace
    data::Vector{Float64}
end

function test_trace!(dst::TestTensor, src::TestTensor, beta::Float64; kw = 1)
    dst.data .= dst.data .* beta
    return nothing
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(test_trace!)},
        RT::Type{<:Const},
        dst::Annotation{TestTensor},
        src::Annotation{TestTensor},
        beta::Duplicated{Float64};
        kw = 1
    )
    test_trace!(dst.val, src.val, beta.val; kw = kw)
    return nothing
end

struct TestCallWithKWargs{K <: NamedTuple}
    kwargs::K
end

function (f::TestCallWithKWargs)(func, args...)
    return func(args...; f.kwargs...)
end

@testset "Rooted constant with active non-rooted arg" begin
    dst = TestTensor(TestSpace(2, true), [1.0, 2.0])
    src = TestTensor(TestSpace(2, true), [3.0, 4.0])
    beta = 2.0
    dbeta = 1.0

    # `test_trace!` has a custom rule, which may read the whole argument, so since
    # EnzymeAD/Enzyme#3352 nothing infers the data half of the split convention
    # `readnone` from its body on any Julia version: runtime activity is needed.
    @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
        Forward,
        TestCallWithKWargs((;)),
        Const,
        Const(test_trace!),
        Const(dst),
        Const(src),
        Duplicated(beta, dbeta)
    )

    dst = TestTensor(TestSpace(2, true), [1.0, 2.0])

    autodiff(
        set_runtime_activity(Forward),
        TestCallWithKWargs((;)),
        Const,
        Const(test_trace!),
        Const(dst),
        Const(src),
        Duplicated(beta, dbeta)
    )
    @test dst.data == [2.0, 4.0]
end

# Rules that have a type as an argument. `conv_fixed` uses the fixed-type form
# and `conv_generic` uses the type-variable form.
@noinline conv_fixed(T, x) = convert(T, x)^2
@noinline conv_generic(T, x) = convert(T, x)^2

function forward(config, ::Const{typeof(conv_fixed)}, ::Type{<:Duplicated}, ::Const{Enzyme.EnzymeCore.TypeEgal{Float64}}, x::Duplicated)
    return Duplicated(conv_fixed(Float64, x.val), 100.0 * x.dval)
end

function forward(config, ::Const{typeof(conv_generic)}, ::Type{<:Duplicated}, ::Const{<:Type{T}}, x::Duplicated) where {T <: AbstractFloat}
    return Duplicated(conv_generic(T, x.val), 100.0 * x.dval)
end

conv_fixed_caller(x) = conv_fixed(Float64, x)
conv_generic_caller(x) = conv_generic(Float64, x)

@testset "Type argument" begin
    @test Enzyme.autodiff(ForwardWithPrimal, conv_fixed, Const(Float64), Duplicated(3.0, 1.0)) == (100.0, 9.0)
    @test Enzyme.autodiff(ForwardWithPrimal, conv_generic, Const(Float64), Duplicated(3.0, 1.0)) == (100.0, 9.0)
    @test Enzyme.autodiff(ForwardWithPrimal, conv_fixed_caller, Duplicated(3.0, 1.0)) == (100.0, 9.0)
    @test Enzyme.autodiff(ForwardWithPrimal, conv_generic_caller, Duplicated(3.0, 1.0)) == (100.0, 9.0)
end

# A rule compares a type from the differentiated code with a type that the rule names.
# The two types are the same object, so `===` must be true.
struct IdentityTag end
# The result is not `x`. If it was, LLVM could replace the result with the argument, and
# Enzyme would call the rule with a `Const` return type.
@noinline tagged(@nospecialize(T), x) = 2 * x

function forward(config, ::Const{typeof(tagged)}, ::Type{<:Duplicated}, T::Const, x::Duplicated)
    d = (T.val === IdentityTag || T.val === Float64) ? 17.0 : 99.0
    return Duplicated(2 * x.val, d * x.dval)
end

tagged_user(x) = tagged(Base.inferencebarrier(IdentityTag), x)
tagged_wellknown(x) = tagged(Base.inferencebarrier(Float64), x)

@testset "Object identity in a rule" begin
    @test Enzyme.autodiff(ForwardWithPrimal, tagged_user, Duplicated(3.0, 1.0)) == (17.0, 6.0)
    @test Enzyme.autodiff(ForwardWithPrimal, tagged_wellknown, Duplicated(3.0, 1.0)) == (17.0, 6.0)
end

struct Cache4005
    buf::Vector{Float64}
end
get_buf_4005(c::Cache4005, x::Float64) = c.buf
get_vec_4005(c::Vector{Float64}, x::Float64) = c

const SHADOW_4005 = Ref(zeros(1))

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(get_buf_4005)},
        ::Type{<:Annotation},
        c::Annotation{<:Cache4005},
        x::Annotation,
    )
    primal = get_buf_4005(c.val, x.val)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(primal, SHADOW_4005[])
    elseif EnzymeRules.needs_shadow(config)
        return SHADOW_4005[]
    elseif EnzymeRules.needs_primal(config)
        return primal
    else
        return nothing
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(get_vec_4005)},
        ::Type{<:Annotation},
        c::Annotation{<:Vector{Float64}},
        x::Annotation,
    )
    primal = get_vec_4005(c.val, x.val)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(primal, SHADOW_4005[])
    elseif EnzymeRules.needs_shadow(config)
        return SHADOW_4005[]
    elseif EnzymeRules.needs_primal(config)
        return primal
    else
        return nothing
    end
end

function loss_cache_4005(x, c)
    b = get_buf_4005(c, x)
    b[1] = x
    return b[1]^2
end
dloss_cache_4005(x, c) = only(autodiff(Forward, loss_cache_4005, Duplicated(x, 1.0), Const(c)))

function loss_vec_4005(x, c)
    b = get_vec_4005(c, x)
    b[1] = x
    return b[1]^2
end
dloss_vec_4005(x, c) = only(autodiff(Forward, loss_vec_4005, Duplicated(x, 1.0), Const(c)))

@noinline get_vec_active_4005(c::Vector{Float64}, x::Float64) = c
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(get_vec_active_4005)},
        ::Type{<:Annotation},
        c::Annotation{<:Vector{Float64}},
        x::Annotation{Float64},
    )
    primal = get_vec_active_4005(c.val, x.val)
    dc = c isa Const ? zeros(length(primal)) : c.dval
    dx = x isa Const ? 0.0 : x.dval
    shadow = dc .+ 10.0 * dx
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
loss_vec_active_4005(x, c) = x * get_vec_active_4005(c, x)[1]
dloss_vec_active_4005(x, c) = only(autodiff(Forward, loss_vec_active_4005, Duplicated(x, 1.0), Const(c)))

lit_const_4005(a::Float64, n::Int) = a^3 + n
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(lit_const_4005)},
        ::Type{<:Annotation},
        a::Annotation{Float64},
        n::Annotation{Int},
    )
    y = lit_const_4005(a.val, n.val)
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? y : nothing
    dy = 3.0 * a.val^2 * (a isa Const ? 0.0 : a.dval)
    return EnzymeRules.needs_primal(config) ? Duplicated(y, dy) : dy
end
loss_lit_const_4005(y) = lit_const_4005(y, 10)^2
d1_lit_const_4005(y) = only(autodiff(Forward, Const(loss_lit_const_4005), Duplicated(y, 1.0)))
d2_lit_const_4005(y) = only(autodiff(Forward, Const(d1_lit_const_4005), Duplicated(y, 1.0)))
d3_lit_const_4005(y) = only(autodiff(Forward, Const(d2_lit_const_4005), Duplicated(y, 1.0)))

@testset "Nested forward mode through custom rule with unused/constant primal args (#4005)" begin
    @test dloss_cache_4005(0.3, Cache4005(zeros(1))) ≈ 0.6
    @test autodiff(Forward, Const(dloss_cache_4005), Duplicated(0.3, 1.0), Const(Cache4005(zeros(1)))) == (2.0,)

    @test dloss_vec_4005(0.3, zeros(1)) ≈ 0.6
    @test autodiff(Forward, Const(dloss_vec_4005), Duplicated(0.3, 1.0), Const(zeros(1))) == (2.0,)

    @test dloss_vec_active_4005(0.3, [5.0]) ≈ 8.0
    @test autodiff(Forward, Const(dloss_vec_active_4005), Duplicated(0.3, 1.0), Const([5.0]))[1] ≈ 20.0

    @test d1_lit_const_4005(2.0) ≈ 432.0
    @test d2_lit_const_4005(2.0) ≈ 720.0
    @test d3_lit_const_4005(2.0) ≈ 1080.0
end

end # module ForwardRules
