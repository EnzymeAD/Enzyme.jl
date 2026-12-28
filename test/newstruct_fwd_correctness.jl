using Enzyme
using Test

struct ImmutPairFwd
    x::Float64
    y::Float64
end

struct MixedPairFwd
    x::Float64
    v::Vector{Float64}
end

mutable struct MutPairFwd
    x::Float64
    v::Vector{Float64}
end

struct MixedUndefFwd
    x::Float64
    v::Vector{Float64}
    tail::Any
    MixedUndefFwd(x, v) = new(x, v)
end

struct RecImmutFwd
    x::Float64
    next::Union{Nothing, RecImmutFwd}
end

struct ImmutEmptyFwd end
mutable struct MutEmptyFwd end

# Non-const globals so Julia lowers kwarg/tuple/struct construction through
# jl_f_tuple / jl_new_structv / jl_new_structt with unknown/constant operands.
g_fwd_tspan = (0.0, 0.5)
g_fwd_val = 7.0
g_fwd_mixed = MixedPairFwd(10.0, [20.0])
g_fwd_nt_mixed = (a = 10.0, b = [20.0])
g_fwd_mu = MixedUndefFwd(5.0, [20.0])
g_fwd_rec = RecImmutFwd(5.0, RecImmutFwd(7.0, nothing))

@eval _fwd_new0(T) = $(Expr(:new, :T))
@eval _fwd_new(T, a, b) = $(Expr(:new, :T, :a, :b))
@eval _fwd_splatnew(T, fields) = $(Expr(:splatnew, :T, :fields))

@noinline _use_kwargs_fwd(x, kw) = sum(abs2, x) + kw.val + kw.abstol + kw.tspan[2]
@noinline _use_pair_fwd(t) = sum(abs2, t[1]) * t[2][2] + t[2][1]
@noinline _use_mixed_fwd(t) = 2.0 * t[1] + 3.0 * t[2].x + 5.0 * t[2].v[1]
@noinline _use_vec_pair_fwd(t) = sum(t[1]) + sum(t[2])
@noinline _use_nt_mixed_fwd(t) = 2.0 * t[1] + 3.0 * t[2].a + 5.0 * t[2].b[1]
@noinline _use_mu_fwd(t) = 2.0 * t[1] + 3.0 * t[2].x + 5.0 * t[2].v[1]
@noinline _use_rec_fwd(t) = 2.0 * t[1] + 3.0 * t[2].x + 4.0 * t[2].next.x

function f_kw_fwd(x)
    kw = (val = g_fwd_val, abstol = 1.0e-9, tspan = g_fwd_tspan)
    return _use_kwargs_fwd(x, kw)
end

function f_pair_global_fwd(x)
    t = (x, g_fwd_tspan)
    return _use_pair_fwd(t)
end

function f_pair_ref_fwd(x, r)
    t = (x, r[])
    return _use_pair_fwd(t)
end

function f_mixed_global_fwd(x)
    t = (x, g_fwd_mixed)
    return _use_mixed_fwd(t)
end

function f_vec_const_in_tuple_fwd(x, r)
    t = (x, r[])
    return _use_vec_pair_fwd(t)
end

function f_mut_all_const_then_write_fwd(tref::Base.RefValue{Any}, x::Float64)
    T = tref[]
    s = _fwd_new(T, g_fwd_val, g_fwd_mixed.v)::MutPairFwd
    s.x = 4.0 * x
    return s.x + 3.0 * s.v[1]
end

function f_newstructt_const_fwd(tref::Base.RefValue{Any}, x::Float64)
    T = tref[]
    s = _fwd_splatnew(T, g_fwd_tspan)::ImmutPairFwd
    return 2.0 * x + 2.0 * s.x + 3.0 * s.y
end

function f_newstructt_mut_const_fwd(tref::Base.RefValue{Any}, x::Float64)
    T = tref[]
    tup = Base.inferencebarrier((g_fwd_val, g_fwd_mixed.v))
    s = _fwd_splatnew(T, tup)::MutPairFwd
    s.x = 5.0 * x
    return s.x + 3.0 * s.v[1]
end

function f_dup_tref_fwd(tref::Base.RefValue{Any}, x::Float64)
    T = tref[]
    s = _fwd_new(T, x, 1.0)::ImmutPairFwd
    return 2.0 * s.x + 3.0 * s.y
end

function f_ccall_newstructv_fwd(x::Float64)
    v = Any[x, 2.0]
    p = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), ImmutPairFwd, v, 2)::ImmutPairFwd
    return p.x + p.y
end

function f_nt_mixed_fwd(x)
    t = (x, g_fwd_nt_mixed)
    return _use_nt_mixed_fwd(t)
end

function f_mu_fwd(x)
    t = (x, g_fwd_mu)
    return _use_mu_fwd(t)
end

function f_rec_fwd(x)
    t = (x, g_fwd_rec)
    return _use_rec_fwd(t)
end

function f_empty_struct_fwd(tref::Base.RefValue{Any}, x::Float64)
    T = tref[]
    s = _fwd_new0(T)
    return (s === _fwd_new0(T) ? 1.0 : 2.0) * x
end

@testset "Forward-mode correctness for jl_f_tuple, jl_new_structv, jl_new_structt" begin
    x = [1.0, 2.0]
    v = [1.0, 0.0]
    v2 = [0.0, 1.0]

    @testset "all-inactive NamedTuple from non-const globals" begin
        @test autodiff(Forward, f_kw_fwd, Duplicated(x, v))[1] ≈ 2.0
        @test autodiff(set_runtime_activity(Forward), f_kw_fwd, Duplicated(x, v))[1] ≈ 2.0
    end

    @testset "mixed active + constant float/tuple operands" begin
        @test autodiff(Forward, f_pair_global_fwd, Duplicated(x, v))[1] ≈ 1.0
        @test autodiff(set_runtime_activity(Forward), f_pair_global_fwd, Duplicated(x, v))[1] ≈ 1.0
        res_b = autodiff(Forward, f_pair_global_fwd, BatchDuplicated(x, (v, v2)))[1]
        @test res_b[1] ≈ 1.0
        @test res_b[2] ≈ 2.0
        res_rb = autodiff(set_runtime_activity(Forward), f_pair_global_fwd, BatchDuplicated(x, (v, v2)))[1]
        @test res_rb[1] ≈ 1.0
        @test res_rb[2] ≈ 2.0

        c_ref = Ref{Any}((0.0, 0.5))
        @test autodiff(Forward, f_pair_ref_fwd, Duplicated(x, v), Const(c_ref))[1] ≈ 1.0
        @test autodiff(set_runtime_activity(Forward), f_pair_ref_fwd, Duplicated(x, v), Const(c_ref))[1] ≈ 1.0
    end

    @testset "MixedState inactive field and DupState error without RTA" begin
        @test autodiff(set_runtime_activity(Forward), f_mixed_global_fwd, Duplicated(3.0, 1.0))[1] ≈ 2.0
        @test g_fwd_mixed.v == [20.0]

        c_vec_ref = Ref{Any}([10.0, 20.0])
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
            Forward, f_vec_const_in_tuple_fwd, Duplicated(x, v), Const(c_vec_ref)
        )
        @test autodiff(
            set_runtime_activity(Forward), f_vec_const_in_tuple_fwd, Duplicated(x, v), Const(c_vec_ref)
        )[1] ≈ 1.0
    end

    @testset "mutable struct with all-inactive inputs keeps distinct shadow" begin
        tref_mut = Ref{Any}(MutPairFwd)
        @test autodiff(
            set_runtime_activity(Forward), f_mut_all_const_then_write_fwd, Const(tref_mut), Duplicated(3.0, 1.0)
        )[1] ≈ 4.0
        @test g_fwd_mixed.v == [20.0]
    end

    @testset "jl_new_structt constant tuples" begin
        tref_immut = Ref{Any}(ImmutPairFwd)
        tref_mut = Ref{Any}(MutPairFwd)

        @test autodiff(Forward, f_newstructt_const_fwd, Const(tref_immut), Duplicated(3.0, 1.0))[1] ≈ 2.0
        @test autodiff(
            set_runtime_activity(Forward), f_newstructt_const_fwd, Const(tref_immut), Duplicated(3.0, 1.0)
        )[1] ≈ 2.0

        @test autodiff(
            set_runtime_activity(Forward), f_newstructt_mut_const_fwd, Const(tref_mut), Duplicated(3.0, 1.0)
        )[1] ≈ 5.0
        @test g_fwd_mixed.v == [20.0]
    end

    @testset "non-const type operand, C-ABI jl_new_structv, and complex MixedState fields" begin
        tref = Ref{Any}(ImmutPairFwd)
        @test autodiff(Forward, f_dup_tref_fwd, Duplicated(tref, tref), Duplicated(3.0, 1.0))[1] ≈ 2.0
        @test autodiff(
            set_runtime_activity(Forward), f_dup_tref_fwd, Duplicated(tref, tref), Duplicated(3.0, 1.0)
        )[1] ≈ 2.0

        @test autodiff(Forward, f_ccall_newstructv_fwd, Duplicated(3.0, 1.0))[1] ≈ 1.0
        @test autodiff(set_runtime_activity(Forward), f_ccall_newstructv_fwd, Duplicated(3.0, 1.0))[1] ≈ 1.0
        res_cb = autodiff(Forward, f_ccall_newstructv_fwd, BatchDuplicated(3.0, (1.0, 2.0)))[1]
        @test res_cb[1] ≈ 1.0
        @test res_cb[2] ≈ 2.0
        res_cbr = autodiff(
            set_runtime_activity(Forward), f_ccall_newstructv_fwd, BatchDuplicated(3.0, (1.0, 2.0))
        )[1]
        @test res_cbr[1] ≈ 1.0
        @test res_cbr[2] ≈ 2.0

        @test autodiff(set_runtime_activity(Forward), f_nt_mixed_fwd, Duplicated(3.0, 1.0))[1] ≈ 2.0
        @test g_fwd_nt_mixed.b == [20.0]

        @test autodiff(set_runtime_activity(Forward), f_mu_fwd, Duplicated(3.0, 1.0))[1] ≈ 2.0
        @test g_fwd_mu.v == [20.0]

        @test autodiff(set_runtime_activity(Forward), f_rec_fwd, Duplicated(3.0, 1.0))[1] ≈ 2.0

        @test autodiff(
            set_runtime_activity(Forward), f_empty_struct_fwd, Const(Ref{Any}(ImmutEmptyFwd)), Duplicated(3.0, 1.0)
        )[1] ≈ 1.0
        @test autodiff(
            set_runtime_activity(Forward), f_empty_struct_fwd, Const(Ref{Any}(MutEmptyFwd)), Duplicated(3.0, 1.0)
        )[1] ≈ 2.0

        # Nested Forward-over-Forward
        inner_fwd(x) = autodiff(Forward, f_pair_global_fwd, Duplicated(x, [1.0, 0.0]))[1]
        @test autodiff(Forward, inner_fwd, Duplicated([1.0, 2.0], [1.0, 0.0]))[1] ≈ 1.0
        inner_rta(x) = autodiff(set_runtime_activity(Forward), f_pair_global_fwd, Duplicated(x, [1.0, 0.0]))[1]
        @test autodiff(set_runtime_activity(Forward), inner_rta, Duplicated([1.0, 2.0], [1.0, 0.0]))[1] ≈ 1.0
    end
end
