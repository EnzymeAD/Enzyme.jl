using Enzyme
using Test

struct ImmutPairFwd
    x::Float64
    y::Float64
end

@eval _fwd_new(T, a, b) = $(Expr(:new, :T, :a, :b))

function f_dup_tref_fwd(tref::Base.RefValue{Any}, x::Float64)
    T = tref[]
    s = _fwd_new(T, x, 0.0)::ImmutPairFwd
    return 2.0 * s.x + 3.0 * s.y
end

function f_ccall_newstructv_fwd(x::Float64)
    v = Any[x, 2.0]
    p = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), ImmutPairFwd, v, 2)::ImmutPairFwd
    return p.x + p.y
end

@testset "Forward-mode correctness for jl_f_tuple, jl_new_structv, jl_new_structt" begin
    @testset "non-const type operand and C-ABI jl_new_structv" begin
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
    end
end
