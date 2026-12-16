module ReverseMixedRules

using Enzyme
using Enzyme: EnzymeRules
using Test

import .EnzymeRules: augmented_primal, reverse, Annotation, has_rrule_from_sig
using .EnzymeRules

function mixfnc(tup)
    return tup[1] * tup[2][1]
end

function mixouter(x, y)
    res = mixfnc((x, y))
    fill!(y, 0.0)
    return res
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, func::Const{typeof(mixfnc)},
        ::Type{<:Active}, tup::MixedDuplicated{Tuple{Float64, Vector{Float64}}}
    )
    pval = func.val(tup.val)
    vec = copy(tup.val[2])
    primal = if EnzymeRules.needs_primal(config)
        pval
    else
        nothing
    end
    return AugmentedReturn(primal, nothing, vec)
end

function EnzymeRules.reverse(
        config::RevConfigWidth{1}, func::Const{typeof(mixfnc)},
        dret::Active, tape, tup::MixedDuplicated{Tuple{Float64, Vector{Float64}}}
    )
    prev = tup.dval[]
    tup.dval[] = (7 * tape[1] * dret.val, prev[2])
    prev[2][1] = 1000 * dret.val * tup.val[1]
    return (nothing,)
end

@testset "Mixed activity rule" begin
    x = [3.14]
    dx = [0.0]
    res = autodiff(Reverse, mixouter, Active, Active(2.7), Duplicated(x, dx))[1][1]
    @test res ≈ 7 * 3.14
    @test dx[1] ≈ 1000 * 2.7
    @test x[1] ≈ 0.0
end


function recmixfnc(tup)
    return sum(tup[1]) * tup[2][1]
end

function recmixouter(x, y, z)
    res = recmixfnc(((x, z), y))
    fill!(y, 0.0)
    return res
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, func::Const{typeof(recmixfnc)},
        ::Type{<:Active}, tup
    )
    pval = func.val(tup.val)
    vec = copy(tup.val[2])
    primal = if EnzymeRules.needs_primal(config)
        pval
    else
        nothing
    end
    return AugmentedReturn(primal, nothing, vec)
end

function EnzymeRules.reverse(
        config::RevConfigWidth{1}, func::Const{typeof(recmixfnc)},
        dret::Active, tape, tup
    )
    prev = tup.dval[]
    dRT = typeof(prev)

    tup.dval[] = Enzyme.Compiler.splatnew(
        dRT, ntuple(Val(fieldcount(dRT))) do i
            Base.@_inline_meta
            pv = getfield(prev, i)
            if i == 1
                next = (7 * tape[1] * dret.val, 31 * tape[1] * dret.val)
                Enzyme.Compiler.recursive_add(pv, next, identity, Enzyme.Compiler.guaranteed_nonactive)
            else
                pv
            end
        end
    )
    prev[2][1] = 1000 * dret.val * tup.val[1][1] + 0.0001 * dret.val * tup.val[1][2]
    return (nothing,)
end

@testset "Recursive Mixed activity rule" begin
    x = [3.14]
    dx = [0.0]
    res = autodiff(Reverse, recmixouter, Active, Active(2.7), Duplicated(x, dx), Active(56.47))[1]
    @test res[1] ≈ 7 * 3.14
    @test res[3] ≈ 31 * 3.14
    @test dx[1] ≈ 1000 * 2.7 + 0.0001 * 56.47
    @test x[1] ≈ 0.0
end

# Issue #4094: BatchMixedDuplicated in custom reverse rules (both with inline primal roots
# and with zero primal roots, e.g. raw Ptr + Float64).
struct BatchMixVecScalar
    v::Vector{Float64}
    s::Float64
end

@noinline function batch_mix_vec_fn(m::BatchMixVecScalar)
    return m.v[1] * m.s + 2.0 * m.s^2
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(batch_mix_vec_fn)},
        ::Type{<:Active},
        m::Union{MixedDuplicated{BatchMixVecScalar}, BatchMixedDuplicated{BatchMixVecScalar}},
    )
    p = EnzymeRules.needs_primal(config) ? batch_mix_vec_fn(m.val) : nothing
    return AugmentedReturn(p, nothing, nothing)
end

function EnzymeRules.reverse(
        config::RevConfigWidth{1},
        ::Const{typeof(batch_mix_vec_fn)},
        dret::Active,
        tape,
        m::MixedDuplicated{BatchMixVecScalar},
    )
    m.dval[].v[1] += dret.val * m.val.s
    m.dval[] = BatchMixVecScalar(m.dval[].v, m.dval[].s + dret.val * (m.val.v[1] + 4.0 * m.val.s))
    return (nothing,)
end

function EnzymeRules.reverse(
        config::RevConfigWidth{N},
        ::Const{typeof(batch_mix_vec_fn)},
        dret::NTuple{N, <:Active},
        tape,
        m::BatchMixedDuplicated{BatchMixVecScalar, N},
    ) where {N}
    for i in 1:N
        dr = dret[i].val
        m.dval[i][].v[1] += dr * m.val.s
        m.dval[i][] = BatchMixVecScalar(m.dval[i][].v, m.dval[i][].s + dr * (m.val.v[1] + 4.0 * m.val.s))
    end
    return (nothing,)
end

call_batch_mix_vec(v, s) = batch_mix_vec_fn(BatchMixVecScalar(v, s))
function jac_batch_mix_vec(x)
    y = [x[1]]
    r = batch_mix_vec_fn(BatchMixVecScalar(y, x[2]))
    return [r, 2.0 * r]
end

struct BatchMixPtrScalar
    p::Ptr{Float64}
    s::Float64
end

@noinline function batch_mix_ptr_fn(m::BatchMixPtrScalar)
    return unsafe_load(m.p) * m.s + 2.0 * m.s^2
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(batch_mix_ptr_fn)},
        ::Type{<:Active},
        m::Union{MixedDuplicated{BatchMixPtrScalar}, BatchMixedDuplicated{BatchMixPtrScalar}},
    )
    p = EnzymeRules.needs_primal(config) ? batch_mix_ptr_fn(m.val) : nothing
    return AugmentedReturn(p, nothing, nothing)
end

function EnzymeRules.reverse(
        config::RevConfigWidth{1},
        ::Const{typeof(batch_mix_ptr_fn)},
        dret::Active,
        tape,
        m::MixedDuplicated{BatchMixPtrScalar},
    )
    unsafe_store!(m.dval[].p, unsafe_load(m.dval[].p) + dret.val * m.val.s)
    m.dval[] = BatchMixPtrScalar(m.dval[].p, m.dval[].s + dret.val * (unsafe_load(m.val.p) + 4.0 * m.val.s))
    return (nothing,)
end

function EnzymeRules.reverse(
        config::RevConfigWidth{N},
        ::Const{typeof(batch_mix_ptr_fn)},
        dret::NTuple{N, <:Active},
        tape,
        m::BatchMixedDuplicated{BatchMixPtrScalar, N},
    ) where {N}
    for i in 1:N
        dr = dret[i].val
        unsafe_store!(m.dval[i][].p, unsafe_load(m.dval[i][].p) + dr * m.val.s)
        m.dval[i][] = BatchMixPtrScalar(m.dval[i][].p, m.dval[i][].s + dr * (unsafe_load(m.val.p) + 4.0 * m.val.s))
    end
    return (nothing,)
end

function call_batch_mix_ptr(v, s)
    GC.@preserve v begin
        return batch_mix_ptr_fn(BatchMixPtrScalar(pointer(v), s))
    end
end

@testset "BatchMixedDuplicated in custom reverse rules" begin
    # n_primal_roots == 1 (Vector + Float64)
    v = [5.0]
    dv1 = [0.0]
    dv2 = [0.0]
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(call_batch_mix_vec)},
        Active,
        BatchDuplicated{Vector{Float64}, 2},
        Active{Float64},
    )
    tape, prim, _ = fwd(Const(call_batch_mix_vec), BatchDuplicated(v, (dv1, dv2)), Active(7.0))
    @test prim ≈ 5.0 * 7.0 + 2.0 * 49.0
    dargs = rev(Const(call_batch_mix_vec), BatchDuplicated(v, (dv1, dv2)), Active(7.0), (1.0, 3.0), tape)
    @test dv1[1] ≈ 7.0
    @test dv2[1] ≈ 21.0
    @test dargs[1][2][1] ≈ 33.0
    @test dargs[1][2][2] ≈ 99.0

    J = Enzyme.jacobian(Reverse, jac_batch_mix_vec, [5.0, 7.0])
    @test J[1] ≈ [7.0 33.0; 14.0 66.0]

    # n_primal_roots == 0 (Ptr + Float64)
    v = [5.0]
    dv = [0.0]
    res1 = autodiff(Reverse, call_batch_mix_ptr, Active, Duplicated(v, dv), Active(7.0))
    @test dv[1] ≈ 7.0
    @test res1[1][2] ≈ 33.0

    v = [5.0]
    dv1 = [0.0]
    dv2 = [0.0]
    fwdp, revp = autodiff_thunk(
        ReverseSplitWithPrimal,
        Const{typeof(call_batch_mix_ptr)},
        Active,
        BatchDuplicated{Vector{Float64}, 2},
        Active{Float64},
    )
    tapep, primp, _ = fwdp(Const(call_batch_mix_ptr), BatchDuplicated(v, (dv1, dv2)), Active(7.0))
    @test primp ≈ 5.0 * 7.0 + 2.0 * 49.0
    dargsp = revp(Const(call_batch_mix_ptr), BatchDuplicated(v, (dv1, dv2)), Active(7.0), (1.0, 3.0), tapep)
    @test dv1[1] ≈ 7.0
    @test dv2[1] ≈ 21.0
    @test dargsp[1][2][1] ≈ 33.0
    @test dargsp[1][2][2] ≈ 99.0
end

end # ReverseMixedRules
