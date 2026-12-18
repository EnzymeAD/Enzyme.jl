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

struct BatchMixedRuleArg
    v::Vector{Float64}
    s::Float64
end
batchmixed_dot(p::BatchMixedRuleArg, x) = p.s * sum(p.v) * x
batchmixed_outer(p, x) = batchmixed_dot(p, x) + 0.0

function augmented_primal(
        config, ::Const{typeof(batchmixed_dot)}, ::Type{<:Active},
        p::Union{MixedDuplicated, BatchMixedDuplicated}, x::Active
    )
    primal = EnzymeRules.needs_primal(config) ? batchmixed_dot(p.val, x.val) : nothing
    return AugmentedReturn(primal, nothing, nothing)
end

function reverse(
        config, ::Const{typeof(batchmixed_dot)}, dret, tape,
        p::Union{MixedDuplicated, BatchMixedDuplicated}, x::Active
    )
    W = EnzymeRules.width(config)
    dr = W == 1 ? (dret.val,) : ntuple(i -> dret[i].val, Val(W))
    shadows = W == 1 ? (p.dval,) : p.dval
    for i in 1:W
        old = shadows[i][]
        shadows[i][] = BatchMixedRuleArg(old.v, old.s + dr[i] * sum(p.val.v) * x.val)
        old.v .+= dr[i] * p.val.s * x.val
    end
    dx = ntuple(i -> dr[i] * p.val.s * sum(p.val.v), Val(W))
    return (nothing, W == 1 ? dx[1] : dx)
end

# Issue #3559: each lane of a BatchMixedDuplicated argument to a rule has a different box.
@testset "BatchMixedDuplicated argument to a rule" begin
    p = BatchMixedRuleArg([1.0, 2.0], 3.0)
    d1 = Ref(BatchMixedRuleArg([0.0, 0.0], 0.0))
    d2 = Ref(BatchMixedRuleArg([0.0, 0.0], 0.0))
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(batchmixed_outer)}, Active,
        BatchMixedDuplicated{BatchMixedRuleArg, 2}, Active{Float64}
    )
    bm = BatchMixedDuplicated(p, (d1, d2))
    tape, prim, _ = fwd(Const(batchmixed_outer), bm, Active(2.0))
    @test prim ≈ 18.0
    res = rev(Const(batchmixed_outer), bm, Active(2.0), (1.0, 10.0), tape)
    @test res[1][2][1] ≈ 9.0
    @test res[1][2][2] ≈ 90.0
    @test d1[].s ≈ 6.0
    @test d2[].s ≈ 60.0
    @test d1[].v ≈ [6.0, 6.0]
    @test d2[].v ≈ [60.0, 60.0]

    dm = Ref(BatchMixedRuleArg([0.0, 0.0], 0.0))
    autodiff(Reverse, batchmixed_outer, Active, MixedDuplicated(p, dm), Active(2.0))
    @test dm[].s ≈ 6.0
    @test dm[].v ≈ [6.0, 6.0]
end

end # ReverseMixedRules
