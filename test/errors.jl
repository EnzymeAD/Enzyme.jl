using Enzyme, Test

array_square(x) = 2 .* x

@testset "Array of Pointer Copy" begin
    @test_throws Enzyme.Compiler.EnzymeNonScalarReturnException Enzyme.gradient(Reverse, array_square, [2.0])
end


function sumsin(x)
    return sin(sum(x))
end

@testset "Incorrect thunk arguments" begin
    fwd, rev = Enzyme.autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(sumsin)}, Active, Duplicated{Vector{Float64}})

    @test_throws Enzyme.Compiler.ThunkCallError fwd(Duplicated([1.0], [2.0]))

    @test_throws Enzyme.Compiler.ThunkCallError fwd(Const(sumsin), Duplicated([1.0], [2.0]), Active(3.14))
end

struct BatchWidthParams
    α::Float64
    β::Float64
end
batch_width_f!(out, x, y) = (out[1] = 2 * sum(x) + 3 * sum(y); nothing)
batch_width_mf!(out, x, p) = (out[1] = 2 * sum(x) + 3 * p.α; nothing)
batch_width_g(x, y) = 2 * sum(x) + 3 * sum(y)
struct BatchWidthCallable
    v::Vector{Float64}
end
(c::BatchWidthCallable)(out, x) = (out[1] = sum(c.v) * sum(x); nothing)
mutable struct BatchWidthClosure
    a::Float64
end
(c::BatchWidthClosure)(x) = c.a * x * x
batch_width_h(x) = [x[1] * x[2]]

# An annotation with a different batch width than the thunk gave wrong derivatives or a crash.
@testset "Batch width mismatch of annotations" begin
    VF = Vector{Float64}
    BD2 = BatchDuplicated{VF, 2}
    mismatch = r"Batch width mismatch"

    # Width 1 annotations in a thunk of width 2
    @test_throws mismatch autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(batch_width_f!)}, Const{Nothing}, BD2, BD2, Duplicated{VF})
    @test_throws mismatch autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(batch_width_f!)}, Const{Nothing}, BD2, BD2, DuplicatedNoNeed{VF})
    @test_throws r"BatchMixedDuplicated" autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(batch_width_mf!)}, Const{Nothing}, BD2, BD2, MixedDuplicated{BatchWidthParams})
    @test_throws mismatch autodiff_thunk(ReverseSplitWithPrimal, Duplicated{BatchWidthCallable}, Const{Nothing}, BD2, BD2)
    @test_throws mismatch autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(batch_width_g)}, Duplicated, BD2, Const{VF})
    @test_throws mismatch autodiff_thunk(Forward, Const{typeof(batch_width_g)}, BatchDuplicated, BD2, Duplicated{VF})
    @test_throws mismatch autodiff_thunk(Forward, Const{typeof(batch_width_g)}, Duplicated{Float64}, BD2, Const{VF})

    # An explicit width in the mode
    mode = ReverseSplitWidth(ReverseSplitWithPrimal, Val(2))
    @test_throws mismatch autodiff_thunk(mode, Const{typeof(batch_width_f!)}, Const{Nothing}, Duplicated{VF}, Duplicated{VF}, Duplicated{VF})
    @test_throws mismatch autodiff_thunk(mode, Const{typeof(batch_width_f!)}, Const{Nothing}, BatchDuplicated{VF, 3}, BatchDuplicated{VF, 3}, Const{VF})

    # autodiff and autodiff_deferred
    bx() = BatchDuplicated([1.0, 1.0], ([0.0, 0.0], [0.0, 0.0]))
    bout() = BatchDuplicated(zeros(1), ([1.0], [10.0]))
    @test_throws mismatch autodiff(Reverse, batch_width_f!, Const, bout(), bx(), Duplicated([1.0], [0.0]))
    @test_throws mismatch autodiff(Reverse, batch_width_mf!, Const, bout(), bx(), MixedDuplicated(BatchWidthParams(1.0, 1.0), Ref(BatchWidthParams(0.0, 0.0))))
    @test_throws mismatch autodiff(Forward, batch_width_g, bx(), Duplicated([1.0], [5.0]))
    @test_throws mismatch autodiff_deferred(Reverse, Const(batch_width_f!), Const, bout(), bx(), Duplicated([1.0], [0.0]))

    # Annotations of the correct width
    x = bx()
    y = BatchDuplicated([1.0], ([0.0], [0.0]))
    autodiff(Reverse, batch_width_f!, Const, bout(), x, y)
    @test x.dval == ([2.0, 2.0], [20.0, 20.0])
    @test y.dval == ([3.0], [30.0])

    r1 = Ref(BatchWidthParams(0.0, 0.0))
    r2 = Ref(BatchWidthParams(0.0, 0.0))
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(batch_width_mf!)}, Const{Nothing}, BD2, BD2, BatchMixedDuplicated{BatchWidthParams, 2})
    out = bout()
    x = bx()
    p = BatchMixedDuplicated(BatchWidthParams(1.0, 1.0), (r1, r2))
    tape = fwd(Const(batch_width_mf!), out, x, p)[1]
    rev(Const(batch_width_mf!), out, x, p, tape)
    @test r1[] == BatchWidthParams(3.0, 0.0)
    @test r2[] == BatchWidthParams(30.0, 0.0)
    @test x.dval == ([2.0, 2.0], [20.0, 20.0])

    # A batch annotation in a thunk of width 1
    @test_throws r"Use Duplicated\{Vector\{Float64\}\}" autodiff_thunk(ReverseSplitWidth(ReverseSplitWithPrimal, Val(1)), Const{typeof(batch_width_f!)}, Const{Nothing}, BD2, BD2, BD2)

    # Const and Active are valid at all widths
    fwd, rev = autodiff_thunk(mode, Const{typeof(batch_width_g)}, Active, Const{VF}, Const{VF})
    @test fwd isa Enzyme.Compiler.AugmentedForwardThunk

    # The function annotation gives the width if no argument has a batch annotation
    c = BatchWidthClosure(3.0)
    d1 = BatchWidthClosure(0.0)
    d2 = BatchWidthClosure(0.0)
    res = autodiff(Reverse, BatchDuplicated(c, (d1, d2)), Active, Active(2.0))
    @test res[1][1] == (12.0, 12.0)
    @test (d1.a, d2.a) == (4.0, 4.0)
    res = autodiff(Forward, BatchDuplicated(c, (BatchWidthClosure(1.0), BatchWidthClosure(10.0))), Const(2.0))
    @test values(res[1]) == (4.0, 40.0)
    d1 = BatchWidthClosure(0.0)
    d2 = BatchWidthClosure(0.0)
    res = autodiff_deferred(Reverse, BatchDuplicated(c, (d1, d2)), Active, Active(2.0))
    @test res[1][1] == (12.0, 12.0)
    @test (d1.a, d2.a) == (4.0, 4.0)
    d1 = BatchWidthClosure(0.0)
    d2 = BatchWidthClosure(0.0)
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, BatchDuplicated{BatchWidthClosure, 2}, Active, Active{Float64})
    fa = BatchDuplicated(c, (d1, d2))
    tape = fwd(fa, Active(2.0))[1]
    @test rev(fa, Active(2.0), (1.0, 10.0), tape)[1][1] == (12.0, 120.0)
    @test (d1.a, d2.a) == (4.0, 40.0)
    res = autodiff_deferred(Forward, BatchDuplicated(c, (BatchWidthClosure(1.0), BatchWidthClosure(10.0))), Duplicated, Const(2.0))
    @test values(res[1]) == (4.0, 40.0)
    d1 = BatchWidthClosure(0.0)
    d2 = BatchWidthClosure(0.0)
    FA = BatchDuplicated{BatchWidthClosure, 2}
    TapeType = tape_type(ReverseSplitWithPrimal, FA, Active{Float64}, Active{Float64})
    fwd, rev = autodiff_deferred_thunk(ReverseSplitWithPrimal, TapeType, FA, Active{Float64}, Active{Float64})
    fa = BatchDuplicated(c, (d1, d2))
    tape = fwd(fa, Active(2.0))[1]
    @test rev(fa, Active(2.0), (1.0, 10.0), tape)[1][1] == (12.0, 120.0)
    @test (d1.a, d2.a) == (4.0, 40.0)
    @test_throws "Multiple distinct batch sizes" autodiff(Forward, BatchDuplicated(c, (d1, d2, d1)), BatchDuplicated(2.0, (1.0, 1.0)))

    # A `Duplicated` return annotation is not valid in a thunk of width 2
    @test_throws mismatch tape_type(ReverseSplitWithPrimal, Const{typeof(batch_width_h)}, Duplicated, BD2)
    @test_throws mismatch tape_type(ReverseSplitWithPrimal, Const{typeof(batch_width_h)}, Duplicated{VF}, BD2)
    TapeType = tape_type(ReverseSplitWithPrimal, Const{typeof(batch_width_h)}, BD2, BD2)
    @test_throws mismatch autodiff_deferred_thunk(ReverseSplitWithPrimal, TapeType, Const{typeof(batch_width_h)}, Duplicated, BD2)
    @test_throws mismatch autodiff_deferred_thunk(ReverseSplitWithPrimal, TapeType, Const{typeof(batch_width_h)}, Duplicated{VF}, BD2)

    # A `BatchDuplicated` return annotation without parameters gets the return type and the width
    @testset "deferred thunk with return annotation $A" for A in (BatchDuplicated, BD2)
        TapeType = tape_type(ReverseSplitWithPrimal, Const{typeof(batch_width_h)}, A, BD2)
        fwd, rev = autodiff_deferred_thunk(ReverseSplitWithPrimal, TapeType, Const{typeof(batch_width_h)}, A, BD2)
        @test fwd isa Enzyme.Compiler.AugmentedForwardThunk{Ptr{Cvoid}, Const{typeof(batch_width_h)}, BD2}
        x = BatchDuplicated([2.0, 5.0], (zeros(2), zeros(2)))
        tape, prim, shadows = fwd(Const(batch_width_h), x)
        @test prim == [10.0]
        shadows[1][1] = 1.0
        shadows[2][1] = 10.0
        rev(Const(batch_width_h), x, tape)
        @test x.dval == ([5.0, 2.0], [50.0, 20.0])
    end
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(batch_width_h)}, BatchDuplicated, BD2)
    @test fwd isa Enzyme.Compiler.AugmentedForwardThunk{Ptr{Cvoid}, Const{typeof(batch_width_h)}, BD2}
    res = autodiff_deferred(Forward, Const(batch_width_g), BatchDuplicated, bx(), Const([1.0]))
    @test values(res[1]) == (0.0, 0.0)
    res = autodiff_deferred(Forward, BatchDuplicated(c, (BatchWidthClosure(1.0), BatchWidthClosure(10.0))), BatchDuplicated, Const(2.0))
    @test values(res[1]) == (4.0, 40.0)
end
