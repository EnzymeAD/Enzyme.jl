using Enzyme, LLVM, Test

# The tape of a split reverse pass points to cached primal values, which may be active.
# An outer differentiation that keeps the tape in a container must keep the shadow of the
# tape (EnzymeAD/Enzyme.jl#4330).

# Through pointers, so that the tape holds only the pointers to the cached values of x
# (with array arguments it also holds the array objects, and is not constant for that).
function tape_sq!(y, x, n)
    GC.@preserve x y begin
        px = pointer(x)
        py = pointer(y)
        for i in 1:n
            unsafe_store!(py, unsafe_load(px, i)^2, i)
        end
    end
    return nothing
end

@testset "tape pointers are not guaranteed constant" begin
    world = Base.get_world_counter()
    for AS in (0, 1)
        P = Core.LLVMPtr{Any, AS}
        @test Enzyme.Compiler.active_reg(P, world) == Enzyme.Compiler.DupState
        @test !Enzyme.Compiler.guaranteed_const(P)
        @test Enzyme.Compiler.guaranteed_nonactive(P)
        @test !Enzyme.Compiler.guaranteed_const(Vector{P})
        @test !Enzyme.Compiler.guaranteed_const(Tuple{P, P})
        LLVM.@dispose ctx = LLVM.Context() begin
            dl = LLVM.DataLayout(LLVM.JITTargetMachine())
            @test string(Enzyme.Compiler.typetree(P, ctx, dl)) == "{[-1]:Pointer}"
        end
        p = reinterpret(P, UInt(0x1234))
        @test Enzyme.make_zero(p) === p
        @test Enzyme.Compiler.make_zero_immutable!(p, nothing) === p
        @test Enzyme.Compiler.recursive_add(p, p) === p
        @test Enzyme.accumulate_into(p, IdDict(), p, p, Val(false)) === (p, p)
    end
    # Primitive pointer types preserve their value in accumulate_into / deepcopy reverse.
    pf = Ptr{Float64}(UInt(0x1234))
    @test Enzyme.accumulate_into(pf, IdDict(), pf, pf, Val(false)) === (pf, pf)
    # A genuine pointer to nothing is still constant.
    @test Enzyme.Compiler.guaranteed_const(Ptr{Cvoid})
    @test Enzyme.Compiler.guaranteed_const(Core.LLVMPtr{Cvoid, 0})
    @test Enzyme.Compiler.guaranteed_const(Vector{Core.LLVMPtr{Cvoid, 0}})
end

# Forward over a split reverse pass whose tape is kept in an array between the two halves,
# as KernelAbstractions does with its per-block tapes. Without the shadow of the tape, the
# tangents of the cached values of x are lost.

# dx = d/dx (w ⋅ x .^ 2) = 2 x .* w
function tape_sq_grad!(dx, x, w)
    y = zero(x)
    yb = zero(x)
    fill!(dx, 0)
    fwd, rev = autodiff_thunk(
        ReverseSplitWithPrimal, Const{typeof(tape_sq!)}, Const,
        Duplicated{Vector{Float64}}, Duplicated{Vector{Float64}}, Const{Int}
    )
    TT = Enzyme.tape_type(
        ReverseSplitWithPrimal, Const{typeof(tape_sq!)}, Const,
        Duplicated{Vector{Float64}}, Duplicated{Vector{Float64}}, Const{Int}
    )
    @assert isbitstype(TT)
    tapes = Vector{TT}(undef, 1)
    tapes[1] = fwd(Const(tape_sq!), Duplicated(y, yb), Duplicated(x, dx), Const(length(x)))[1]
    yb .= w
    rev(Const(tape_sq!), Duplicated(y, yb), Duplicated(x, dx), Const(length(x)), tapes[1])
    return nothing
end

@testset "forward over reverse with the tape in an array" begin
    x = [1.0, 2.0, 3.0]
    v = [0.5, -1.0, 2.0]
    w = [1.0, 3.0, -2.0]
    dx = zero(x)
    tape_sq_grad!(dx, x, w)
    @test dx ≈ 2 .* x .* w
    # d/dt dx(x + t v) = 2 v .* w
    hv = zero(x)
    autodiff(Forward, tape_sq_grad!, Const, Duplicated(zero(x), hv), Duplicated(x, copy(v)), Const(w))
    @test hv ≈ 2 .* v .* w
end
