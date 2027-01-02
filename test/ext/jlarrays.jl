using Enzyme, Test, JLArrays
using LinearAlgebra: mul!, dot, transpose, adjoint, Symmetric

function jlres(x)
    return 2 * collect(x)
end

@testset "JLArrays" begin
    # TODO fix activity of jlarray
    # Enzyme.jacobian(Forward, jlres, JLArray([3.0, 5.0]))
    # Enzyme.jacobian(Reverse, jlres, JLArray([3.0, 5.0]))
end

#=
The AbstractGPUArray matmul/dot rules. JLArray is a CPU-backed AbstractGPUArray,
so it hits the same LinearAlgebra entry points a real backend does, no device
needed.

The rules sit on the storage-level product LinearAlgebra hands GPU arrays to
(`generic_matmatmul!` / `generic_matvecmul!` before Julia 1.13, the `mul!` methods
taking wrapper chars from then on), so these tests call `mul!` into an explicit
buffer and seed the output shadow with ones, which is what `sum(C)` would hand
back.
=#
@testset "GPUArrays linalg rules" begin
    jl(x) = JLArray(x)

    function matmul!(C, A, B)
        mul!(C, A, B)
        return nothing
    end

    # Central differences over the entries of `X0`. For complex inputs Enzyme's
    # cotangent of a real loss is ∂L/∂Re + i·∂L/∂Im, so the imaginary direction
    # gets its own difference.
    function fdgrad(f, X0, ϵ = 1.0e-6)
        g = zero(X0)
        for idx in eachindex(X0)
            Xp = copy(X0); Xp[idx] += ϵ
            Xm = copy(X0); Xm[idx] -= ϵ
            g[idx] = (f(Xp) - f(Xm)) / (2ϵ)
            if eltype(X0) <: Complex
                Xip = copy(X0); Xip[idx] += im * ϵ
                Xim = copy(X0); Xim[idx] -= im * ϵ
                g[idx] += im * (f(Xip) - f(Xim)) / (2ϵ)
            end
        end
        return g
    end

    @testset "matmul reverse ($m×$k × $k×$n)" for (m, k, n) in ((3, 4, 2), (5, 5, 1))
        A0 = randn(m, k)
        B0 = randn(k, n)

        # dC = ones is the cotangent of sum(A·B); analytic grads dA = ones·B',
        # dB = A'·ones
        dA = jl(zero(A0))
        dB = jl(zero(B0))
        Enzyme.autodiff(
            Reverse, matmul!, Const,
            Duplicated(jl(zeros(m, n)), jl(ones(m, n))),
            Duplicated(jl(A0), dA), Duplicated(jl(B0), dB),
        )

        ones_mn = ones(m, n)
        @test collect(dA) ≈ ones_mn * B0'
        @test collect(dB) ≈ A0' * ones_mn
    end

    # Width 2, the only case that reaches `_bget` and the `ntuple(Val(N))` loops.
    # The shadows start at different values, so this also checks each batch
    # element accumulates into its own array.
    @testset "batched matmul reverse" begin
        m, k, n = 3, 4, 2
        A0 = randn(m, k)
        B0 = randn(k, n)
        dA1 = jl(fill(1.0, m, k))
        dA2 = jl(fill(-2.0, m, k))
        Enzyme.autodiff(
            Reverse, matmul!, Const,
            BatchDuplicated(jl(zeros(m, n)), (jl(ones(m, n)), jl(ones(m, n)))),
            BatchDuplicated(jl(A0), (dA1, dA2)), Const(jl(B0)),
        )
        expected = ones(m, n) * B0'
        @test collect(dA1) ≈ 1.0 .+ expected
        @test collect(dA2) ≈ -2.0 .+ expected
    end

    # Active α at width 2, where the cotangent comes back as a tuple of scalars:
    # dα[i] = ⟨dCᵢ, A·B⟩.
    @testset "batched matmul reverse, Active alpha" begin
        m, k, n = 3, 4, 2
        A0 = randn(m, k)
        B0 = randn(k, n)
        function lossα!(C, A, B, α)
            mul!(C, A, B, α, 0.5)
            return nothing
        end
        out = Enzyme.autodiff(
            Reverse, lossα!, Const,
            BatchDuplicated(jl(randn(m, n)), (jl(ones(m, n)), jl(fill(2.0, m, n)))),
            Const(jl(A0)), Const(jl(B0)), Active(2.0),
        )
        s = sum(A0 * B0)
        @test all(out[1][4] .≈ (s, 2.0 * s))
    end

    # A `Const` output has no shadow, so the rule returns early and the operands
    # get nothing.
    @testset "Const output buffer" begin
        m, k, n = 3, 4, 2
        dA = jl(fill(7.0, m, k))
        Enzyme.autodiff(
            Reverse, matmul!, Const,
            Const(jl(zeros(m, n))), Duplicated(jl(randn(m, k)), dA),
            Const(jl(randn(k, n))),
        )
        @test all(collect(dA) .≈ 7.0)
    end

    # The rule keeps copies of its operands in the tape. The copies must stay
    # alive if the garbage collector runs between the forward pass and the
    # reverse pass. A freed copy gives "Attempt to use a freed reference".
    @testset "tape survives a garbage collection" begin
        X0 = randn(6, 3)
        β0 = randn(3)
        function gcollect!(y, z, X, β)
            mul!(z, X, β)
            GC.gc(true)
            mul!(y, transpose(X), z)
            return nothing
        end
        dβ = jl(zero(β0))
        Enzyme.autodiff(
            Reverse, gcollect!, Const,
            Duplicated(jl(zeros(3)), jl(ones(3))), Duplicated(jl(zeros(6)), jl(zeros(6))),
            Duplicated(jl(X0), jl(zero(X0))), Duplicated(jl(β0), dβ),
        )
        @test collect(dβ) ≈ transpose(X0) * (X0 * ones(3)) rtol = 1.0e-8
    end

    # The same operand plain and transposed, both products matrix-vector: two
    # passes through the matvec entry point, tA = 'N' then 'T'.
    @testset "matvec reverse with transpose" begin
        X0 = randn(6, 3)
        β0 = randn(3)
        function g!(y, z, X, β)
            mul!(z, X, β)
            mul!(y, transpose(X), z)
            return nothing
        end
        dX = jl(zero(X0))
        dβ = jl(zero(β0))
        Enzyme.autodiff(
            Reverse, g!, Const,
            Duplicated(jl(zeros(3)), jl(ones(3))), Duplicated(jl(zeros(6)), jl(zeros(6))),
            Duplicated(jl(X0), dX), Duplicated(jl(β0), dβ),
        )

        gcpu(X, β) = sum(transpose(X) * (X * β))
        @test collect(dβ) ≈ fdgrad(β -> gcpu(X0, β), β0) rtol = 1.0e-4
        @test collect(dX) ≈ fdgrad(X -> gcpu(X, β0), X0) rtol = 1.0e-4
    end

    #=
    Wrapped operands, where the char algebra in `_pullback!` actually matters: the
    chars differ per combination, 'C' is a real adjoint once the eltype is complex,
    and a transposed complex operand needs a materialized conjugate that no char
    can express. A real `dC` of ones seeds `real(sum(C))`, which is what `fdgrad`
    differentiates.
    =#
    @testset "matmul reverse, $name" for (name, T, wa, wb) in (
            ("transpose(A)·B", Float64, transpose, identity),
            ("A·transpose(B)", Float64, identity, transpose),
            ("adjoint(A)·B, complex", ComplexF64, adjoint, identity),
            ("transpose(A)·B, complex", ComplexF64, transpose, identity),
            ("A·adjoint(B), complex", ComplexF64, identity, adjoint),
        )
        m, k, n = 3, 4, 2
        A0 = randn(T, wa === identity ? (m, k) : (k, m))
        B0 = randn(T, wb === identity ? (k, n) : (n, k))
        cpu(A) = real(sum(wa(A) * wb(B0)))

        function wrapped_mul!(C, A, B)
            mul!(C, wa(A), wb(B))
            return nothing
        end
        dA = jl(zero(A0))
        Enzyme.autodiff(
            Reverse, wrapped_mul!, Const,
            Duplicated(jl(zeros(T, m, n)), jl(ones(T, m, n))),
            Duplicated(jl(copy(A0)), dA), Const(jl(B0)),
        )

        @test collect(dA) ≈ fdgrad(cpu, A0) rtol = 1.0e-4
    end

    # 5-arg `mul!`, which the tests above miss: β ≠ 0 scales dC by conj(β), and an
    # Active α/β has to come back as the scalar's own type (one `MulAddMul` before
    # Julia 1.12).
    @testset "mul! beta != 0 and Active alpha/beta" begin
        A0 = randn(3, 4)
        B0 = randn(4, 2)
        C0 = randn(3, 2)

        # loss = sum(2·A·B + 0.5·C₀)  ⇒  dA = 2·ones·B',  dC₀ = 0.5
        function loss!(C, A, B)
            mul!(C, A, B, 2.0, 0.5)
            return nothing
        end
        dA = jl(zero(A0))
        dC = jl(ones(3, 2))
        Enzyme.autodiff(
            Reverse, loss!, Const,
            Duplicated(jl(copy(C0)), dC), Duplicated(jl(A0), dA), Const(jl(B0)),
        )
        @test collect(dA) ≈ 2.0 .* (ones(3, 2) * B0')
        @test all(collect(dC) .≈ 0.5)

        # dα = sum(A·B) and dβ = sum(C₀) come back as Active argument cotangents
        function lossα!(C, A, B, α)
            mul!(C, A, B, α, 0.5)
            return nothing
        end
        outα = Enzyme.autodiff(
            Reverse, lossα!, Const,
            Duplicated(jl(copy(C0)), jl(ones(3, 2))), Duplicated(jl(A0), jl(zero(A0))),
            Const(jl(B0)), Active(2.0),
        )
        @test outα[1][4] ≈ sum(A0 * B0)

        function lossβ!(C, A, B, β)
            mul!(C, A, B, 2.0, β)
            return nothing
        end
        outβ = Enzyme.autodiff(
            Reverse, lossβ!, Const,
            Duplicated(jl(copy(C0)), jl(ones(3, 2))), Duplicated(jl(A0), jl(zero(A0))),
            Const(jl(B0)), Active(0.5),
        )
        @test outβ[1][4] ≈ sum(C0)
    end

    @testset "dot reverse" begin
        a0 = randn(8)
        b0 = randn(8)
        h(a, b) = dot(a, b)
        da = jl(zero(a0))
        db = jl(zero(b0))
        Enzyme.autodiff(Reverse, h, Active, Duplicated(jl(a0), da), Duplicated(jl(b0), db))
        @test collect(da) ≈ b0
        @test collect(db) ≈ a0
    end

    # Batched, so the return cotangent is a tuple of `Active`s. The shadows start
    # apart to check per-element accumulation.
    @testset "batched dot reverse" begin
        a0 = randn(6)
        b0 = randn(6)
        h(a, b) = dot(a, b)
        da1 = jl(fill(1.0, 6))
        da2 = jl(fill(-2.0, 6))
        Enzyme.autodiff(
            Reverse, h, Active,
            BatchDuplicated(jl(a0), (da1, da2)), Const(jl(b0)),
        )
        @test collect(da1) ≈ 1.0 .+ b0
        @test collect(da2) ≈ -2.0 .+ b0
    end

    # Only `a`'s cotangent picks up conj(dr), which a real cotangent can't tell
    # apart, so the loss is complex (dr = 2-3im). Reference values come from Enzyme
    # on plain `Array`s, which these rules don't touch.
    @testset "dot reverse, complex conjugation" begin
        a0 = ComplexF64[1 + 2im, -3 + 1im, 0.5 - 1.5im]
        b0 = ComplexF64[2 - 1im, 0.25 + 3im, -1 + 0.5im]
        closs(a, b) = real((2 + 3im) * dot(a, b))

        ref_da, ref_db = zero(a0), zero(b0)
        Enzyme.autodiff(
            Reverse, closs, Active,
            Duplicated(copy(a0), ref_da), Duplicated(copy(b0), ref_db),
        )

        da, db = jl(zero(a0)), jl(zero(b0))
        Enzyme.autodiff(
            Reverse, closs, Active,
            Duplicated(jl(copy(a0)), da), Duplicated(jl(copy(b0)), db),
        )
        @test collect(da) ≈ ref_da
        @test collect(db) ≈ ref_db
        # and explicitly: conj on `a`'s cotangent only
        @test collect(da) ≈ conj(2 - 3im) .* b0
        @test collect(db) ≈ (2 - 3im) .* a0
    end

    # Symmetric/Hermitian operands need their cotangent projected onto the stored
    # triangle, which isn't a matmul, so the rule rejects them for now. Triangular
    # operands go elsewhere in LinearAlgebra and have no rule at all.
    @testset "Symmetric operand is rejected" begin
        n = 4
        X0 = randn(n, n)
        dX = jl(zero(X0))
        @test_throws ArgumentError Enzyme.autodiff(
            Reverse, matmul!, Const,
            Duplicated(jl(zeros(n, 3)), jl(ones(n, 3))),
            Duplicated(Symmetric(jl(X0), :U), Symmetric(dX, :U)), Const(jl(randn(n, 3))),
        )
    end
end

#=
The AbstractGPUArray reduction rules. `sum`/`mapreduce` over a GPU array goes
through `GPUArrays._mapreduce`, which allocates the output and, before GPUArrays
12, fills it with `GPUArrays.mapreducedim!`; both have rules in
EnzymeGPUArraysExt. GPUArrays 12 reduces with AcceleratedKernels and has no
`mapreducedim!`, so there only the `_mapreduce` rules apply. Without them Enzyme
descends into the backend reduction kernel, which aborts on a JLArray.
=#
@testset "GPUArrays reduction rules" begin
    jl(x) = JLArray(x)
    x0 = [1.0, 2.0, 3.0, 4.0]
    scaled(x) = 3.0 * sum(x)

    @testset "reverse" begin
        dx = jl(zeros(4))
        Enzyme.autodiff(Reverse, scaled, Active, Duplicated(jl(x0), dx))
        @test collect(dx) ≈ fill(3.0, 4)
    end

    @testset "reverse, batched" begin
        d1, d2 = jl(zeros(4)), jl(zeros(4))
        Enzyme.autodiff(Reverse, scaled, Active, BatchDuplicated(jl(x0), (d1, d2)))
        @test collect(d1) ≈ fill(3.0, 4)
        @test collect(d2) ≈ fill(3.0, 4)
    end

    @testset "forward" begin
        dx = jl([1.0, 1.0, 0.0, 0.0])
        res = only(Enzyme.autodiff(Forward, scaled, Duplicated, Duplicated(jl(x0), dx)))
        @test res ≈ 6.0
    end

    @testset "forward, batched" begin
        seeds = (jl([1.0, 0.0, 0.0, 0.0]), jl([0.0, 1.0, 0.0, 0.0]))
        res = only(
            Enzyme.autodiff(
                Forward, scaled, BatchDuplicated, BatchDuplicated(jl(x0), seeds),
            )
        )
        @test res[1] ≈ 3.0
        @test res[2] ≈ 3.0
    end

    # `init` is a constant offset, so it must not appear in the tangent.
    @testset "forward, init" begin
        suminit(x) = sum(x; init = 5.0)
        dx = jl([1.0, 1.0, 0.0, 0.0])
        res = only(Enzyme.autodiff(Forward, suminit, Duplicated, Duplicated(jl(x0), dx)))
        @test res ≈ 2.0
    end

    # `sum` of a complex array is complex, so take a real loss off it; each
    # entry's cotangent is then 1.
    @testset "complex eltype" begin
        realsum(x) = real(sum(x))
        c0 = ComplexF64[1 + 2im, 3 - 1im]
        dc = jl(zeros(ComplexF64, 2))
        Enzyme.autodiff(Reverse, realsum, Active, Duplicated(jl(c0), dc))
        @test collect(dc) ≈ fill(complex(1.0), 2)
    end

    # `sum(x; init)` with no `dims` is a scalar again; on GPUArrays 12 a missing
    # `init` is `_NoInit()` rather than `nothing`.
    @testset "reverse, init" begin
        suminit(x) = sum(x; init = 5.0)
        dx = jl(zeros(4))
        Enzyme.autodiff(Reverse, suminit, Active, Duplicated(jl(x0), dx))
        @test collect(dx) ≈ ones(4)
    end

    #=
    With `dims` the result is an array, so its cotangent arrives through the
    shadow the rule returns instead of as an `Active` (#3808). Each entry of `x`
    feeds one entry of the result, so the cotangent broadcasts back along the
    reduced dims. The losses stay off broadcasts, which a JLArray can't
    differentiate (see the `fill!` rule below).
    =#
    @testset "dims" begin
        X0 = [1.0 2.0 3.0; 4.0 5.0 6.0]
        w = jl([1.0, 2.0, 3.0])
        sum1(x) = 2.0 * sum(sum(x; dims = 1))
        sum2(x) = 2.0 * sum(sum(x; dims = 2))
        sum12(x) = 2.0 * sum(sum(x; dims = (1, 2)))
        # weights the reduced entries differently, so a cotangent that ends up
        # in the wrong place shows
        wsum1(w, x) = dot(w, vec(sum(x; dims = 1)))

        @testset "reverse $(nameof(g))" for g in (sum1, sum2, sum12)
            dx = jl(zeros(2, 3))
            Enzyme.autodiff(Reverse, g, Active, Duplicated(jl(X0), dx))
            @test collect(dx) ≈ fill(2.0, 2, 3)
        end

        @testset "reverse, weighted" begin
            dx = jl(zeros(2, 3))
            Enzyme.autodiff(Reverse, wsum1, Active, Const(w), Duplicated(jl(X0), dx))
            @test collect(dx) ≈ [1.0 2.0 3.0; 1.0 2.0 3.0]
        end

        @testset "reverse, batched" begin
            d1, d2 = jl(zeros(2, 3)), jl(zeros(2, 3))
            Enzyme.autodiff(Reverse, sum1, Active, BatchDuplicated(jl(X0), (d1, d2)))
            @test collect(d1) ≈ fill(2.0, 2, 3)
            @test collect(d2) ≈ fill(2.0, 2, 3)
        end

        # `init` is a constant offset, so it must not change the cotangent.
        @testset "reverse, init" begin
            suminit1(x) = 2.0 * sum(sum(x; dims = 1, init = 5.0))
            dx = jl(zeros(2, 3))
            Enzyme.autodiff(Reverse, suminit1, Active, Duplicated(jl(X0), dx))
            @test collect(dx) ≈ fill(2.0, 2, 3)
        end

        # An unused reduction has a `Const` result and must not contribute.
        @testset "reverse, unused result" begin
            unused(x) = (sum(x; dims = 1); sum(x))
            dx = jl(zeros(2, 3))
            Enzyme.autodiff(Reverse, unused, Active, Duplicated(jl(X0), dx))
            @test collect(dx) ≈ ones(2, 3)
        end

        @testset "forward" begin
            colsums(x) = sum(x; dims = 1)
            dX = jl([1.0 0.0 1.0; 1.0 1.0 0.0])
            res = only(Enzyme.autodiff(Forward, colsums, Duplicated, Duplicated(jl(X0), dX)))
            @test collect(res) ≈ [2.0 1.0 1.0]

            res = only(Enzyme.autodiff(Forward, sum1, Duplicated, Duplicated(jl(X0), dX)))
            @test res ≈ 2.0 * 4.0
        end
    end
end

# A float alongside a field that carries no derivative, so the bulk path can't
# be used and `make_zero` has to go through the host.
struct MixedField
    x::Float64
    i::Int
end

#=
`make_zero`/`make_zero!` are defined element-wise, which would need scalar
indexing on a GPU array, so EnzymeGPUArraysCoreExt zeroes in bulk when every
part of the element type is a float and falls back to a host round-trip
otherwise.
=#
@testset "GPUArrays make_zero" begin
    jl(x) = JLArray(x)

    @testset "bulk path" begin
        x = jl([1.0, 2.0, 3.0])
        z = Enzyme.make_zero(x)
        @test z isa JLArray{Float64, 1}
        @test collect(z) == zeros(3)
        # the input is left alone
        @test collect(x) == [1.0, 2.0, 3.0]

        c = jl(ComplexF64[1 + 2im, 3 - 1im])
        @test collect(Enzyme.make_zero(c)) == zeros(ComplexF64, 2)

        Enzyme.make_zero!(x)
        @test collect(x) == zeros(3)
    end

    @testset "host path" begin
        p = jl([MixedField(1.0, 7), MixedField(2.0, 9)])
        z = Enzyme.make_zero(p)
        @test z isa JLArray{MixedField, 1}
        # only the float part is zeroed
        @test collect(z) == [MixedField(0.0, 7), MixedField(0.0, 9)]

        Enzyme.make_zero!(p)
        @test collect(p) == [MixedField(0.0, 7), MixedField(0.0, 9)]
    end

    # Like `Array`: an inactive element type is returned as is.
    @testset "inactive eltype" begin
        idx = jl([1, 2, 3])
        @test Enzyme.make_zero(idx) === idx
        Enzyme.make_zero!(idx)
        @test collect(idx) == [1, 2, 3]
    end

    # Two references to the same array have to come back as one zeroed array.
    @testset "aliasing" begin
        x = jl([1.0, 2.0])
        za, zb = Enzyme.make_zero((x, x))
        @test za === zb
        @test collect(za) == zeros(2)
    end
end

#=
The AbstractGPUArray `fill!` rule. Without it Enzyme descends into the backend
fill kernel, which a JLArray can't differentiate (KernelAbstractions has no
`mkcontext` for the JL backend under Enzyme) and which is an opaque `memset` on
CUDA.
=#
@testset "GPUArrays fill! rules" begin
    jl(x) = JLArray(x)

    function fillsum(A, x)
        fill!(A, x)
        return sum(A)
    end

    function fillonly(A, x)
        fill!(A, x)
        return nothing
    end

    # every entry of `A` is `x`, so d(sum(A))/dx is `length(A)`
    @testset "reverse" begin
        dA = jl(zeros(5))
        res = Enzyme.autodiff(
            Reverse, fillsum, Active, Duplicated(jl(zeros(5)), dA), Active(3.0),
        )
        @test res[1][2] ≈ 5.0
        # `fill!` overwrites `A`, so its shadow is consumed
        @test collect(dA) == zeros(5)
    end

    @testset "reverse, scaled" begin
        scaledfill(A, x) = 2.0 * fillsum(A, x)
        res = Enzyme.autodiff(
            Reverse, scaledfill, Active, Duplicated(jl(zeros(5)), jl(zeros(5))),
            Active(1.5),
        )
        @test res[1][2] ≈ 10.0
    end

    @testset "reverse, batched" begin
        seeds = (jl(zeros(4)), jl(zeros(4)))
        res = Enzyme.autodiff(
            Reverse, fillsum, Active, BatchDuplicated(jl(zeros(4)), seeds), Active(1.0),
        )
        @test res[1][2] == (4.0, 4.0)
    end

    @testset "forward" begin
        dA = jl(zeros(3))
        Enzyme.autodiff(
            Forward, fillonly, Const, Duplicated(jl(zeros(3)), dA), Duplicated(2.0, 1.0),
        )
        @test collect(dA) ≈ ones(3)
    end

    # a `Const` fill value leaves no derivative behind, so the shadow is cleared
    # rather than left holding whatever it had
    @testset "forward, constant fill value" begin
        dA = jl(ones(3))
        Enzyme.autodiff(
            Forward, fillonly, Const, Duplicated(jl(zeros(3)), dA), Const(2.0),
        )
        @test collect(dA) == zeros(3)
    end

    @testset "Float32" begin
        dA = jl(zeros(Float32, 6))
        res = Enzyme.autodiff(
            Reverse, fillsum, Active, Duplicated(jl(zeros(Float32, 6)), dA),
            Active(1.0f0),
        )
        @test res[1][2] isa Float32
        @test res[1][2] ≈ 6.0f0
    end

    # CUDA's rule stopped at the memset-compatible element types, so neither
    # Float64 above nor complex here was covered before.
    @testset "complex eltype" begin
        function realfillsum(A, x)
            fill!(A, x)
            return real(sum(A))
        end
        dA = jl(zeros(ComplexF64, 4))
        res = Enzyme.autodiff(
            Reverse, realfillsum, Active, Duplicated(jl(zeros(ComplexF64, 4)), dA),
            Active(1.0 + 0im),
        )
        @test res[1][2] ≈ 4.0 + 0im
    end
end

# `GPUArrays.DataRef` ownership and refcounting rules in `EnzymeGPUArraysExt`:
# `copy(::DataRef)` (`view`/`reshape`/`reinterpret`), `DataRef(finalizer, ref)`,
# `unsafe_free!`, and `AbstractGPUArray(undef, ...)`.
@testset "GPUArrays view and reshape keep the shadow buffer alive" begin
    refcount(a) = a.data.rc.count[]

    @testset "$name" for (name, f, exp_dx) in (
            ("view", x -> sum(view(x, 1:2)), [1.0, 1.0, 0.0, 0.0]),
            ("reshape", x -> sum(reshape(x, 2, :)), ones(4)),
            ("reinterpret", x -> sum(reinterpret(Float64, reshape(x, 2, :))), ones(4)),
        )
        x = JLArray(ones(4))
        dx = JLArray(zeros(4))
        autodiff(Reverse, f, Active, Duplicated(x, dx))
        GC.gc(true)
        @test refcount(x) == 1
        @test refcount(dx) == 1
        @test Array(dx) == exp_dx

        x2 = JLArray(ones(4))
        dx2 = JLArray(collect(1.0:4.0))
        df = autodiff(Forward, f, Duplicated(x2, dx2))[1]
        GC.gc(true)
        @test refcount(x2) == 1
        @test refcount(dx2) == 1
        @test df == dot(exp_dx, 1.0:4.0)
    end

    @testset "constant with runtime activity (#3370)" begin
        for f in (
                p -> sum(reshape(p.c, 2, :)) * sum(p.x),
                p -> sum(view(p.c, 1:2)) * sum(p.x),
            )
            c, x, dx = JLArray(ones(4)), JLArray(ones(2)), JLArray(zeros(2))
            autodiff(
                set_runtime_activity(Reverse), f, Active,
                Duplicated((; c, x), (; c, x = dx)),
            )
            GC.gc(true)
            @test refcount(c) == 1

            c2, x2, dx2 = JLArray(ones(4)), JLArray(ones(2)), JLArray(ones(2))
            autodiff(
                set_runtime_activity(Forward), f,
                Duplicated((; c = c2, x = x2), (; c = c2, x = dx2)),
            )
            GC.gc(true)
            @test refcount(c2) == 1
        end

        # Statically `Const` GPU array under runtime activity (including `Flux.gradient`
        # closure-captured inputs).
        f_const(a, x) = a * sum(reshape(x, 2, :))
        c = JLArray(ones(4))
        res = autodiff(set_runtime_activity(Reverse), f_const, Active, Active(2.0), Const(c))
        GC.gc(true)
        @test res[1][1] == 4.0
        @test refcount(c) == 1

        c2 = JLArray(ones(4))
        autodiff(set_runtime_activity(Forward), f_const, Duplicated(2.0, 1.0), Const(c2))
        GC.gc(true)
        @test refcount(c2) == 1

        W, dW = JLArray(ones(2, 2)), JLArray(zeros(2, 2))
        cx = JLArray(ones(4))
        g_mm(M, b) = sum(M * reshape(b, 2, :))
        autodiff(set_runtime_activity(Reverse), g_mm, Active, Duplicated(W, dW), Const(cx))
        GC.gc(true)
        @test refcount(cx) == 1
        @test refcount(W) == 1
        @test refcount(dW) == 1
        @test Array(dW) == fill(2.0, 2, 2)

        c3 = JLArray(ones(4))
        W2, dW2 = JLArray(ones(2, 2)), JLArray(zeros(2, 2))
        h_cap(M) = sum(M * reshape(c3, 2, :))
        autodiff(set_runtime_activity(Reverse), Const(h_cap), Active, Duplicated(W2, dW2))
        GC.gc(true)
        @test refcount(c3) == 1
        @test Array(dW2) == fill(2.0, 2, 2)

        # Without runtime activity, creating an active view of a `Const` array must error
        # without leaking a refcount on `c4`.
        c4 = JLArray(ones(4))
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
            Reverse, f_const, Active, Active(2.0), Const(c4),
        )
        GC.gc(true)
        @test refcount(c4) == 1
    end

    @testset "batched reshape" begin
        f_b(p) = sum(reshape(p.c, 2, :)) * sum(p.x)
        c, x = JLArray(ones(4)), JLArray(ones(2))
        dc2, dx1, dx2 = JLArray(ones(4)), JLArray(ones(2)), JLArray(ones(2))
        autodiff(
            set_runtime_activity(Forward), f_b,
            BatchDuplicated((; c, x), ((; c, x = dx1), (; c = dc2, x = dx2))),
        )
        GC.gc(true)
        @test refcount(c) == 1
        @test refcount(dc2) == 1

        c_r, x_r = JLArray(ones(4)), JLArray(ones(2))
        dc2_r, dx1_r, dx2_r = JLArray(zeros(4)), JLArray(zeros(2)), JLArray(zeros(2))
        autodiff(
            set_runtime_activity(Reverse), f_b, Active,
            BatchDuplicated(
                (; c = c_r, x = x_r),
                ((; c = c_r, x = dx1_r), (; c = dc2_r, x = dx2_r)),
            ),
        )
        GC.gc(true)
        @test refcount(c_r) == 1
        @test refcount(dc2_r) == 1
    end

    @testset "forward shadow-only return" begin
        fwd_reshape_only(c, dc) =
            autodiff(Forward, a -> reshape(a, 2, :), Duplicated, Duplicated(c, dc))[1]
        c, dc = JLArray(ones(4)), JLArray(ones(4))
        sh = fwd_reshape_only(c, dc)
        GC.gc(true)
        @test refcount(c) == 1
        @test refcount(dc) == 2
        sh = nothing
        GC.gc(true)
        @test refcount(c) == 1
        @test refcount(dc) == 1
    end

    @testset "unsafe_free! in forward and reverse mode" begin
        function free_view(a)
            v = reshape(a, 2, :)
            s = sum(v)
            JLArrays.GPUArrays.unsafe_free!(v)
            return s
        end

        # Forward mode releases both primal and shadow handles immediately (no GC needed).
        x, dx = JLArray(ones(4)), JLArray(collect(1.0:4.0))
        df = autodiff(Forward, free_view, Duplicated(x, dx))[1]
        @test df == 10.0
        @test refcount(x) == 1
        @test refcount(dx) == 1
        GC.gc(true)
        @test refcount(x) == 1
        @test refcount(dx) == 1

        c, y, dy = JLArray(ones(4)), JLArray(ones(2)), JLArray(ones(2))
        function free_const_view(p)
            v = reshape(p.c, 2, :)
            s = sum(v) * sum(p.x)
            JLArrays.GPUArrays.unsafe_free!(v)
            return s
        end
        autodiff(
            set_runtime_activity(Forward), free_const_view,
            Duplicated((; c, x = y), (; c, x = dy)),
        )
        @test refcount(c) == 1
        GC.gc(true)
        @test refcount(c) == 1

        xb, dxb1, dxb2 = JLArray(ones(4)), JLArray(ones(4)), JLArray(fill(2.0, 4))
        dfb = autodiff(Forward, free_view, BatchDuplicated(xb, (dxb1, dxb2)))[1]
        @test Tuple(dfb) == (4.0, 8.0)
        @test refcount(xb) == 1
        @test refcount(dxb1) == 1
        @test refcount(dxb2) == 1

        # Reverse mode defers freeing so the reverse pass can still access primal/shadow.
        xr, dxr = JLArray(ones(4)), JLArray(zeros(4))
        autodiff(Reverse, free_view, Active, Duplicated(xr, dxr))
        @test Array(dxr) == ones(4)
        GC.gc(true)
        @test refcount(xr) == 1
        @test refcount(dxr) == 1

        function free_tmp_matmul(A, B)
            tmp = similar(A)
            mul!(tmp, A, B)
            s = sum(tmp)
            JLArrays.GPUArrays.unsafe_free!(tmp)
            return s
        end
        A, dA = JLArray(ones(2, 2)), JLArray(zeros(2, 2))
        B, dB = JLArray(fill(2.0, 2, 2)), JLArray(zeros(2, 2))
        autodiff(Reverse, free_tmp_matmul, Active, Duplicated(A, dA), Duplicated(B, dB))
        @test Array(dA) == fill(4.0, 2, 2)
        @test Array(dB) == fill(2.0, 2, 2)
        GC.gc(true)
        @test refcount(A) == 1 && refcount(dA) == 1
        @test refcount(B) == 1 && refcount(dB) == 1

        function free_const_tmp_matmul(A, C)
            tmp = copy(C)
            out = similar(A)
            mul!(out, A, tmp)
            s = sum(out)
            JLArrays.GPUArrays.unsafe_free!(tmp)
            JLArrays.GPUArrays.unsafe_free!(out)
            return s
        end
        A2, dA2 = JLArray(ones(2, 2)), JLArray(zeros(2, 2))
        C2 = JLArray(fill(3.0, 2, 2))
        autodiff(Reverse, free_const_tmp_matmul, Active, Duplicated(A2, dA2), Const(C2))
        @test Array(dA2) == fill(6.0, 2, 2)
        GC.gc(true)
        @test refcount(C2) == 1
    end

    @testset "fresh AbstractGPUArray(undef, ...) allocations" begin
        struct UndefMixedEl
            x::Float64
            n::Int
        end

        x, dx = JLArray(collect(1.0:4.0)), JLArray(ones(4))
        dval, val = autodiff(ForwardWithPrimal, a -> similar(a), Duplicated, Duplicated(x, dx))
        @test val.data !== dval.data
        @test val.data.rc !== dval.data.rc
        @test val.data.rc.count !== dval.data.rc.count
        @test val.data.rc.obj !== dval.data.rc.obj
        @test refcount(val) == 1
        @test refcount(dval) == 1
        @test Array(dval) == zeros(4)

        d0, v0 = autodiff(ForwardWithPrimal, () -> JLArray{Float64, 0}(undef), Duplicated)
        @test Array(d0)[] == 0.0
        @test v0.data.rc.count !== d0.data.rc.count
        @test refcount(v0) == 1 && refcount(d0) == 1

        de, ve = autodiff(ForwardWithPrimal, () -> JLArray{Float64, 1}(undef, 0), Duplicated)
        @test length(de) == 0
        @test ve.data.rc.count !== de.data.rc.count
        @test refcount(ve) == 1 && refcount(de) == 1

        dm, vm = autodiff(ForwardWithPrimal, () -> JLArray{UndefMixedEl, 1}(undef, 3), Duplicated)
        @test all(e -> e.x == 0.0 && e.n == 0, Array(dm))
        @test refcount(vm) == 1 && refcount(dm) == 1

        val = dval = v0 = d0 = ve = de = vm = dm = nothing
        GC.gc(true)
    end

    @testset "direct DataRef(finalizer, ref)" begin
        freed_log = Any[]
        fin = obj -> push!(freed_log, obj)

        b1, db1 = [1.0, 2.0], [3.0, 4.0]
        dd, d = autodiff(
            ForwardWithPrimal, JLArrays.GPUArrays.DataRef, Duplicated,
            Const(fin), Duplicated(b1, db1),
        )
        @test d.rc !== dd.rc
        @test d.rc.count !== dd.rc.count
        @test d.rc.count[] == 1 && dd.rc.count[] == 1
        JLArrays.GPUArrays.unsafe_free!(d)
        JLArrays.GPUArrays.unsafe_free!(dd)
        @test length(freed_log) == 2 && freed_log[1] === b1 && freed_log[2] === db1

        # Aliased primal/shadow under runtime activity share one RefCounted so `fin` runs once.
        empty!(freed_log)
        b2 = [1.0, 2.0]
        dd2, d2 = autodiff(
            set_runtime_activity(ForwardWithPrimal), JLArrays.GPUArrays.DataRef,
            Duplicated, Const(fin), Duplicated(b2, b2),
        )
        @test d2 !== dd2 && d2.rc === dd2.rc && d2.rc.count[] == 2
        JLArrays.GPUArrays.unsafe_free!(d2)
        @test isempty(freed_log) && d2.rc.count[] == 1
        JLArrays.GPUArrays.unsafe_free!(dd2)
        @test length(freed_log) == 1 && freed_log[1] === b2

        # BatchDuplicated with lane 2 aliased to primal and lane 3 aliased to lane 1.
        empty!(freed_log)
        b3, db3 = [1.0], [2.0]
        dd3s, d3 = autodiff(
            set_runtime_activity(ForwardWithPrimal), JLArrays.GPUArrays.DataRef,
            BatchDuplicated, Const(fin), BatchDuplicated(b3, (db3, b3, db3)),
        )
        @test d3.rc === dd3s[2].rc && d3.rc.count[] == 2
        @test dd3s[1].rc === dd3s[3].rc && dd3s[1].rc !== d3.rc && dd3s[1].rc.count[] == 2
        JLArrays.GPUArrays.unsafe_free!(d3)
        foreach(JLArrays.GPUArrays.unsafe_free!, dd3s)
        @test length(freed_log) == 2

        # Const without runtime activity throws cleanly without invoking `fin`.
        empty!(freed_log)
        b4 = [1.0, 2.0]
        @test_throws Enzyme.Compiler.EnzymeRuntimeActivityError autodiff(
            ForwardWithPrimal, JLArrays.GPUArrays.DataRef, Duplicated,
            Const(fin), Const(b4),
        )
        @test isempty(freed_log)

        # Reverse mode through `DataRef(nothing, x)` and `unsafe_free!`.
        function rev_dataref(x)
            r = JLArrays.GPUArrays.DataRef(nothing, x)
            s = sum(r[])
            JLArrays.GPUArrays.unsafe_free!(r)
            return s
        end
        xr, dxr = [1.0, 2.0, 3.0], zeros(3)
        autodiff(Reverse, rev_dataref, Active, Duplicated(xr, dxr))
        @test dxr == ones(3)
    end
end

# Chunked `onehot` and forward-mode `gradient` on GPU arrays (#4048).
# `EnzymeGPUArraysCoreExt` had a typo on the chunked `onehot` signature, causing
# `onehot(x, start, endl)` to fall back to `src/sugar.jl` and fail when scalar
# indexing is disallowed.
@testset "GPUArrays onehot and forward gradient" begin
    x = JLArray(ones(Float32, 3))
    f(y) = 0.0f0

    oh = Enzyme.onehot(x)
    @test length(oh) == 3
    @test map(Array, oh) == (Float32[1, 0, 0], Float32[0, 1, 0], Float32[0, 0, 1])

    ohc = Enzyme.onehot(x, 1, 3)
    @test length(ohc) == 3
    @test map(Array, ohc) == (Float32[1, 0, 0], Float32[0, 1, 0], Float32[0, 0, 1])

    ohc2 = Enzyme.onehot(x, 2, 3)
    @test length(ohc2) == 2
    @test map(Array, ohc2) == (Float32[0, 1, 0], Float32[0, 0, 1])

    sh = Enzyme.create_shadows(Val(2), x)
    @test map(Array, sh[1][1]) == (Float32[1, 0, 0], Float32[0, 1, 0])
    @test map(Array, sh[1][2]) == (Float32[0, 0, 1],)

    @test Enzyme.gradient(Forward, f, x; chunk = Val(3))[1] == Float32[0, 0, 0]
    @test Enzyme.gradient(Forward, sum, x; chunk = Val(2))[1] ≈ Float32[1, 1, 1]
    res = Enzyme.gradient(ForwardWithPrimal, sum, x; chunk = Val(2))
    @test res.val ≈ 3.0f0
    @test res.derivs[1] ≈ Float32[1, 1, 1]
end

# Forward-mode `jacobian` returning a GPU array uses the `AbstractGPUArray`
# `tupstack` method in `EnzymeGPUArraysCoreExt`.
@testset "GPUArrays forward jacobian tupstack" begin
    X = JLArray(Float32[1 2 3; 4 5 6])
    expected = zeros(Float32, 1, 3, 2, 3)
    for col in 1:3, row in 1:2
        expected[1, col, row, col] = 1.0f0
    end

    for chunk in (nothing, Val(2))
        J = Enzyme.jacobian(Forward, y -> sum(y; dims = 1), X; chunk)[1]
        @test J isa JLArray{Float32, 4}
        @test size(J) == (1, 3, 2, 3)
        @test Array(J) ≈ expected
    end

    # Concrete inference and layout for large tuples (both 1D and ND `inshape`).
    cols = ntuple(i -> JLArray(Float32[i, -i]), 100)
    res1 = @inferred Enzyme.tupstack(cols, (2,), (100,))
    @test res1 isa JLArray{Float32, 2}
    @test size(res1) == (2, 100)
    @test Array(res1) == reduce(hcat, [Float32[i, -i] for i in 1:100])

    res2 = @inferred Enzyme.tupstack(cols, (2,), (10, 10))
    @test res2 isa JLArray{Float32, 3}
    @test size(res2) == (2, 10, 10)
    @test Array(res2) == reshape(Array(res1), 2, 10, 10)

    # 0-D and empty GPU array outputs.
    z0 = ntuple(i -> JLArray(fill(Float32(i))), 4)
    r0 = @inferred Enzyme.tupstack(z0, (), (2, 2))
    @test r0 isa JLArray{Float32, 2}
    @test Array(r0) == Float32[1 3; 2 4]

    ze = ntuple(_ -> JLArray(Float32[]), 4)
    re = @inferred Enzyme.tupstack(ze, (0,), (2, 2))
    @test re isa JLArray{Float32, 3}
    @test size(re) == (0, 2, 2)
end
