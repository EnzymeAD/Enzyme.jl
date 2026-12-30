using CUDA
using Enzyme
using LinearAlgebra: mul!, dot, Symmetric
using Test

@testset "CUDA memory copies" begin
    grad_roundtrip = function (to_gpu)
        x = Float32[1, 2, 3]
        dx = zeros(Float32, 3)
        Enzyme.autodiff(
            Reverse,
            x -> sum(abs2, Array(to_gpu(x))),
            Active,
            Duplicated(x, dx),
        )
        return dx
    end

    @testset "device memory" begin
        @test grad_roundtrip(x -> cu(x)) == Float32[2, 4, 6]
    end

    @testset "complex copies, $T" for T in (ComplexF32, ComplexF64)
        n = 8
        seed, prior = T(1 + 2im), T(10 - 3im)
        copy_kernel = (dst, src) -> (copyto!(dst, src); nothing)

        dev, hst = (v -> CuArray(v)), identity
        directions = (
            ("device to device", dev, dev),
            ("host to device", dev, hst),
            ("device to host", hst, dev),
        )
        @testset "$name" for (name, to_dst, to_src) in directions
            src_vals = T[i + 2im * i for i in 1:n]
            src = to_src(copy(src_vals))
            dst = to_dst(zeros(T, n))
            dsrc = to_src(fill(prior, n))
            ddst = to_dst(fill(seed, n))

            Enzyme.autodiff(
                Reverse, Const(copy_kernel), Const,
                Duplicated(dst, ddst), Duplicated(src, dsrc),
            )
            CUDA.synchronize()

            @test Array(dst) == src_vals
            @test Array(dsrc) == fill(prior + seed, n)
            @test all(iszero, Array(ddst))
        end

        @testset "constant source" begin
            src = CuArray(T[i + 2im * i for i in 1:n])
            dst = CUDA.zeros(T, n)
            ddst = CuArray(fill(seed, n))

            Enzyme.autodiff(
                Reverse, Const(copy_kernel), Const,
                Duplicated(dst, ddst), Const(src),
            )
            CUDA.synchronize()

            @test Array(dst) == Array(src)
            @test all(iszero, Array(ddst))
        end

        @testset "batched" begin
            src_vals = T[i + 2im * i for i in 1:n]
            src = CuArray(copy(src_vals))
            dst = CUDA.zeros(T, n)
            dsrc = (CUDA.zeros(T, n), CUDA.zeros(T, n))
            ddst = (CuArray(fill(seed, n)), CuArray(fill(2 * seed, n)))

            Enzyme.autodiff(
                Reverse, Const(copy_kernel), Const,
                BatchDuplicated(dst, ddst), BatchDuplicated(src, dsrc),
            )
            CUDA.synchronize()

            @test Array(dst) == src_vals
            @test Array(dsrc[1]) == fill(seed, n)
            @test Array(dsrc[2]) == fill(2 * seed, n)
            @test all(all(iszero, Array(d)) for d in ddst)
        end
    end

    @testset "pointer level, $R vs $C" for (R, C) in
        ((Float32, ComplexF32), (Float64, ComplexF64))
        ptr_copy = function (S)
            n = 8
            src = CuArray(S[i for i in 1:n])
            dst = CUDA.zeros(S, n)
            dsrc = CUDA.zeros(S, n)
            ddst = CuArray(ones(S, n))
            kernel = function (d, s)
                GC.@preserve d s begin
                    unsafe_copyto!(pointer(d), pointer(s), n)
                end
                return nothing
            end
            Enzyme.autodiff(
                Reverse, Const(kernel), Const,
                Duplicated(dst, ddst), Duplicated(src, dsrc),
            )
            CUDA.synchronize()
            return (
                copied = Array(dst) == Array(src),
                src_shadow_zero = all(iszero, Array(dsrc)),
                dst_shadow_zero = all(iszero, Array(ddst)),
            )
        end

        @test ptr_copy(C) == ptr_copy(R)
    end

    @testset "forward pointer copies, $T" for T in (Float32, ComplexF64)
        n = 4
        copy_ptr = (d, s) -> (unsafe_copyto!(d, s, n); nothing)
        dev, hst = CuArray, identity
        directions = (
            ("device to device", dev, dev),
            ("host to device", dev, hst),
            ("device to host", hst, dev),
        )
        @testset "$name" for (name, to_dst, to_src) in directions
            src = to_src(T[i for i in 1:n])
            dsrc = to_src(T[10i for i in 1:n])
            dst = to_dst(zeros(T, n))
            ddst = to_dst(ones(T, n))
            GC.@preserve src dsrc dst ddst begin
                Enzyme.autodiff(
                    Forward, Const(copy_ptr), Const,
                    Duplicated(pointer(dst), pointer(ddst)),
                    Duplicated(pointer(src), pointer(dsrc)),
                )
            end
            CUDA.synchronize()
            @test Array(dst) == Array(src)
            @test Array(ddst) == Array(dsrc)

            # the tangent of a constant source is zero
            fill!(ddst, one(T))
            GC.@preserve src dst ddst begin
                Enzyme.autodiff(
                    Forward, Const(copy_ptr), Const,
                    Duplicated(pointer(dst), pointer(ddst)), Const(pointer(src)),
                )
            end
            CUDA.synchronize()
            @test all(iszero, Array(ddst))
        end
    end

    # Issue #4094: forward-mode differentiation through CuArray copies and inactive CUDA
    # driver handle types.
    @testset "CUDA driver handle types are inactive" begin
        for T in (
                CUDA.CuStream,
                CUDA.CuContext,
                CUDA.CuPrimaryContext,
                CUDA.CuEvent,
                CUDA.CuModule,
                CUDA.CuFunction,
                CUDA.CuMemoryPool,
            )
            @test Enzyme.Compiler.guaranteed_const(T)
        end
    end

    @testset "forward array copies, $T" for T in (Float32, Float64, ComplexF64)
        n = 4
        copy_arr = (d, s) -> (copyto!(d, s); nothing)
        dev, hst = CuArray, identity
        directions = (
            ("device to device", dev, dev),
            ("host to device", dev, hst),
            ("device to host", hst, dev),
        )
        @testset "$name" for (name, to_dst, to_src) in directions
            src = to_src(T[i for i in 1:n])
            dsrc = to_src(T[10i for i in 1:n])
            dst = to_dst(zeros(T, n))
            ddst = to_dst(ones(T, n))
            Enzyme.autodiff(
                Forward, Const(copy_arr), Const,
                Duplicated(dst, ddst), Duplicated(src, dsrc),
            )
            CUDA.synchronize()
            @test Array(dst) == Array(src)
            @test Array(ddst) == Array(dsrc)

            # constant source zeroes the destination tangent
            fill!(ddst, one(T))
            Enzyme.autodiff(
                Forward, Const(copy_arr), Const,
                Duplicated(dst, ddst), Const(src),
            )
            CUDA.synchronize()
            @test all(iszero, Array(ddst))
        end
    end

    @testset "forward host-to-device and broadcast (#4094)" begin
        xh = [0.1, 0.2, 0.3, 0.4]
        xd = CuArray(xh)
        f0 = s -> (x = CuArray(xh); sum(s .* x))
        f1 = s -> (x = CuArray(xh); sum(x) * s)
        f2 = (s, a) -> sum(s .* a)
        f4 = s -> (x = CuArray([s, 2s]); sum(x))
        f5 = (s, a) -> Array(a .* s)[1]

        d0, p0 = autodiff(ForwardWithPrimal, Const(f0), Duplicated(2.0, 1.0))
        @test p0 ≈ 2.0
        @test d0 ≈ 1.0
        @test autodiff(Forward, Const(f1), Duplicated(2.0, 1.0))[1] ≈ 1.0
        @test autodiff(set_runtime_activity(Forward), Const(f2), Duplicated(2.0, 1.0), Const(xd))[1] ≈ 1.0
        @test autodiff(Forward, Const(f2), Duplicated(2.0, 1.0), Duplicated(xd, CUDA.zeros(Float64, length(xh))))[1] ≈ 1.0
        @test autodiff(Forward, Const(f4), Duplicated(2.0, 1.0))[1] ≈ 3.0
        @test autodiff(set_runtime_activity(Forward), Const(f5), Duplicated(2.0, 1.0), Const(xd))[1] ≈ 0.1
        @test autodiff(Forward, Const(f5), Duplicated(2.0, 1.0), Duplicated(xd, CUDA.zeros(Float64, length(xh))))[1] ≈ 0.1

        # pointer copy with explicit stream/async kwargs
        src = copy(xh)
        dsrc = [10.0, 20.0, 30.0, 40.0]
        dst = CUDA.zeros(Float64, length(xh))
        ddst = CUDA.ones(Float64, length(xh))
        copy_ptr_kw = (d, s, n) -> (unsafe_copyto!(d, s, n; stream = CUDA.stream(), async = true); nothing)
        GC.@preserve src dsrc dst ddst begin
            autodiff(
                Forward, Const(copy_ptr_kw), Const,
                Duplicated(pointer(dst), pointer(ddst)),
                Duplicated(pointer(src), pointer(dsrc)),
                Const(length(xh)),
            )
        end
        CUDA.synchronize()
        @test Array(dst) == src
        @test Array(ddst) == dsrc
    end
    @testset "unified memory" begin
        @test grad_roundtrip(x -> cu(x; unified = true)) == Float32[2, 4, 6]
    end
    @testset "host memory" begin
        @test grad_roundtrip(x -> cu(x; host = true)) == Float32[2, 4, 6]
    end

    x = CuArray(Float32[1, 2, 3])
    original = copy(x)
    dx = CUDA.zeros(Float32, 3)
    Enzyme.autodiff(
        Reverse,
        x -> sum(abs2, Array(x)),
        Active,
        Duplicated(x, dx),
    )
    @test Array(x) == Array(original)
    @test Array(dx) == 2 .* Array(x)

    fill!(dx, 0)
    Enzyme.autodiff(
        Reverse,
        x -> sum(abs2, Array(copy(x))),
        Active,
        Duplicated(x, dx),
    )
    @test Array(x) == Array(original)
    @test Array(dx) == 2 .* Array(x)
end

function mul_kernel(A)
    i = threadIdx().x
    if i <= length(A)
        A[i] *= A[i]
    end
    return nothing
end

function grad_mul_kernel(A, dA)
    autodiff_deferred(Reverse, Const(mul_kernel), Const, Duplicated(A, dA))
    return nothing
end

@testset "mul_kernel" begin
    A = CUDA.ones(64)
    @cuda threads = length(A) mul_kernel(A)
    A = CUDA.ones(64)
    dA = similar(A)
    dA .= 1
    @cuda threads = length(A) grad_mul_kernel(A, dA)
    @test all(dA .== 2)
end

function exp_kernel(A)
    i = threadIdx().x
    if i <= length(A)
        A[i] = exp(A[i])
    end
    return nothing
end

function grad_exp_kernel(A, dA)
    autodiff_deferred(Reverse, Const(exp_kernel), Const, Duplicated(A, dA))
    return nothing
end

@testset "exp_kernel" begin
    A = CUDA.ones(64)
    @cuda threads = length(A) exp_kernel(A)
    A = CUDA.ones(64)
    dA = similar(A)
    dA .= 1
    @cuda threads = length(A) grad_exp_kernel(A, dA)
    @test all(dA .== exp(1.0f0))
end

# `tape_type` with a parent job, as KernelAbstractions' reverse rule calls it, gives the tape of the
# derivative that the kernel then compiles with `autodiff_deferred_thunk`, a deferred job. For `exp`,
# a top-level compilation gives another tape than the deferred one, and the kernel's compilation
# fails with `expectedTapeType === TapeType`.
function exp_store!(x, y)
    x[1] = exp(y[1]) * y[1]
    return nothing
end
const exp_tape_mode = ReverseSplitModified(ReverseSplitWithPrimal, Val((true, true, true)))
function exp_aug!(tape, x, dx, y, dy, ::Val{TT}) where {TT}
    fwd, _ = autodiff_deferred_thunk(
        exp_tape_mode, TT, Const{typeof(exp_store!)}, Const{Nothing},
        Duplicated{typeof(x)}, Duplicated{typeof(y)}
    )
    tape[1] = fwd(Const(exp_store!), Duplicated(x, dx), Duplicated(y, dy))[1]
    return nothing
end
function exp_rev!(tape, x, dx, y, dy, ::Val{TT}) where {TT}
    _, rev = autodiff_deferred_thunk(
        exp_tape_mode, TT, Const{typeof(exp_store!)}, Const{Nothing},
        Duplicated{typeof(x)}, Duplicated{typeof(y)}
    )
    rev(Const(exp_store!), Duplicated(x, dx), Duplicated(y, dy), tape[1])
    return nothing
end
@testset "tape_type with a CUDA parent job, as the kernel's derivative, $T" for T in (Float32, Float64)
    job = Enzyme.EnzymeCore.compiler_job_from_backend(CUDA.CUDABackend(), typeof(() -> return), Tuple{})
    TT = Enzyme.tape_type(
        job, exp_tape_mode, Const{typeof(exp_store!)}, Const{Nothing},
        Duplicated{CuDeviceVector{T, 1}}, Duplicated{CuDeviceVector{T, 1}}
    )
    x = CUDA.zeros(T, 1); dx = CUDA.ones(T, 1); y = CuArray(T[0.7]); dy = CUDA.zeros(T, 1)
    tape = CuArray{TT}(undef, 1)
    @cuda exp_aug!(tape, x, dx, y, dy, Val(TT))
    @cuda exp_rev!(tape, x, dx, y, dy, Val(TT))
    @test Array(dy)[1] ≈ exp(T(0.7)) * (1 + T(0.7))
end

function cos_kernel(A)
    i = threadIdx().x
    if i <= length(A)
        A[i] = cos(A[i])
    end
    return nothing
end

function grad_cos_kernel(A, dA)
    autodiff_deferred(Reverse, Const(cos_kernel), Const, Duplicated(A, dA))
    return nothing
end

@testset "cos_kernel" begin
    A = CUDA.ones(64)
    @cuda threads = length(A) cos_kernel(A)
    A = CUDA.ones(64)
    dA = similar(A)
    dA .= 1
    @cuda threads = length(A) grad_cos_kernel(A, dA)
    @test all(dA .≈ -sin(1.0f0))
end

function val_kernel!(_, ::Val{N}) where {N}
    return nothing
end

function dval_kernel!(du, ::Val{N}) where {N}
    autodiff_deferred(Reverse, Const(val_kernel!), Const, du, Const(Val(N)))
    return nothing
end

# Test for https://github.com/EnzymeAD/Enzyme.jl/issues/358
@testset "Test val kernel" begin
    n = 10
    u = CUDA.rand(n)
    dzdu = CUDA.rand(n)
    @cuda threads = 4 dval_kernel!(Duplicated(u, dzdu), Val(n))
end

# https://github.com/EnzymeAD/Enzyme.jl/issues/367

relu(x) = ifelse(x < 0, zero(x), x)
## Define CUDA kernel for dense layer
function dense!(
        feats_out, feats_in, W, b,
        ::Val{nfeat_out}, ::Val{nfeat_in}, ::Val{ndof}
    ) where {nfeat_out, nfeat_in, ndof}

    ## Each thread will update features for a single sample
    idof = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    ## Prevent out-of-bounds array access
    (idof > ndof) && return nothing

    ## Compute `feats_out`
    for i in 1:nfeat_out
        for k in 1:nfeat_in
            feats_out[i, idof] += W[i, k] * feats_in[k, idof]
        end

        feats_out[i, idof] = relu(feats_out[i, idof] + b[i])
    end

    return nothing
end # dense!

## Wrapper for Enzyme to differentiate `dense!`
function ddense!(
        dfeats_out, dfeats_in, dW, db,
        ::Val{nfeat_out}, ::Val{nfeat_in}, ::Val{ndof}
    ) where {nfeat_out, nfeat_in, ndof}

    autodiff_deferred(
        Reverse,
        Const(dense!),
        Const,
        dfeats_out, dfeats_in, dW, db,
        Const(Val(nfeat_out)), Const(Val(nfeat_in)), Const(Val(ndof))
    )
    return nothing

end # ddense!

function call_ddense()
    nthread = 32
    ndof = 32
    nblock = ceil(Int, ndof / nthread)
    nfeat_out = 32
    nfeat_in = 16
    feats_out = zeros(nfeat_out, ndof) |> cu
    feats_in = rand(nfeat_in, ndof) |> cu
    W = rand(nfeat_out, nfeat_in) |> cu
    b = rand(nfeat_out) |> cu
    dzdfeats_out = rand(nfeat_out, ndof) |> cu
    dfeats_out = Duplicated(feats_out, dzdfeats_out)
    dzdfeats_in = zero(feats_in)
    dfeats_in = Duplicated(feats_in, dzdfeats_in)
    dzdW = zero(W)
    dW = Duplicated(W, dzdW)
    dzdb = zero(b)
    db = Duplicated(b, dzdb)

    return @cuda threads = nthread blocks = nblock ddense!(
        dfeats_out, dfeats_in, dW, db,
        Val(nfeat_out), Val(nfeat_in), Val(ndof)
    )

end # call_ddense

@testset "DDense" begin
    call_ddense()
end

function square_kernel!(x)
    i = threadIdx().x
    x[i] *= x[i]
    sync_threads()
    return nothing
end

# basic squaring on GPU
function square!(x)
    @cuda blocks = 1 threads = length(x) square_kernel!(x)
    return nothing
end

@testset "Reverse Kernel" begin
    A = CUDA.rand(64)
    dA = CUDA.ones(64)
    A .= (1:1:64)
    dA .= 1
    Enzyme.autodiff(Reverse, square!, Duplicated(A, dA))
    @test all(dA .≈ (2:2:128))

    A = CUDA.rand(32)
    dA = CUDA.ones(32)
    dA2 = CUDA.ones(32)
    A .= (1:1:32)
    dA .= 1
    dA2 .= 3
    Enzyme.autodiff(Reverse, square!, BatchDuplicated(A, (dA, dA2)))
    @test all(dA .≈ (2:2:64))
    @test all(dA2 .≈ 3 * (2:2:64))
end

#=
The matmul/dot rules on a real backend, where they route through CUBLAS instead of
the GPUArrays fallback kernels. This file also covers the allocating `A * B` and
reductions over the result, neither of which works on JLArray (see
test/ext/jlarrays.jl for why, and for the rest of the coverage).
=#
@testset "GPUArrays linalg rules" begin
    cu(x) = CuArray(x)

    # sum(A·B) seeds dC with ones, so dA = ones·B' and dB = A'·ones.
    @testset "matmul reverse" begin
        A0 = randn(Float32, 3, 4)
        B0 = randn(Float32, 4, 2)
        dA = cu(zero(A0))
        dB = cu(zero(B0))
        Enzyme.autodiff(Reverse, (A, B) -> sum(A * B), Active, Duplicated(cu(A0), dA), Duplicated(cu(B0), dB))
        @test Array(dA) ≈ ones(Float32, 3, 2) * B0'
        @test Array(dB) ≈ A0' * ones(Float32, 3, 2)
    end

    # `X` plain and transposed in one loss, so both cotangents accumulate into the
    # same shadow. Checked against central differences.
    @testset "composed transpose matmul" begin
        X0 = randn(Float32, 6, 3)
        β0 = randn(Float32, 3)
        dX = cu(zero(X0))
        dβ = cu(zero(β0))
        Enzyme.autodiff(Reverse, (X, β) -> sum(transpose(X) * (X * β)), Active, Duplicated(cu(X0), dX), Duplicated(cu(β0), dβ))
        ϵ = 1.0f-3
        fdβ = map(eachindex(β0)) do i
            βp = copy(β0); βp[i] += ϵ
            βm = copy(β0); βm[i] -= ϵ
            (sum(transpose(X0) * (X0 * βp)) - sum(transpose(X0) * (X0 * βm))) / (2ϵ)
        end
        @test Array(dβ) ≈ fdβ rtol = 1.0f-2
    end

    # 3-arg `mul!` on an explicit buffer, the path the JLArray tests use throughout.
    @testset "mul! reverse (preallocated)" begin
        A0 = randn(Float32, 3, 4)
        B0 = randn(Float32, 4, 2)
        dA = cu(zero(A0))
        dB = cu(zero(B0))
        function matmul!(C, A, B)
            mul!(C, A, B)
            return nothing
        end
        C = cu(zeros(Float32, 3, 2))
        dC = cu(ones(Float32, 3, 2))
        Enzyme.autodiff(Reverse, matmul!, Const, Duplicated(C, dC), Duplicated(cu(A0), dA), Duplicated(cu(B0), dB))
        @test Array(dA) ≈ ones(Float32, 3, 2) * B0'
        @test Array(dB) ≈ A0' * ones(Float32, 3, 2)
    end

    @testset "dot reverse" begin
        a0 = randn(Float32, 8)
        b0 = randn(Float32, 8)
        da = cu(zero(a0))
        db = cu(zero(b0))
        Enzyme.autodiff(Reverse, (a, b) -> dot(a, b), Active, Duplicated(cu(a0), da), Duplicated(cu(b0), db))
        @test Array(da) ≈ b0
        @test Array(db) ≈ a0
    end

    # `sum` with `dims` returns an array, whose cotangent reaches the `_mapreduce`
    # rule through its shadow (#3808). The losses stay off broadcasts: reverse-mode
    # broadcast on a CuArray isn't differentiable through CUDA's kernel launch rules
    # yet, so `2 .* sum(X; dims)` would fail for reasons unrelated to these rules.
    @testset "sum with dims, reverse" begin
        X0 = randn(Float32, 3, 4)
        sum1(X) = 2.0f0 * sum(sum(X; dims = 1))
        sum2(X) = 2.0f0 * sum(sum(X; dims = 2))
        sum12(X) = 2.0f0 * sum(sum(X; dims = (1, 2)))
        # weights the reduced entries differently, so a cotangent that ends up
        # in the wrong place shows
        wsum1(w, X) = dot(w, vec(sum(X; dims = 1)))

        @testset "$(nameof(g))" for g in (sum1, sum2, sum12)
            dX = cu(zero(X0))
            Enzyme.autodiff(Reverse, g, Active, Duplicated(cu(X0), dX))
            @test Array(dX) ≈ fill(2.0f0, 3, 4)
        end

        @testset "weighted" begin
            w = Float32[1, 2, 3, 4]
            dX = cu(zero(X0))
            Enzyme.autodiff(Reverse, wsum1, Active, Const(cu(w)), Duplicated(cu(X0), dX))
            @test Array(dX) ≈ repeat(w', 3)
        end

        @testset "batched" begin
            d1, d2 = cu(zero(X0)), cu(zero(X0))
            Enzyme.autodiff(Reverse, sum1, Active, BatchDuplicated(cu(X0), (d1, d2)))
            @test Array(d1) ≈ fill(2.0f0, 3, 4)
            @test Array(d2) ≈ fill(2.0f0, 3, 4)
        end
    end

    # #3807: `fill!` on a Float32 CuArray used to be ambiguous between Enzyme's
    # GPUArrays rule and CUDA's own. CUDA 6.5 dropped its rule, so this only checks
    # that `fill!` differentiates; the sum keeps it off broadcasts too. Before 6.5,
    # `fill!` reaches `cuMemsetD32Async`, which Enzyme has no derivative for.
    if pkgversion(CUDA) >= v"6.5"
        @testset "fill! is not ambiguous" begin
            function fill_sum(x)
                y = similar(x)
                fill!(y, 0.0f0)
                return sum(x) + sum(y)
            end
            x = CUDA.rand(Float32, 4)
            dx = CUDA.zeros(Float32, 4)
            Enzyme.autodiff(Reverse, fill_sum, Active, Duplicated(x, dx))
            @test Array(dx) == ones(Float32, 4)
        end
    end

    # Symmetric/Hermitian operands aren't supported yet; the rule rejects them
    # instead of returning the full matrix's cotangent.
    @testset "Symmetric operand is rejected" begin
        n = 4
        X0 = randn(Float32, n, n)
        dX = cu(zero(X0))
        function matmul!(C, A, B)
            mul!(C, A, B)
            return nothing
        end
        @test_throws ArgumentError Enzyme.autodiff(
            Reverse, matmul!, Const,
            Duplicated(cu(zeros(Float32, n, 3)), cu(ones(Float32, n, 3))),
            Duplicated(Symmetric(cu(X0), :U), Symmetric(dX, :U)), Const(cu(randn(Float32, n, 3))),
        )
    end
end

# A view or reshape shares the buffer of its parent and retains it. The shadow view
# releases the shadow buffer when it is finalized, so the shadow buffer must be retained too.
@testset "view and reshape keep the shadow buffer alive" begin
    refcount(a) = a.data.rc.count[]
    @testset "$name" for (name, f) in (
            ("view", x -> sum(view(x, 1:2))),
            ("reshape", x -> sum(reshape(x, 2, :))),
        )
        x = CUDA.ones(Float64, 4)
        dx = CUDA.zeros(Float64, 4)
        autodiff(Reverse, f, Active, Duplicated(x, dx))
        GC.gc(true)
        # since CUDA 6.5, finalizers only queue arrays for release, so the views'
        # references are dropped by a later task; `reclaim` releases them now.
        CUDA.reclaim()
        @test refcount(x) == 1
        @test refcount(dx) == 1
        @test Array(dx) == (name == "view" ? [1.0, 1.0, 0.0, 0.0] : ones(4))
    end
end

# Errors in differentiated device code are reported by throw site (#4154).
checked_sqrt(x) = x > 0 ? sqrt(x) : throw(DomainError(x))
function checked_sqrt_kernel(out, x)
    i = threadIdx().x
    @inbounds out[i] = autodiff_deferred(
        Forward, Const(checked_sqrt), Duplicated, Duplicated(x[i], one(eltype(x))),
    )[1]
    return nothing
end

@testset "throw in differentiated device code" begin
    x = CuArray(Float32[1, 4, 9, 16])
    out = similar(x)
    @cuda threads = 4 checked_sqrt_kernel(out, x)
    @test Array(out) ≈ Float32[1 / 2, 1 / 4, 1 / 6, 1 / 8]

    x = CuArray(Float32[1, 4, 9, -1])
    @test_throws "KernelException" begin
        @cuda threads = 4 checked_sqrt_kernel(out, x)
        CUDA.synchronize()
    end
end
