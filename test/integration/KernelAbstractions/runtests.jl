using Test
using Enzyme
using KernelAbstractions

@kernel function square!(A)
    I = @index(Global, Linear)
    @inbounds A[I] *= A[I]
end

function square_caller(A)
    backend = get_backend(A)
    kernel = square!(backend)
    kernel(A, ndrange = size(A))
    KernelAbstractions.synchronize(backend)
    return
end


@kernel function mul!(A, B)
    I = @index(Global, Linear)
    @inbounds A[I] *= B
end

function mul_caller(A, B)
    backend = get_backend(A)
    kernel = mul!(backend)
    kernel(A, B, ndrange = size(A))
    KernelAbstractions.synchronize(backend)
    return
end

@testset "kernels" begin
    A = Array{Float64}(undef, 64)
    dA = Array{Float64}(undef, 64)

    A .= (1:1:64)
    dA .= 1

    Enzyme.autodiff(Reverse, square_caller, Duplicated(A, dA))
    @test all(dA .≈ (2:2:128))

    A .= (1:1:64)
    dA .= 1

    _, dB = Enzyme.autodiff(Reverse, mul_caller, Duplicated(A, dA), Active(1.2))[1]

    @test all(dA .≈ 1.2)
    @test dB ≈ sum(1:1:64)

    A .= (1:1:64)
    dA .= 1

    Enzyme.autodiff(Forward, square_caller, Duplicated(A, dA))
    @test all(dA .≈ 2:2:128)
end

# Forward over reverse through a kernel: the outer derivative must keep the shadow of the
# tapes that the reverse rule stores between the two kernel launches (EnzymeAD/Enzyme.jl#4330).
@kernel function sq_kernel!(y, @Const(x))
    I = @index(Global, Linear)
    @inbounds y[I] = x[I] * x[I]
end

@kernel function xz_kernel!(y, @Const(x), @Const(z))
    I = @index(Global, Linear)
    @inbounds y[I] = x[I] * z[I]
end

# sum(x .^ 4)
function sum_sq_sq(x)
    backend = get_backend(x)
    y = similar(x)
    sq_kernel!(backend)(y, x, ndrange = size(x))
    KernelAbstractions.synchronize(backend)
    return sum(abs2, y)
end

# sum(x .^ 2 .* z .^ 2)
function sum_sq_xz(x, z)
    backend = get_backend(x)
    y = similar(x)
    xz_kernel!(backend)(y, x, z, ndrange = size(x))
    KernelAbstractions.synchronize(backend)
    return sum(abs2, y)
end

function grad_sum_sq_sq!(dx, x)
    fill!(dx, 0)
    Enzyme.autodiff_deferred(Reverse, Const(sum_sq_sq), Active, Duplicated(x, dx))
    return nothing
end

function grad_sum_sq_xz!(dx, dz, x, z)
    fill!(dx, 0)
    fill!(dz, 0)
    Enzyme.autodiff_deferred(Reverse, Const(sum_sq_xz), Active, Duplicated(x, dx), Duplicated(z, dz))
    return nothing
end

@testset "forward over reverse" begin
    x = [0.7, -1.3, 2.1, 0.4, -0.9]
    v = [0.3, 1.0, -0.5, 2.0, 0.25]
    z = [-1.1, 0.2, 0.6, -0.4, 1.5]
    vz = [1.5, -0.25, 0.8, 0.1, -2.0]

    hv = zero(x)
    Enzyme.autodiff(Forward, grad_sum_sq_sq!, Const, Duplicated(zero(x), hv), Duplicated(x, copy(v)))
    @test hv ≈ 12 .* x .^ 2 .* v

    @test Enzyme.hvp(sum_sq_sq, x, v) ≈ 12 .* x .^ 2 .* v

    hx = zero(x)
    hz = zero(z)
    Enzyme.autodiff(
        Forward, grad_sum_sq_xz!, Const,
        Duplicated(zero(x), hx), Duplicated(zero(z), hz),
        Duplicated(x, copy(v)), Duplicated(z, copy(vz))
    )
    @test hx ≈ 2 .* z .^ 2 .* v .+ 4 .* x .* z .* vz
    @test hz ≈ 4 .* x .* z .* v .+ 2 .* x .^ 2 .* vz
end
