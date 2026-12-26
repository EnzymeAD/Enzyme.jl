using Test
using EnzymeCore
import EnzymeCore.EnzymeRules: forward, has_frule_from_sig

g(x) = x^2
function forward(config, ::Const{typeof(g)}, ::Type{<:Const}, x::Const)
    return Const(g(x.val))
end

@test has_frule_from_sig(Base.signature_type(g, Tuple{Float64}))

f(; kwargs) = 1.0

function forward(config, ::Const{typeof(f)}, ::Type{<:Const}; kwargs...)
    return Const(f(; kwargs...))
end

@test has_frule_from_sig(Base.signature_type(f, Tuple{}))

# Signatures with `where` variables.
struct Scale{T}
    factor::T
end
(s::Scale)(x) = s.factor .* x

function forward(config, ::Const{F}, ::Type{<:Const}, x::Const{Float64}) where {F <: Scale}
    return Const(x.val)
end
function forward(config, ::Const{Scale{T}}, ::Type{<:Const}, x::Const{Vector{T}}) where {T <: Integer}
    return Const(x.val)
end

@test has_frule_from_sig(Tuple{F, Float64} where {F <: Scale})
@test has_frule_from_sig(Tuple{Scale{T}, Vector{T}} where {T <: Integer})
@test !has_frule_from_sig(Tuple{F, Int} where {F <: Scale})

data = [1.0, 2.0, 3.0, 4.0]

d = @view data[2:end]
y = @view data[3:end]
@test_skip @test_throws AssertionError Duplicated(d, y)

@test_throws ErrorException Active(data)
@test_skip @test_throws ErrorException Active(d)

@testset "EnzymeRules.runtime_active (#3713)" begin
    using EnzymeCore.EnzymeRules: FwdConfig, RevConfig, runtime_active, runtime_activity, strong_zero

    fwd_no_rta = FwdConfig{true, true, 1, false, false}()
    fwd_rta = FwdConfig{true, true, 1, true, true}()
    rev_no_rta = RevConfig{true, true, 1, (false, false), false, false}()
    rev_rta = RevConfig{true, true, 1, (false, false), true, true}()

    @test !runtime_activity(typeof(fwd_no_rta))
    @test runtime_activity(typeof(fwd_rta))
    @test !strong_zero(typeof(fwd_no_rta))
    @test strong_zero(typeof(fwd_rta))
    @test !runtime_activity(typeof(rev_no_rta))
    @test runtime_activity(typeof(rev_rta))
    @test !strong_zero(typeof(rev_no_rta))
    @test strong_zero(typeof(rev_rta))

    x = [1.0, 2.0]
    dx = [0.0, 0.0]
    dx2 = [0.0, 0.0]

    for cfg in (fwd_no_rta, typeof(fwd_no_rta), rev_no_rta, typeof(rev_no_rta))
        @test !runtime_active(cfg, Const(x))
        @test runtime_active(cfg, Active(1.0))
        @test runtime_active(cfg, Duplicated(x, dx))
        @test runtime_active(cfg, Duplicated(x, x))
        @test runtime_active(cfg, DuplicatedNoNeed(x, x))
        @test runtime_active(cfg, BatchDuplicated(x, (x, x)))
        @test runtime_active(cfg, BatchDuplicatedNoNeed(x, (x, x)))
        @test runtime_active(cfg, MixedDuplicated(1.0, Ref(0.0)))
        @test runtime_active(cfg, BatchMixedDuplicated(1.0, (Ref(0.0), Ref(0.0))))
    end

    for cfg in (fwd_rta, typeof(fwd_rta), rev_rta, typeof(rev_rta))
        @test !runtime_active(cfg, Const(x))
        @test runtime_active(cfg, Active(1.0))
        @test runtime_active(cfg, Duplicated(x, dx))
        @test !runtime_active(cfg, Duplicated(x, x))
        @test runtime_active(cfg, DuplicatedNoNeed(x, dx))
        @test !runtime_active(cfg, DuplicatedNoNeed(x, x))
        @test runtime_active(cfg, BatchDuplicated(x, (dx, dx2)))
        @test runtime_active(cfg, BatchDuplicated(x, (x, dx)))
        @test !runtime_active(cfg, BatchDuplicated(x, (x, x)))
        @test runtime_active(cfg, BatchDuplicatedNoNeed(x, (x, dx)))
        @test !runtime_active(cfg, BatchDuplicatedNoNeed(x, (x, x)))
        @test runtime_active(cfg, MixedDuplicated(1.0, Ref(0.0)))
        @test runtime_active(cfg, BatchMixedDuplicated(1.0, (Ref(0.0), Ref(0.0))))
    end
end

@testset "EnzymeRules.runtime_active compares the memory of arrays (#4396)" begin
    using EnzymeCore.EnzymeRules: FwdConfig, runtime_active

    config = FwdConfig{true, true, 1, true, false}()
    active(x, dx) = runtime_active(config, Duplicated(x, dx))
    x, dx = [1.0, 2.0, 3.0, 4.0], zeros(4)

    # `reshape` makes a new array on the same memory, also inside of another type
    for wrap in (identity, adjoint, m -> view(m, :, 1), m -> PermutedDimsArray(m, (2, 1)), m -> (m, 1.0))
        @test !active(wrap(reshape(x, 2, 2)), wrap(reshape(x, 2, 2)))
        @test active(wrap(reshape(x, 2, 2)), wrap(reshape(dx, 2, 2)))
    end

    # Two parts of one array
    @test active(reshape(view(x, 1:2), 2, 1), reshape(view(x, 3:4), 2, 1))

    # Equal, but on no memory of their own
    @test active(1.0, 1.0)
    @test active(Float64[], Float64[])

    # One shadow of a batch
    batch = BatchDuplicated(x, (dx, reshape(x, 4)))
    @test runtime_active(config, batch)
    @test runtime_active(config, batch, 1)
    @test !runtime_active(config, batch, 2)
end
