module EnzymeGPUArraysExt

using GPUArrays
using Enzyme
using LinearAlgebra: Adjoint, Transpose, dot, mul!
using SparseArrays: nonzeros
using Enzyme.EnzymeCore.EnzymeRules:
    EnzymeRules,
    Annotation,
    needs_primal,
    needs_shadow,
    width

#=
Rules for the two reduction entry points GPUArrays owns.

`sum`/`mapreduce` over a GPU array land in `GPUArrays._mapreduce`, which
allocates the output and, before GPUArrays 12, calls `GPUArrays.mapreducedim!`
to fill it. GPUArrays 12 reduces with AcceleratedKernels instead and has no
`mapreducedim!` hook, so there only the `_mapreduce` rule applies. Both are
backend-agnostic: the bodies below only need `fill!`, broadcast, and a call back
into the same function on the shadows, so one rule per entry point covers every
`AbstractGPUArray` backend. Without them Enzyme descends into the backend
reduction kernel, which it cannot always differentiate.

Only `identity`/`add_sum` is handled; other `f`/`op` pairs still go through the
kernel.
=#

# Batch element `i` of a shadow: bare at width 1, an N-tuple when batched.
@inline _bget(x, ::Val{1}, ::Int) = x
@inline _bget(x, ::Val{N}, i::Int) where {N} = x[i]

# Unwraps the return cotangent. At width > 1 `dres` is a tuple of `Active`s, not
# one `Active` holding a tuple.
@inline _dret(dres, w::Val, i::Int) = _bget(dres, w, i).val

# True when an operand takes no cotangent: `Const`, or a runtime-activity shadow
# that aliases the primal. Writing to the latter would clobber the primal.
@inline _isconst(_, ::Const) = true
@inline _isconst(config, x::Annotation) =
    EnzymeRules.runtime_activity(config) && x.dval === x.val

# The `init` for a reduction over shadows. `init` is a constant offset of the
# primal, so its derivative is zero.
@inline _dinit(::Nothing) = nothing
@inline _dinit(init) = zero(init)
# GPUArrays 12 marks a missing `init` with `_NoInit()` (`nothing` is a value there).
@static if isdefined(GPUArrays, :_NoInit)
    @inline _dinit(init::GPUArrays._NoInit) = init
end

# The tangent of `_mapreduce` for one batch element.
@inline function _mapreduce_shadow(config, ofn, f, op, A, dA, dims, init)
    res = ofn.val(f.val, op.val, dA; dims, init = _dinit(init))
    # A shadow that aliases its primal holds primal values, not a tangent.
    return _isconst(config, A) ? zero(res) : res
end

@static if isdefined(GPUArrays, :mapreducedim!)

    #=
    `mapreducedim!(identity, add_sum, R, A; init)` writes `sum(A)` over the reduced
    dims into `R`. `init` has no default here on purpose: GPUArrays only passes it
    from `_mapreduce`, where `R` is a fresh buffer that `init` initializes. A call
    that omits it accumulates onto `R`'s existing contents instead, and the reverse
    rule's unconditional zeroing of `dR` would be wrong for that case, so leave
    those calls to the kernel.

    The derivative is the same reduction on the shadows: the map is `identity` and
    the reduction is a sum, so `dR = sum(dA)` and `dA += dR`.
    =#
    function EnzymeRules.forward(
            config,
            ofn::Const{typeof(GPUArrays.mapreducedim!)},
            ::Type{RT},
            f::Const{typeof(Base.identity)},
            op::Const{typeof(Base.add_sum)},
            R::Annotation{<:AnyGPUArray{T}},
            A::Annotation;
            init,
        ) where {RT, T}
        if !(R isa DuplicatedNoNeed || R isa BatchDuplicatedNoNeed)
            ofn.val(f.val, op.val, R.val, A.val; init)
        end

        if !_isconst(config, R)
            N = width(config)
            ntuple(Val(N)) do i
                Base.@_inline_meta
                dR = _bget(R.dval, Val(N), i)
                # A `Const` input contributes nothing, and `init` means `R`'s prior
                # contents don't either, so the output shadow is zero.
                if _isconst(config, A)
                    Base.fill!(dR, zero(T))
                else
                    ofn.val(
                        f.val, op.val, dR, _bget(A.dval, Val(N), i);
                        init = _dinit(init),
                    )
                end
                nothing
            end
        end

        return if needs_primal(config) && needs_shadow(config)
            R
        elseif needs_shadow(config)
            R.dval
        elseif needs_primal(config)
            R.val
        else
            nothing
        end
    end

    function EnzymeRules.augmented_primal(
            config,
            ofn::Const{typeof(GPUArrays.mapreducedim!)},
            ::Type{RT},
            f::Const{typeof(Base.identity)},
            op::Const{typeof(Base.add_sum)},
            R::Annotation{<:AnyGPUArray{T}},
            A::Annotation;
            init,
        ) where {RT, T}
        ofn.val(f.val, op.val, R.val, A.val; init)

        primal = needs_primal(config) ? R.val : nothing
        shadow = needs_shadow(config) ? R.dval : nothing
        return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
    end

    function EnzymeRules.reverse(
            config,
            ofn::Const{typeof(GPUArrays.mapreducedim!)},
            ::Type{RT},
            tape,
            f::Const{typeof(Base.identity)},
            op::Const{typeof(Base.add_sum)},
            R::Annotation{<:AnyGPUArray{T}},
            A::Annotation;
            init,
        ) where {RT, T}
        if !_isconst(config, R)
            a_const = _isconst(config, A)
            N = width(config)
            ntuple(Val(N)) do i
                Base.@_inline_meta
                dR = _bget(R.dval, Val(N), i)
                # Each entry of `A` feeds exactly one entry of `R`, so the cotangent
                # broadcasts back along the reduced dims.
                if !a_const
                    _bget(A.dval, Val(N), i) .+= dR
                end
                # `init` overwrites `R`, so its cotangent is consumed here even
                # when `A` is constant.
                Base.fill!(dR, zero(T))
                nothing
            end
        end

        return (nothing, nothing, nothing, nothing)
    end

end # isdefined(GPUArrays, :mapreducedim!)

#=
`_mapreduce(identity, add_sum, A; dims, init)` allocates its own output, so
there is nothing to seed: the primal is `sum(A)` and the derivative is `sum(dA)`.
=#
function EnzymeRules.forward(
        config,
        ofn::Const{typeof(GPUArrays._mapreduce)},
        ::Type{RT},
        f::Const{typeof(Base.identity)},
        op::Const{typeof(Base.add_sum)},
        A::Annotation{<:AnyGPUArray{T}};
        dims::D,
        init,
    ) where {RT, T, D}
    N = width(config)
    return if needs_primal(config) && needs_shadow(config)
        primal = ofn.val(f.val, op.val, A.val; dims, init)
        if N == 1
            Duplicated(
                primal, _mapreduce_shadow(config, ofn, f, op, A, A.dval, dims, init),
            )
        else
            BatchDuplicated(
                primal,
                ntuple(Val(N)) do i
                    Base.@_inline_meta
                    _mapreduce_shadow(config, ofn, f, op, A, A.dval[i], dims, init)
                end
            )
        end
    elseif needs_shadow(config)
        if N == 1
            _mapreduce_shadow(config, ofn, f, op, A, A.dval, dims, init)
        else
            ntuple(Val(N)) do i
                Base.@_inline_meta
                _mapreduce_shadow(config, ofn, f, op, A, A.dval[i], dims, init)
            end
        end
    elseif needs_primal(config)
        ofn.val(f.val, op.val, A.val; dims, init)
    else
        nothing
    end
end

function EnzymeRules.augmented_primal(
        config,
        ofn::Const{typeof(GPUArrays._mapreduce)},
        ::Type{Active{RT}},
        f::Const{typeof(Base.identity)},
        op::Const{typeof(Base.add_sum)},
        A::Annotation{<:AnyGPUArray{T}};
        dims::D,
        init,
    ) where {RT, T, D}
    primal = needs_primal(config) ? ofn.val(f.val, op.val, A.val; dims, init) : nothing
    shadow = needs_shadow(config) ? A.dval : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

# `dres` is untyped on purpose: at width 1 it is an `Active`, at width > 1 a
# tuple of them, and a `Const` when the result is unused.
function EnzymeRules.reverse(
        config,
        ofn::Const{typeof(GPUArrays._mapreduce)},
        dres,
        tape,
        f::Const{typeof(Base.identity)},
        op::Const{typeof(Base.add_sum)},
        A::Annotation{<:AnyGPUArray{T}};
        dims::D,
        init,
    ) where {T, D}
    if !_isconst(config, A) && !(dres isa Const)
        N = width(config)
        ntuple(Val(N)) do i
            Base.@_inline_meta
            # `Ref` so that the cotangent is broadcast as a scalar; for a
            # non-scalar element type like `SVector` it would otherwise
            # broadcast over its own axes.
            _bget(A.dval, Val(N), i) .+= Ref(_dret(dres, Val(N), i))
            nothing
        end
    end

    return (nothing, nothing, nothing)
end

# Builds one fresh zero shadow per batch element of `x`.
struct _ZeroLike{X}
    x::X
end
@inline (z::_ZeroLike)(::Int) = zero(z.x)

#=
With `dims`, `_mapreduce` returns an array `R`, so its cotangent is not handed
to `reverse` but accumulated by the caller into the shadow returned here. Keep
that shadow on the tape. Each entry of `A` feeds exactly one entry of `R`, so
`dA += dR`, broadcast back along the reduced dims; `init` is a constant offset
and contributes nothing.

The primal runs even when it isn't needed, since its shape and eltype define
the shadow.
=#
function EnzymeRules.augmented_primal(
        config,
        ofn::Const{typeof(GPUArrays._mapreduce)},
        ::Type{RT},
        f::Const{typeof(Base.identity)},
        op::Const{typeof(Base.add_sum)},
        A::Annotation{<:AnyGPUArray{T}};
        dims::D,
        init,
    ) where {
        RT <: Union{Duplicated, DuplicatedNoNeed, BatchDuplicated, BatchDuplicatedNoNeed},
        T, D,
    }
    R = ofn.val(f.val, op.val, A.val; dims, init)
    N = width(config)
    dR = N == 1 ? zero(R) : ntuple(_ZeroLike(R), Val(N))
    primal = needs_primal(config) ? R : nothing
    shadow = needs_shadow(config) ? dR : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, dR)
end

function EnzymeRules.reverse(
        config,
        ofn::Const{typeof(GPUArrays._mapreduce)},
        ::Type{RT},
        tape,
        f::Const{typeof(Base.identity)},
        op::Const{typeof(Base.add_sum)},
        A::Annotation{<:AnyGPUArray{T}};
        dims::D,
        init,
    ) where {
        RT <: Union{Duplicated, DuplicatedNoNeed, BatchDuplicated, BatchDuplicatedNoNeed},
        T, D,
    }
    if !_isconst(config, A)
        N = width(config)
        for i in 1:N
            _bget(A.dval, Val(N), i) .+= _bget(tape, Val(N), i)
        end
    end
    return (nothing, nothing, nothing)
end

# A result that carries no derivative, e.g. one that is never used, has no
# cotangent to propagate.
function EnzymeRules.augmented_primal(
        config,
        ofn::Const{typeof(GPUArrays._mapreduce)},
        ::Type{<:Const},
        f::Const{typeof(Base.identity)},
        op::Const{typeof(Base.add_sum)},
        A::Annotation{<:AnyGPUArray{T}};
        dims::D,
        init,
    ) where {T, D}
    primal = needs_primal(config) ? ofn.val(f.val, op.val, A.val; dims, init) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
        config,
        ofn::Const{typeof(GPUArrays._mapreduce)},
        ::Type{<:Const},
        tape,
        f::Const{typeof(Base.identity)},
        op::Const{typeof(Base.add_sum)},
        A::Annotation{<:AnyGPUArray{T}};
        dims::D,
        init,
    ) where {T, D}
    return (nothing, nothing, nothing)
end

# GPUArrays counts the arrays that share a buffer in `rc.count`, a `Threads.Atomic{Int}`.
# That type is inactive, so the `retain` done by `view` and `reshape` (through
# `copy(::DataRef)`) updates only the primal count. The shadow array that the view makes
# still gets the finalizer (see the rule for `Base.finalizer`), and that finalizer releases
# the shadow buffer. Retain the shadow buffer too, else it is freed while still in use.
_retain_shadow(::Const) = nothing
function _retain_shadow(rc::Duplicated)
    rc.dval !== rc.val && GPUArrays.retain(rc.dval)
    return nothing
end
function _retain_shadow(rc::BatchDuplicated)
    for drc in rc.dval
        drc !== rc.val && GPUArrays.retain(drc)
    end
    return nothing
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(GPUArrays.retain)},
        ::Type{<:Const},
        rc::Annotation{<:GPUArrays.RefCounted},
    )
    func.val(rc.val)
    _retain_shadow(rc)
    return nothing
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(GPUArrays.retain)},
        ::Type{<:Const},
        rc::Annotation{<:GPUArrays.RefCounted},
    )
    func.val(rc.val)
    _retain_shadow(rc)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(GPUArrays.retain)},
        ::Type{<:Const},
        tape,
        rc::Annotation{<:GPUArrays.RefCounted},
    )
    return (nothing,)
end

#=
Rules for `mul!(C, A, B, α, β)` with a sparse `A`. They are the ones of `SparseMatrixCSC`,
and only the two products of the reverse pass are specific to the GPU.
=#
@static if isdefined(GPUArrays, :AbstractGPUSparseMatrixCSC) || isdefined(GPUArrays, :GPUSparseMatrixCSC)
    # The formats are concrete types since GPUArrays 13.
    @static if isdefined(GPUArrays, :GPUSparseMatrixCSC)
        using GPUArrays: GPUSparseMatrixCSC, GPUSparseMatrixCSR
    else
        using GPUArrays: AbstractGPUSparseMatrixCSC as GPUSparseMatrixCSC,
            AbstractGPUSparseMatrixCSR as GPUSparseMatrixCSR
    end

    const _GPUSparse{T} = Union{GPUSparseMatrixCSC{T}, GPUSparseMatrixCSR{T}}
    const _GPUSparseOrAdjTrans{T} =
        Union{_GPUSparse{T}, Adjoint{T, <:_GPUSparse{T}}, Transpose{T, <:_GPUSparse{T}}}

    # Rows and columns of the stored entries, along the second dimension. The compressed
    # ones are found inside the kernel.
    _expand(ptr, inds) =
        Broadcast.broadcasted(searchsortedlast, (ptr,), transpose(eachindex(inds)))
    _indices(A::GPUSparseMatrixCSC) = (transpose(A.rowVal), _expand(A.colPtr, A.rowVal))
    _indices(A::GPUSparseMatrixCSR) = (_expand(A.rowPtr, A.colVal), transpose(A.colVal))
    _indices(A::Union{Adjoint, Transpose}) = reverse(_indices(parent(A)))

    _outer(k, X, Y, i, j) = @inbounds X[i, k] * conj(Y[j, k])

    function Enzyme._sparse_accumulate_outer!(
            dA::_GPUSparseOrAdjTrans{T}, dC, B, α
        ) where {T}
        if axes(dA) != (axes(dC, 1), axes(B, 1)) || axes(dC, 2) != axes(B, 2)
            Enzyme._throw_sparse_mul_dim_mismatch(dA, dC, B)
        end
        op = dA isa Adjoint ? conj : identity
        f = x -> Enzyme._project(T, op(α * x))
        vals = reshape(nonzeros(dA isa _GPUSparse ? dA : parent(dA)), 1, :)
        terms = Broadcast.broadcasted(_outer, axes(B, 2), (dC,), (B,), _indices(dA)...)
        if size(B, 2) == 1
            vals .+= f.(terms)
        else
            Base.mapreducedim!(f, +, vals, Broadcast.instantiate(terms))
        end
        return nothing
    end

    _adjoint_mul(A, X) = A' * X
    _adjoint_mul(A::Transpose{<:Complex}, X) = conj(parent(A) * conj(X))

    function Enzyme._sparse_adjoint_mul_and_dot!(
            dB, A::_GPUSparseOrAdjTrans{T}, dC, α::Number, B
        ) where {T}
        if B === nothing && eltype(dB) === eltype(dC) === T && !(A isa Transpose{<:Complex})
            mul!(dB, A', dC, conj(α), true)
            return nothing
        end
        AdC = _adjoint_mul(A, dC)
        dB === nothing || _add_projected!(dB, AdC, conj(α))
        return B === nothing ? nothing : dot(B, AdC)
    end

    _add_projected!(Y::AbstractArray{T}, X, α) where {T} =
        Y .+= (x -> Enzyme._project(T, α * x)).(X)

    EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(mul!)},
        ::Type,
        C::Annotation{<:AbstractGPUVecOrMat},
        A::Annotation{<:_GPUSparseOrAdjTrans},
        B::Annotation{<:AbstractGPUVecOrMat},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
    ) = Enzyme._sparse_mul_augmented_primal(config, func, C, A, B, α, β)

    EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(mul!)},
        ::Type,
        tape,
        C::Annotation{<:AbstractGPUVecOrMat},
        A::Annotation{<:_GPUSparseOrAdjTrans},
        B::Annotation{<:AbstractGPUVecOrMat},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
    ) = Enzyme._sparse_mul_reverse(config, tape, C, A, B, α, β)

    EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(mul!)},
        ::Type,
        C::Annotation{<:AbstractGPUVecOrMat},
        A::Annotation{<:_GPUSparseOrAdjTrans},
        B::Annotation{<:AbstractGPUVecOrMat},
        α::Annotation{<:Number},
        β::Annotation{<:Number},
    ) = Enzyme._sparse_mul_forward(config, func, C, A, B, α, β)
end

end # module
