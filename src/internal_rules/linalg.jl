# From LinearAlgebra ~/.julia/juliaup/julia-1.10.0-beta3+0.x64.apple.darwin14/share/julia/stdlib/v1.10/LinearAlgebra/src/generic.jl:1110
@inline function compute_lu_cache(cache_A::AT, b::BT) where {AT, BT}
    LinearAlgebra.require_one_based_indexing(cache_A, b)
    m, n = size(cache_A)

    if m == n
        if LinearAlgebra.istril(cache_A)
            if LinearAlgebra.istriu(cache_A)
                return LinearAlgebra.Diagonal(cache_A)
            else
                return LinearAlgebra.LowerTriangular(cache_A)
            end
        elseif LinearAlgebra.istriu(cache_A)
            return LinearAlgebra.UpperTriangular(cache_A)
        else
            return LinearAlgebra.lu(cache_A)
        end
    end
    return LinearAlgebra.qr(cache_A, ColumnNorm())
end

@inline onedimensionalize(::Type{T}) where {T <: Array} = Vector{eltype(T)}

# Triangular solves for derivatives. For a strided triangular BLAS matrix, `ldiv!` and `\`
# call LAPACK's trtrs, which besides solving checks the matrix for singularity, which the
# primal computation already did. OpenBLAS also runs trtrs multithreaded for any matrix with
# more than one right-hand side, so that solving a 2×2 system took microseconds. Solve with
# BLAS's trsv/trsm instead, which compute the same result.
const _EnzymeTriangular{T, S} = Union{
    LowerTriangular{T, S},
    UpperTriangular{T, S},
    UnitLowerTriangular{T, S},
    UnitUpperTriangular{T, S},
}

_tri_uplo(::Union{LowerTriangular, UnitLowerTriangular}) = 'L'
_tri_uplo(::Union{UpperTriangular, UnitUpperTriangular}) = 'U'
_tri_diag(::Union{LowerTriangular, UpperTriangular}) = 'N'
_tri_diag(::Union{UnitLowerTriangular, UnitUpperTriangular}) = 'U'
_flip_uplo(uplo::Char) = uplo == 'L' ? 'U' : 'L'

# The stored matrix, and the uplo, trans and diag arguments, with which BLAS solves with A, or
# nothing if it cannot.
_tri_blas_args(A) = nothing
_tri_blas_args(A::_EnzymeTriangular{T, <:StridedMatrix{T}}) where {T <: LinearAlgebra.BlasFloat} =
    (A.data, _tri_uplo(A), 'N', _tri_diag(A))
# The triangle used of the transpose of the stored matrix is the opposite one of the stored matrix.
_tri_blas_args(A::_EnzymeTriangular{T, <:Transpose{T, <:StridedMatrix{T}}}) where {T <: LinearAlgebra.BlasFloat} =
    (parent(A.data), _flip_uplo(_tri_uplo(A)), 'T', _tri_diag(A))
_tri_blas_args(A::_EnzymeTriangular{T, <:Adjoint{T, <:StridedMatrix{T}}}) where {T <: LinearAlgebra.BlasFloat} =
    (parent(A.data), _flip_uplo(_tri_uplo(A)), 'C', _tri_diag(A))
_tri_blas_args(A::Transpose{T, <:_EnzymeTriangular{T, <:StridedMatrix{T}}}) where {T <: LinearAlgebra.BlasFloat} =
    (parent(A).data, _tri_uplo(parent(A)), 'T', _tri_diag(parent(A)))
_tri_blas_args(A::Adjoint{T, <:_EnzymeTriangular{T, <:StridedMatrix{T}}}) where {T <: LinearAlgebra.BlasFloat} =
    (parent(A).data, _tri_uplo(parent(A)), 'C', _tri_diag(parent(A)))

# Like `ldiv!(A, B)`, for A triangular.
_trisolve!(A, B) = ldiv!(A, B)
function _trisolve!(A::AbstractMatrix{T}, B::StridedVecOrMat{T}) where {T <: LinearAlgebra.BlasFloat}
    args = _tri_blas_args(A)
    if args === nothing || stride(args[1], 1) != 1 || stride(B, 1) != 1
        return ldiv!(A, B)
    end
    data, uplo, trans, diag = args
    if B isa AbstractVector
        BLAS.trsv!(uplo, trans, diag, data, B)
    else
        BLAS.trsm!('L', uplo, trans, diag, one(T), data, B)
    end
    return B
end

# Like `A \ B`, for A triangular.
_trisolve(A, B) = A \ B
_trisolve(A::AbstractMatrix{T}, B::StridedVecOrMat{T}) where {T <: LinearAlgebra.BlasFloat} =
    _tri_blas_args(A) === nothing ? A \ B : _trisolve!(A, copy(B))

# y=inv(A) B
#   dA −= z y^T
#   dB += z, where  z = inv(A^T) dy
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(\)},
        ::Type{RT},
        A::Annotation{AT},
        b::Annotation{BT},
    ) where {RT, AT <: Array, BT <: Array}

    cache_A = if EnzymeRules.overwritten(config)[2]
        copy(A.val)
    else
        A.val
    end

    cache_A = compute_lu_cache(cache_A, b.val)

    res = (cache_A \ b.val)::eltype(RT)

    dres = if EnzymeRules.width(config) == 1
        zero(res)
    else
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            zero(res)
        end
    end

    retres = if EnzymeRules.needs_primal(config)
        res
    else
        nothing
    end

    cache_res = if EnzymeRules.needs_primal(config)
        copy(res)
    else
        res
    end

    cache_b = if EnzymeRules.overwritten(config)[3]
        copy(b.val)
    else
        nothing
    end

    UT = Union{
        LinearAlgebra.Diagonal{eltype(AT), onedimensionalize(BT)},
        LinearAlgebra.LowerTriangular{eltype(AT), AT},
        LinearAlgebra.UpperTriangular{eltype(AT), AT},
        LinearAlgebra.LU{eltype(AT), AT, Vector{Int}},
        LinearAlgebra.QRPivoted{eltype(AT), AT, onedimensionalize(BT), Vector{Int}},
    }

    cache = NamedTuple{
        (Symbol("1"), Symbol("2"), Symbol("3"), Symbol("4")),
        Tuple{
            eltype(RT),
            EnzymeRules.needs_shadow(config) ?
                (
                    EnzymeRules.width(config) == 1 ? eltype(RT) :
                    NTuple{EnzymeRules.width(config), eltype(RT)}
                ) : Nothing,
            UT,
            typeof(cache_b),
        },
    }((cache_res, dres, cache_A, cache_b))

    return EnzymeRules.AugmentedReturn{
        EnzymeRules.primal_type(config, RT),
        EnzymeRules.shadow_type(config, RT),
        typeof(cache),
    }(
        retres,
        dres,
        cache,
    )
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(\)},
        ::Type{RT},
        cache,
        A::Annotation{<:Array},
        b::Annotation{<:Array},
    ) where {RT}

    y, dys, cache_A, cache_b = cache

    if !EnzymeRules.overwritten(config)[3]
        cache_b = b.val
    end

    if EnzymeRules.width(config) == 1
        dys = (dys,)
    end

    dAs = if EnzymeRules.width(config) == 1
        if typeof(A) <: Const
            (nothing,)
        else
            (A.dval,)
        end
    else
        if typeof(A) <: Const
            ntuple(Returns(nothing), Val(EnzymeRules.width(config)))
        else
            A.dval
        end
    end

    dbs = if EnzymeRules.width(config) == 1
        if typeof(b) <: Const
            (nothing,)
        else
            (b.dval,)
        end
    else
        if typeof(b) <: Const
            ntuple(Returns(nothing), Val(EnzymeRules.width(config)))
        else
            b.dval
        end
    end

    for (dA, db, dy) in zip(dAs, dbs, dys)
        z = _trisolve(transpose(cache_A), dy)
        if !(typeof(A) <: Const)
            dA .-= z * transpose(y)
        end
        if !(typeof(b) <: Const)
            db .+= z
        end
        dy .= eltype(dy)(0)
    end

    return (nothing, nothing)
end

# The shadow of `x` in batch lane `i`, or `nothing` if `x` is inactive there: it is `Const`, or
# runtime activity is on and its shadow is the primal itself.
@inline function _active_shadow(config, x::Annotation, i)
    x isa Const && return nothing
    dx = EnzymeRules.width(config) == 1 ? x.dval : x.dval[i]
    return EnzymeRules.runtime_activity(config) && dx === x.val ? nothing : dx
end

# y = inv(A) B
# dy = inv(A) [ dB - dA y ]
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(\)},
        ::Type{RT},
        A::Annotation{<:Matrix},
        B::Annotation{<:VecOrMat},
    ) where {RT}
    if !EnzymeRules.needs_shadow(config)
        return EnzymeRules.needs_primal(config) ? func.val(A.val, B.val) : nothing
    end

    fact = compute_lu_cache(A.val, B.val)
    y = (fact \ B.val)::eltype(RT)
    square = size(A.val, 1) == size(A.val, 2)

    dys = ntuple(Val(EnzymeRules.width(config))) do i
        Base.@_inline_meta
        dA = _active_shadow(config, A, i)
        dB = _active_shadow(config, B, i)
        dA === nothing && dB === nothing && return zero(y)
        # For a non-square A, y is a least-squares or minimum-norm solution. It is still linear
        # in B, but its derivative with respect to A is not the one above.
        if dA !== nothing && !square
            throw(ArgumentError("forward mode of `A \\ B` is not implemented for an active non-square `A`"))
        end
        # dB - dA y, in the element type of y
        rhs = similar(y, size(B.val))
        dB === nothing ? fill!(rhs, 0) : copyto!(rhs, dB)
        dA === nothing || mul!(rhs, dA, y, -1, 1)
        return (square ? _trisolve!(fact, rhs) : fact \ rhs)::typeof(y)
    end

    if EnzymeRules.needs_primal(config)
        return EnzymeRules.width(config) == 1 ? Duplicated(y, dys[1]) : BatchDuplicated(y, dys)
    else
        return EnzymeRules.width(config) == 1 ? dys[1] : dys
    end
end

const EnzymeTriangulars = Union{
    UpperTriangular{<:Complex},
    LowerTriangular{<:Complex},
    UnitUpperTriangular{<:Complex},
    UnitLowerTriangular{<:Complex},
}

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(ldiv!)},
        ::Type{RT},
        Y::Annotation{YT},
        A::Annotation{AT},
        B::Annotation{BT},
    ) where {RT, YT <: Array, AT <: EnzymeTriangulars, BT <: Array}
    # EnzymeRules.overwritten(config)[3] only tracks the top-level wrapper
    # reference, not mutations to A.val.data (see Enzyme.jl#3955), so copy A.val
    # whenever Y is active.
    cache_A = !(Y isa Const) ? copy(A.val) : A.val
    primal = EnzymeRules.needs_primal(config) ? Y.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? Y.dval : nothing
    func.val(Y.val, A.val, B.val)
    cache_Y = if !(Y isa Const) && !(A isa Const) && EnzymeRules.overwritten(config)[2]
        copy(Y.val)
    else
        Y.val
    end
    return EnzymeRules.AugmentedReturn{
        EnzymeRules.primal_type(config, RT),
        EnzymeRules.shadow_type(config, RT),
        Tuple{typeof(cache_Y), typeof(cache_A)},
    }(
        primal,
        shadow,
        (cache_Y, cache_A),
    )
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(ldiv!)},
        ::Type{RT},
        cache,
        Y::Annotation{YT},
        A::Annotation{AT},
        B::Annotation{BT},
    ) where {YT <: Array, RT, AT <: EnzymeTriangulars, BT <: Array}
    if !isa(Y, Const)
        (cache_Yout, cache_A) = cache
        rta = EnzymeRules.runtime_activity(config)
        N = EnzymeRules.width(config)
        for b in 1:N
            dY = N == 1 ? Y.dval : Y.dval[b]
            rta && dY === Y.val && continue
            z = _trisolve(adjoint(cache_A), dY)
            if !isa(B, Const)
                dB = N == 1 ? B.dval : B.dval[b]
                if !(rta && dB === B.val)
                    dB .+= z
                end
            end
            if !isa(A, Const)
                dA = N == 1 ? A.dval : A.dval[b]
                if !(rta && dA === A.val)
                    dA.data .-= _zero_unused_elements!(z * adjoint(cache_Yout), cache_A)
                end
            end
            dY .= zero(eltype(dY))
        end
    end
    return (nothing, nothing, nothing)
end

# `dB .-= A * B` for A triangular, using `tmp`, which is like B, as scratch. Unlike `mul!`, this
# uses BLAS also when A wraps the transpose or adjoint of a matrix, except for tiny products,
# for which the generic `mul!` is faster than a BLAS call (n^2 m <= 128, as measured with
# OpenBLAS).
_trimul_sub!(dB, A, B, tmp) = mul!(dB, A, B, -1, 1)
function _trimul_sub!(
        dB::StridedVecOrMat{T}, A::AbstractMatrix{T}, B::StridedVecOrMat{T}, tmp::StridedVecOrMat{T}
    ) where {T <: LinearAlgebra.BlasFloat}
    args = _tri_blas_args(A)
    if args === nothing || stride(args[1], 1) != 1 || stride(tmp, 1) != 1 ||
            size(A, 1)^2 * size(B, 2) <= 128
        return mul!(dB, A, B, -1, 1)
    end
    data, uplo, trans, diag = args
    copyto!(tmp, B)
    if tmp isa AbstractVector
        BLAS.trmv!(uplo, trans, diag, data, tmp)
    else
        BLAS.trmm!('L', uplo, trans, diag, one(T), data, tmp)
    end
    dB .-= tmp
    return dB
end

# Solve with, or multiply by, the lower (`Val(:L)`) or upper (`Val(:U)`) triangular factor of a
# Cholesky factorization C. Unlike `C.L` and `C.U`, these do not copy the factor that is not
# stored, but use its adjoint. They branch on `C.uplo` so that each branch has concrete types.
function _chol_trisolve!(C::Cholesky, ::Val{:L}, B)
    return C.uplo == 'L' ? _trisolve!(LowerTriangular(C.factors), B) :
        _trisolve!(LowerTriangular(C.factors'), B)
end
function _chol_trisolve!(C::Cholesky, ::Val{:U}, B)
    return C.uplo == 'U' ? _trisolve!(UpperTriangular(C.factors), B) :
        _trisolve!(UpperTriangular(C.factors'), B)
end
function _chol_trimul_sub!(dB, uplo::Char, factors, ::Val{:L}, B, tmp)
    return uplo == 'L' ? _trimul_sub!(dB, LowerTriangular(factors), B, tmp) :
        _trimul_sub!(dB, LowerTriangular(factors'), B, tmp)
end
function _chol_trimul_sub!(dB, uplo::Char, factors, ::Val{:U}, B, tmp)
    return uplo == 'U' ? _trimul_sub!(dB, UpperTriangular(factors), B, tmp) :
        _trimul_sub!(dB, UpperTriangular(factors'), B, tmp)
end
_chol_trimul_sub!(dB, C::Cholesky, v::Union{Val{:L}, Val{:U}}, B, tmp) =
    _chol_trimul_sub!(dB, C.uplo, C.factors, v, B, tmp)

# y = inv(A) B
# dY = inv(A) [ dB - dA y ]
# ->
# B(out) = inv(A) B(in)
# dB(out) = inv(A) [ dB(in) - dA B(out) ]
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(ldiv!)},
        RT::Type{<:Union{Const, Duplicated, DuplicatedNoNeed, BatchDuplicated, BatchDuplicatedNoNeed}},
        fact::Annotation{<:Cholesky},
        B::Annotation{<:AbstractVecOrMat};
        kwargs...,
    )
    return if B isa Const
        retval = func.val(fact.val, B.val; kwargs...)
        if EnzymeRules.needs_primal(config)
            retval
        else
            return nothing
        end
    else
        N = EnzymeRules.width(config)
        rta = EnzymeRules.runtime_activity(config)
        retval = B.val
        uplo = fact.val.uplo

        # Scratch for the products with the factors' shadows, shared by all lanes
        fact_inactive = fact isa Const || (
            rta && (
                N == 1 ? (fact.dval === fact.val || fact.dval.factors === fact.val.factors) :
                    all(df -> df === fact.val || df.factors === fact.val.factors, fact.dval)
            )
        )
        tmp = fact_inactive ? nothing : similar(B.val)

        _chol_trisolve!(fact.val, Val(:L), B.val)
        ntuple(Val(N)) do b
            Base.@_inline_meta
            dB = N == 1 ? B.dval : B.dval[b]
            rta && dB === B.val && return nothing
            if !(fact isa Const)
                dfact = N == 1 ? fact.dval : fact.dval[b]
                if !(rta && (dfact === fact.val || dfact.factors === fact.val.factors))
                    _chol_trimul_sub!(dB, uplo, dfact.factors, Val(:L), B.val, tmp)
                end
            end
            _chol_trisolve!(fact.val, Val(:L), dB)
            return nothing
        end

        _chol_trisolve!(fact.val, Val(:U), B.val)
        dretvals = ntuple(Val(N)) do b
            Base.@_inline_meta
            dB = N == 1 ? B.dval : B.dval[b]
            rta && dB === B.val && return dB
            if !(fact isa Const)
                dfact = N == 1 ? fact.dval : fact.dval[b]
                if !(rta && (dfact === fact.val || dfact.factors === fact.val.factors))
                    _chol_trimul_sub!(dB, uplo, dfact.factors, Val(:U), B.val, tmp)
                end
            end
            _chol_trisolve!(fact.val, Val(:U), dB)
            return dB
        end


        if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
            if EnzymeRules.width(config) == 1
                return Duplicated(retval, dretvals[1])
            else
                return BatchDuplicated(retval, dretvals)
            end
        elseif EnzymeRules.needs_shadow(config)
            if EnzymeRules.width(config) == 1
                return dretvals[1]
            else
                return dretvals
            end
        elseif EnzymeRules.needs_primal(config)
            return retval
        else
            return nothing
        end
    end
end


_zero_unused_elements!(X, ::UpperTriangular) = triu!(X)
_zero_unused_elements!(X, ::LowerTriangular) = tril!(X)
_zero_unused_elements!(X, ::UnitUpperTriangular) = triu!(X, 1)
_zero_unused_elements!(X, ::UnitLowerTriangular) = tril!(X, -1)

@inline function _any_active(config, x::Annotation)
    x isa Const && return false
    EnzymeRules.runtime_activity(config) || return true
    N = EnzymeRules.width(config)
    N == 1 && return x.dval !== x.val
    for i in 1:N
        x.dval[i] !== x.val && return true
    end
    return false
end

struct _SparseMulTape{TC, TA, TB, Tα}
    C::TC
    A::TA
    B::TB
    α::Tα
end

@inline _is_array_backed(::Type{<:Array}) = true
@inline _is_array_backed(::Type{<:SubArray{<:Any, <:Any, P}}) where {P} = _is_array_backed(P)
@inline _is_array_backed(::Type{<:Base.ReshapedArray{<:Any, <:Any, P}}) where {P} =
    _is_array_backed(P)
@inline _is_array_backed(::Type{<:Base.ReinterpretArray{<:Any, <:Any, <:Any, P}}) where {P} =
    _is_array_backed(P)
@inline _is_array_backed(::Type) = false

const _SparseMatrixCSCAdjTrans = Union{
    Adjoint{<:Any, <:SparseArrays.SparseMatrixCSCUnion},
    Transpose{<:Any, <:SparseArrays.SparseMatrixCSCUnion},
}
const _SparseMatrixCSCOrAdjTrans = Union{
    SparseArrays.SparseMatrixCSCUnion,
    _SparseMatrixCSCAdjTrans,
}

@inline _sparse_copy(A) = copy(A)
@inline _sparse_copy(A::Adjoint) = Adjoint(copy(parent(A)))
@inline _sparse_copy(A::Transpose) = Transpose(copy(parent(A)))

@inline _sparse_mul_copy_type(::Type{T}) where {T <: Array} = T
@inline _sparse_mul_copy_type(::Type{T}) where {T <: StridedArray} =
    _is_array_backed(T) ? Array{eltype(T), ndims(T)} : Any
@inline _sparse_mul_copy_type(::Type{T}) where {T <: SparseArrays.SparseMatrixCSC} = T
@inline function _sparse_mul_copy_type(
        ::Type{SubArray{Tv, 2, P, I, L}}
    ) where {Tv, P <: SparseArrays.AbstractSparseMatrixCSC, I, L}
    return _sparse_mul_copy_type(P)
end
@inline function _sparse_mul_copy_type(
        ::Type{Adjoint{T, P}}
    ) where {T, P <: SparseArrays.SparseMatrixCSCUnion}
    CP = _sparse_mul_copy_type(P)
    return CP === Any ? Any : Adjoint{T, CP}
end
@inline function _sparse_mul_copy_type(
        ::Type{Transpose{T, P}}
    ) where {T, P <: SparseArrays.SparseMatrixCSCUnion}
    CP = _sparse_mul_copy_type(P)
    return CP === Any ? Any : Transpose{T, CP}
end
@inline _sparse_mul_copy_type(::Type) = Any

@inline function _sparse_mul_prod_type(::Type{AT}, ::Type{BT}) where {AT, BT}
    TA = eltype(AT)
    TB = eltype(BT)
    if _is_array_backed(BT) && isconcretetype(TA) && isconcretetype(TB) &&
            TA <: Number && TB <: Number
        a0 = zero(TA) * zero(TB)
        return Array{typeof(a0 + a0), ndims(BT)}
    end
    return Any
end

@inline function _mul_return_shadow(config, C::Annotation)
    C isa Const || return C.dval
    N = EnzymeRules.width(config)
    rta = EnzymeRules.runtime_activity(config)
    if N == 1
        return rta ? C.val : Enzyme.make_zero(C.val)
    else
        return ntuple(Val(N)) do _
            Base.@_inline_meta
            rta ? C.val : Enzyme.make_zero(C.val)
        end
    end
end

EnzymeRules.augmented_primal(
    config::EnzymeRules.RevConfig,
    func::Const{typeof(LinearAlgebra.mul!)},
    ::Type,
    C::Annotation{<:StridedVecOrMat},
    A::Annotation{<:_SparseMatrixCSCOrAdjTrans},
    B::Annotation{<:StridedVecOrMat},
    α::Annotation{<:Number},
    β::Annotation{<:Number},
) = _sparse_mul_augmented_primal(config, func, C, A, B, α, β)

# Shared with the sparse GPU matrices, which only need their own methods of
# `_sparse_accumulate_outer!` and `_sparse_adjoint_mul_and_dot!`.
function _sparse_mul_augmented_primal(
        config, func, C::Annotation{CT}, A::Annotation{AT}, B::Annotation{BT}, α, β
    ) where {CT, AT, BT}
    any_C = _any_active(config, C)
    any_A = _any_active(config, A)
    any_B = _any_active(config, B)
    α_active = !isa(α, Const)
    β_active = !isa(β, Const)

    cache_C = (any_C && β_active) ? copy(C.val) : nothing
    # Always need to do forward pass otherwise primal may not be correct
    func.val(C.val, A.val, B.val, α.val, β.val)

    primal = EnzymeRules.needs_primal(config) ? C.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? _mul_return_shadow(config, C) : nothing

    # Cache A / B whenever needed by the reverse pass: `overwritten(config)` only tracks
    # the top-level LLVM argument pointer, not mutations to `SparseMatrixCSC.nzval` or an
    # `Array`'s underlying `GenericMemory` (see #3725, #3955).
    # When B is active we already cache A for dB, so fuse dα with dB instead of running an
    # extra `A * B` forward matvec.
    cache_A = (any_C && any_B) ? _sparse_copy(A.val) : nothing
    cache_B = (any_C && (any_A || (α_active && any_B))) ? copy(B.val) : nothing
    cache_α = (any_C && α_active && !any_B) ? A.val * B.val : nothing

    tape = if EnzymeRules.runtime_activity(config)
        C_may = !isa(C, Const)
        A_may = !isa(A, Const)
        B_may = !isa(B, Const)
        TC = (C_may && β_active) ? Union{Nothing, _sparse_mul_copy_type(CT)} : Nothing
        TA = (C_may && B_may) ? Union{Nothing, _sparse_mul_copy_type(AT)} : Nothing
        TB = (C_may && (A_may || (α_active && B_may))) ?
            Union{Nothing, _sparse_mul_copy_type(BT)} : Nothing
        Tα = (C_may && α_active) ? Union{Nothing, _sparse_mul_prod_type(AT, BT)} : Nothing
        _SparseMulTape{TC, TA, TB, Tα}(cache_C, cache_A, cache_B, cache_α)
    else
        _SparseMulTape(cache_C, cache_A, cache_B, cache_α)
    end

    return EnzymeRules.AugmentedReturn(primal, shadow, tape)
end

# This is required to handle arguments that mix real and complex numbers
_project(::Type{<:Real}, x) = x
_project(::Type{<:Real}, x::Complex) = real(x)
_project(::Type{<:Complex}, x) = x

@noinline function _throw_sparse_mul_dim_mismatch(dA, dC, B)
    return throw(
        DimensionMismatch(
            "incompatible dimensions for sparse mul! adjoint: size(dA)=$(size(dA)), size(dC)=$(size(dC)), size(B)=$(size(B))"
        )
    )
end

@noinline function _throw_sparse_adjoint_dim_mismatch(A, dC, dB, B)
    return throw(
        DimensionMismatch(
            "incompatible dimensions for sparse mul! adjoint: size(A)=$(size(A)), size(dC)=$(size(dC))" *
                (dB !== nothing ? ", size(dB)=$(size(dB))" : "") *
                (B !== nothing ? ", size(B)=$(size(B))" : "")
        )
    )
end

@noinline function _throw_sparse_mul_shadow_dim_mismatch(dC, C)
    return throw(
        DimensionMismatch(
            "incompatible shadow dimensions for sparse mul!: size(dC)=$(size(dC)), size(C)=$(size(C))"
        )
    )
end

# dP[i, j] += α * (conjX ? conj(X[i, k]) : X[i, k]) * (conjY ? conj(Y[j, k]) : Y[j, k])
# for every stored entry (i, j) of dP, leaving its sparsity pattern untouched.
function _sparse_accumulate_outer_csc!(
        dP::SparseArrays.SparseMatrixCSCUnion, X, Y, α, ::Val{conjX}, ::Val{conjY},
    ) where {conjX, conjY}
    α isa Bool && !α && return nothing
    rows = SparseArrays.rowvals(dP)
    vals = SparseArrays.nonzeros(dP)
    cols = axes(dP, 2)
    isempty(cols) && return nothing
    nz = first(SparseArrays.nzrange(dP, first(cols))):last(SparseArrays.nzrange(dP, last(cols)))
    checkbounds(rows, nz)
    checkbounds(vals, nz)
    TA = eltype(dP)
    @inbounds for ti in axes(X, 2), j in cols
        rk = SparseArrays.nzrange(dP, j)
        isempty(rk) && continue
        Yj = conjY ? conj(Y[j, ti]) : Y[j, ti]
        αYj = α isa Bool ? Yj : α * Yj
        for k in rk
            Xik = conjX ? conj(X[rows[k], ti]) : X[rows[k], ti]
            vals[k] += _project(TA, Xik * αYj)
        end
    end
    return nothing
end

# dA[i, j] += α (dC * B')[i, j] for every stored entry (i, j) of dA, leaving its sparsity
# pattern untouched. For Adjoint(dP): dP += conj(α) * B * dC'; for Transpose(dP):
# dP += α * conj(B) * transpose(dC).
function _sparse_accumulate_outer!(dA::_SparseMatrixCSCOrAdjTrans, dC, B, α)
    if axes(dA, 1) != axes(dC, 1) || axes(dA, 2) != axes(B, 1) || axes(dC, 2) != axes(B, 2)
        _throw_sparse_mul_dim_mismatch(dA, dC, B)
    end
    if dA isa Adjoint
        _sparse_accumulate_outer_csc!(parent(dA), B, dC, conj(α), Val(false), Val(true))
    elseif dA isa Transpose
        _sparse_accumulate_outer_csc!(parent(dA), B, dC, α, Val(true), Val(false))
    else
        _sparse_accumulate_outer_csc!(dA, dC, B, α, Val(false), Val(true))
    end
    return nothing
end

# Accumulate `dB[j, ti] += _project(eltype(dB), conj(α) * (A' * dC)[j, ti])` when
# `dB !== nothing`, and return `conj(dot(dC, A * B)) = sum((A' * dC)[j, ti] * conj(B[j, ti]))`
# when `B !== nothing` (else `nothing`), in a single allocation-free pass over `A`.
function _sparse_adjoint_mul_and_dot!(
        dB::Union{Nothing, AbstractVecOrMat},
        A::SparseArrays.SparseMatrixCSCUnion,
        dC::AbstractVecOrMat,
        α::Number,
        B::Union{Nothing, AbstractVecOrMat},
    )
    if axes(A, 1) != axes(dC, 1) ||
            (dB !== nothing && (axes(dB, 1) != axes(A, 2) || axes(dB, 2) != axes(dC, 2))) ||
            (B !== nothing && (axes(B, 1) != axes(A, 2) || axes(B, 2) != axes(dC, 2)))
        _throw_sparse_adjoint_dim_mismatch(A, dC, dB, B)
    end
    skip_dB = dB === nothing || (α isa Bool && !α)
    a0 = conj(zero(eltype(A))) * zero(eltype(dC))
    Tcol = typeof(a0 + a0)
    acc = if B === nothing
        nothing
    else
        b0 = zero(Tcol) * conj(zero(eltype(B)))
        zero(b0 + b0)
    end
    if skip_dB && B === nothing
        return acc
    end
    cols = axes(A, 2)
    isempty(cols) && return acc
    rows = SparseArrays.rowvals(A)
    vals = SparseArrays.nonzeros(A)
    nz = first(SparseArrays.nzrange(A, first(cols))):last(SparseArrays.nzrange(A, last(cols)))
    checkbounds(rows, nz)
    checkbounds(vals, nz)
    αc = conj(α)
    @inbounds for ti in axes(dC, 2), j in cols
        rk = SparseArrays.nzrange(A, j)
        isempty(rk) && continue
        col_acc = zero(Tcol)
        for k in rk
            col_acc += conj(vals[k]) * dC[rows[k], ti]
        end
        if B !== nothing
            acc += col_acc * conj(B[j, ti])
        end
        if !skip_dB
            contrib = α isa Bool ? col_acc : αc * col_acc
            dB[j, ti] += _project(eltype(dB), contrib)
        end
    end
    return acc
end

function _sparse_adjoint_mul_and_dot!(
        dB::Union{Nothing, AbstractVecOrMat},
        A::_SparseMatrixCSCAdjTrans,
        dC::AbstractVecOrMat,
        α::Number,
        B::Union{Nothing, AbstractVecOrMat},
    )
    if axes(A, 1) != axes(dC, 1) ||
            (dB !== nothing && (axes(dB, 1) != axes(A, 2) || axes(dB, 2) != axes(dC, 2))) ||
            (B !== nothing && (axes(B, 1) != axes(A, 2) || axes(B, 2) != axes(dC, 2)))
        _throw_sparse_adjoint_dim_mismatch(A, dC, dB, B)
    end
    skip_dB = dB === nothing || (α isa Bool && !α)
    P = parent(A)
    is_adj = A isa Adjoint
    v0 = is_adj ? zero(eltype(P)) : conj(zero(eltype(P)))
    Tcol = if B === nothing
        Union{}
    else
        b0 = v0 * conj(zero(eltype(B)))
        typeof(b0 + b0)
    end
    acc = if B === nothing
        nothing
    else
        a0 = zero(eltype(dC)) * zero(Tcol)
        zero(a0 + a0)
    end
    if skip_dB && B === nothing
        return acc
    end
    cols = axes(P, 2)
    isempty(cols) && return acc
    rows = SparseArrays.rowvals(P)
    vals = SparseArrays.nonzeros(P)
    nz = first(SparseArrays.nzrange(P, first(cols))):last(SparseArrays.nzrange(P, last(cols)))
    checkbounds(rows, nz)
    checkbounds(vals, nz)
    αc = conj(α)
    @inbounds for ti in axes(dC, 2), j in cols
        rk = SparseArrays.nzrange(P, j)
        isempty(rk) && continue
        dCj = dC[j, ti]
        αdC = α isa Bool ? dCj : αc * dCj
        col_acc = B === nothing ? nothing : zero(Tcol)
        for k in rk
            r = rows[k]
            v = is_adj ? vals[k] : conj(vals[k])
            if B !== nothing
                col_acc += v * conj(B[r, ti])
            end
            if !skip_dB
                dB[r, ti] += _project(eltype(dB), αdC * v)
            end
        end
        if B !== nothing
            acc += dCj * col_acc
        end
    end
    return acc
end

@inline function _sparse_mul_reverse_lane!(
        config,
        C::Annotation,
        A::Annotation,
        B::Annotation,
        α::Annotation,
        β::Annotation,
        Cval,
        Aval,
        Bval,
        cache_α,
        i::Int,
    )
    Rα = α isa Const ? Nothing : typeof(α.val)
    Rβ = β isa Const ? Nothing : typeof(β.val)
    dC = _active_shadow(config, C, i)
    if dC === nothing
        return (
            α isa Const ? nothing : zero(α.val),
            β isa Const ? nothing : zero(β.val),
        )::Tuple{Rα, Rβ}
    end
    # Compute dβ before scaling dC below.
    dβ_i = if β isa Const
        nothing
    elseif Cval !== nothing
        convert(Rβ, _project(Rβ, conj(LinearAlgebra.dot(dC, Cval))))
    else
        zero(β.val)
    end
    dA = _active_shadow(config, A, i)
    if dA !== nothing && Bval !== nothing
        # dA .+= α' * dC * B' on the stored entries of dA so its sparsity pattern is preserved.
        _sparse_accumulate_outer!(dA, dC, Bval, conj(α.val))
    end
    dB = _active_shadow(config, B, i)
    dα_i = if !(α isa Const)
        raw_dα = if cache_α !== nothing
            # `cache_α` is only populated when `!any_B`, so `dB === nothing` here.
            conj(LinearAlgebra.dot(dC, cache_α))
        elseif Aval !== nothing && Bval !== nothing
            _sparse_adjoint_mul_and_dot!(dB, Aval, dC, α.val, Bval)
        else
            zero(α.val)
        end
        convert(Rα, _project(Rα, raw_dα))
    else
        if dB !== nothing && Aval !== nothing
            _sparse_adjoint_mul_and_dot!(dB, Aval, dC, α.val, nothing)
        end
        nothing
    end
    if !(β.val isa Bool && β.val)
        dC .*= _project(eltype(dC), conj(β.val))
    end
    return (dα_i, dβ_i)::Tuple{Rα, Rβ}
end

EnzymeRules.reverse(
    config::EnzymeRules.RevConfig,
    ::Const{typeof(LinearAlgebra.mul!)},
    ::Type,
    tape::_SparseMulTape,
    C::Annotation{<:StridedVecOrMat},
    A::Annotation{<:_SparseMatrixCSCOrAdjTrans},
    B::Annotation{<:StridedVecOrMat},
    α::Annotation{<:Number},
    β::Annotation{<:Number},
) = _sparse_mul_reverse(config, tape, C, A, B, α, β)

function _sparse_mul_reverse(config, tape::_SparseMulTape, C, A, B, α, β)
    N = EnzymeRules.width(config)
    if N == 1
        dα, dβ = _sparse_mul_reverse_lane!(
            config, C, A, B, α, β, tape.C, tape.A, tape.B, tape.α, 1
        )
    else
        res = ntuple(Val(N)) do i
            Base.@_inline_meta
            _sparse_mul_reverse_lane!(
                config, C, A, B, α, β, tape.C, tape.A, tape.B, tape.α, i
            )
        end
        dα = α isa Const ? nothing : map(first, res)
        dβ = β isa Const ? nothing : map(last, res)
    end

    return (nothing, nothing, nothing, dα, dβ)
end

# Scalar tangent in batch lane `i`, or `nothing` if inactive. Unlike `_active_shadow`,
# bitstype scalars compare equal by value (`1.0 === 1.0`), so `dx === x.val` only signals
# runtime inactivity for non-bitstype numbers such as `BigFloat` or `Complex{BigFloat}`.
@inline function _scalar_shadow(config, x::Annotation{T}, i) where {T <: Number}
    x isa Const && return nothing
    dx = EnzymeRules.width(config) == 1 ? x.dval : x.dval[i]
    return !isbitstype(T) && EnzymeRules.runtime_activity(config) && dx === x.val ? nothing : dx
end

@inline function _sparse_mul_forward_lane!(
        config,
        C::Annotation,
        A::Annotation,
        B::Annotation,
        α::Annotation,
        β::Annotation,
        i::Int,
    )
    dC = _active_shadow(config, C, i)
    dC === nothing && return nothing
    dA = _active_shadow(config, A, i)
    dB = _active_shadow(config, B, i)
    dα = _scalar_shadow(config, α, i)
    dβ = _scalar_shadow(config, β, i)

    αval = α.val
    βval = β.val
    α_is_false = αval isa Bool && !αval
    have_dA = dA !== nothing && !α_is_false
    have_dB = dB !== nothing && !α_is_false
    have_dα = dα !== nothing

    # Compute dC = β * dC₀ + dβ * C₀ + dα * A * B + α * dA * B + α * A * dB
    # while C.val still holds C₀. Fold the β scaling into the first sparse mul! when possible.
    if have_dB
        LinearAlgebra.mul!(dC, A.val, dB, αval, βval)
    elseif have_dA
        LinearAlgebra.mul!(dC, dA, B.val, αval, βval)
        have_dA = false
    elseif have_dα
        LinearAlgebra.mul!(dC, A.val, B.val, dα, βval)
        have_dα = false
    else
        if axes(dC) != axes(C.val)
            _throw_sparse_mul_shadow_dim_mismatch(dC, C.val)
        end
        if iszero(βval)
            fill!(dC, zero(eltype(dC)))
        elseif !(βval isa Bool)
            dC .*= βval
        end
    end

    if dβ !== nothing
        dC .+= dβ .* C.val
    end
    if have_dA
        LinearAlgebra.mul!(dC, dA, B.val, αval, true)
    end
    if have_dα
        LinearAlgebra.mul!(dC, A.val, B.val, dα, true)
    end
    return nothing
end

EnzymeRules.forward(
    config::EnzymeRules.FwdConfig,
    func::Const{typeof(LinearAlgebra.mul!)},
    ::Type,
    C::Annotation{<:StridedVecOrMat},
    A::Annotation{<:_SparseMatrixCSCOrAdjTrans},
    B::Annotation{<:StridedVecOrMat},
    α::Annotation{<:Number},
    β::Annotation{<:Number},
) = _sparse_mul_forward(config, func, C, A, B, α, β)

function _sparse_mul_forward(config, func, C, A, B, α, β)
    N = EnzymeRules.width(config)
    if !(C isa Const)
        for i in 1:N
            _sparse_mul_forward_lane!(config, C, A, B, α, β, i)
        end
    end
    func.val(C.val, A.val, B.val, α.val, β.val)

    if EnzymeRules.needs_shadow(config)
        dC = _mul_return_shadow(config, C)
        if EnzymeRules.needs_primal(config)
            return N == 1 ? Duplicated(C.val, dC) : BatchDuplicated(C.val, dC)
        else
            return dC
        end
    elseif EnzymeRules.needs_primal(config)
        return C.val
    else
        return nothing
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(det)},
        ::Type{RT},
        A::Annotation{AT},
    ) where {RT, AT <: StridedMatrix}
    cache_A = EnzymeRules.overwritten(config)[2] ? copy(A.val) : A.val
    res = det(A.val)
    retres = EnzymeRules.needs_primal(config) ? res : nothing
    dres = if EnzymeRules.width(config) == 1 && EnzymeRules.needs_shadow(config)
        zero(res)
    elseif EnzymeRules.width(config) > 1 && EnzymeRules.needs_shadow(config)
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            zero(res)
        end
    else
        nothing
    end
    cache = (res, cache_A)
    return EnzymeRules.AugmentedReturn(retres, dres, cache)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(det)},
        dret::Active,
        cache,
        A::Annotation{<:StridedMatrix},
    )
    ret, cache_A = cache
    if !isa(A, Const)
        A.dval .+= inv(cache_A)' * dot(ret, dret.val)
    end
    return (nothing,)
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(det)},
        ::Type{<:Const},
        cache,
        A::Annotation{<:Array},
    )
    return (nothing,)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(det)},
        ::Type{RT},
        A::Annotation{<:StridedMatrix},
    ) where {RT}
    res = det(A.val)
    dres = !isa(A, Const) ? res * sum(diag(A.val \ A.dval)) : zero(res)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(res, dres)
    elseif EnzymeRules.needs_primal(config)
        return res
    elseif EnzymeRules.needs_shadow(config)
        return dres
    else
        return nothing
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(logdet)},
        ::Type{RT},
        A::Annotation{AT},
    ) where {RT, AT <: StridedMatrix}
    cache_A = EnzymeRules.overwritten(config)[2] ? copy(A.val) : A.val
    res = logdet(A.val)
    retres = EnzymeRules.needs_primal(config) ? res : nothing
    dres = if EnzymeRules.width(config) == 1 && EnzymeRules.needs_shadow(config)
        zero(res)
    elseif EnzymeRules.width(config) > 1 && EnzymeRules.needs_shadow(config)
        ntuple(Val(EnzymeRules.width(config))) do i
            Base.@_inline_meta
            zero(res)
        end
    else
        nothing
    end
    return EnzymeRules.AugmentedReturn(retres, dres, cache_A)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(logdet)},
        dret::Active,
        cache_A,
        A::Annotation{<:StridedMatrix},
    )
    !isa(A, Const) && (A.dval .+= dret.val * inv(cache_A)')
    return (nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(logdet)},
        ::Type{<:Const},
        cache,
        A::Annotation{<:StridedMatrix},
    )
    return (nothing,)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(logdet)},
        ::Type{RT},
        A::Annotation{<:StridedMatrix},
    ) where {RT}
    res = logdet(A.val)
    dres = !isa(A, Const) ? sum(diag(A.val \ A.dval)) : zero(res)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(res, dres)
    elseif EnzymeRules.needs_primal(config)
        return res
    elseif EnzymeRules.needs_shadow(config)
        return dres
    else
        return nothing
    end
end

EnzymeRules.has_readonly_rule(::typeof(logdet), ::StridedMatrix) = true
EnzymeRules.has_attribute_preserving_rule(::typeof(logdet), ::StridedMatrix) = true
EnzymeRules.has_readonly_rule(::typeof(det), ::StridedMatrix) = true
EnzymeRules.has_attribute_preserving_rule(::typeof(det), ::StridedMatrix) = true
