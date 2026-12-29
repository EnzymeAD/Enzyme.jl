module EnzymeGPUArraysExt

using GPUArrays
using Enzyme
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

#=
Ownership and reference-counting rules for `GPUArrays.DataRef` and
`AbstractGPUArray` allocations.

`GPUArrays` tracks shared device buffers with `RefCounted{D}`, whose
`count::Threads.Atomic{Int}` is inactive (`guaranteed_const`), and per-array
`DataRef{D}(rc, freed, cached)` handles released by `unsafe_free!` (both from
GC finalizers and synchronously for temporary buffers). Differentiating through
those internals fails in three ways:

1. `DataRef(finalizer, ref)` shares the inactive `Threads.Atomic{Int}(1)`
   across primal and shadow `RefCounted`s (double-free on GC), and backends
   without an `(::UndefInitializer, ...)` rule (e.g. `JLArray`, `oneArray`) can
   even share the backing buffer when it is `Vector{UInt8}`.
2. `copy(::DataRef)` (used by `view`, `reshape`, `reinterpret`) only increments
   the primal refcount, while shadow arrays still get finalizers. Intercepting
   `copy(::DataRef)` rather than `GPUArrays.retain` lets us match `retain`
   1-to-1 with every `DataRef` actually constructed (`needs_primal` /
   `needs_shadow` / `width`), covering `Duplicated`, `BatchDuplicated`,
   runtime-aliased `Duplicated(c, c)`, and statically `Const(c)` under
   `set_runtime_activity`.
3. `unsafe_free!` mirrors `freed = true` to the shadow `DataRef` without
   releasing its `RefCounted` (permanent leak in forward mode) and frees
   buffers before the reverse pass runs (use-after-free in reverse mode).
=#

@inline function _fwd_return(config, primal, shadow)
    return if needs_primal(config) && needs_shadow(config)
        width(config) == 1 ? Duplicated(primal, shadow) : BatchDuplicated(primal, shadow)
    elseif needs_shadow(config)
        shadow
    elseif needs_primal(config)
        primal
    else
        nothing
    end
end

@inline function _check_const_dataref(config, ref::Const, op::String)
    if needs_shadow(config) && !EnzymeRules.runtime_activity(config)
        throw(
            Enzyme.Compiler.EnzymeRuntimeActivityError{String, Nothing, Nothing}(
                "Cannot create an active shadow from a constant GPU array in `$op` without runtime activity.",
                nothing,
                nothing,
            ),
        )
    end
    return nothing
end
@inline _check_const_dataref(config, ::Annotation, ::String) = nothing

## `Base.copy(::DataRef)`

@inline _copy_dataref_lane(ref::Const, ::Val{N}, ::Int) where {N} = copy(ref.val)
@inline _copy_dataref_lane(ref::Annotation, ::Val{N}, i::Int) where {N} =
    copy(_bget(ref.dval, Val(N), i))

@inline function _copy_dataref_shadows(config, ref)
    needs_shadow(config) || return nothing
    N = width(config)
    N == 1 && return _copy_dataref_lane(ref, Val(1), 1)
    return ntuple(Val(N)) do i
        Base.@_inline_meta
        _copy_dataref_lane(ref, Val(N), i)
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(Base.copy)},
        ::Type{RT},
        ref::Annotation{<:GPUArrays.DataRef},
    ) where {RT}
    _check_const_dataref(config, ref, "copy(::GPUArrays.DataRef)")
    primal = needs_primal(config) ? copy(ref.val) : nothing
    shadow = _copy_dataref_shadows(config, ref)
    return _fwd_return(config, primal, shadow)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.copy)},
        ::Type{RT},
        ref::Annotation{<:GPUArrays.DataRef},
    ) where {RT}
    _check_const_dataref(config, ref, "copy(::GPUArrays.DataRef)")
    primal = needs_primal(config) ? copy(ref.val) : nothing
    shadow = _copy_dataref_shadows(config, ref)
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(Base.copy)},
        ::Type{RT},
        tape,
        ref::Annotation{<:GPUArrays.DataRef},
    ) where {RT}
    return (nothing,)
end

## `GPUArrays.DataRef(finalizer, ref)`

@inline function _dataref_shadow(config, fin, primal, ref::Const)
    N = width(config)
    if N == 1
        return needs_primal(config) ? copy(primal) : GPUArrays.DataRef(fin, ref.val)
    end
    base = needs_primal(config) ? primal : GPUArrays.DataRef(fin, ref.val)
    return ntuple(Val(N)) do i
        Base.@_inline_meta
        (!needs_primal(config) && i == 1) ? base : copy(base)
    end
end

@inline function _dataref_shadow(config, fin, primal, ref::Annotation{D}) where {D}
    N = width(config)
    need_p = needs_primal(config) && !(ref isa DuplicatedNoNeed || ref isa BatchDuplicatedNoNeed)
    if N == 1
        return (need_p && ref.dval === ref.val) ? copy(primal) : GPUArrays.DataRef(fin, ref.dval)
    end
    dvals = ref.dval
    DR = isconcretetype(D) ? GPUArrays.DataRef{D} : GPUArrays.DataRef
    out = Vector{DR}(undef, N)
    @inbounds for i in 1:N
        dref = dvals[i]
        if need_p && dref === ref.val
            out[i] = copy(primal)
        else
            found = 0
            for j in 1:(i - 1)
                if dvals[j] === dref
                    found = j
                    break
                end
            end
            out[i] = found > 0 ? copy(out[found]) : GPUArrays.DataRef(fin, dref)
        end
    end
    return ntuple(Val(N)) do i
        Base.@_inline_meta
        @inbounds out[i]
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{Type{GPUArrays.DataRef}},
        ::Type{RT},
        fin::Annotation,
        ref::Annotation,
    ) where {RT}
    _check_const_dataref(config, ref, "GPUArrays.DataRef")
    primal = needs_primal(config) ? GPUArrays.DataRef(fin.val, ref.val) : nothing
    shadow = needs_shadow(config) ? _dataref_shadow(config, fin.val, primal, ref) : nothing
    return _fwd_return(config, primal, shadow)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{Type{GPUArrays.DataRef}},
        ::Type{RT},
        fin::Annotation,
        ref::Annotation,
    ) where {RT}
    _check_const_dataref(config, ref, "GPUArrays.DataRef")
    primal = needs_primal(config) ? GPUArrays.DataRef(fin.val, ref.val) : nothing
    shadow = needs_shadow(config) ? _dataref_shadow(config, fin.val, primal, ref) : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{Type{GPUArrays.DataRef}},
        ::Type{RT},
        tape,
        fin::Annotation,
        ref::Annotation,
    ) where {RT}
    dfin = if fin isa Active
        N = width(config)
        N == 1 ? Enzyme.make_zero(fin.val) : ntuple(_ -> Enzyme.make_zero(fin.val), Val(N))
    else
        nothing
    end
    return (dfin, nothing)
end

## `GPUArrays.unsafe_free!`

const _Freeable = @static if isdefined(GPUArrays, :AbstractGPUSparseArray)
    Union{GPUArrays.DataRef, AbstractGPUArray, GPUArrays.AbstractGPUSparseArray}
else
    Union{GPUArrays.DataRef, AbstractGPUArray}
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        func::Const{typeof(GPUArrays.unsafe_free!)},
        ::Type{<:Const},
        x::Annotation{<:_Freeable},
    )
    if !(x isa DuplicatedNoNeed || x isa BatchDuplicatedNoNeed)
        func.val(x.val)
    end
    if x isa Duplicated || x isa DuplicatedNoNeed
        func.val(x.dval)
    elseif x isa BatchDuplicated || x isa BatchDuplicatedNoNeed
        foreach(func.val, x.dval)
    end
    return nothing
end

# In reverse mode, do not early-free primal or shadow buffers during the forward
# pass: the reverse pass may read a taped primal or accumulate into the shadow.
# GC finalizers will release both once forward and reverse finish.
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(GPUArrays.unsafe_free!)},
        ::Type{<:Const},
        x::Annotation{<:_Freeable},
    )
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(GPUArrays.unsafe_free!)},
        ::Type{<:Const},
        tape,
        x::Annotation{<:_Freeable},
    )
    return (nothing,)
end

## `AbstractGPUArray(::UndefInitializer, ...)`

# Bytewise zeroing matches CPU shadow allocations and works for arbitrary
# `isbits` element types (including structs mixing floats with integers).
@inline function _zeroed_gpu_shadow(ctor, uval, primargs)
    shadow = ctor(uval, primargs...)
    T = eltype(shadow)
    if isbitstype(T) && sizeof(T) > 0 && !isempty(shadow)
        v = vec(shadow)
        bytes = reinterpret(UInt8, v)
        fill!(bytes, 0x00)
        bytes isa AbstractGPUArray && bytes !== v && bytes !== shadow && GPUArrays.unsafe_free!(bytes)
        v isa AbstractGPUArray && v !== shadow && GPUArrays.unsafe_free!(v)
    end
    return shadow
end

@inline function _zeroed_gpu_shadows(config, ofn, uval, primargs)
    needs_shadow(config) || return nothing
    N = width(config)
    N == 1 && return _zeroed_gpu_shadow(ofn.val, uval.val, primargs)
    return ntuple(Val(N)) do _
        Base.@_inline_meta
        _zeroed_gpu_shadow(ofn.val, uval.val, primargs)
    end
end

# Keep `config` untyped and `args...` varargs to avoid method ambiguities with
# backend-specific rules (e.g. `CUDACore`, `AMDGPU`, `Metal`).
function EnzymeRules.forward(
        config,
        ofn::Const{<:Type{AT}},
        ::Type{RT},
        uval::Annotation{UndefInitializer},
        args...,
    ) where {AT <: AbstractGPUArray, RT}
    primargs = map(arg -> arg.val, args)
    primal = needs_primal(config) ? ofn.val(uval.val, primargs...) : nothing
    shadow = _zeroed_gpu_shadows(config, ofn, uval, primargs)
    return _fwd_return(config, primal, shadow)
end

function EnzymeRules.augmented_primal(
        config,
        ofn::Const{<:Type{AT}},
        ::Type{RT},
        uval::Annotation{UndefInitializer},
        args...,
    ) where {AT <: AbstractGPUArray, RT}
    primargs = map(arg -> arg.val, args)
    primal = needs_primal(config) ? ofn.val(uval.val, primargs...) : nothing
    shadow = _zeroed_gpu_shadows(config, ofn, uval, primargs)
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config,
        ofn::Const{<:Type{AT}},
        ::Type{RT},
        tape,
        uval::Annotation{UndefInitializer},
        args::Vararg{Annotation, N},
    ) where {AT <: AbstractGPUArray, RT, N}
    return ntuple(_ -> nothing, Val(N + 1))
end

function EnzymeRules.noalias(
        ::Type{AT}, ::UndefInitializer, args...
    ) where {AT <: AbstractGPUArray}
    return nothing
end

end # module
