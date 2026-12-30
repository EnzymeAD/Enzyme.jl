module EnzymeCUDAExt

using CUDA
using Enzyme
using Enzyme: EnzymeRules

# A CuPtr is a device address. Use the type tree of a Ptr for it. Type analysis then knows
# that integer arithmetic on a CuPtr is pointer arithmetic. On Julia 1.13, LLVM folds
# `CuPtr + n` into an `add i64`. Without this type tree, Enzyme cannot differentiate that add.
function Enzyme.typetree_inner(::Type{CuPtr{T}}, ctx, dl, seen::Enzyme.Compiler.TypeTreeTable) where {T}
    return Enzyme.typetree_inner(Ptr{T}, ctx, dl, seen)
end

# Device pointers and device references refer to mutable device memory. Their activity
# comes from their element type, as for an Array. `CuRefValue` is not public, and it is in
# CUDACore on CUDA 6 and in CUDA on CUDA 5. `parentmodule(CuPtr)` is that module.
const CuRefValue = parentmodule(CuPtr).CuRefValue
Enzyme.Compiler.is_mutable_array(::Type{<:Union{CuPtr, CuArrayPtr, CuRefValue}}) = true

# CUDA driver handles (streams, contexts, events, modules, functions, memory pools)
# are opaque runtime resources and synchronization metadata, never differentiable data.
for T in (
        CUDA.CuStream,
        CUDA.CuContext,
        CUDA.CuPrimaryContext,
        CUDA.CuEvent,
        CUDA.CuModule,
        CUDA.CuFunction,
        CUDA.CuMemoryPool,
    )
    @eval @inline EnzymeRules.inactive_type(::Type{$T}) = true
end

# CUDA stream/context/device getters return opaque driver handles; prevent inlining
# into `@inline CUDA.stream()`'s ScopedValue / task-local storage lookups.
for fn in (
        CUDA.stream,
        CUDA.context,
        CUDA.device,
    )
    @eval EnzymeRules.inactive(::typeof($fn), args...) = nothing
end

# Complex is handled here because the shadow operations are element-wise: zeroing is a
# `memset` sized by `sizeof(T)`, and accumulation is a broadcast, both of which are
# agnostic to the real/complex split.
function _zero!(ptr::Ptr{T}, off::Integer, n::Integer) where {T <: Union{AbstractFloat, Complex{<:AbstractFloat}}}
    Base.Libc.memset(ptr + off * sizeof(T), 0, n * sizeof(T))
    return nothing
end
function _zero!(ptr::CuPtr{T}, off::Integer, n::Integer) where {T <: Union{AbstractFloat, Complex{<:AbstractFloat}}}
    bytes = reinterpret(CuPtr{UInt8}, ptr + off * sizeof(T))
    CUDA.memset(bytes, UInt8(0), n * sizeof(T))
    return nothing
end

const StridedSubArray{
    T, N, I <: Tuple{
        Vararg{
            Union{
                Base.RangeIndex, Base.ReshapedUnitRange,
                Base.AbstractCartesianIndex,
            },
        },
    },
} =
    SubArray{T, N, <:Array, I}
const StridedArray{T, N} = Union{Array{T, N}, StridedSubArray{T, N}}

#= Element-wise `dst .+= src`, moving across host/device as needed.

 The device path could instead call cuBLAS via `axpy!(one(eltype(dst)), src, dst)`,
 but broadcast is faster in the size regime these shadows live in:

eltype    n           broadcast(us)   axpy(us)        speedup(bcast/axpy)
Float32   1           7.896           13.734          0.57
Float32   16          8.115           13.123          0.62
Float32   256         8.668           13.615          0.64
Float32   4096        8.096           13.318          0.61
Float32   65536       8.483           13.476          0.63
Float32   1048576     8.266           13.597          0.61
Float32   16777216    96.727          95.242          1.02
Float64   1           9.326           13.458          0.69
Float64   16          9.092           13.423          0.68
Float64   256         9.014           14.109          0.64
Float64   4096        8.579           13.794          0.62
Float64   65536       8.256           14.423          0.57
Float64   1048576     9.157           13.786          0.66
Float64   16777216    256.104         257.62          0.99
=#
_accumulate!(dst::StridedCuArray, src::StridedCuArray) = (dst .+= src; nothing)
_accumulate!(dst::StridedArray, src::StridedArray) = (dst .+= src; nothing)
_accumulate!(dst::StridedCuArray, src::StridedArray) = _accumulate!(dst, CuArray(src))
_accumulate!(dst::StridedArray, src::StridedCuArray) = _accumulate!(dst, Array(src))

function _accumulate!(
        acc::Union{Ptr, CuPtr}, aoff::Integer,
        val::Union{Ptr, CuPtr}, voff::Integer, n::Integer,
    )
    dst = acc isa CuPtr ? unsafe_wrap(CuArray, acc + aoff, n; own = false) :
        unsafe_wrap(Array, acc + aoff, n; own = false)
    src = val isa CuPtr ? unsafe_wrap(CuArray, val + voff, n; own = false) :
        unsafe_wrap(Array, val + voff, n; own = false)
    _accumulate!(dst, src)
    return nothing
end

function _accumulate_and_zero!(src, soff, dest, doff, n::Integer)
    n == 0 && return nothing
    return nothing
end

@inline function _shadow(x, config, batch)
    return EnzymeRules.width(config) == 1 ? x.dval : x.dval[batch]
end

# This rule should _NOT_ be needed. Without it there appears to be
# a correctness bug, we should find out the actual root cause of the bug
# rather than adding this here.
# function EnzymeRules.augmented_primal(
#         config::EnzymeRules.RevConfig,
#         func::Const{typeof(pointer)},
#         ::Type{RT},
#         array::Annotation{<:StridedCuArray},
#         index::Const;
#         kwargs...,
#     ) where {RT}
#     primal = if EnzymeRules.needs_primal(config)
#         func.val(array.val, index.val; kwargs...)
#     else
#         nothing
#     end
#     shadow = if EnzymeRules.needs_shadow(config) && !(array isa Const)
#         if EnzymeRules.width(config) == 1
#             func.val(array.dval, index.val; kwargs...)
#         else
#             ntuple(Val(EnzymeRules.width(config))) do batch
#                 func.val(array.dval[batch], index.val; kwargs...)
#             end
#         end
#     else
#         nothing
#     end
#     return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
# end
#
# function EnzymeRules.reverse(
#         config::EnzymeRules.RevConfig,
#         func::Const{typeof(pointer)},
#         ::Type{RT},
#         tape,
#         array::Annotation{<:StridedCuArray},
#         index::Const;
#         kwargs...,
#     ) where {RT}
#     return (nothing, nothing)
# end

const PTR_COPY_DIRECTIONS = (
    (Ptr, CuPtr),
    (CuPtr, Ptr),
    (CuPtr, CuPtr),
)

for (DstPtr, SrcPtr) in PTR_COPY_DIRECTIONS
    @eval begin
        function EnzymeRules.inactive_kwarg(
                ::typeof(Base.unsafe_copyto!),
                ::$DstPtr,
                ::$SrcPtr,
                ::Integer;
                kwargs...,
            )
            return nothing
        end

        # the tangent is copied along with the value; a constant source has a zero tangent
        function EnzymeRules.forward(
                config::EnzymeRules.FwdConfig,
                func::Const{typeof(Base.unsafe_copyto!)},
                ::Type{RT},
                dest::Annotation{<:$DstPtr{T}},
                src::Annotation{<:$SrcPtr{T}},
                n::Const;
                kwargs...,
            ) where {RT, T}
            func.val(dest.val, src.val, n.val; kwargs...)
            if !(dest isa Const)
                for batch in 1:EnzymeRules.width(config)
                    ddest = _shadow(dest, config, batch)
                    if !(src isa Const)
                        func.val(ddest, _shadow(src, config, batch), n.val; kwargs...)
                    elseif T <: Union{AbstractFloat, Complex{<:AbstractFloat}}
                        _zero!(ddest, 0, n.val)
                    else
                        func.val(ddest, src.val, n.val; kwargs...)
                    end
                end
            end
            return if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
                if EnzymeRules.width(config) == 1
                    Duplicated(dest.val, dest.dval)
                else
                    BatchDuplicated(dest.val, dest.dval)
                end
            elseif EnzymeRules.needs_shadow(config)
                dest.dval
            elseif EnzymeRules.needs_primal(config)
                dest.val
            else
                nothing
            end
        end

        function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfig,
                func::Const{typeof(Base.unsafe_copyto!)},
                ::Type{RT},
                dest::Annotation{<:$DstPtr},
                src::Annotation{<:$SrcPtr},
                n::Const;
                kwargs...,
            ) where {RT}
            func.val(dest.val, src.val, n.val; kwargs...)
            primal = EnzymeRules.needs_primal(config) ? dest.val : nothing
            shadow = if !(RT <: Const) && EnzymeRules.needs_shadow(config) &&
                    !(dest isa Const)
                dest.dval
            else
                nothing
            end
            return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
        end

        function EnzymeRules.reverse(
                config::EnzymeRules.RevConfig,
                func::Const{typeof(Base.unsafe_copyto!)},
                ::Type{RT},
                tape,
                dest::Annotation{<:$DstPtr{T}},
                src::Annotation{<:$SrcPtr{T}},
                n::Const;
                kwargs...,
            ) where {RT, T <: Union{AbstractFloat, Complex{<:AbstractFloat}}}
            if !(dest isa Const)
                for batch in 1:EnzymeRules.width(config)
                    ddest = _shadow(dest, config, batch)
                    if !(src isa Const)
                        dsrc = _shadow(src, config, batch)
                        _accumulate!(dsrc, 0, ddest, 0, n.val)
                    end
                    _zero!(ddest, 0, n.val)
                end
            end
            return (nothing, nothing, nothing)
        end
    end
end

const ARRAY_COPY_DIRECTIONS = (
    (DenseCuArray, DenseCuArray),
    (DenseCuArray, Array),
    (Array, DenseCuArray),
)

for (DstArr, SrcArr) in ARRAY_COPY_DIRECTIONS
    @eval begin
        function EnzymeRules.forward(
                config::EnzymeRules.FwdConfig,
                func::Const{typeof(Base.unsafe_copyto!)},
                ::Type{RT},
                dest::Annotation{<:$DstArr{T}},
                doffs::Const,
                src::Annotation{<:$SrcArr{T}},
                soffs::Const,
                n::Const,
            ) where {RT, T <: Union{AbstractFloat, Complex{<:AbstractFloat}}}
            func.val(dest.val, doffs.val, src.val, soffs.val, n.val)
            if !(dest isa Const) && n.val > 0
                for batch in 1:EnzymeRules.width(config)
                    ddest = _shadow(dest, config, batch)
                    if EnzymeRules.runtime_activity(config) && ddest === dest.val
                        continue
                    end
                    if !(src isa Const)
                        dsrc = _shadow(src, config, batch)
                        if !(EnzymeRules.runtime_activity(config) && dsrc === src.val)
                            func.val(ddest, doffs.val, dsrc, soffs.val, n.val)
                        else
                            GC.@preserve ddest _zero!(pointer(ddest, doffs.val), 0, n.val)
                        end
                    else
                        GC.@preserve ddest _zero!(pointer(ddest, doffs.val), 0, n.val)
                    end
                end
            end
            return if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
                if EnzymeRules.width(config) == 1
                    Duplicated(dest.val, dest.dval)
                else
                    BatchDuplicated(dest.val, dest.dval)
                end
            elseif EnzymeRules.needs_shadow(config)
                dest.dval
            elseif EnzymeRules.needs_primal(config)
                dest.val
            else
                nothing
            end
        end

        function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfig,
                func::Const{typeof(Base.unsafe_copyto!)},
                ::Type{RT},
                dest::Annotation{<:$DstArr{T}},
                doffs::Const,
                src::Annotation{<:$SrcArr{T}},
                soffs::Const,
                n::Const
            ) where {RT, T <: Union{AbstractFloat, Complex{<:AbstractFloat}}}
            func.val(dest.val, doffs.val, src.val, soffs.val, n.val)
            primal = EnzymeRules.needs_primal(config) ? dest.val : nothing
            shadow = if !(RT <: Const) && EnzymeRules.needs_shadow(config) &&
                    !(dest isa Const)
                dest.dval
            else
                nothing
            end
            return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
        end

        function EnzymeRules.reverse(
                config::EnzymeRules.RevConfig,
                func::Const{typeof(Base.unsafe_copyto!)},
                ::Type{RT},
                tape,
                dest::Annotation{<:$DstArr{T}},
                doffs::Const,
                src::Annotation{<:$SrcArr{T}},
                soffs::Const,
                n::Const
            ) where {RT, T <: Union{AbstractFloat, Complex{<:AbstractFloat}}}
            if !(dest isa Const)
                for batch in 1:EnzymeRules.width(config)
                    ddest = _shadow(dest, config, batch)
                    if !(src isa Const)
                        dsrc = _shadow(src, config, batch)
                        _accumulate!(@view(dsrc[soffs.val:(soffs.val + n.val - 1)]), @view(ddest[doffs.val:(doffs.val + n.val - 1)]))
                    end
                    _zero!(pointer(ddest, doffs.val), 0, n.val)
                end
            end
            return (nothing, nothing, nothing, nothing, nothing)
        end
    end
end

end # module
