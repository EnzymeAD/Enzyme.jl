# Recursively return x + f(y), where y is active, otherwise x

@generated function recursive_add(
        x::T,
        y::T,
        f::F = identity,
        forcelhs::F2 = guaranteed_const,
    ) where {T, F, F2}
    # primitive types and singletons have nothing to add; `new(T)` would be uninitialized
    if fieldcount(T) == 0
        return :(return x)
    end
    fields = Any[
        :(recursive_add(getfield(x, $i), getfield(y, $i), f, forcelhs)::$(fieldtype(T, i)))
            for i in 1:fieldcount(T)
    ]
    return quote
        Base.@_inline_meta
        forcelhs(T) && return x
        return $(Expr(:new, T, fields...))
    end
end

@inline function recursive_add(
        x::T,
        y::T,
        f::F = identity,
        forcelhs::F2 = guaranteed_const,
    ) where {T <: AbstractFloat, F, F2}
    if forcelhs(T)
        return x
    end
    return x + f(y)
end

@inline function recursive_add(
        x::T,
        y::T,
        f::F = identity,
        forcelhs::F2 = guaranteed_const,
    ) where {T <: Complex, F, F2}
    if forcelhs(T)
        return x
    end
    return x + f(y)
end

@inline mutable_register(::Type{T}) where {T <: Integer} = true
@inline mutable_register(::Type{T}) where {T <: Enum} = true
@inline mutable_register(::Type{T}) where {T <: AbstractFloat} = false
@inline mutable_register(::Type{Complex{T}}) where {T <: AbstractFloat} = false
@inline mutable_register(::Type{T}) where {T <: Tuple} = false
@inline mutable_register(::Type{T}) where {T <: NamedTuple} = false
@inline mutable_register(::Type{Core.Box}) = true
@inline mutable_register(::Type{T}) where {T <: Array} = true
@inline mutable_register(::Type{T}) where {T} = ismutabletype(T)

@llvmgenerated builder function atomicrmw_add!(ptr::Ptr{T}, val::T)::Nothing where {T <: Union{Float16, Float32, Float64}}
    if !(ptr.value_type isa LLVM.PointerType)
        # before Julia 1.12, `llvmcall` passes pointers as integers
        ptr = inttoptr!(builder, ptr, LLVM.PointerType(val.value_type))
    end
    atomic_rmw!(builder, LLVM.AtomicRMWBinOp.FAdd, ptr, val, LLVM.AtomicOrdering.Monotonic, false)
    return nothing
end

"""
    atomic_accumulate_supported(T)

Whether `atomic_accumulate!` can add a `T` in place: `T` is stored inline (`isbitstype`),
and every floating-point field is `Float16`, `Float32`, or `Float64`.
"""
Base.@assume_effects :foldable function atomic_accumulate_supported(@nospecialize(T::Type))::Bool
    (T === Float64 || T === Float32 || T === Float16) && return true
    T <: AbstractFloat && return false
    isbitstype(T) || return false
    for i in 1:fieldcount(T)
        atomic_accumulate_supported(fieldtype(T, i)) || return false
    end
    return true
end


@generated function atomic_accumulate!(
        x::Ptr{T},
        y::Ptr{T},
        f::F = identity,
        ::Val{zero_y} = Val(false),
    ) where {T, F, zero_y}
    if !Base.isabstracttype(T) && Base.isconcretetype(T)
        if T === Float64 || T === Float32 || T === Float16
            zero_expr = zero_y ? :(unsafe_store!(Ptr{$T}(y), $(zero(T)))) : nothing
            return quote
                Base.@_inline_meta
                atomicrmw_add!(Ptr{$T}(x), $T(f(unsafe_load(y))))
                $zero_expr
                return nothing
            end
        elseif T <: AbstractFloat
            return quote
                if guaranteed_const($T)
                    return nothing
                else
                    error("Atomic accumulation not supported for type $T")
                end
            end
        else
            nf = fieldcount(T)
            nf == 0 && return :(return nothing)
            desc = Base.DataTypeFieldDesc(T)
            exprs = []
            for i in 1:nf
                ST = fieldtype(T, i)
                if !desc[i].isptr
                    push!(
                        exprs, quote
                            px = Ptr{$ST}(x + $(fieldoffset(T, i)))
                            py = Ptr{$ST}(y + $(fieldoffset(T, i)))
                            atomic_accumulate!(px, py, f, Val($zero_y))
                        end
                    )
                else
                    push!(
                        exprs, quote
                            if guaranteed_const($ST)
                                # Do nothing
                            else
                                error("Atomic accumulation not supported for boxed type $T")
                            end
                        end
                    )
                end
            end
            return quote
                Base.@_inline_meta
                if guaranteed_const($T)
                    return nothing
                end
                $(exprs...)
                return nothing
            end
        end
    else
        return quote
            if guaranteed_const($T)
                return nothing
            else
                error("Atomic accumulation not supported for type $T")
            end
        end
    end
end

# Recursively In-place accumulate(aka +=). E.g. generalization of x .+= f(y)
@inline function recursive_accumulate(x::Array{T}, y::Array{T}, ::Val{atomic} = Val(false), f::F = identity) where {T, atomic, F}
    return if !mutable_register(T)
        GC.@preserve x y begin
            for I in eachindex(x)
                if atomic
                    atomic_accumulate!(pointer(x, I), pointer(y, I), f)
                else
                    @inbounds x[I] = recursive_add(x[I], (@inbounds y[I]), f, mutable_register)
                end
            end
        end
    end
end

@inline function recursive_accumulate(x::Core.Box, y::Core.Box, ::Val{atomic} = Val(false), f::F = identity) where {atomic, F}
    return recursive_accumulate(x.contents, y.contents, Val(atomic), f)
end

@generated function recursive_accumulate(x::T, y::T, ::Val{atomic} = Val(false), f::F = identity) where {T, atomic, F}
    @assert !Base.isabstracttype(T)
    @assert Base.isconcretetype(T)
    if !ismutabletype(T)
        return :(nothing)
    end
    if atomic
        return quote
            GC.@preserve x y begin
                px = Ptr{T}(pointer_from_objref(x))
                py = Ptr{T}(pointer_from_objref(y))
                atomic_accumulate!(px, py, f)
            end
            return nothing
        end
    else
        nf = fieldcount(T)
        exprs = []
        for i in 1:nf
            ST = fieldtype(T, i)
            if !mutable_register(ST)
                push!(
                    exprs, quote
                        if isdefined(x, $i)
                            xi = getfield(x, $i)
                            yi = getfield(y, $i)
                            nexti = recursive_add(xi, yi, f, mutable_register)
                            setfield!(x, $i, nexti)
                        end
                    end
                )
            else
                push!(
                    exprs, quote
                        if isdefined(x, $i) && isdefined(y, $i)
                            xi = getfield(x, $i)
                            yi = getfield(y, $i)
                            recursive_accumulate(xi, yi, Val(false), f)
                        end
                    end
                )
            end
        end
        return quote
            $(exprs...)
            return nothing
        end
    end
end

@generated function recursive_accumulate(x::Base.RefValue{T}, y::Base.RefValue{T}, ::Val{atomic} = Val(false), f::F = identity) where {T, atomic, F}
    if ismutabletype(T)
        return quote
            recursive_accumulate(x[], y[], Val($atomic), f)
            return nothing
        end
    else
        return quote
            if $atomic
                GC.@preserve x y begin
                    px = Ptr{T}(pointer_from_objref(x))
                    py = Ptr{T}(pointer_from_objref(y))
                    atomic_accumulate!(px, py, f)
                end
            else
                x[] = recursive_add(x[], y[], f, mutable_register)
            end
            return nothing
        end
    end
end
