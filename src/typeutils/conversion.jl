# return result and if contains any
function to_tape_type(@nospecialize(Type::LLVM.LLVMType))::Tuple{DataType, Bool}
    if Type isa LLVM.StructType
        tys = DataType[]
        containsAny = false
        syms = Symbol[]
        for (i, e) in enumerate(Type.elements)
            T, sub = to_tape_type(e)
            containsAny |= sub
            push!(tys, T)
            push!(syms, Symbol(i))
        end
        Tup = Tuple{tys...}
        if containsAny
            res = (syms...,)
            return NamedTuple{res, Tup}, false
        else
            return Tup, false
        end
    end
    if Type isa LLVM.PointerType
        addrspace = Type.addrspace
        if 10 <= addrspace <= 12
            return Any, true
        elseif LLVM.isopaque(Type)
            return Core.LLVMPtr{Cvoid, Int(addrspace)}, false
        else
            e = Type.element_type
            if e isa LLVM.FunctionType
                return Core.LLVMPtr{Cvoid, Int(addrspace)}, false
            else
                return Core.LLVMPtr{to_tape_type(e)[1], Int(addrspace)}, false
            end
        end
    end
    if Type isa LLVM.ArrayType
        T, sub = to_tape_type(Type.element_type)
        len = Type.length
        Tup = NTuple{len, T}
        if sub
            return NamedTuple{ntuple(Core.Symbol, Val(len)), Tup}, false
        else
            return Tup, false
        end
    end
    if Type isa LLVM.VectorType
        T, sub = to_tape_type(Type.element_type)
        len = Type.length
        Tup = NTuple{len, Core.VecElement{T}}
        if sub
            return NamedTuple{ntuple(Core.Symbol, Val(len)), Tup}, false
        else
            return Tup, false
        end
    end
    if Type isa LLVM.IntegerType
        N = Type.width
        if N == 1
            return Bool, false
        elseif N == 8
            return UInt8, false
        elseif N == 16
            return UInt16, false
        elseif N == 32
            return UInt32, false
        elseif N == 64
            return UInt64, false
        elseif N == 128
            return UInt128, false
        elseif N == 256
            return UInt256, false
        elseif N == 512
            return UInt512, false
        elseif N == 1024
            return UInt1024, false
        elseif N == 2048
            return UInt2048, false
        else
            error("Can't construct tape type for integer of width $N")
        end
    end
    if Type isa LLVM.HalfType
        return Float16, false
    end
    @static if isdefined(Core, :BFloat16)
        if Type isa LLVM.BFloatType
            return Core.BFloat16, false
        end
    end
    if Type isa LLVM.FloatType
        return Float32, false
    end
    if Type isa LLVM.DoubleType
        return Float64, false
    end
    if Type isa LLVM.FP128Type
        return Float128, false
    end
    error("Can't construct tape type for $(string(Type))")
end

function tape_type(@nospecialize(LLVMType::LLVM.LLVMType))
    TT, isAny = to_tape_type(LLVMType)
    if isAny
        return AnonymousStruct(Tuple{Any})
    end
    return TT
end

from_tape_type(::Type{T}) where {T <: AbstractFloat} = convert(LLVMType, T)
from_tape_type(::Type{T}) where {T <: Integer} = convert(LLVMType, T)
from_tape_type(::Type{NTuple{Size, T}}) where {Size, T} =
    LLVM.ArrayType(from_tape_type(T), Size)
from_tape_type(::Type{Core.VecElement{T}}) where {T} = from_tape_type(T)
from_tape_type(::Type{NTuple{Size, Core.VecElement{T}}}) where {Size, T} =
    LLVM.VectorType(from_tape_type(T), Size)
from_tape_type(::Type{Core.LLVMPtr{T, Addr}}) where {T, Addr} =
    LLVM.PointerType(from_tape_type(UInt8), Addr)
# from_tape_type(::Type{Core.LLVMPtr{T, Addr}}, ctx) where {T, Addr} = LLVM.PointerType(from_tape_type(T, ctx), Addr)
from_tape_type(::Type{Any}) = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
function from_tape_type(::Type{NamedTuple{A, B}}) where {A, B}
    return from_tape_type(B)
end
function from_tape_type(::Type{B}) where {B <: Tuple}
    ar = LLVM.LLVMType[from_tape_type(b) for b in B.parameters]
    if length(B.parameters) >= 1 && all(ar[1] == b for b in ar)
        return LLVM.ArrayType(ar[1], length(B.parameters))
    else
        return LLVM.StructType(LLVM.LLVMType[from_tape_type(b) for b in B.parameters])
    end
end

# How a tape crosses between Enzyme and Julia
#
# Enzyme describes a tape by an LLVM type `T` and reads and writes it in the layout
# of `T`. Julia sees it as a value of the mirror type `tape_type(T)`. The two layouts
# agree only while Julia stores every member of the mirror type inline. Julia does not
# store an immutable inline if it holds a GC-tracked pointer and its layout needs
# 32-bit field descriptors (a field of 32768 bytes or more, or a last field at offset
# 65536 or more; `jl_datatype_isinlinealloc` in julia/src/datatype.c). Such a member
# is one pointer to a box in Julia's layout, at any depth.
#
# The functions below are the one place that knows this:
#   - `tape_layout_inline` asks Julia whether the mirror type has the layout of `T`.
#   - `heap_tape_type` gives the type tag of an object that holds tapes in the layout
#     of `T` (`julia_allocator`), so that the GC finds their tracked pointers.

"""
    tape_layout_inline(TT) -> Bool

Say if Julia gives an object of the tape type `TT = tape_type(T)` the layout of the
LLVM type `T`. This is the case if Julia stores each member of `TT` inline, at each
depth. The answer comes from Julia (`Base.allocatedinline`) and not from a size limit.

`TT` itself can be a type that Julia does not store inline in other objects. An
object of type `TT` then still holds its members inline.
"""
function tape_layout_inline(@nospecialize(TT::Type))::Bool
    # A GC-tracked pointer in both layouts.
    TT === Any && return true
    (TT isa DataType && isconcretetype(TT)) || return false
    # Julia stores a type without GC-tracked pointers inline at each depth.
    Base.datatype_pointerfree(TT) && return true
    prev = nothing
    for i in 1:fieldcount(TT)
        FT = fieldtype(TT, i)
        # The members of an array have one type. Check it once.
        (FT === Any || FT === prev) && continue
        Base.allocatedinline(FT) || return false
        tape_layout_inline(FT) || return false
        prev = FT
    end
    return true
end

"""
    TapeRoot

One GC-tracked pointer of a [`tape_shape_fields`](@ref) type.
"""
struct TapeRoot
    ref::Any
end

# Append to `offs` the byte offset of each GC-tracked pointer of `T` (the pointers
# that `to_tape_type` maps to `Any`), in layout order.
function tape_root_offsets!(offs::Vector{Int}, dl::LLVM.DataLayout, @nospecialize(T::LLVM.LLVMType), base::Int = 0)
    if isa(T, LLVM.PointerType)
        if any_jltypes(T)
            push!(offs, base)
        end
    elseif isa(T, LLVM.StructType)
        for (i, ElT) in enumerate(T.elements)
            any_jltypes(ElT) || continue
            tape_root_offsets!(offs, dl, ElT, base + LLVM.offsetof(dl, T, i))
        end
    elseif isa(T, LLVM.ArrayType) || isa(T, LLVM.VectorType)
        ElT = T.element_type
        if any_jltypes(ElT)
            esz = LLVM.abi_size(dl, ElT)
            for i in 0:(Int(T.length) - 1)
                tape_root_offsets!(offs, dl, ElT, base + i * esz)
            end
        end
    end
    return offs
end

# The size in words up to which `tape_shape_fields` puts fields in one group. This
# number only bounds the number of fields of the result. It does not decide if Julia
# stores a group inline: `push_shape_group!` asks Julia.
const TAPE_SHAPE_GROUP_WORDS = 2048

# Move the fields of `group` to `fields`, as one field if Julia stores a tuple of them
# inline, which keeps their offsets.
function push_shape_group!(fields::Vector{Any}, group::Vector{Any})
    if length(group) > 1
        G = Tuple{group...}
        if Base.allocatedinline(G)
            empty!(group)
            push!(group, G)
        end
    end
    append!(fields, group)
    empty!(group)
    return fields
end

"""
    tape_shape_fields(dl, T) -> Union{Nothing, Vector{Any}}

The field types of a tuple type that has the size of the LLVM type `T` and a
GC-tracked pointer ([`TapeRoot`](@ref)) at the offset of each GC-tracked pointer of
`T`. Words of the `UInt` type fill the space between the pointers. The tuple type
keeps nothing else of the structure of `T`. Thus Julia has no member to store out of
line, and an object of the tuple type has the layout of `T` for the GC, whatever the
size of `T`.

Pointers and small fillers that are near to each other go in a group: a tuple that
Julia stores inline. The groups keep the number of fields small for a type with many
pointers, which matters when [`repeated_tuple_type`](@ref) repeats the fields.

Return `nothing` if the pointers of `T` are not at offsets that words can fill.
"""
function tape_shape_fields(dl::LLVM.DataLayout, @nospecialize(T::LLVM.LLVMType))::Union{Nothing, Vector{Any}}
    word = sizeof(Ptr{Cvoid})
    size = Int(LLVM.abi_size(dl, T))
    offs = tape_root_offsets!(Int[], dl, T)
    # The end of the type closes the last filler.
    push!(offs, size)
    fields = Any[]
    group = Any[]
    group_words = 0
    cur = 0
    for (i, off) in enumerate(offs)
        (off >= cur && (off - cur) % word == 0) || return nothing
        gap = (off - cur) ÷ word
        if gap >= TAPE_SHAPE_GROUP_WORDS
            # Julia stores a type without pointers inline, whatever its size.
            push_shape_group!(fields, group)
            group_words = 0
            push!(fields, NTuple{gap, UInt})
        elseif gap > 0
            if group_words + gap > TAPE_SHAPE_GROUP_WORDS
                push_shape_group!(fields, group)
                group_words = 0
            end
            push!(group, NTuple{gap, UInt})
            group_words += gap
        end
        i == length(offs) && break
        if group_words + 1 > TAPE_SHAPE_GROUP_WORDS
            push_shape_group!(fields, group)
            group_words = 0
        end
        push!(group, TapeRoot)
        group_words += 1
        cur = off + word
    end
    push_shape_group!(fields, group)
    return fields
end

"""
    repeated_tuple_type(T, n) -> Type

The tuple type whose field types are the field types of the tuple type `T`, `n` times
in sequence. An object of this type has the layout of `n` objects of type `T` in
sequence, also if Julia does not store `T` inline (unlike `NTuple{n, T}`).

Compiled code calls this function for a heap tape whose number of elements is known
only at run time (see [`heap_tape_type`](@ref)).
"""
function repeated_tuple_type(@nospecialize(T::Type), n::Integer)::Type
    return Tuple{repeat(Any[T.parameters...], Int(n))...}
end

"""
    heap_tape_type(dl, T, n) -> Union{Nothing, Tuple{Type, Bool}}

The type tag for an object that holds `n` tapes of the LLVM type `T` in sequence, in
the layout of `T`. `n` is `nothing` if the number of tapes is known only at run time.

The result is `(ET, repeat)`. `ET` describes one tape. If `repeat` is false, the tag
is `ET` for one tape and `NTuple{n, ET}` otherwise. This is the case if Julia gives
the mirror type `tape_type(T)` the layout of `T` ([`tape_layout_inline`](@ref)), and,
for more than one tape, stores it inline. If `repeat` is true, `ET` is a tuple type
made of [`tape_shape_fields`](@ref) and the tag is `repeated_tuple_type(ET, n)`.

Return `nothing` if no Julia type describes the layout of `T`.
"""
function heap_tape_type(dl::LLVM.DataLayout, @nospecialize(T::LLVM.LLVMType), n::Union{Nothing, Int})::Union{Nothing, Tuple{Type, Bool}}
    size = LLVM.abi_size(dl, T)
    TT = tape_type(T)::DataType
    if tape_layout_inline(TT) && sizeof(TT) == size && (n == 1 || Base.allocatedinline(TT))
        return (TT, false)
    end
    fields = tape_shape_fields(dl, T)
    fields === nothing && return nothing
    ET = Tuple{fields...}
    sizeof(ET) == size || return nothing
    return (ET, true)
end
