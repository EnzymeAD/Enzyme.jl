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
#   - `julia_tape_type` gives the type a thunk hands to Julia: the mirror type if Julia
#     can hold it by value in the layout of `T`, and `EnzymeTapeToLoad` otherwise.
#   - `emit_tape_box!` and `emit_tape_unbox!` move a tape into and out of the object
#     behind an `EnzymeTapeToLoad`, which holds it in the layout of `T`.
#   - `heap_tape_type` gives the type tag of an object that holds tapes in the layout
#     of `T` (`julia_allocator`), so that the GC finds their tracked pointers.

"""
    EnzymeTapeToLoad{T}

The tape of a split reverse-mode derivative that Julia holds behind a GC-tracked
pointer and not by value. `data` is the pointer. The object behind it holds the tape
in the layout of its LLVM type, of which `T` is the mirror type ([`tape_type`](@ref)).
The type tag of that object is [`heap_tape_type`](@ref), which is not always `T`.
Hence the field is an `Any` and Julia code must treat the object as opaque.

Enzyme makes such an object for a recursive function (an anonymous tape). The
augmented forward wrapper makes one for a tape that Julia cannot hold by value in the
layout of its LLVM type (see [`julia_tape_type`](@ref)). The reverse wrapper loads the
tape from the object in both cases ([`emit_tape_unbox!`](@ref)).

This type is immutable and has one pointer: Julia stores it inline as that pointer.
"""
struct EnzymeTapeToLoad{T}
    data::Any
end
Base.eltype(::EnzymeTapeToLoad{T}) where {T} = T
Base.eltype(::Type{EnzymeTapeToLoad{T}}) where {T} = T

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
    julia_tape_type(T::LLVM.LLVMType, anonymous::Bool) -> Type

The Julia type of the tape that the thunks of a split reverse-mode derivative give to
and take from Julia. `T` is the LLVM type of the tape.

If Julia holds the mirror type `tape_type(T)` by value in the layout of `T`, the
result is the mirror type and the tape crosses by value. Otherwise the result is
`EnzymeTapeToLoad{tape_type(T)}`: the tape crosses as a pointer to an object that
holds it in the layout of `T`. `anonymous` says that Enzyme made that object already
(the tape of a recursive function), in which case `T` is the type of the tape in the
object.
"""
function julia_tape_type(@nospecialize(T::LLVM.LLVMType), anonymous::Bool)::Type
    TT = tape_type(T)
    if anonymous || !(Base.allocatedinline(TT) && tape_layout_inline(TT))
        return EnzymeTapeToLoad{TT}
    end
    return TT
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

"""
    emit_tape_box!(B, tape) -> LLVM.Value

Allocate the object of an [`EnzymeTapeToLoad`](@ref) for the tape value `tape`, store
the tape in it and return the GC-tracked pointer to it. The object has the layout of
the LLVM type of `tape` and the type tag of [`heap_tape_type`](@ref): it is the object
that Enzyme allocates for an anonymous tape (`julia_allocator`).

`B` must not emit a call that can allocate between this store and the point where
the caller has rooted the pointer.
"""
function emit_tape_box!(B::LLVM.IRBuilder, @nospecialize(tape::LLVM.Value))::LLVM.Value
    T = tape.value_type
    mod = B.insert_block.parent.parent
    T_size = convert(LLVM.LLVMType, Int)
    size = LLVM.ConstantInt(T_size, LLVM.abi_size(mod.datalayout, T))
    count = LLVM.ConstantInt(T_size, 1)
    mem = julia_allocator(B, T, count, size, #=IsDefault=# UInt8(1), convert(Ptr{LLVM.API.LLVMValueRef}, C_NULL))
    mem = LLVM.Value(mem)
    if !isa(mem, LLVM.Instruction)
        # `julia_allocator` found no type for the object and emitted an error.
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
        return LLVM.UndefValue(T_prjlvalue)
    end
    obj = mem
    while isa(obj, LLVM.BitCastInst) || isa(obj, LLVM.AddrSpaceCastInst)
        obj = obj.operands[1]
    end
    # The object is new, and no call that can allocate lies between its allocation
    # and these stores. Hence each field holds a valid pointer before the GC can run.
    extract_struct_into!(B, struct_ptr!(B, obj, T), tape, "tape_box")
    if any_jltypes(T)
        emit_writebarrier!(B, get_julia_inner_types(B, obj, tape))
    end
    return obj
end

"""
    emit_tape_unbox!(B, box, T) -> LLVM.Value

Load the tape of LLVM type `T` from the object of an [`EnzymeTapeToLoad`](@ref).
`box` is the GC-tracked pointer to the object, or an `EnzymeTapeToLoad` value in the
Julia calling convention, which holds that pointer. The inverse of
[`emit_tape_box!`](@ref).
"""
function emit_tape_unbox!(B::LLVM.IRBuilder, @nospecialize(box::LLVM.Value), @nospecialize(T::LLVM.LLVMType))::LLVM.Value
    while !isa(box.value_type, LLVM.PointerType)
        box = extract_value!(B, box, 0)
    end
    mod = B.insert_block.parent.parent
    if LLVM.abi_size(mod.datalayout, T) == 0
        # Enzyme allocates no object for an empty tape: the pointer is null.
        return LLVM.UndefValue(T)
    end
    tape = load!(B, T, struct_ptr!(B, box, T), "tape_unbox")
    # A derivative of this code must keep the tape, as the reverse pass reads it.
    API.SetMustCache!(tape)
    return tape
end
