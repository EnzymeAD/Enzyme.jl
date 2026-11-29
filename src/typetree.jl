# TODO:
# - type tags?
# - recursive types

import LLVM: refcheck
import GPUCompiler
LLVM.@checked struct TypeTree
    ref::API.CTypeTreeRef
end
Base.unsafe_convert(::Type{API.CTypeTreeRef}, tt::TypeTree) = tt.ref
LLVM.dispose(tt::TypeTree) = API.EnzymeFreeTypeTree(tt)

TypeTree() = TypeTree(API.EnzymeNewTypeTree())
TypeTree(CT, ctx) = TypeTree(API.EnzymeNewTypeTreeCT(CT, ctx))
function TypeTree(CT, idx, ctx)
    tt = TypeTree(CT, ctx)
    only!(tt, idx)
    return tt
end
Base.copy(tt::TypeTree) = TypeTree(API.EnzymeNewTypeTreeTR(tt))
Base.copy!(dst::TypeTree, src::TypeTree) = API.EnzymeSetTypeTree(dst, src)

function Base.string(tt::TypeTree)
    raw = API.EnzymeTypeTreeToString(tt)
    str = Base.unsafe_string(raw)
    API.EnzymeStringFree(raw)
    return str
end

# function Base.show(io::IO, ::MIME"text/plain", tt::TypeTree)
#     print(io, "TypeTree: ")
#     for data in tt.data
#         println(io)
#         print(io, "- ")
#         show(io, data)
#     end
# end

function only!(tt::TypeTree, offset::Integer)
    return API.EnzymeTypeTreeOnlyEq(tt, offset)
end

function data0!(tt::TypeTree)
    return API.EnzymeTypeTreeData0Eq(tt)
end

function canonicalize!(tt::TypeTree, size, dl)
    return API.EnzymeTypeTreeCanonicalizeInPlace(tt, size, dl)
end
function shift!(tt::TypeTree, dl, offset, maxSize, addOffset)
    return API.EnzymeTypeTreeShiftIndiciesEq(tt, dl, offset, maxSize, addOffset)
end

function merge!(dst::TypeTree, src::TypeTree; consume = true)
    API.EnzymeMergeTypeTree(dst, src)
    if consume
        LLVM.dispose(src)
    end
    return nothing
end

@inline function typetree_primitive(t)
    return nothing
end
@inline function typetree_primitive(::Type{T}) where {T <: Integer}
    return API.DT_Integer
end
@inline function typetree_primitive(::Type{T}) where {T <: Enum}
    return API.DT_Integer
end
@inline function typetree_primitive(::Type{Char})
    return API.DT_Integer
end
@inline function typetree_primitive(::Type{Float16})
    return API.DT_Half
end
@inline function typetree_primitive(::Type{Float32})
    return API.DT_Float
end
@inline function typetree_primitive(::Type{Float64})
    return API.DT_Double
end
@static if VERSION >= v"1.11-"
    @inline function typetree_primitive(::Type{Core.BFloat16})
        return API.DT_BFloat16
    end
end


@static if VERSION >= v"1.11-"
    const TypeTreePrimitives = (Char, Float16, Float32, Float64, Core.BFloat16)
else
    const TypeTreePrimitives = (Char, Float16, Float32, Float64)
end

const TypeTreeEmptyPointers = (BigFloat, Any, Symbol, Union{})

function get_offsets(@nospecialize(T::Type))
    for sT in (Integer, Enum, TypeTreePrimitives...)
        if T <: sT
            return ((typetree_primitive(T), 0),)
        end
    end
    for sT in (DataType, AbstractString)
        if T <: sT
            return ((API.DT_Pointer, 0),)
        end
    end
    for sT in TypeTreeEmptyPointers
        if T == sT
            return ((API.DT_Pointer, 0),)
        end
    end
    @static if VERSION < v"1.11-"
        TypeTreePtrs = (Core.SimpleVector, Ptr, Core.LLVMPtr, Array)
    else
        TypeTreePtrs = (Core.SimpleVector, Ptr, Core.LLVMPtr, Array, GenericMemory)
    end
    for sT in TypeTreePtrs
        if T <: sT
            return ((API.DT_Pointer, 0),)
        end
    end

    @assert !(T <: AbstractFloat)

    if fieldcount(T) == 0
        return ()
    end

    results = Tuple{API.CConcreteType, Int}[]
    for f in 1:fieldcount(T)
        offset = fieldoffset(T, f)
        subT = typed_fieldtype(T, f)

        if !allocatedinline(subT) || subT isa UnionAll || subT isa Union || subT == Union{}
            push!(results, (API.DT_Pointer, offset))
            continue
        end

        for (sT, sO) in get_offsets(subT)
            push!(results, (sT, sO + offset))
        end
    end
    return results
end

"""
    is_reference_typetree(T)

Whether [`get_offsets`](@ref) describes a `T` as a single pointer without looking at
its fields, i.e. as a reference to the object rather than as its contents.
"""
function is_reference_typetree(@nospecialize(T::Type))
    T <: DataType && return true
    T <: AbstractString && return true
    T <: Core.SimpleVector && return true
    T <: Array && return true
    @static if VERSION >= v"1.11-"
        T <: GenericMemory && return true
    end
    for sT in TypeTreeEmptyPointers
        T == sT && return true
    end
    return false
end

function push_offset_md!(mds::Vector{LLVM.Metadata}, sT::API.CConcreteType, rel_off::Int)
    if sT == API.DT_Pointer
        push!(mds, LLVM.MDString("Pointer"))
    elseif sT == API.DT_Integer
        push!(mds, LLVM.MDString("Integer"))
    elseif sT == API.DT_Half
        push!(mds, LLVM.MDString("Float@half"))
    elseif sT == API.DT_Float
        push!(mds, LLVM.MDString("Float@float"))
    elseif sT == API.DT_BFloat16
        push!(mds, LLVM.MDString("Float@bf16"))
    elseif sT == API.DT_Double
        push!(mds, LLVM.MDString("Float@double"))
    else
        @assert false
    end
    push!(mds, LLVM.Metadata(LLVM.ConstantInt(rel_off)))
    return nothing
end

"""
    to_fullmd(world, T, offset, lim)

Construct the full type metadata of `T` for the bytes from `offset` to `lim`.

Packages can add methods to `get_offsets`. Thus `to_fullmd` calls `get_offsets` in `world`.
See [`typetree_in_world`](@ref).
"""
function to_fullmd(world::UInt, @nospecialize(T::Type), offset::Int, lim::Int)
    return fullmd_entries_to_md(fullmd_entries(world, T, offset, lim))
end

"""
    to_fullmd(world, ET, offset, lim, sz_et)

Construct the full type metadata for `lim` bytes starting at byte `offset` (`0 <= offset < sz_et`)
within a contiguous sequence of inline elements of type `ET` with byte stride `sz_et`.
"""
function to_fullmd(world::UInt, @nospecialize(ET::Type), offset::Int, lim::Int, sz_et::Int)
    return fullmd_entries_to_md(fullmd_entries(world, ET, offset, lim, sz_et))
end

"""
    fullmd_entries(world, T, offset, lim)
    fullmd_entries(world, ET, offset, lim, sz_et)

The `(type, offset)` entries of the corresponding [`to_fullmd`](@ref) method, with
offsets relative to `offset`.
"""
function fullmd_entries(world::UInt, @nospecialize(T::Type), offset::Int, lim::Int)
    entries = Tuple{API.CConcreteType, Int}[]
    offs = Core._call_in_world_total(world, get_offsets, T)

    minoff = -1
    for (sT, sO) in offs
        if sO >= offset
            if sO == offset
                minoff = sO
            end
        else
            minoff = max(minoff, sO)
        end
    end

    for (sT, sO) in offs
        if sO != minoff && (sO < offset)
            continue
        end
        if sO >= lim + offset
            continue
        end
        push!(entries, (sT, max(0, sO - offset)))
    end
    return entries
end

function fullmd_entries(world::UInt, @nospecialize(ET::Type), offset::Int, lim::Int, sz_et::Int)
    entries = Tuple{API.CConcreteType, Int}[]
    offs = Core._call_in_world_total(world, get_offsets, ET)
    isempty(offs) && return entries

    end_off = offset + lim
    nel = cld(end_off, sz_et)

    minoff = -1
    for (_, sO) in offs
        if sO >= offset
            if sO == offset
                minoff = sO
            end
        else
            minoff = max(minoff, sO)
        end
    end

    for (sT, sO) in offs
        if sO != minoff && sO < offset
            continue
        end
        if sO >= end_off
            continue
        end
        push!(entries, (sT, max(0, sO - offset)))
    end

    for elem_idx in 1:(nel - 1)
        base_off = elem_idx * sz_et
        for (sT, sO) in offs
            pos = base_off + sO
            if pos >= end_off
                continue
            end
            push!(entries, (sT, pos - offset))
        end
    end
    return entries
end

function fullmd_entries_to_md(entries::Vector{Tuple{API.CConcreteType, Int}})
    mds = LLVM.Metadata[]
    for (sT, off) in entries
        push_offset_md!(mds, sT, off)
    end
    return LLVM.MDNode(mds)
end

function to_md(tt::TypeTree, ctx)
    return LLVM.Metadata(
        LLVM.MetadataAsValue(
            ccall(
                (:EnzymeTypeTreeToMD, API.libEnzyme),
                LLVM.API.LLVMValueRef,
                (API.CTypeTreeRef, LLVM.API.LLVMContextRef),
                tt,
                ctx,
            ),
        ),
    )
end

const TypeTreeTable = IdDict{Any, Union{Nothing, TypeTree}}

"""
    function typetree(T, ctx, dl, seen=TypeTreeTable())

Construct a Enzyme typetree from a Julia type.

!!! warning
    When using a memoized lookup by providing `seen` across multiple calls to typtree
    the user must call `copy` on the returned value before mutating it.
"""
function typetree(@nospecialize(T::Type), ctx, dl, seen = TypeTreeTable())
    if haskey(seen, T)
        tree = seen[T]
        if tree === nothing
            return TypeTree() # stop recursion, but don't cache
        end
    else
        seen[T] = nothing # place recursion marker
        tree = typetree_inner(T, ctx, dl, seen)
        seen[T] = tree
    end
    return tree::TypeTree
end

"""
    typetree_in_world(world, T, ctx, dl, seen=TypeTreeTable())

Call [`typetree`](@ref) in `world`, usually the world of the compilation.

Packages can add methods to `typetree_inner` (for example, in a package extension). The
compiler runs in a generator, in the world in which Enzyme defined the generated function.
That world is older than the world of these methods. Thus plain dispatch does not find them.

In a generator, `Base.invoke_in_world` does not change the world. Thus use
`Core._call_in_world_total`, which changes the world also in a generator. The recursive
calls to `typetree` in `typetree_inner` then also dispatch in `world`.
"""
function typetree_in_world(world::UInt, @nospecialize(T::Type), ctx, dl, seen::TypeTreeTable = TypeTreeTable())
    return Core._call_in_world_total(world, typetree, T, ctx, dl, seen)::TypeTree
end

function typetree_inner(::Type{<:Integer}, ctx, dl, seen::TypeTreeTable)
    return TypeTree(API.DT_Integer, -1, ctx)
end
function typetree_inner(::Type{<:Enum}, ctx, dl, seen::TypeTreeTable)
    return TypeTree(API.DT_Integer, -1, ctx)
end
for sT in TypeTreePrimitives
    @eval function typetree_inner(::Type{$sT}, ctx, dl, seen::TypeTreeTable)
        return TypeTree($(typetree_primitive(sT)), -1, ctx)
    end
end

function typetree_inner(::Type{<:DataType}, ctx, dl, seen::TypeTreeTable)
    return TypeTree()
end
function typetree_inner(::Type{<:AbstractString}, ctx, dl, seen::TypeTreeTable)
    return TypeTree()
end
for sT in TypeTreeEmptyPointers
    @eval function typetree_inner(::Type{$sT}, ctx, dl, seen::TypeTreeTable)
        return TypeTree()
    end
end


function typetree_inner(::Type{Core.SimpleVector}, ctx, dl, seen::TypeTreeTable)
    tt = TypeTree()
    for i in 0:(sizeof(Csize_t) - 1)
        merge!(tt, TypeTree(API.DT_Integer, i, ctx))
    end
    return tt
end

function typetree_inner(
        ::Type{<:Union{Ptr{T}, Core.LLVMPtr{T}}},
        ctx,
        dl,
        seen::TypeTreeTable,
    ) where {T}
    tt = copy(typetree(T == UInt8 ? Nothing : T, ctx, dl, seen))
    @static if Base.USE_GPL_LIBS
        cholmod_exception = T != SparseArrays.LibSuiteSparse.cholmod_dense_struct && T != SparseArrays.LibSuiteSparse.cholmod_sparse_struct && T != SparseArrays.LibSuiteSparse.cholmod_factor_struct
    else
        cholmod_exception = true
    end
    if !allocatedinline(T) && Base.isconcretetype(T) && cholmod_exception
        merge!(tt, TypeTree(API.DT_Pointer, ctx))
        only!(tt, -1)
    end
    merge!(tt, TypeTree(API.DT_Pointer, ctx))
    only!(tt, -1)
    return tt
end

@static if VERSION < v"1.11-"
    function typetree_inner(::Type{<:Array{T}}, ctx, dl, seen::TypeTreeTable) where {T}
        offset = 0

        tt = copy(typetree(Ptr{T}, ctx, dl, seen))
        if !allocatedinline(T) && T != Union{}
            st0 = TypeTree(API.DT_Pointer, -1, ctx)
            only!(st0, -1)
            merge!(tt, st0)
        end
        shift!(tt, dl, 0, sizeof(Int), offset)

        offset += sizeof(Ptr{Cvoid})

        sizeofstruct = offset + 2 + 2 + 4 + 2 * sizeof(Csize_t)
        if true # STORE_ARRAY_LEN
            sizeofstruct += sizeof(Csize_t)
        end

        for i in offset:(sizeofstruct - 1)
            merge!(tt, TypeTree(API.DT_Integer, i, ctx))
        end
        return tt
    end
else
    function typetree_inner(
            ::Type{<:GenericMemory{kind, T}},
            ctx,
            dl,
            seen::TypeTreeTable,
        ) where {kind, T}
        tt = copy(typetree(Ptr{T}, ctx, dl, seen))

        if !allocatedinline(T) && T != Union{}
            st0 = TypeTree(API.DT_Pointer, -1, ctx)
            only!(st0, -1)
            merge!(tt, st0)
        end

        shift!(tt, dl, 0, sizeof(Int), sizeof(Csize_t))
        for i in 0:(sizeof(Csize_t) - 1)
            merge!(tt, TypeTree(API.DT_Integer, i, ctx))
        end

        return tt
    end

    function typetree_inner(
            AT::Type{<:GenericMemoryRef{kind, T}},
            ctx,
            dl,
            seen::TypeTreeTable,
        ) where {kind, T}
        tt = copy(typetree(typed_fieldtype(AT, 1), ctx, dl, seen))
        shift!(tt, dl, 0, sizeof(Int), 0)

        for f in 2:fieldcount(AT)
            offset = fieldoffset(AT, f)
            subT = typed_fieldtype(AT, f)

            subtree = copy(typetree(subT, ctx, dl, seen))

            # Allocated inline so adjust first path
            if allocatedinline(subT)
                shift!(subtree, dl, 0, sizeof(subT), offset)
            else
                Enzyme.merge!(subtree, TypeTree(API.DT_Pointer, ctx))
                only!(subtree, offset)
            end

            Enzyme.merge!(tt, subtree)
        end
        canonicalize!(tt, sizeof(AT), dl)

        return tt
    end
end

import Base: ismutabletype

function typetree_inner(@nospecialize(T::Type), ctx, dl, seen::TypeTreeTable)
    if T isa UnionAll || T isa Union || T == Union{} || Base.isabstracttype(T)
        return TypeTree()
    end

    if T === Tuple
        return TypeTree()
    end

    if is_concrete_tuple(T) && any(T2 isa Core.TypeofVararg for T2 in T.parameters)
        return TypeTree()
    end

    if T <: AbstractFloat
        throw(AssertionError("Unknown floating point type $T"))
    end

    try
        fieldcount(T)
    catch
        GPUCompiler.@safe_warn "Type does not have a definite number of fields" T
        return TypeTree()
    end

    if fieldcount(T) == 0
        if T <: Function
            return TypeTree()
        end
        if isa(T, DataType) && !ismutabletype(T) # singleton
            return TypeTree()
        end
        if T <: Module
            return TypeTree()
        end
    end

    if !Base.isconcretetype(T)
        return TypeTree(API.DT_Pointer, -1, ctx)
    end

    tt = TypeTree()

    desc = Base.DataTypeFieldDesc(T)

    for f in 1:fieldcount(T)
        offset = Int(fieldoffset(T, f))
        subT = typed_fieldtype(T, f)

        endbytes = offset + Int(desc[f].size)
        nextbytes = if f == fieldcount(T)
            Int(sizeof(T))
        else
            Int(fieldoffset(T, f + 1))
        end

        # Fill in padding gaps with Anything, unless subT was an integer or Enum
        padding_T = (subT <: Integer || subT <: Enum) ? API.DT_Integer : API.DT_Anything
        for i in endbytes:(nextbytes - 1)
            merge!(tt, TypeTree(padding_T, i, ctx))
        end

        if !desc[f].isptr && subT isa Union
            rmT = remove_nothing_from_union_type(subT)
            if !(rmT isa Union)
                subtree = copy(typetree(rmT, ctx, dl, seen))
                shift!(subtree, dl, 0, sizeof(rmT), offset)
                merge!(tt, subtree)
            end
            subtree = copy(typetree(UInt8, ctx, dl, seen))
            shift!(subtree, dl, 0, 1, offset + desc[f].size - 1)
            merge!(tt, subtree)
            continue
        end

        if subT isa UnionAll || subT isa Union || subT == Union{}
            if desc[f].isptr
                subtree = TypeTree(API.DT_Pointer, offset, ctx)
                merge!(tt, subtree)
            end
            # FIXME: Handle union
            continue
        end

        subtree = copy(typetree(subT, ctx, dl, seen))

        # Allocated inline so adjust first path
        if !desc[f].isptr
            shift!(subtree, dl, 0, sizeof(subT), offset)
        else
            merge!(subtree, TypeTree(API.DT_Pointer, ctx))
            only!(subtree, offset)
        end

        merge!(tt, subtree)
    end

    canonicalize!(tt, sizeof(T), dl)
    return tt
end

"""
    typetree_suffix(T, start, ctx, dl, seen=TypeTreeTable())

The typetree of the bytes of a `T` from byte `start` on, with offsets relative to
`start`, or `nothing` if `T` is not a plain struct or `start` is inside a field that
cannot be split (a float, a pointer, a `Union`).

This is what [`typetree`](@ref) gives for those bytes, built field by field so that
it is not cut at `maxtypeoffset` bytes from the start of `T`. It types an interior
pointer.
"""
function typetree_suffix(@nospecialize(T::Type), start::Int, ctx, dl, seen::TypeTreeTable = TypeTreeTable())
    start == 0 && return copy(typetree(T, ctx, dl, seen))
    if T <: Integer || T <: Enum
        (isconcretetype(T) && start < sizeof(T)) || return nothing
        tt = TypeTree()
        for i in 0:(sizeof(T) - start - 1)
            merge!(tt, TypeTree(API.DT_Integer, i, ctx))
        end
        return tt
    end
    (T isa DataType && isconcretetype(T) && !is_reference_typetree(T)) || return nothing
    (T <: AbstractFloat || T <: AbstractChar || T <: Ptr || T <: Core.LLVMPtr) && return nothing
    @static if VERSION >= v"1.11-"
        T <: GenericMemoryRef && return nothing
    end
    (0 < start < sizeof(T) && fieldcount(T) > 0) || return nothing

    tt = TypeTree()
    desc = Base.DataTypeFieldDesc(T)
    for f in 1:fieldcount(T)
        offset = Int(fieldoffset(T, f))
        subT = typed_fieldtype(T, f)

        endbytes = offset + Int(desc[f].size)
        nextbytes = f == fieldcount(T) ? Int(sizeof(T)) : Int(fieldoffset(T, f + 1))
        nextbytes <= start && continue

        # the padding and fields below are handled as in `typetree_inner`
        padding_T = (subT <: Integer || subT <: Enum) ? API.DT_Integer : API.DT_Anything
        for i in max(endbytes, start):(nextbytes - 1)
            merge!(tt, TypeTree(padding_T, i - start, ctx))
        end
        endbytes <= start && continue

        if offset < start
            if desc[f].isptr || subT isa Union || subT isa UnionAll
                LLVM.dispose(tt)
                return nothing
            end
            subtree = typetree_suffix(subT, start - offset, ctx, dl, seen)
            if subtree === nothing
                LLVM.dispose(tt)
                return nothing
            end
            merge!(tt, subtree)
            continue
        end
        offset -= start

        if !desc[f].isptr && subT isa Union
            rmT = remove_nothing_from_union_type(subT)
            if !(rmT isa Union)
                subtree = copy(typetree(rmT, ctx, dl, seen))
                shift!(subtree, dl, 0, sizeof(rmT), offset)
                merge!(tt, subtree)
            end
            subtree = copy(typetree(UInt8, ctx, dl, seen))
            shift!(subtree, dl, 0, 1, offset + desc[f].size - 1)
            merge!(tt, subtree)
            continue
        end

        if subT isa UnionAll || subT isa Union || subT == Union{}
            if desc[f].isptr
                merge!(tt, TypeTree(API.DT_Pointer, offset, ctx))
            end
            continue
        end

        subtree = copy(typetree(subT, ctx, dl, seen))
        if !desc[f].isptr
            shift!(subtree, dl, 0, sizeof(subT), offset)
        else
            merge!(subtree, TypeTree(API.DT_Pointer, ctx))
            only!(subtree, offset)
        end
        merge!(tt, subtree)
    end
    return tt
end

struct FnTypeInfo
    rTT::TypeTree
    argTTs::Vector{TypeTree}
    known_values::Vector{API.IntList}
end
Base.cconvert(::Type{API.CFnTypeInfo}, fnti::FnTypeInfo) = fnti
function Base.unsafe_convert(::Type{API.CFnTypeInfo}, fnti::FnTypeInfo)
    args_kv = Base.unsafe_convert(
        Ptr{API.IntList},
        Base.cconvert(Ptr{API.IntList}, fnti.known_values),
    )
    rTT = Base.unsafe_convert(API.CTypeTreeRef, Base.cconvert(API.CTypeTreeRef, fnti.rTT))

    tts = API.CTypeTreeRef[]
    for tt in fnti.argTTs
        raw_tt = Base.unsafe_convert(API.CTypeTreeRef, Base.cconvert(API.CTypeTreeRef, tt))
        push!(tts, raw_tt)
    end
    argTTs = Base.unsafe_convert(
        Ptr{API.CTypeTreeRef},
        Base.cconvert(Ptr{API.CTypeTreeRef}, tts),
    )
    return API.CFnTypeInfo(argTTs, rTT, args_kv)
end
