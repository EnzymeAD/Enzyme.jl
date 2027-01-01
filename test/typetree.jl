using Enzyme
using LLVM
using Test

import Enzyme: typetree, TypeTree, API, make_zero

const ctx = LLVM.Context()
const dl = string(LLVM.DataLayout(LLVM.JITTargetMachine()))

tt(T) = string(typetree(T, ctx, dl))

@enum MyEnum Default Success

struct Atom
    x::Float32
    y::Float32
    z::Float32
    type::Int32
end

struct Composite
    k::Atom
    y::Atom
end

struct LList2{T}
    next::Union{Nothing, LList2{T}}
    v::T
end

struct Sibling{T}
    a::T
    b::T
end

struct Sibling2{T}
    a::T
    something::Bool
    b::T
end

struct InlineUnionTT
    x::Float64
    u::Union{Float64, Int}
    y::Float64
end
struct InlineNothingFloatTT
    x::Float64
    u::Union{Nothing, Float32}
    y::Float64
end
struct InlineNothingPtrTT
    u::Union{Nothing, Ptr{Float64}}
    n::Int
end
struct InlineGhostUnionTT
    x::Float32
    u::Union{Nothing, Missing}
    y::Float64
end

struct UnionMember
    a::Float32
    b::Union{Function, Number}
    c::Bool
end

struct UnionStruct1{T}
    x::Union{T, Nothing}
    y::Any
end

struct EmptyStruct
end

struct Wrapper{T}
    d::T
end

@testset "TypeTree" begin
    @test tt(MyEnum) == "{[-1]:Integer}"
    @test tt(Float16) == "{[-1]:Float@half}"
    @test tt(Float32) == "{[-1]:Float@float}"
    @test tt(Float64) == "{[-1]:Float@double}"
    @test tt(Symbol) == "{}"
    @test tt(String) == "{}"
    @test tt(AbstractChannel) == "{}"
    @test tt(Base.ImmutableDict{Symbol, Any}) == "{[-1]:Pointer}"
    @test tt(Atom) == "{[0]:Float@float, [4]:Float@float, [8]:Float@float, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer}"
    @test tt(Composite) == "{[0]:Float@float, [4]:Float@float, [8]:Float@float, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer, [16]:Float@float, [20]:Float@float, [24]:Float@float, [28]:Integer, [29]:Integer, [30]:Integer, [31]:Integer}"
    @test tt(Tuple{Any, Any}) == "{[-1]:Pointer}"
    at = Atom(1.0, 2.0, 3.0, 4)
    at2 = make_zero(at)
    @test at2.x == 0.0
    @test at2.y == 0.0
    @test at2.z == 0.0
    @test at2.type == 4


    if Sys.WORD_SIZE == 64
        @test tt(UnionMember) == "{[0]:Float@float, [4]:Anything, [5]:Anything, [6]:Anything, [7]:Anything, [8]:Pointer, [16]:Integer, [17]:Integer, [18]:Integer, [19]:Integer, [20]:Integer, [21]:Integer, [22]:Integer, [23]:Integer}"
        @test tt(LList2{Float64}) == "{[0]:Pointer, [8]:Float@double}"
        @test tt(Sibling{LList2{Float64}}) == "{[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Float@double}"
        @test tt(Sibling2{LList2{Float64}}) ==
            "{[0]:Pointer, [0,0]:Pointer, [0,8]:Float@double, [8]:Integer, [9]:Integer, [10]:Integer, [11]:Integer, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer, [16]:Pointer, [16,0]:Pointer, [16,8]:Float@double}"
        @test tt(Sibling{Tuple{Int, Float64}}) ==
            "{[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Float@double, [16]:Integer, [17]:Integer, [18]:Integer, [19]:Integer, [20]:Integer, [21]:Integer, [22]:Integer, [23]:Integer, [24]:Float@double}"
        @test tt(Sibling{LList2{Tuple{Int, Float64}}}) ==
            "{[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Float@double}"
        @test tt(Sibling2{Sibling2{LList2{Tuple{Float32, Float64}}}}) ==
            "{[0]:Pointer, [0,0]:Pointer, [0,8]:Float@float, [0,12]:Anything, [0,13]:Anything, [0,14]:Anything, [0,15]:Anything, [0,16]:Float@double, [8]:Integer, [9]:Integer, [10]:Integer, [11]:Integer, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer, [16]:Pointer, [16,0]:Pointer, [16,8]:Float@float, [16,12]:Anything, [16,13]:Anything, [16,14]:Anything, [16,15]:Anything, [16,16]:Float@double, [24]:Integer, [25]:Integer, [26]:Integer, [27]:Integer, [28]:Integer, [29]:Integer, [30]:Integer, [31]:Integer, [32]:Pointer, [32,0]:Pointer, [32,8]:Float@float, [32,12]:Anything, [32,13]:Anything, [32,14]:Anything, [32,15]:Anything, [32,16]:Float@double, [40]:Integer, [41]:Integer, [42]:Integer, [43]:Integer, [44]:Integer, [45]:Integer, [46]:Integer, [47]:Integer, [48]:Pointer, [48,0]:Pointer, [48,8]:Float@float, [48,12]:Anything, [48,13]:Anything, [48,14]:Anything, [48,15]:Anything, [48,16]:Float@double}"

        @static if VERSION < v"1.11-"
            @test tt(Vector{Vector{Float32}}) == "{[0]:Pointer, [0,-1]:Pointer, [0,-1,0]:Pointer, [0,-1,0,-1]:Float@float, [0,-1,8]:Integer, [0,-1,9]:Integer, [0,-1,10]:Integer, [0,-1,11]:Integer, [0,-1,12]:Integer, [0,-1,13]:Integer, [0,-1,14]:Integer, [0,-1,15]:Integer, [0,-1,16]:Integer, [0,-1,17]:Integer, [0,-1,18]:Integer, [0,-1,19]:Integer, [0,-1,20]:Integer, [0,-1,21]:Integer, [0,-1,22]:Integer, [0,-1,23]:Integer, [0,-1,24]:Integer, [0,-1,25]:Integer, [0,-1,26]:Integer, [0,-1,27]:Integer, [0,-1,28]:Integer, [0,-1,29]:Integer, [0,-1,30]:Integer, [0,-1,31]:Integer, [0,-1,32]:Integer, [0,-1,33]:Integer, [0,-1,34]:Integer, [0,-1,35]:Integer, [0,-1,36]:Integer, [0,-1,37]:Integer, [0,-1,38]:Integer, [0,-1,39]:Integer, [8]:Integer, [9]:Integer, [10]:Integer, [11]:Integer, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer, [16]:Integer, [17]:Integer, [18]:Integer, [19]:Integer, [20]:Integer, [21]:Integer, [22]:Integer, [23]:Integer, [24]:Integer, [25]:Integer, [26]:Integer, [27]:Integer, [28]:Integer, [29]:Integer, [30]:Integer, [31]:Integer, [32]:Integer, [33]:Integer, [34]:Integer, [35]:Integer, [36]:Integer, [37]:Integer, [38]:Integer, [39]:Integer}"
            @test tt(Vector{Any}) == "{[0]:Pointer, [0,-1]:Pointer, [8]:Integer, [9]:Integer, [10]:Integer, [11]:Integer, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer, [16]:Integer, [17]:Integer, [18]:Integer, [19]:Integer, [20]:Integer, [21]:Integer, [22]:Integer, [23]:Integer, [24]:Integer, [25]:Integer, [26]:Integer, [27]:Integer, [28]:Integer, [29]:Integer, [30]:Integer, [31]:Integer, [32]:Integer, [33]:Integer, [34]:Integer, [35]:Integer, [36]:Integer, [37]:Integer, [38]:Integer, [39]:Integer}"
            @test tt(Vector{Union{}}) == "{[0]:Pointer, [8]:Integer, [9]:Integer, [10]:Integer, [11]:Integer, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer, [16]:Integer, [17]:Integer, [18]:Integer, [19]:Integer, [20]:Integer, [21]:Integer, [22]:Integer, [23]:Integer, [24]:Integer, [25]:Integer, [26]:Integer, [27]:Integer, [28]:Integer, [29]:Integer, [30]:Integer, [31]:Integer, [32]:Integer, [33]:Integer, [34]:Integer, [35]:Integer, [36]:Integer, [37]:Integer, [38]:Integer, [39]:Integer}"
            @test tt(Vector{Wrapper}) == "{[0]:Pointer, [0,-1]:Pointer, [8]:Integer, [9]:Integer, [10]:Integer, [11]:Integer, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer, [16]:Integer, [17]:Integer, [18]:Integer, [19]:Integer, [20]:Integer, [21]:Integer, [22]:Integer, [23]:Integer, [24]:Integer, [25]:Integer, [26]:Integer, [27]:Integer, [28]:Integer, [29]:Integer, [30]:Integer, [31]:Integer, [32]:Integer, [33]:Integer, [34]:Integer, [35]:Integer, [36]:Integer, [37]:Integer, [38]:Integer, [39]:Integer}"
        else
            @test tt(MemoryRef{Float32}) == "{[-1]:Pointer, [0,-1]:Float@float, [8,0]:Integer, [8,1]:Integer, [8,2]:Integer, [8,3]:Integer, [8,4]:Integer, [8,5]:Integer, [8,6]:Integer, [8,7]:Integer, [8,8]:Pointer, [8,8,-1]:Float@float}"
            @test tt(Memory{Vector{Float32}}) == "{[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Pointer, [8,-1]:Pointer, [8,-1,0]:Pointer, [8,-1,0,-1]:Float@float, [8,-1,8]:Pointer, [8,-1,8,0]:Integer, [8,-1,8,1]:Integer, [8,-1,8,2]:Integer, [8,-1,8,3]:Integer, [8,-1,8,4]:Integer, [8,-1,8,5]:Integer, [8,-1,8,6]:Integer, [8,-1,8,7]:Integer, [8,-1,8,8]:Pointer, [8,-1,8,8,-1]:Float@float, [8,-1,16]:Integer, [8,-1,17]:Integer, [8,-1,18]:Integer, [8,-1,19]:Integer, [8,-1,20]:Integer, [8,-1,21]:Integer, [8,-1,22]:Integer, [8,-1,23]:Integer}"
        end
    else
        @test tt(UnionMember) == "{[0]:Float@float, [4]:Pointer, [8]:Integer, [9]:Integer, [10]:Integer, [11]:Integer}"
        @test tt(LList2{Float64}) == "{[0]:Pointer, [4]:Float@double}"
        @test tt(Sibling{LList2{Float64}}) == "{[-1]:Pointer, [-1,0]:Pointer, [-1,4]:Float@double}"
        @test tt(Sibling2{LList2{Float64}}) ==
            "{[0]:Pointer, [0,0]:Pointer, [0,4]:Float@double, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Pointer, [8,0]:Pointer, [8,4]:Float@double}"
        @test tt(Sibling{Tuple{Int, Float64}}) ==
            "{[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Float@double, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer, [16]:Float@double}"
        @test tt(Sibling{LList2{Tuple{Int, Float64}}}) ==
            "{[-1]:Pointer, [-1,0]:Pointer, [-1,4]:Integer, [-1,5]:Integer, [-1,6]:Integer, [-1,7]:Integer, [-1,8]:Float@double}"
        @test tt(Sibling2{Sibling2{LList2{Tuple{Float32, Float64}}}}) ==
            "{[0]:Pointer, [0,0]:Pointer, [0,4]:Float@float, [0,8]:Float@double, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Pointer, [8,0]:Pointer, [8,4]:Float@float, [8,8]:Float@double, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer, [16]:Pointer, [16,0]:Pointer, [16,4]:Float@float, [16,8]:Float@double, [20]:Integer, [21]:Integer, [22]:Integer, [23]:Integer, [24]:Pointer, [24,0]:Pointer, [24,4]:Float@float, [24,8]:Float@double}"
    end

    @static if VERSION >= v"1.11-"
        if Sys.WORD_SIZE == 64
            @test tt(MemoryRef{EmptyStruct}) == "{[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Pointer, [8,0]:Integer, [8,1]:Integer, [8,2]:Integer, [8,3]:Integer, [8,4]:Integer, [8,5]:Integer, [8,6]:Integer, [8,7]:Integer, [8,8]:Pointer}"
            @test tt(MemoryRef{Union{Float64, Int64}}) == "{[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Pointer, [8,0]:Integer, [8,1]:Integer, [8,2]:Integer, [8,3]:Integer, [8,4]:Integer, [8,5]:Integer, [8,6]:Integer, [8,7]:Integer, [8,8]:Pointer}"
            @test tt(MemoryRef{Float64}) == "{[-1]:Pointer, [0,-1]:Float@double, [8,0]:Integer, [8,1]:Integer, [8,2]:Integer, [8,3]:Integer, [8,4]:Integer, [8,5]:Integer, [8,6]:Integer, [8,7]:Integer, [8,8]:Pointer, [8,8,-1]:Float@double}"


            @test tt(Memory{Any}) == "{[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Pointer, [8,-1]:Pointer}"
            @test tt(Memory{Union{}}) == "{[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Pointer}"

            @test tt(Memory{Float64}) == "{[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Pointer, [8,-1]:Float@double}"

            @test tt(Memory{Wrapper}) == "{[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Pointer, [8,-1]:Pointer}"
        end
    end

    @test tt(UnionStruct1{Float32}) == "{[0]:Float@float, [4]:Integer, [5]:Anything, [6]:Anything, [7]:Anything, [8]:Pointer}"

    if Sys.WORD_SIZE == 64
        @test tt(UnionStruct1{Float64}) == "{[0]:Float@double, [8]:Integer, [9]:Anything, [10]:Anything, [11]:Anything, [12]:Anything, [13]:Anything, [14]:Anything, [15]:Anything, [16]:Pointer}"
    else
        @test tt(UnionStruct1{Float64}) == "{[0]:Float@double, [8]:Integer, [9]:Anything, [10]:Anything, [11]:Anything, [12]:Pointer}"
    end
end

@testset "GetOffsets" begin
    @test Enzyme.get_offsets(MyEnum) == ((Enzyme.API.DT_Integer, 0),)
    @test Enzyme.get_offsets(Float16) == ((Enzyme.API.DT_Half, 0),)
    @test Enzyme.get_offsets(Float32) == ((Enzyme.API.DT_Float, 0),)
    @test Enzyme.get_offsets(Float64) == ((Enzyme.API.DT_Double, 0),)
    @test Enzyme.get_offsets(Int) == ((Enzyme.API.DT_Integer, 0),)
    @test Enzyme.get_offsets(Char) == ((Enzyme.API.DT_Integer, 0),)
    @test Enzyme.get_offsets(Ptr) == ((Enzyme.API.DT_Pointer, 0),)
    @test Enzyme.get_offsets(Ptr{Char}) == ((Enzyme.API.DT_Pointer, 0),)
    @test Enzyme.get_offsets(Ptr{Float32}) == ((Enzyme.API.DT_Pointer, 0),)
    @static if VERSION < v"1.11-"
        @test Enzyme.get_offsets(Vector{Float32}) == ((Enzyme.API.DT_Pointer, 0),)
    else
        # a `MemoryRef` (two pointers) and the size
        P = sizeof(Int)
        @test Enzyme.get_offsets(Vector{Float32}) == [(Enzyme.API.DT_Pointer, 0), (Enzyme.API.DT_Pointer, P), (Enzyme.API.DT_Integer, 2P)]
        @test Enzyme.get_offsets(Memory{Float32}) == ((Enzyme.API.DT_Pointer, 0),)
    end
    @test Enzyme.get_offsets(Tuple{Float64, Int}) == [(Enzyme.API.DT_Double, 0), (Enzyme.API.DT_Integer, 8)]

    # A `Union` stored inline is the bytes of the live member, then a selector byte.
    # Members that disagree leave the bytes unknown; `Nothing` has none.
    # The alignment of `Float64` is 4 on 32-bit x86. Thus the offset of the last field
    # depends on the platform.
    @test Enzyme.get_offsets(InlineUnionTT) == [(Enzyme.API.DT_Double, 0), (Enzyme.API.DT_Unknown, 8), (Enzyme.API.DT_Integer, 16), (Enzyme.API.DT_Double, Int(fieldoffset(InlineUnionTT, 3)))]
    @test Enzyme.get_offsets(InlineNothingFloatTT) == [(Enzyme.API.DT_Double, 0), (Enzyme.API.DT_Float, 8), (Enzyme.API.DT_Integer, 12), (Enzyme.API.DT_Double, 16)]
    @test Enzyme.get_offsets(InlineNothingPtrTT) == [(Enzyme.API.DT_Pointer, 0), (Enzyme.API.DT_Integer, sizeof(Int)), (Enzyme.API.DT_Integer, 2 * sizeof(Int))]
    @test Enzyme.get_offsets(InlineGhostUnionTT) == [(Enzyme.API.DT_Float, 0), (Enzyme.API.DT_Integer, 4), (Enzyme.API.DT_Double, 8)]

    if Sys.WORD_SIZE == 64
        @test Enzyme.get_offsets(UnionMember) == [(Enzyme.API.DT_Float, 0), (Enzyme.API.DT_Pointer, 8), (Enzyme.API.DT_Integer, 16)]
    else
        @test Enzyme.get_offsets(UnionMember) == [(Enzyme.API.DT_Float, 0), (Enzyme.API.DT_Pointer, 4), (Enzyme.API.DT_Integer, 8)]
    end
end

# The `enzyme_truetype` of a copy of the whole memory of an object of type `T`.
function object_truetype(@nospecialize(T::Type))
    world = Base.get_world_counter()
    enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
    n = Enzyme.Compiler.datatype_layoutsize(T)
    mod = LLVM.Module("truetype")
    fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
    slot = LLVM.IRBuilder() do B
        LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        slot = LLVM.alloca!(B, LLVM.ArrayType(LLVM.Int8Type(), n))
        addr = string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(T)))
        slot.metadata["enzymejl_allocart"] = LLVM.MDNode(LLVM.Metadata[LLVM.MDString(addr)])
        LLVM.ret!(B)
        slot
    end
    len = LLVM.ConstantInt(LLVM.Int64Type(), n)
    md = Enzyme.Compiler.memtransfer_truetype(world, slot, len, enzyme_ctx)
    res = md === nothing ? nothing : replace(string(md), r"^.*= " => "")
    LLVM.dispose(mod)
    return res
end

@testset "enzyme_truetype of the memory of an object" begin
    LLVM.Context() do ctx
        # The offsets in the metadata have the type of `Int`.
        I = "i$(Sys.WORD_SIZE)"
        last = Int(fieldoffset(InlineUnionTT, 3))
        @test object_truetype(Base.RefValue{Float64}) == "!{!\"Float@double\", $I 0}"
        @test object_truetype(Base.RefValue{InlineUnionTT}) ==
            "!{!\"Float@double\", $I 0, !\"Unknown\", $I 8, !\"Integer\", $I 16, !\"Float@double\", $I $last}"
        # `get_offsets` describes these as a reference, which says nothing of their
        # own memory (the length of a `Memory` is not a pointer)
        @test object_truetype(DataType) === nothing
        @static if VERSION < v"1.11-"
            @test object_truetype(Vector{Float64}) === nothing
        else
            @test object_truetype(Memory{Float64}) === nothing
            # an `Array` is a struct: a `MemoryRef` (two pointers) and its size
            @test object_truetype(Vector{Float64}) ==
                "!{!\"Pointer\", $I 0, !\"Pointer\", $I $(sizeof(Int)), !\"Integer\", $I $(2 * sizeof(Int))}"
        end
    end
end

@testset "from_tape_type" begin
    LLVM.Context() do ctx
        @test Enzyme.Compiler.from_tape_type(NTuple{8, VecElement{Float32}}) == LLVM.VectorType(LLVM.FloatType(), 8)
        @test Enzyme.Compiler.from_tape_type(NTuple{8, Float32}) == LLVM.ArrayType(LLVM.FloatType(), 8)
    end
end

# A generator runs in the world in which its generated function was defined. Enzyme's
# `thunk` generator thus cannot see methods that packages add to `typetree_inner` or
# `get_offsets` later (for example, in a package extension). This generator is defined
# before the methods for `ExtPtr` below, and gives its `world` to Enzyme in the same way as
# the compiler.
function ext_typetree_generator(world::UInt, source, @nospecialize(self), @nospecialize(T::Type))
    @nospecialize
    T = T.parameters[1]
    stub = Core.GeneratedFunctionStub(identity, Core.svec(Symbol("#self#"), :T), Core.svec())
    tt = string(Enzyme.typetree_in_world(world, T, ctx, dl))
    md = string(Enzyme.to_fullmd(world, T, 0, sizeof(T)))
    return stub(world, source, :(return ($tt, $md)))
end

@eval function ext_typetree(T)
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, ext_typetree_generator))
end

primitive type ExtPtr Sys.WORD_SIZE end
function Enzyme.typetree_inner(::Type{ExtPtr}, ctx, dl, seen::Enzyme.Compiler.TypeTreeTable)
    return Enzyme.typetree_inner(Ptr{Float64}, ctx, dl, seen)
end
Enzyme.get_offsets(::Type{ExtPtr}) = ((Enzyme.API.DT_Pointer, 0),)

@testset "typetree methods from a newer world" begin
    tt, md = ext_typetree(ExtPtr)
    @test tt == "{[-1]:Pointer, [-1,-1]:Float@double}"
    @test occursin("Pointer", md)

    # `typetree_inner` for a tuple calls `typetree` for each field. These calls must also
    # find the methods for `ExtPtr`.
    tt, md = ext_typetree(Tuple{Float64, ExtPtr})
    @test tt == "{[0]:Float@double, [8]:Pointer, [8,-1]:Float@double}"
    @test occursin("Pointer", md)
end

struct UninhabitedBroadcastSentinel <: Real end

function dead_bottom_array_branch!(out::Vector{Float32}, y::Matrix{Float32}, case::Int)
    tmp = UninhabitedBroadcastSentinel()
    arr = if case == 1
        2.0f0 .* y
    elseif case == 2
        y .* tmp
    else
        error("unknown case")
    end
    sum!(reshape(out, :, 1), arr)
    return nothing
end

@testset "Array{Union{}} phi merge in TypeAnalysis" begin
    y = Float32[1.0 2.0; 3.0 4.0]
    dy = Float32[0.5 -1.0; 2.0 0.25]
    out = zeros(Float32, 2)
    dout = zeros(Float32, 2)
    autodiff(
        Forward,
        dead_bottom_array_branch!,
        Const,
        Duplicated(out, dout),
        Duplicated(y, dy),
        Const(1),
    )
    @test out ≈ Float32[6.0, 14.0]
    @test dout ≈ Float32[-1.0, 4.5]
end

struct PtrFieldTT{T}
    p::Ptr{T}
end

# The `enzyme_truetype` of a copy of `n` bytes through the `Ptr{T}` held by a stack slot.
function byvalue_ptr_truetype(@nospecialize(T::Type), n::Int)
    world = Base.get_world_counter()
    enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
    mod = LLVM.Module("truetype")
    # Without a data layout, a pointer has 8 bytes also on a 32-bit platform. The stack
    # slot then does not agree with the size of `PtrFieldTT`.
    LLVM.datalayout!(mod, "e-p:$(Sys.WORD_SIZE):$(Sys.WORD_SIZE)")
    fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
    i8ptr = LLVM.PointerType(LLVM.Int8Type())
    ptr = LLVM.IRBuilder() do B
        LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        slot = LLVM.alloca!(B, i8ptr)
        addr = string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(PtrFieldTT{T})))
        slot.metadata["enzymejl_allocart"] = LLVM.MDNode(LLVM.Metadata[LLVM.MDString(addr)])
        ptr = LLVM.load!(B, i8ptr, slot)
        LLVM.ret!(B)
        ptr
    end
    len = LLVM.ConstantInt(LLVM.Int64Type(), n)
    md = Enzyme.Compiler.memtransfer_truetype(world, ptr, len, enzyme_ctx)
    res = md === nothing ? nothing : replace(string(md), r"^.*= " => "")
    LLVM.dispose(mod)
    return res
end

@testset "enzyme_truetype of a copy through a by-value Ptr" begin
    LLVM.Context() do ctx
        # the memory behind a `Ptr{Any}` holds references
        I = "i$(Sys.WORD_SIZE)"
        P = sizeof(Int)
        @test byvalue_ptr_truetype(Any, P) == "!{!\"Pointer\", $I 0}"
        @test byvalue_ptr_truetype(Any, 2P) == "!{!\"Pointer\", $I 0}"
        # nothing is known of the memory behind a pointer to an abstract type
        @test byvalue_ptr_truetype(Integer, 8) === nothing
        @test byvalue_ptr_truetype(Float64, 8) == "!{!\"Float@double\", $I 0}"
    end
end

primitive type CustomPrimInt <: Integer 32 end

struct CustomStructInt <: Integer
    x::Int
    y::Float64
end

mutable struct CustomMutableInt <: Integer
    x::Int
end

struct ParamInt{T} <: Integer
    x::T
end

struct AbstractIntVecMonomial
    α::AbstractVector{Integer}
end

function eval_monomial_like(x::Vector{Float64}, m::AbstractIntVecMonomial)
    acc = 0.0
    α = m.α
    for i in eachindex(x)
        acc += x[i] * Float64(α[i]::Int)
    end
    return acc
end

@testset "Abstract and non-primitive Integer/Enum TypeTrees" begin
    @test tt(Int) == "{[-1]:Integer}"
    @test tt(Bool) == "{[-1]:Integer}"
    @test tt(MyEnum) == "{[-1]:Integer}"
    @test tt(CustomPrimInt) == "{[-1]:Integer}"

    for T in (Integer, Signed, Unsigned, Enum, Enum{Int32}, Union{Int, BigInt}, Union{Int32, Int64}, ParamInt)
        @test tt(T) == "{}"
        @test tt(Ptr{T}) == "{[-1]:Pointer}"
    end

    @static if VERSION < v"1.11-"
        for T in (Integer, Signed, Unsigned, Enum, Enum{Int32}, Union{Int, BigInt}, ParamInt)
            @test tt(Vector{T}) == tt(Vector{Any})
        end
    else
        for T in (Integer, Signed, Unsigned, Enum, Enum{Int32}, Union{Int, BigInt}, ParamInt)
            @test tt(Memory{T}) == tt(Memory{Any})
            @test tt(MemoryRef{T}) == tt(MemoryRef{Any})
            @test tt(Vector{T}) == tt(Vector{Any})
        end
        @test tt(Memory{Union{Int32, Int64}}) == tt(Memory{Union{Float64, Int64}})
    end

    # Composite / mutable subtypes of Integer must inspect their fields rather than assuming DT_Integer
    @test Enzyme.get_offsets(CustomStructInt) == [
        (API.DT_Integer, 0),
        (API.DT_Double, Int(fieldoffset(CustomStructInt, 2))),
    ]
    @test Enzyme.get_offsets(BigInt) == [
        (API.DT_Integer, 0),
        (API.DT_Integer, Int(fieldoffset(BigInt, 2))),
        (API.DT_Pointer, Int(fieldoffset(BigInt, 3))),
    ]
    @test occursin("Pointer", tt(BigInt))
    @test occursin("Float@double", tt(CustomStructInt))
    for T in (BigInt, CustomStructInt, CustomMutableInt)
        @test !isempty(tt(Vector{T}))
    end

    for T in (Integer, Signed, Enum, Enum{Int32}, Union{}, Union{Int, BigInt}, ParamInt)
        @test Enzyme.get_offsets(T) == ((API.DT_Pointer, 0),)
    end
    @test Enzyme.get_offsets(CustomPrimInt) == ((API.DT_Integer, 0),)

    # End-to-end autodiff with a struct holding Vector{Integer}
    m = AbstractIntVecMonomial(Integer[2, 3])
    x = [4.0, 5.0]
    dx = zeros(2)
    autodiff(Reverse, eval_monomial_like, Active, Duplicated(x, dx), Const(m))
    @test dx == [2.0, 3.0]

    res = autodiff(Forward, eval_monomial_like, Duplicated(x, [1.0, 0.5]), Const(m))
    @test res[1] == 3.5
end

struct _NoSpecTT1
    a::Float64
    b::Int
end
struct _NoSpecTT2
    a::Float32
    b::Int32
    c::Float64
end
struct _NoSpecTT3
    x::Vector{_NoSpecTT1}
    y::Ptr{_NoSpecTT2}
end

@testset "typetree_inner does not specialize per element type" begin
    # Edge cases for abstract / UnionAll / Union pointer and container types
    @test tt(Ptr) == "{}"
    @test tt(Ptr{Vector{T}} where {T}) == "{}"
    @test tt(Union{Ptr{Int}, Ptr{Float64}}) == "{}"
    @test tt(Core.LLVMPtr{Float64}) == "{[-1]:Pointer, [-1,-1]:Float@double}"
    @test tt(Array) == "{}"
    @test tt(Array{Vector{T}} where {T}) == "{}"
    @static if VERSION >= v"1.11-"
        @test tt(GenericMemory) == "{}"
        @test tt(GenericMemory{:not_atomic, Vector{T}} where {T}) == "{}"
        @test tt(GenericMemoryRef) == "{}"
    end

    # Warm once on `_NoSpecTT1`, then walk unrelated element types and verify no new
    # `typetree_inner` specializations are compiled for Ptr / Array / GenericMemory / GenericMemoryRef.
    @test !isempty(tt(Ptr{_NoSpecTT1}))
    @test !isempty(tt(Vector{_NoSpecTT1}))

    ptr_m = which(Enzyme.typetree_inner, (Type{Ptr{Int}}, LLVM.Context, String, Enzyme.TypeTreeTable))
    generic_m = which(Enzyme.typetree_inner, (Type, LLVM.Context, String, Enzyme.TypeTreeTable))
    @static if VERSION < v"1.11-"
        cont_ms = (ptr_m, generic_m, which(Enzyme.typetree_inner, (Type{Vector{Int}}, LLVM.Context, String, Enzyme.TypeTreeTable)))
    else
        cont_ms = (
            ptr_m,
            generic_m,
            which(Enzyme.typetree_inner, (Type{Memory{Int}}, LLVM.Context, String, Enzyme.TypeTreeTable)),
            which(Enzyme.typetree_inner, (Type{MemoryRef{Int}}, LLVM.Context, String, Enzyme.TypeTreeTable)),
        )
    end
    before = [count(!isnothing, Base.specializations(m)) for m in cont_ms]

    @test !isempty(tt(Ptr{_NoSpecTT2}))
    @test !isempty(tt(Vector{_NoSpecTT2}))
    @test !isempty(tt(_NoSpecTT3))
    @test !isempty(tt(Vector{_NoSpecTT3}))

    after = [count(!isnothing, Base.specializations(m)) for m in cont_ms]
    @test after == before

    # `typetree_table` reuses the same table for matching (ctx, dl) and resets on change.
    ectx = Enzyme.EnzymeContext(Base.get_world_counter())
    t1 = Enzyme.typetree_table(ectx, ctx, dl)
    t2 = Enzyme.typetree_table(ectx, ctx, dl)
    @test t1 === t2
    t3 = Enzyme.typetree_table(ectx, ctx, dl * "-other")
    @test t3 !== t1
end
