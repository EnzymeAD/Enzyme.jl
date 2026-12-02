using Enzyme, Test
import LLVM

# Integer loads and stores of the memory of a Julia object get the type of the bytes
# they access as `enzyme_truetype`, which does not depend on type analysis reaching
# their offset (EnzymeAD/Enzyme.jl#4142).
struct TruetypeLayout
    x::Float64
    v::Vector{Float64}
    n::Int
    f::Float32
end
struct TruetypeUnionLayout
    x::Float64
    u::Union{Float64, Int}
end

# A stack slot of Julia type `T`, with an `i64` store and an `i64` load at byte `offset`
# and a `double` store at byte 0.
function truetype_accesses(@nospecialize(T::Type), offset::Int)
    mod = LLVM.Module("truetype")
    fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
    i64 = LLVM.Int64Type()
    insts = LLVM.IRBuilder() do B
        LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        slot = LLVM.alloca!(B, LLVM.ArrayType(i64, cld(sizeof(T), 8)))
        addr = string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(T)))
        slot.metadata["enzymejl_allocart"] = LLVM.MDNode(LLVM.Metadata[LLVM.MDString(addr)])
        bytes = LLVM.bitcast!(B, slot, LLVM.PointerType(LLVM.Int8Type()))
        at = LLVM.gep!(B, LLVM.Int8Type(), bytes, [LLVM.ConstantInt(i64, offset)])
        word = LLVM.bitcast!(B, at, LLVM.PointerType(i64))
        store = LLVM.store!(B, LLVM.ConstantInt(i64, 1), word)
        load = LLVM.load!(B, i64, word)
        dbl = LLVM.bitcast!(B, slot, LLVM.PointerType(LLVM.DoubleType()))
        fstore = LLVM.store!(B, LLVM.ConstantFP(LLVM.DoubleType(), 1.0), dbl)
        LLVM.ret!(B)
        (store, load, fstore)
    end
    return mod, insts
end

function truetype_of(@nospecialize(T::Type), offset::Int, which::Int)
    world = Base.get_world_counter()
    enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
    mod, insts = truetype_accesses(T, offset)
    found = Enzyme.Compiler.loadstore_entries(world, insts[which], LLVM.datalayout(mod), enzyme_ctx)
    res = found === nothing ? nothing :
        replace(string(Enzyme.Compiler.fullmd_entries_to_md(found)), r"^.*= " => "")
    LLVM.dispose(mod)
    return res
end

@testset "enzyme_truetype of integer loads and stores" begin
    LLVM.Context() do ctx
        # the bits of a float, stored and loaded as an integer
        @test truetype_of(TruetypeLayout, 0, 1) == "!{!\"Float@double\", i64 0}"
        @test truetype_of(TruetypeLayout, 0, 2) == "!{!\"Float@double\", i64 0}"
        # a pointer field
        @test truetype_of(TruetypeLayout, 8, 1) == "!{!\"Pointer\", i64 0}"
        # a float narrower than the access
        @test truetype_of(TruetypeLayout, 24, 2) == "!{!\"Float@float\", i64 0}"
        # integers only: nothing to say
        @test truetype_of(TruetypeLayout, 16, 1) === nothing
        @test truetype_of(TruetypeLayout, 16, 2) === nothing
        # the LLVM type already says it is a float
        @test truetype_of(TruetypeLayout, 0, 3) === nothing
        # the bytes of an inline Union of a float and an integer have no single type
        @test truetype_of(TruetypeUnionLayout, 0, 1) == "!{!\"Float@double\", i64 0}"
        @test truetype_of(TruetypeUnionLayout, 8, 2) === nothing
    end
end
