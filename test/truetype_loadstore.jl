using Enzyme, Test
import LLVM

# Loads and stores of non-float, non-pointer values (integers, aggregates, vectors)
# accessing the memory of a Julia object get the type of the bytes they access as
# `enzyme_truetype`, which does not depend on type analysis reaching their offset
# (EnzymeAD/Enzyme.jl#4142).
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

# A stack slot of Julia type `T`, with a store and a load of an integer of `bits` bits at
# byte `offset`, and a `double` store at byte 0.
function truetype_accesses(@nospecialize(T::Type), offset::Int, bits::Int)
    mod = LLVM.Module("truetype")
    fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
    i64 = LLVM.Int64Type()
    ity = LLVM.IntType(bits)
    insts = LLVM.IRBuilder() do B
        LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        slot = LLVM.alloca!(B, LLVM.ArrayType(i64, cld(sizeof(T), 8)))
        addr = string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(T)))
        slot.metadata["enzymejl_allocart"] = LLVM.MDNode(LLVM.Metadata[LLVM.MDString(addr)])
        bytes = LLVM.bitcast!(B, slot, LLVM.PointerType(LLVM.Int8Type()))
        at = LLVM.gep!(B, LLVM.Int8Type(), bytes, [LLVM.ConstantInt(i64, offset)])
        word = LLVM.bitcast!(B, at, LLVM.PointerType(ity))
        store = LLVM.store!(B, LLVM.ConstantInt(ity, 1), word)
        load = LLVM.load!(B, ity, word)
        dbl = LLVM.bitcast!(B, slot, LLVM.PointerType(LLVM.DoubleType()))
        fstore = LLVM.store!(B, LLVM.ConstantFP(LLVM.DoubleType(), 1.0), dbl)
        LLVM.ret!(B)
        (store, load, fstore)
    end
    return mod, insts
end

function truetype_of(@nospecialize(T::Type), offset::Int, which::Int, bits::Int = 64)
    world = Base.get_world_counter()
    enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
    mod, insts = truetype_accesses(T, offset, bits)
    found = Enzyme.Compiler.loadstore_entries(world, insts[which], LLVM.datalayout(mod), enzyme_ctx)
    res = found === nothing ? nothing :
        replace(string(Enzyme.Compiler.fullmd_entries_to_md(found)), r"^.*= " => "")
    LLVM.dispose(mod)
    return res
end

@testset "enzyme_truetype of loads and stores" begin
    LLVM.Context() do ctx
        # The offsets in the metadata have the type of `Int`. The offsets of the fields and
        # the size of a pointer depend on the platform.
        I = "i$(Sys.WORD_SIZE)"
        W = Sys.WORD_SIZE
        off_v = Int(fieldoffset(TruetypeLayout, 2))
        off_n = Int(fieldoffset(TruetypeLayout, 3))
        off_f = Int(fieldoffset(TruetypeLayout, 4))
        # the bits of a float, stored and loaded as an integer
        @test truetype_of(TruetypeLayout, 0, 1) == "!{!\"Float@double\", $I 0}"
        @test truetype_of(TruetypeLayout, 0, 2) == "!{!\"Float@double\", $I 0}"
        # a pointer field
        @test truetype_of(TruetypeLayout, off_v, 1, W) == "!{!\"Pointer\", $I 0}"
        # a float as wide as the access
        @test truetype_of(TruetypeLayout, off_f, 2, 32) == "!{!\"Float@float\", $I 0}"
        # a float narrower than the access. The other bytes of the access are padding.
        # There is no padding after the last field on 32-bit x86.
        if off_f + 8 <= sizeof(TruetypeLayout)
            @test truetype_of(TruetypeLayout, off_f, 2) == "!{!\"Float@float\", $I 0}"
        end
        # integer fields also get enzyme_truetype (needed past maxtypeoffset)
        @test truetype_of(TruetypeLayout, off_n, 1, W) == "!{!\"Integer\", $I 0}"
        @test truetype_of(TruetypeLayout, off_n, 2, W) == "!{!\"Integer\", $I 0}"
        # the LLVM type already says it is a float
        @test truetype_of(TruetypeLayout, 0, 3) === nothing
        # the bytes of an inline Union of a float and an integer have no single type
        @test truetype_of(TruetypeUnionLayout, 0, 1) == "!{!\"Float@double\", $I 0}"
        @test truetype_of(TruetypeUnionLayout, 8, 2) === nothing

        # aggregate (struct) loads and stores get enzyme_truetype too, including
        # storing a typed value into an untyped stack slot
        world = Base.get_world_counter()
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
        mod = LLVM.Module("truetype_agg")
        agg_ty = convert(LLVM.LLVMType, TruetypeLayout)
        fn = LLVM.Function(mod, "f_agg", LLVM.FunctionType(LLVM.VoidType(), [agg_ty]))
        push!(
            fn.parameter_attributes[1],
            LLVM.StringAttribute(
                "enzymejl_parmtype",
                string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(TruetypeLayout))),
            ),
        )
        push!(
            fn.parameter_attributes[1],
            LLVM.StringAttribute("enzymejl_parmtype_ref", string(UInt(Enzyme.Compiler.GPUCompiler.BITS_VALUE))),
        )
        agg_store, agg_load = LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
            untyped_slot = LLVM.alloca!(B, agg_ty)
            st = LLVM.store!(B, fn.parameters[1], untyped_slot)
            typed_slot = LLVM.alloca!(B, agg_ty)
            addr = string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(TruetypeLayout)))
            typed_slot.metadata["enzymejl_allocart"] = LLVM.MDNode(LLVM.Metadata[LLVM.MDString(addr)])
            ld = LLVM.load!(B, agg_ty, typed_slot)
            LLVM.ret!(B)
            (st, ld)
        end
        st_entries = Enzyme.Compiler.loadstore_entries(world, agg_store, LLVM.datalayout(mod), enzyme_ctx)
        ld_entries = Enzyme.Compiler.loadstore_entries(world, agg_load, LLVM.datalayout(mod), enzyme_ctx)
        expected_agg = "!{!\"Float@double\", $I 0, !\"Pointer\", $I $off_v, !\"Integer\", $I $off_n, !\"Float@float\", $I $off_f}"
        @test st_entries !== nothing
        @test ld_entries !== nothing
        @test replace(string(Enzyme.Compiler.fullmd_entries_to_md(st_entries)), r"^.*= " => "") == expected_agg
        @test replace(string(Enzyme.Compiler.fullmd_entries_to_md(ld_entries)), r"^.*= " => "") == expected_agg
        LLVM.dispose(mod)
    end
end

# A load from a GEP with a dynamic index into the elements of `T`. `trailing` are the
# constant indices after the dynamic one, into the LLVM type `srcty_fn()`. With
# `gc_loaded = false`, the base is an argument of type `Ptr{T}`. With `gc_loaded = true`,
# it is `julia.gc_loaded(mem, ptr)` with an argument `mem` of type `Memory{T}` and an
# argument `ptr` of no known type.
struct TruetypeIntFloat
    a::Int64
    b::Float64
end

function add_parmtype!(fn::LLVM.Function, i::Int, @nospecialize(T::Type), cc)
    addr = string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(T)))
    push!(LLVM.parameter_attributes(fn)[i], LLVM.StringAttribute("enzymejl_parmtype", addr))
    push!(LLVM.parameter_attributes(fn)[i], LLVM.StringAttribute("enzymejl_parmtype_ref", string(UInt(cc))))
    return
end

function dynamic_gep_load(@nospecialize(T::Type), srcty_fn, trailing::Vector{Int}, gc_loaded::Bool)
    mod = LLVM.Module("dyngep")
    LLVM.datalayout!(mod, "e-i64:64-f64:64")
    i64 = LLVM.Int64Type()
    ptrty = LLVM.PointerType(LLVM.Int8Type())
    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), 10)
    T_derived = LLVM.PointerType(LLVM.Int8Type(), 11)
    cc = Enzyme.Compiler.GPUCompiler
    if gc_loaded
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue, ptrty, i64]))
        add_parmtype!(fn, 1, Memory{T}, cc.MUT_REF)
    else
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType(), [ptrty, i64]))
        add_parmtype!(fn, 1, Ptr{T}, cc.BITS_VALUE)
    end
    params = LLVM.parameters(fn)
    load = LLVM.IRBuilder() do B
        LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        if gc_loaded
            gcl_ty = LLVM.FunctionType(T_derived, [T_prjlvalue, ptrty])
            gcl = LLVM.Function(mod, "julia.gc_loaded", gcl_ty)
            data = LLVM.call!(B, gcl_ty, gcl, LLVM.Value[params[1], params[2]])
        else
            data = params[1]
        end
        srcty = srcty_fn()
        base = LLVM.bitcast!(B, data, LLVM.PointerType(srcty, LLVM.addrspace(LLVM.value_type(data))))
        idx = LLVM.Value[params[end]]
        for t in trailing
            push!(idx, LLVM.ConstantInt(LLVM.Int32Type(), t))
        end
        at = LLVM.gep!(B, srcty, base, idx)
        word = LLVM.bitcast!(B, at, LLVM.PointerType(i64, LLVM.addrspace(LLVM.value_type(at))))
        load = LLVM.load!(B, i64, word)
        LLVM.ret!(B)
        load
    end
    return mod, load
end

# The truetype entries of the 8 bytes that the load reads, or `nothing`.
function dynamic_gep_entries(@nospecialize(T::Type), srcty_fn, trailing::Vector{Int}, gc_loaded::Bool)
    world = Base.get_world_counter()
    enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
    mod, load = dynamic_gep_load(T, srcty_fn, trailing, gc_loaded)
    res = Enzyme.Compiler.memtransfer_entries(world, load.operands[1], 8, enzyme_ctx, 0, 0)
    LLVM.dispose(mod)
    return res
end

intfloat_llvm_type() = LLVM.StructType([LLVM.Int64Type(), LLVM.DoubleType()])
i8_llvm_type() = LLVM.Int8Type()

@testset "Truetype of loads at a dynamic index" begin
    LLVM.Context() do ctx
        if fieldoffset(TruetypeIntFloat, 2) == 8 && sizeof(TruetypeIntFloat) == 16
            for gc_loaded in (VERSION >= v"1.11-" ? (false, true) : (false,))
                # `gep {i64, double}, %p, i64 %i, i32 0` reads the integer field
                @test dynamic_gep_entries(TruetypeIntFloat, intfloat_llvm_type, [0], gc_loaded) ==
                    [(Enzyme.API.DT_Integer, 0)]
                # `gep {i64, double}, %p, i64 %i, i32 1` reads the float field
                @test dynamic_gep_entries(TruetypeIntFloat, intfloat_llvm_type, [1], gc_loaded) ==
                    [(Enzyme.API.DT_Double, 0)]
                # `gep i8, %p, i64 %i` does not move by whole elements
                @test dynamic_gep_entries(TruetypeIntFloat, i8_llvm_type, Int[], gc_loaded) === nothing
            end
        end
    end
end

@static if VERSION >= v"1.11-"
    # The data pointer of `julia.gc_loaded(mem, ptr)` points to an element of `mem`.
    function gc_loaded_type(@nospecialize(MT::Type))
        mod = LLVM.Module("gcloaded")
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), 10)
        ptrty = LLVM.PointerType(LLVM.Int8Type())
        T_derived = LLVM.PointerType(LLVM.Int8Type(), 11)
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue, ptrty]))
        add_parmtype!(fn, 1, MT, Enzyme.Compiler.GPUCompiler.MUT_REF)
        gcl_ty = LLVM.FunctionType(T_derived, [T_prjlvalue, ptrty])
        gcl = LLVM.Function(mod, "julia.gc_loaded", gcl_ty)
        call = LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
            call = LLVM.call!(B, gcl_ty, gcl, LLVM.Value[LLVM.parameters(fn)...])
            LLVM.ret!(B)
            call
        end
        world = Base.get_world_counter()
        res = Enzyme.Compiler.abs_typeof(call, Enzyme.Compiler.EnzymeContext(world))
        LLVM.dispose(mod)
        return res
    end

    @testset "abs_typeof of julia.gc_loaded" begin
        LLVM.Context() do ctx
            @test gc_loaded_type(Memory{TruetypeIntFloat}) ==
                (true, Ptr{TruetypeIntFloat}, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
            # The elements of an AtomicMemory can carry a lock
            @test gc_loaded_type(AtomicMemory{TruetypeIntFloat})[1] == false
            # The selector bytes of an inline Union follow the elements
            @test gc_loaded_type(Memory{Union{Int, Float64}})[1] == false
        end
    end
end
