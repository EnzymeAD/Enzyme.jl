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

@testset "enzyme_truetype of integer loads and stores" begin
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
        # integers only: nothing to say
        @test truetype_of(TruetypeLayout, off_n, 1, W) === nothing
        @test truetype_of(TruetypeLayout, off_n, 2, W) === nothing
        # the LLVM type already says it is a float
        @test truetype_of(TruetypeLayout, 0, 3) === nothing
        # the bytes of an inline Union of a float and an integer have no single type
        @test truetype_of(TruetypeUnionLayout, 0, 1) == "!{!\"Float@double\", $I 0}"
        @test truetype_of(TruetypeUnionLayout, 8, 2) === nothing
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

    # Julia's AllocOpt promotes a small inline `Memory{T}` to an alloca (keeping
    # `enzymejl_gc_alloc_rt`) and rewrites `julia.gc_loaded(mem, gep %mem, 16)` to
    # `julia.gc_loaded(null, gep %alloca, 16)`.
    function inline_memory_gep_test(@nospecialize(MT::Type), offset::Int; gc_loaded::Bool = false, from_arg::Bool = false, nbytes::Int = 8)
        mod = LLVM.Module("inline_mem")
        LLVM.datalayout!(mod, "e-i64:64-f64:64")
        i8 = LLVM.Int8Type()
        i64 = LLVM.Int64Type()
        ptrty = LLVM.PointerType(i8)
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), 10)
        T_derived = LLVM.PointerType(i8, 13)
        fn = if from_arg
            f = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue]))
            add_parmtype!(f, 1, MT, Enzyme.Compiler.GPUCompiler.MUT_REF)
            f
        else
            LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
        end
        val = LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
            base = if from_arg
                LLVM.addrspacecast!(B, LLVM.parameters(fn)[1], ptrty)
            else
                slot = LLVM.alloca!(B, LLVM.ArrayType(i64, 8))
                addr = string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(MT)))
                slot.metadata["enzymejl_gc_alloc_rt"] = LLVM.MDNode(LLVM.Metadata[LLVM.MDString(addr)])
                slot
            end
            gep = LLVM.gep!(B, i8, base, LLVM.Value[LLVM.ConstantInt(i64, offset)])
            v = if gc_loaded
                gcl_ty = LLVM.FunctionType(T_derived, [T_prjlvalue, ptrty])
                gcl = LLVM.Function(mod, "julia.gc_loaded", gcl_ty)
                LLVM.call!(B, gcl_ty, gcl, LLVM.Value[LLVM.null(T_prjlvalue), gep])
            else
                gep
            end
            LLVM.ret!(B)
            v
        end
        world = Base.get_world_counter()
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
        tyres = Enzyme.Compiler.abs_typeof(val, enzyme_ctx)
        entries = Enzyme.Compiler.memtransfer_entries(world, val, nbytes, enzyme_ctx, 0, 0)
        LLVM.dispose(mod)
        return tyres, entries
    end

    @testset "Inline stack-promoted GenericMemory data pointers" begin
        LLVM.Context() do ctx
            if fieldoffset(TruetypeIntFloat, 2) == 8 && sizeof(TruetypeIntFloat) == 16
                # Element-aligned offsets (>= 16) into a stack-promoted Memory{T}
                for gc_loaded in (false, true)
                    tyres, entries = inline_memory_gep_test(Memory{TruetypeIntFloat}, 16; gc_loaded)
                    @test tyres == (true, Ptr{TruetypeIntFloat}, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
                    @test entries == [(Enzyme.API.DT_Integer, 0)]

                    tyres, entries = inline_memory_gep_test(Memory{TruetypeIntFloat}, 32; gc_loaded)
                    @test tyres == (true, Ptr{TruetypeIntFloat}, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
                    @test entries == [(Enzyme.API.DT_Integer, 0)]
                end
                # Offset into the middle of an element: not a `Ptr{T}`, but memtransfer_entries knows the field
                tyres, entries = inline_memory_gep_test(Memory{TruetypeIntFloat}, 24)
                @test tyres[1] == false
                @test entries == [(Enzyme.API.DT_Double, 0)]
                # Offset into the 16-byte GenericMemory header is not inline element data
                tyres, entries = inline_memory_gep_test(Memory{TruetypeIntFloat}, 8)
                @test tyres[1] == false
                @test entries === nothing
                # Arbitrary (possibly non-inline) Memory argument may hold an owner pointer at offset 16
                tyres, entries = inline_memory_gep_test(Memory{TruetypeIntFloat}, 16; from_arg = true)
                @test tyres[1] == false
                @test entries === nothing
                # AtomicMemory, inline Union, and zero-sized elements are rejected
                @test inline_memory_gep_test(AtomicMemory{TruetypeIntFloat}, 16; gc_loaded = true)[1][1] == false
                @test inline_memory_gep_test(Memory{Union{Int, Float64}}, 16; gc_loaded = true)[1][1] == false
                @test inline_memory_gep_test(Memory{Nothing}, 16; gc_loaded = true)[1][1] == false
            end
            # Boxed (non-inline) elements are stored as pointers, not inline struct fields
            tyres, entries = inline_memory_gep_test(Memory{Vector{Float64}}, 16; nbytes = sizeof(Ptr{Cvoid}))
            @test tyres == (true, Ptr{Vector{Float64}}, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
            @test entries == [(Enzyme.API.DT_Pointer, 0)]
        end
    end
end

# End-to-end regression for Enzyme.jl#4440: overwriting a stack-promoted constant-filled
# vector whose fill loop unrolls to integer stores past `MaxIntOffset`.
function overwrite_filled_vec(p, init, ::Val{N}, X) where {N}
    v = init(N)
    @inbounds for i in 1:N
        v[i] = p[1] * X[i] + p[2]^2
    end
    return sum(abs2, v)
end

function overwrite_filled_view(p, ::Val{N}, X) where {N}
    v = ones(N)
    w = @view v[3:N]
    @inbounds for i in 1:length(w)
        w[i] = p[1] * X[i] + p[2]^2
    end
    return sum(abs2, w)
end

function overwrite_filled_tuple(p, ::Val{N}, X) where {N}
    v = fill((1.0, 7), N)
    @inbounds for i in 1:N
        v[i] = (p[1] * X[i] + p[2]^2, i)
    end
    s = 0.0
    @inbounds for i in 1:N
        s += v[i][1]^2
    end
    return s
end

@testset "Overwriting stack-promoted constant-filled vectors (#4440)" begin
    twos(n) = fill(2.0, n)
    ones32(n) = ones(Float32, n)
    for N in (36, 37)
        X = [sin(1.3i) for i in 1:N]
        p = [0.6, -0.9]
        v = p[1] .* X .+ p[2]^2
        ex = [2 * sum(v .* X), 4 * p[2] * sum(v)]
        for init in (zeros, ones, twos)
            d = zeros(2)
            @test_logs min_level = Base.CoreLogging.Warn autodiff(
                Reverse, Const(overwrite_filled_vec), Active, Duplicated(p, d), Const(init), Const(Val(N)), Const(X)
            )
            @test d ≈ ex
        end
        # Float32 variant
        X32 = Float32.(X)
        p32 = Float32.(p)
        v32 = p32[1] .* X32 .+ p32[2]^2
        ex32 = Float32[2 * sum(v32 .* X32), 4 * p32[2] * sum(v32)]
        d32 = zeros(Float32, 2)
        @test_logs min_level = Base.CoreLogging.Warn autodiff(
            Reverse, Const(overwrite_filled_vec), Active, Duplicated(p32, d32), Const(ones32), Const(Val(N)), Const(X32)
        )
        @test d32 ≈ ex32
        # View into stack-promoted filled vector
        Xw = X[1:(N - 2)]
        vw = p[1] .* Xw .+ p[2]^2
        exw = [2 * sum(vw .* Xw), 4 * p[2] * sum(vw)]
        dw = zeros(2)
        @test_logs min_level = Base.CoreLogging.Warn autodiff(
            Reverse, Const(overwrite_filled_view), Active, Duplicated(p, dw), Const(Val(N)), Const(X)
        )
        @test dw ≈ exw
        # Mixed tuple elements (N * 16 > MaxTypeOffset = 500)
        dt = zeros(2)
        @test_logs min_level = Base.CoreLogging.Warn autodiff(
            Reverse, Const(overwrite_filled_tuple), Active, Duplicated(p, dt), Const(Val(N)), Const(X)
        )
        @test dt ≈ ex
    end
end
