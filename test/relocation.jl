using Enzyme, Test
using LLVM, LinearAlgebra, Libdl
import GPUCompiler

# How a Julia object referenced by generated code reaches Enzyme differs between GPUCompiler
# majors: 1.x bakes the host address into the `julia.constgv` slot, 2.x keeps the slot symbolic
# until it is resolved. Enzyme must end up with the host address either way.
#
# These tests cover a toplevel job, whose references `emit_llvm` already resolves. The non-toplevel
# case, where Enzyme resolves a deferred job's references itself, is the "Nested Type Error"
# testset in test/basic.jl.

abstract type RelocAbs end
struct RelocConst{T} <: RelocAbs
    σ::T
end

const RELOC_KEEP = Any[]

function reloc_stores_constant(x)
    dists = RelocAbs[RelocConst{Float64}(1.0)]
    push!(RELOC_KEEP, dists)
    return @inbounds dists[1].σ
end

# A constant that differentiated host code stores into GC-tracked memory must be the real heap
# object (a module-resident replica would make the collector fault on its mark bits).
@testset "constant global survives GC" begin
    empty!(RELOC_KEEP)
    res = autodiff(ForwardWithPrimal, Const(reloc_stores_constant), Duplicated{Float64}, Duplicated(2.7, 3.1))
    @test res[1] == 0.0
    @test res[2] == 1.0

    stored = RELOC_KEEP[1][1]
    @test stored === RelocConst{Float64}(1.0)
    GC.gc(true)
    @test RELOC_KEEP[1][1] === RelocConst{Float64}(1.0)
    empty!(RELOC_KEEP)
end

# The module GPUCompiler 2.x hands Enzyme for a job compiled on behalf of another keeps its slots
# symbolic until the requesting job lowers them, so they are declarations when Enzyme validates
# the module. Folding a load of one takes the object from the recorded values, and inserts a
# global named after it: no address goes into the module.
@static if Enzyme.Compiler.HAS_GPUCOMPILER_2
    @testset "constant-load folding of a symbolic slot" begin
        world = Base.get_world_counter()
        mi = Enzyme.Compiler.my_methodinstance(Forward, typeof(reloc_stores_constant), Tuple{Float64}, world)
        config = GPUCompiler.CompilerConfig(
            Enzyme.Compiler.DefaultCompilerTarget(),
            Enzyme.Compiler.PrimalCompilerParams(Enzyme.API.DEM_ForwardMode);
            kernel = false, libraries = true, toplevel = false, optimize = false,
            cleanup = false, only_entry = false, validate = false, entry_abi = :specfunc,
        )
        job = GPUCompiler.CompilerJob(mi, config, world)
        GPUCompiler.JuliaContext() do _
            GPUCompiler.prepare_job!(job)
            mod, meta = GPUCompiler.emit_llvm(job)
            slots = Set(rec.name for rec in meta.relocations.records)
            enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
            Enzyme.Compiler.record_julia_values!(enzyme_ctx, job, meta)
            nchecked = 0
            for f in mod.functions, bb in f.blocks, inst in bb.instructions
                isa(inst, LLVM.LoadInst) || continue
                gv = inst.operands[1]
                isa(gv, LLVM.GlobalVariable) && gv.name in slots || continue
                gv.initializer === nothing || continue
                for u in inst.uses
                    user = u.user
                    isa(user, LLVM.Instruction) || continue
                    T = user.value_type
                    isa(T, LLVM.PointerType) && T.addrspace == Enzyme.Compiler.Tracked || continue
                    folded = Enzyme.Compiler.try_replace_constant_load!(user, enzyme_ctx; do_replace = false)
                    folded === user && continue # e.g. a mutable object, which is not folded
                    @test startswith(folded.name, "ejl_inserted")
                    legal, val = Enzyme.Compiler.absint(folded, enzyme_ctx)
                    @test legal
                    addr = UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), val))
                    @test !occursin(string(addr), folded.name)
                    nchecked += 1
                end
            end
            # Only Julia 1.11+ emits the slots as declarations.
            GPUCompiler.supports_relocatable_ir() && @test nchecked > 0
        end
    end
end

# The device module of a derivative refers to Julia values through `ejl_` globals, which only the
# host JIT resolves. GPUCompiler 2.x is handed a slot and a relocation record for each instead.
# (GPUCompiler 1.x, which resolves nothing, gets the address; see test/absint.jl.)
@testset "Julia-value globals in a device module" begin
    LLVM.Context() do ctx
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Enzyme.Compiler.Tracked)
        T_int8 = LLVM.Int8Type()
        mod = LLVM.Module("device")
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        key = Enzyme.insert_julia_value!(enzyme_ctx, RelocConst{Float64})
        gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * key, Enzyme.Compiler.Tracked)

        fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.Int1Type(), [T_prjlvalue, LLVM.Int1Type()]))
        LLVM.IRBuilder() do B
            entry, other, join = (LLVM.BasicBlock(fn, n) for n in ("entry", "other", "join"))
            LLVM.position!(B, LLVM.at_end(entry))
            LLVM.br!(B, fn.parameters[2], join, other)
            LLVM.position!(B, LLVM.at_end(other))
            LLVM.br!(B, join)
            LLVM.position!(B, LLVM.at_end(join))
            # Used directly, through a phi, and through constant expressions.
            phi = LLVM.phi!(B, T_prjlvalue)
            append!(phi.incoming, [(gv, entry), (fn.parameters[1], other)])
            # Typed pointers (Julia 1.10, or a context without opaque pointers) want the casts.
            bytes = LLVM.const_bitcast(gv, LLVM.PointerType(T_int8, Enzyme.Compiler.Tracked))
            field = LLVM.const_inbounds_gep(T_int8, bytes, [LLVM.ConstantInt(Int64(8))])
            field = LLVM.bitcast!(B, field, LLVM.PointerType(T_prjlvalue, Enzyme.Compiler.Tracked))
            loaded = LLVM.load!(B, T_prjlvalue, LLVM.addrspacecast!(B, field, LLVM.PointerType(T_prjlvalue, Enzyme.Compiler.Derived)))
            same = LLVM.icmp!(B, LLVM.API.LLVMIntEQ, phi, loaded)
            LLVM.ret!(B, LLVM.and!(B, same, LLVM.icmp!(B, LLVM.API.LLVMIntEQ, fn.parameters[1], gv)))
        end
        @test LLVM.verify(mod) === nothing

        @static if Enzyme.Compiler.HAS_GPUCOMPILER_2
            relocs = GPUCompiler.Relocations()
            Enzyme.Compiler.relocate_julia_value_globals!(mod, relocs, enzyme_ctx.inserted_values, "job")
            @test LLVM.verify(mod) === nothing
            @test !haskey(mod.globals, "ejl_" * key)
            slot_name = "ejl_slot_" * GPUCompiler.safe_name(key) * "_job"
            @test haskey(mod.globals, slot_name)
            @test (mod.globals[slot_name]).initializer === nothing
            rec = only(relocs.records)
            @test rec.name == slot_name
            @test rec.target isa GPUCompiler.JuliaValueRef
            @test rec.target.value === RelocConst{Float64}
            # No address of the value is left in the module.
            addr = string(UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), RelocConst{Float64})))
            @test !occursin(addr, string(mod))
        end
        LLVM.dispose(mod)
    end
end

# Each compilation counts its inserted values from one, so two derivatives can use one key for
# two different values. A kernel links the device modules of all the derivatives that it
# requested. The namespace of the job in the name of the slot keeps the slots apart.
function reloc_device_module(name::String, @nospecialize(val), namespace::String)
    T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Enzyme.Compiler.Tracked)
    enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
    key = Enzyme.insert_julia_value!(enzyme_ctx, val)
    mod = LLVM.Module(name)
    gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * key, Enzyme.Compiler.Tracked)
    fn = LLVM.Function(mod, name, LLVM.FunctionType(LLVM.Int1Type(), [T_prjlvalue]))
    LLVM.IRBuilder() do B
        LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        LLVM.ret!(B, LLVM.icmp!(B, LLVM.API.LLVMIntEQ, fn.parameters[1], gv))
    end
    relocs = GPUCompiler.Relocations()
    Enzyme.Compiler.relocate_julia_value_globals!(mod, relocs, enzyme_ctx.inserted_values, namespace)
    return key, mod, relocs
end

@static if Enzyme.Compiler.HAS_GPUCOMPILER_2
    @testset "Julia-value slots of two derivatives in one kernel" begin
        LLVM.Context() do ctx
            key1, mod1, relocs1 = reloc_device_module("f1", RelocConst{Float64}, "job1")
            key2, mod2, relocs2 = reloc_device_module("f2", RelocConst{Float32}, "job2")
            @test key1 == key2
            kernel = LLVM.Module("kernel")
            kernel_relocs = GPUCompiler.Relocations()
            GPUCompiler.link_relocatable!(kernel, kernel_relocs, mod1, relocs1)
            GPUCompiler.link_relocatable!(kernel, kernel_relocs, mod2, relocs2)
            @test LLVM.verify(kernel) === nothing
            targets = Dict(rec.name => rec.target.value for rec in kernel_relocs.records)
            slot1 = "ejl_slot_" * GPUCompiler.safe_name(key1) * "_job1"
            slot2 = "ejl_slot_" * GPUCompiler.safe_name(key2) * "_job2"
            @test targets == Dict(slot1 => RelocConst{Float64}, slot2 => RelocConst{Float32})
            @test haskey(kernel.globals, slot1)
            @test haskey(kernel.globals, slot2)
            LLVM.dispose(kernel)
        end
    end
end

# In device code GPUCompiler 2.x gives an `isbits` value a box in the module instead of the
# address of a host one, `{header, bytes}`, and points the slot at the bytes: no relocation record
# names the value. Analysis reads it out of the box; the type is the header's small type tag, or,
# for a type without one, the target of the header's relocation record.
@testset "absint reads a materialized box" begin
    LLVM.Context() do ctx
        W = sizeof(Int)
        T_word = LLVM.IntType(8W)
        T_i8 = LLVM.Int8Type()
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_pjlvalue = LLVM.PointerType(T_jlvalue)
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Enzyme.Compiler.Tracked)
        mod = LLVM.Module("device")
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
        B = LLVM.IRBuilder()
        LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        function boxed_slot(name, hdr::UInt, val)
            bytes = collect(reinterpret(UInt8, [val]))
            init = LLVM.ConstantStruct([LLVM.ConstantInt(T_word, hdr), LLVM.ConstantDataArray(T_i8, bytes)])
            box = LLVM.GlobalVariable(mod, init.value_type, name * "_box")
            box.initializer = init
            box.constant = true
            payload = LLVM.const_gep(init.value_type, box, LLVM.Constant[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(1))])
            slot = LLVM.GlobalVariable(mod, T_pjlvalue, name)
            slot.initializer = LLVM.const_pointercast(payload, T_pjlvalue)
            slot.constant = true
            slot.metadata["julia.constgv"] = LLVM.MDNode(LLVM.Metadata[])
            load = LLVM.addrspacecast!(B, LLVM.load!(B, T_pjlvalue, slot), T_prjlvalue)
            return slot, load
        end
        # The header of a boxed `Int64`: its small type tag.
        boxed = Ref{Any}(Int64(7))
        tag = GC.@preserve boxed unsafe_load(Ptr{UInt}(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), boxed[]) - W)) & ~UInt(15)
        int_slot, int_load = boxed_slot("int_slot", tag, Int64(7))
        float_slot, float_load = boxed_slot("float_slot", UInt(0), 2.5)
        LLVM.ret!(B)
        LLVM.dispose(B)

        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        @test Enzyme.Compiler.julia_value_of_slot(int_slot, enzyme_ctx) == Some{Any}(Int64(7))
        @test Enzyme.Compiler.absint(int_load, enzyme_ctx) == (true, Int64(7))
        # No host address stands for the value: the load is not folded.
        @test Enzyme.Compiler.try_replace_constant_load!(int_load, enzyme_ctx; do_replace = false) === int_load
        # A type without a small tag needs the header's relocation record.
        @test Enzyme.Compiler.julia_value_of_slot(float_slot, enzyme_ctx) === nothing
        @static if Enzyme.Compiler.HAS_GPUCOMPILER_2
            relocs = GPUCompiler.Relocations()
            GPUCompiler.add_relocation!(relocs, GPUCompiler.InteriorSite, "float_slot_box", 0, GPUCompiler.JuliaValueRef(Float64))
            push!(enzyme_ctx.relocations, relocs)
            @test Enzyme.Compiler.julia_value_of_slot(float_slot, enzyme_ctx) == Some{Any}(2.5)
            @test Enzyme.Compiler.absint(float_load, enzyme_ctx) == (true, 2.5)
        end
        LLVM.dispose(mod)
    end
end

# An `InlineABI` thunk compiled while an image is generated (a package image, or the output of
# `juliac`) can end up in the image, so its code must hold no address of the process that
# compiled it. `prepare_aot_inline_values!` makes the code load each such address from a slot,
# which the `llvmcall` of the thunk fills where the code runs: with a Julia value that Julia
# relocates, as a value of the module of the `llvmcall` where Julia binds those and as an
# argument that the thunk holds otherwise, or with what `cglobal` resolves.

# The steps of that on modules built by hand.
@testset "slots in place of the addresses of a process" begin
    Compiler = Enzyme.Compiler
    LLVM.Context() do ctx
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_pjlvalue = LLVM.PointerType(T_jlvalue)
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Compiler.Tracked)
        T_i8 = LLVM.Int8Type()
        T_i32 = LLVM.Int32Type()
        T_word = LLVM.IntType(8 * sizeof(Int))
        T_fn = LLVM.FunctionType(LLVM.VoidType())
        # The address `ptr` written into the code, as a pointer to a `T`.
        address(ptr, T) = LLVM.const_inttoptr(LLVM.ConstantInt(T_word, UInt(ptr)), LLVM.PointerType(T))
        function entry_builder(fn)
            B = LLVM.IRBuilder()
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
            return B
        end

        # A global that stands for a Julia value, in an aggregate that a phi takes from two
        # edges of one block and from another block.
        mod = LLVM.Module("aggregate")
        g = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_value", Compiler.Tracked)
        agg1 = LLVM.ConstantStruct(LLVM.Constant[g, LLVM.ConstantInt(T_i32, 1)])
        agg2 = LLVM.ConstantStruct(LLVM.Constant[g, LLVM.ConstantInt(T_i32, 2)])
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(agg1.value_type, LLVM.LLVMType[T_i32]))
        entry = LLVM.BasicBlock(fn, "entry")
        other = LLVM.BasicBlock(fn, "other")
        merge = LLVM.BasicBlock(fn, "merge")
        B = LLVM.IRBuilder()
        LLVM.position!(B, LLVM.at_end(entry))
        sw = LLVM.switch!(B, fn.parameters[1], other, 2)
        LLVM.API.LLVMAddCase(sw, LLVM.ConstantInt(T_i32, 0), merge)
        LLVM.API.LLVMAddCase(sw, LLVM.ConstantInt(T_i32, 1), merge)
        LLVM.position!(B, LLVM.at_end(other))
        LLVM.br!(B, merge)
        LLVM.position!(B, LLVM.at_end(merge))
        phi = LLVM.phi!(B, agg1.value_type)
        append!(phi.incoming, [(agg1, entry), (agg1, entry), (agg2, other)])
        LLVM.ret!(B, phi)
        LLVM.dispose(B)
        Compiler.replace_global_with_slot!(g, LLVM.GlobalVariable(mod, T_pjlvalue, "slot"))
        LLVM.verify(mod)
        @test !haskey(mod.globals, "ejl_value")
        # One load at the end of each block that the phi takes a value from.
        @test count(inst -> inst isa LLVM.LoadInst, entry.instructions) == 1
        @test count(inst -> inst isa LLVM.LoadInst, other.instructions) == 1
        @test count(inst -> inst isa LLVM.InsertValueInst, entry.instructions) == 1
        LLVM.dispose(mod)

        # A Julia value by its address, which is what `unsafe_to_llvm` writes for a value
        # without a name.
        mod = LLVM.Module("value")
        val = Ref(2.5)
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(T_prjlvalue))
        B = entry_builder(fn)
        LLVM.ret!(B, LLVM.const_addrspacecast(address(pointer_from_objref(val), T_jlvalue), T_prjlvalue))
        LLVM.dispose(B)
        slots = Compiler.AOTValueSlots(mod)
        Compiler.relocate_baked_values!(slots)
        LLVM.verify(mod)
        @test length(slots.values) == 1 && slots.values[1] === val
        @test haskey(mod.globals, Compiler.aot_value_slot_name(1))
        Compiler.check_aot_inline_module(mod)
        LLVM.dispose(mod)

        # Where Julia binds the values of a module to its code, the slot of a value holds its
        # address until `enzyme_call` hands the values to Julia, which it finds by the text of
        # the module.
        mod = LLVM.Module("bound")
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(T_pjlvalue))
        B = entry_builder(fn)
        slots = Compiler.AOTValueSlots(mod)
        LLVM.ret!(B, LLVM.load!(B, T_pjlvalue, Compiler.aot_value_slot!(slots, val)))
        LLVM.dispose(B)
        Compiler.mark_aot_value_slots!(mod, slots.values)
        LLVM.verify(mod)
        text = Symbol(string(mod))
        @test occursin(string(UInt(pointer_from_objref(val))), String(text))
        LLVM.dispose(mod)
        # A process that did not compile the module has its text and not its values.
        mod = parse(LLVM.Module, String(text))
        @test_throws "compiled into an image" Compiler.bound_aot_values!(mod, text, :f)
        LLVM.dispose(mod)
        mod = parse(LLVM.Module, String(text))
        @lock Compiler.aot_module_values_lock Compiler.aot_module_values[text] = slots.values
        @test Compiler.bound_aot_values!(mod, text, :f) === (val,)
        @lock Compiler.aot_module_values_lock delete!(Compiler.aot_module_values, text)
        LLVM.verify(mod)
        @test !haskey(mod.globals, Compiler.aot_value_slot_name(1))
        @test LLVM.isdeclaration(mod.globals["llvmcall_jl_global_0"])
        Compiler.check_aot_inline_module(mod)
        # A module without a value has nothing to bind, in any process.
        @test Compiler.bound_aot_values!(mod, text, :f) === nothing
        LLVM.dispose(mod)

        # A call into a library, by the name of the library or by the address of that name:
        # Julia gives the addresses 0 to 3 to the process and to its own libraries.
        blasfunc = String(LinearAlgebra.BLAS.@blasfunc(dscal_))
        blaslib = basename(Libdl.dlpath(Libdl.dlopen(LinearAlgebra.BLAS.libblastrampoline)))
        mod = LLVM.Module("library")
        fn = LLVM.Function(mod, "f", T_fn)
        B = entry_builder(fn)
        for name in ("ejlptr\$jl_gc_enable\$0", "ejlptr\$jl_gc_enable\$2", "ejlstr\$$blasfunc\$$blaslib")
            LLVM.call!(B, T_fn, LLVM.Function(mod, name, T_fn))
        end
        LLVM.ret!(B)
        LLVM.dispose(B)
        slots = Compiler.AOTValueSlots(mod)
        Compiler.relocate_library_symbols!(slots)
        LLVM.verify(mod)
        @test [(sym, lib) for (_, sym, lib) in Compiler.aot_symbol_slots(mod)] == [(:jl_gc_enable, ""), (Symbol(blasfunc), blaslib)]
        @test all(f -> !startswith(f.name, "ejl"), collect(mod.functions))
        LLVM.dispose(mod)

        # A global of Julia's runtime by its name.
        mod = LLVM.Module("global")
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(T_pjlvalue))
        B = entry_builder(fn)
        LLVM.ret!(B, LLVM.load!(B, T_pjlvalue, LLVM.GlobalVariable(mod, T_pjlvalue, "jl_nothing")))
        LLVM.dispose(B)
        slots = Compiler.AOTValueSlots(mod)
        Compiler.relocate_c_globals!(slots)
        LLVM.verify(mod)
        @test !haskey(mod.globals, "jl_nothing")
        @test [(sym, lib) for (_, sym, lib) in Compiler.aot_symbol_slots(mod)] == [(:jl_nothing, "")]
        LLVM.dispose(mod)

        # The addresses that Julia's code generator and `restore_lookups` write into the
        # code: a function of Julia's runtime and one of another library, and a place in a
        # global of the runtime.
        gc_enable = cglobal(:jl_gc_enable)
        blas = Libdl.dlsym(Libdl.dlopen(blaslib), blasfunc)
        options = cglobal(:jl_options)
        mod = LLVM.Module("address")
        fn = LLVM.Function(mod, "f", T_fn)
        B = entry_builder(fn)
        LLVM.call!(B, T_fn, address(gc_enable, T_fn))
        LLVM.call!(B, T_fn, address(blas, T_fn))
        LLVM.load!(B, T_i8, address(options + 1, T_i8))
        LLVM.ret!(B)
        LLVM.dispose(B)
        @test_throws "only the process compiling it has" Compiler.check_aot_inline_module(mod)
        slots = Compiler.AOTValueSlots(mod)
        Compiler.relocate_c_addresses!(slots)
        LLVM.verify(mod)
        Compiler.check_aot_inline_module(mod)
        resolved = Set(Compiler.c_symbol_address(String(sym), lib) for (_, sym, lib) in Compiler.aot_symbol_slots(mod))
        @test resolved == Set([gc_enable, blas, options])
        LLVM.dispose(mod)

        # PE32+ in-memory export table resolution (used on Windows): exact match, offset into
        # a preceding symbol, and skipping forwarded exports pointing inside the export table.
        pe = zeros(UInt8, 0x0300)
        pe_u16!(off, v) = unsafe_store!(Ptr{UInt16}(pointer(pe) + off), UInt16(v))
        pe_u32!(off, v) = unsafe_store!(Ptr{UInt32}(pointer(pe) + off), UInt32(v))
        pe_str!(off, s) = copyto!(pe, off + 1, Vector{UInt8}(s * "\0"), 1, ncodeunits(s) + 1)
        GC.@preserve pe begin
            pe_u16!(0x00, 0x5a4d) # MZ
            pe_u32!(0x3c, 0x40)   # e_lfanew
            pe_u32!(0x40, 0x00004550) # PE\0\0
            pe_u16!(0x40 + 20, 0x80)  # SizeOfOptionalHeader
            opt = 0x40 + 24
            pe_u16!(opt, 0x020b)        # PE32+
            pe_u32!(opt + 56, length(pe)) # SizeOfImage
            pe_u32!(opt + 108, 1)       # NumberOfRvaAndSizes
            pe_u32!(opt + 112, 0x0100)   # Export RVA
            pe_u32!(opt + 116, 0x80)    # Export Size (0x100..0x180)
            exp = 0x0100
            pe_u32!(exp + 20, 3) # NumberOfFunctions
            pe_u32!(exp + 24, 3) # NumberOfNames
            pe_u32!(exp + 28, 0x0180) # AddressOfFunctions
            pe_u32!(exp + 32, 0x0190) # AddressOfNames
            pe_u32!(exp + 36, 0x01a0) # AddressOfNameOrdinals
            pe_u32!(0x0180, 0x0200) # ord 0 -> foo
            pe_u32!(0x0184, 0x0130) # ord 1 -> forwarded string inside export dir
            pe_u32!(0x0188, 0x0240) # ord 2 -> bar
            pe_u32!(0x0190, 0x01b0) # "foo"
            pe_u32!(0x0194, 0x01b8) # "fwd"
            pe_u32!(0x0198, 0x01c0) # "bar"
            pe_u16!(0x01a0, 0)
            pe_u16!(0x01a2, 1)
            pe_u16!(0x01a4, 2)
            pe_str!(0x0130, "OTHER.fwd")
            pe_str!(0x01b0, "foo")
            pe_str!(0x01b8, "fwd")
            pe_str!(0x01c0, "bar")
            base = Ptr{Cvoid}(pointer(pe))
            @test Compiler.pe_export_symbol(base, base + 0x0200) == ("foo", 0)
            @test Compiler.pe_export_symbol(base, base + 0x0205) == ("foo", 5)
            @test Compiler.pe_export_symbol(base, base + 0x0240) == ("bar", 0)
            @test Compiler.pe_export_symbol(base, base + 0x0130) === nothing
            @test Compiler.pe_export_symbol(base, base + 0x01f0) === nothing
        end

        # An address that is no symbol of a library stays, and the module is refused.
        mod = LLVM.Module("unknown")
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(T_i8))
        B = entry_builder(fn)
        GC.@preserve val begin
            LLVM.ret!(B, LLVM.load!(B, T_i8, address(pointer_from_objref(val), T_i8)))
            LLVM.dispose(B)
            slots = Compiler.AOTValueSlots(mod)
            Compiler.relocate_c_addresses!(slots)
            @test length(Compiler.baked_addresses(mod, false)) == 1
            @test_throws "only the process compiling it has" Compiler.check_aot_inline_module(mod)
        end
        LLVM.dispose(mod)

        # Public `jl_*` trampoline declarations are rewritten to `ijl_*` (both renaming and
        # merging into an existing `ijl_*` declaration).
        T_pr12 = LLVM.PointerType(T_jlvalue, 12)
        T_throw = LLVM.FunctionType(LLVM.VoidType(), LLVM.LLVMType[T_pr12])
        mod = LLVM.Module("internalize_rename")
        fn = LLVM.Function(mod, "f", T_throw)
        B = entry_builder(fn)
        LLVM.call!(B, T_throw, LLVM.Function(mod, "jl_throw", T_throw), LLVM.Value[fn.parameters[1]])
        LLVM.ret!(B)
        LLVM.dispose(B)
        Compiler.internalize_julia_functions!(mod)
        LLVM.verify(mod)
        @test !haskey(mod.functions, "jl_throw") && haskey(mod.functions, "ijl_throw")
        LLVM.dispose(mod)

        mod = LLVM.Module("internalize_merge")
        fn = LLVM.Function(mod, "f", T_throw)
        B = entry_builder(fn)
        LLVM.call!(B, T_throw, LLVM.Function(mod, "jl_throw", T_throw), LLVM.Value[fn.parameters[1]])
        LLVM.call!(B, T_throw, LLVM.Function(mod, "ijl_throw", T_throw), LLVM.Value[fn.parameters[1]])
        LLVM.ret!(B)
        LLVM.dispose(B)
        Compiler.internalize_julia_functions!(mod)
        LLVM.verify(mod)
        @test !haskey(mod.functions, "jl_throw") && length(collect(mod.functions["ijl_throw"].uses)) == 2
        LLVM.dispose(mod)
    end
end

# The thunks of a package that differentiates while it precompiles, in a process that loads
# its image. Needs code that can go into an image from Julia's code generator, which wrote the
# addresses of Julia values into the code before 1.11. Once with the `InlineABI` requested,
# which puts the code into the image, and once with the default ABI, whose thunks are held by
# their entry points and linked again where the image is loaded (issue #681). The latter
# does not need relocatable code, but some of the functions below do not differentiate on
# Julia 1.10 while an image is generated.
@testset "Thunks in a package image: $abi_name" for (abi_name, pkg, rev, fwd) in (
        ("InlineABI", "EnzymeInlineABIAOT", "set_abi(Reverse, InlineABI)", "set_abi(Forward, InlineABI)"),
        ("default ABI", "EnzymeDefaultABIAOT", "Reverse", "Forward"),
    )
    if !(Enzyme.Compiler.HAS_GPUCOMPILER_2 && GPUCompiler.supports_relocatable_ir())
        @info "Package image test skipped: Julia's code generator does not emit relocatable IR" VERSION
    else
        # Julia 1.14 before beta3 cannot differentiate tasks and locks (see `runtests.jl`).
        with_tasks = !(v"1.14-" <= VERSION < v"1.14.0-beta3")
        pkg_src = """
        module $pkg
        using Enzyme, LinearAlgebra

        const R = $rev
        const F = $fwd

        function gradient(f::F, x::Vector{Float64}) where {F}
            g = zero(x)
            Enzyme.autodiff(R, f, Active, Duplicated(x, g))
            return g
        end
        derivative(f::F, x::Float64) where {F} = Enzyme.autodiff(R, f, Active(x))[1][1]

        # An allocation and a tape: the type of the array is a Julia value.
        function alloc_fn(x::Vector{Float64})
            y = similar(x)
            @inbounds for i in eachindex(x)
                y[i] = sin(x[i]) * x[i]
            end
            s = 0.0
            @inbounds for i in eachindex(y)
                s += y[i] * y[i]
            end
            return s
        end

        # An error path that is not inlined.
        harmonic(x) = sin(x) / x
        d_harmonic(x::Float64) = Enzyme.autodiff(F, harmonic, Duplicated(x, 1.0))[1]

        # A global, read by a function that is not inlined.
        const SCALE = Ref(2.5)
        @noinline _inner_scale(x) = SCALE[] * x
        @noinline scaled(x) = _inner_scale(x) * x

        # A `ccall` into a library (BLAS), and a call that the derivative rule of another one
        # makes: the addresses of both differ in each process.
        blas_dot(x::Vector{Float64}) = dot(x, x)
        const A = [1.0 2.0; 3.0 4.0]
        blas_gemv(x::Vector{Float64}) = sum(A * x)

        # `nothing` in a constant aggregate.
        function push_fn(x::Vector{Float64})
            v = Float64[]
            for xi in x
                push!(v, xi * xi)
            end
            return sum(v)
        end

        # A call Julia cannot resolve statically: the rule for it passes Julia values (the
        # runtime function, `Val`s, type tags) that have no name in the module.
        const TABLE = Any[2.0, 3.0f0]
        @noinline unstable(x, i) = x * TABLE[i]
        unstable_sum(x) = (unstable(x, 1)::Float64) + (unstable(x, 2)::Float64)

        # Globals of Julia's runtime, read through their addresses.
        function lock_fn(x)
            l = ReentrantLock()
            lock(l)
            y = x * x
            unlock(l)
            return y
        end

        # A derivative that the rule of `Threads.@threads` compiles on its own and links in.
        # The collection runs in the middle of it.
        function threads_fn(x::Vector{Float64})
            y = zero(x)
            Threads.@threads for i in eachindex(x)
                GC.gc()
                y[i] = x[i] * x[i]
            end
            return sum(y)
        end

        # The function of issue #681: a named tuple, and its derivative as one.
        named(θ) = θ.α^2
        d_named(s::Float64) = only(Enzyme.autodiff(R, named, Active((α = s,))))[1].α

        # A thunk that is held as an object, compiled and called while the image is generated.
        const EARLY = Enzyme.autodiff_thunk(F, Const{typeof(scaled)}, Duplicated, Duplicated{Float64})
        early(x::Float64) = EARLY(Const(scaled), Duplicated(x, 1.0))[1]

        # One that is compiled while the image is generated, and called only where the image
        # is loaded.
        @noinline cubed(x) = _inner_scale(x) * x * x
        const LATE = Enzyme.autodiff_thunk(F, Const{typeof(cubed)}, Duplicated, Duplicated{Float64})
        late(x::Float64) = LATE(Const(cubed), Duplicated(x, 1.0))[1]

        function results(x::Vector{Float64}, s::Float64)
            res = Float64[]
            push!(res, d_named(s))
            append!(res, gradient(alloc_fn, x))
            push!(res, d_harmonic(s))
            push!(res, try
                d_harmonic(Inf)
                0.0
            catch e
                e isa DomainError ? 1.0 : 0.0
            end)
            push!(res, derivative(scaled, s))
            push!(res, early(s))
            append!(res, gradient(blas_dot, x))
            append!(res, gradient(blas_gemv, x))
            append!(res, gradient(push_fn, x))
            push!(res, derivative(unstable_sum, s))
            if $with_tasks
                push!(res, derivative(lock_fn, s))
                append!(res, gradient(threads_fn, x))
            end
            return res
        end

        # Compile every thunk while the image is generated.
        const BUILD_PID = getpid()
        const AT_BUILD = results([1.0, 2.0], 3.0)
        const BUILD_ABI = string(nameof(Enzyme.Compiler.aot_abi(Enzyme.FFIABI)))
        end
        """
        build_relevant(arg::AbstractString) = !(
            startswith(arg, "--check-bounds") || startswith(arg, "--code-coverage") ||
                startswith(arg, "--track-allocation") || startswith(arg, "--inline") ||
                startswith(arg, "--pkgimages") || startswith(arg, "--depwarn")
        )
        exec = String[arg for arg in Base.julia_cmd().exec if build_relevant(arg)]
        push!(exec, "--pkgimages=yes")
        # Where Julia binds the values of an `InlineABI` thunk to its code
        # (`LLVMCALL_GLOBAL_SLOTS`), the thunk holds nothing, and only the process that compiled
        # it, which has the values, can generate the code of a call of it: a process that loads
        # the image runs the code that the image has.
        code = """
        using Enzyme, $pkg
        # A call that this process compiles, of a derivative of the image. Its argument is a
        # constant, which Julia's compiler tries to specialize the call of the thunk for.
        fresh() = Enzyme.autodiff($pkg.R, $pkg.scaled, Active(4.0))[1][1]
        # The image has no code for a call of this thunk. The default ABI links it here.
        late = try
            string($pkg.late(4.0))
        catch err
            err isa ErrorException && occursin("compiled into an image", err.msg) || rethrow()
            "uncompiled"
        end
        println(stdout, $pkg.BUILD_PID, ' ', getpid(), ' ', $pkg.BUILD_ABI, ' ', sizeof($pkg.EARLY), ' ', fresh(), ' ', late)
        join(stdout, $pkg.results([2.0, 3.0], 4.0), ' ')
        """
        expected = Float64[
            2 * 4.0,
            (2 * x * sin(x) * (sin(x) + x * cos(x)) for x in (2.0, 3.0))...,
            (cos(4.0) * 4.0 - sin(4.0)) / 4.0^2,
            1.0,
            2 * 2.5 * 4.0,
            2 * 2.5 * 4.0,
            4.0, 6.0,
            4.0, 6.0,
            4.0, 6.0,
            5.0,
        ]
        with_tasks && append!(expected, [8.0, 4.0, 6.0])
        mktempdir() do load_path
            write(joinpath(load_path, pkg * ".jl"), pkg_src)
            # The first process generates the package image, the second one only loads it.
            build_pids = Int[]
            for _ in 1:2
                out = IOBuffer()
                err = IOBuffer()
                cmd = addenv(
                    `$(Cmd(exec)) --project=$(Base.active_project()) --startup-file=no -e $code`,
                    "JULIA_LOAD_PATH" => join([load_path, "@", "@v#.#", "@stdlib"], Sys.iswindows() ? ";" : ":"),
                )
                ok = success(pipeline(cmd; stdout = out, stderr = err))
                out_str = String(take!(out))
                err_str = String(take!(err))
                if !ok
                    println(stderr, "Package image child failed:\n--- stdout ---\n", out_str, "\n--- stderr ---\n", err_str)
                end
                @test ok
                if ok
                    lines = split(chomp(out_str), '\n')
                    if length(lines) != 2
                        println(stderr, "Unexpected package image output:\n--- stdout ---\n", out_str, "\n--- stderr ---\n", err_str)
                    end
                    @test length(lines) == 2
                    if length(lines) == 2
                        fields = split(lines[1])
                        @test length(fields) == 6
                        if length(fields) == 6
                            pids = parse.(Int, fields[1:2])
                            @test pids[1] != pids[2]
                            push!(build_pids, pids[1])
                            @test fields[3] == "FFIABI"
                            bound = Enzyme.Compiler.LLVMCALL_GLOBAL_SLOTS && abi_name == "InlineABI"
                            @test (fields[4] == "0") == bound
                            @test parse(Float64, fields[5]) ≈ 2 * 2.5 * 4.0
                            if bound
                                @test fields[6] == "uncompiled"
                            else
                                @test parse(Float64, fields[6]) ≈ 3 * 2.5 * 4.0^2
                            end
                        end
                        values = parse.(Float64, split(lines[2]))
                        @test length(values) == length(expected)
                        length(values) == length(expected) && @test values ≈ expected
                    end
                end
            end
            @test length(build_pids) == 2 && build_pids[1] == build_pids[2]
        end
    end
end

@testset "The ABI of a thunk outside of an image" begin
    @test Enzyme.Compiler.aot_abi(Enzyme.FFIABI) === Enzyme.FFIABI
    @test Enzyme.Compiler.aot_abi(Enzyme.InlineABI) === Enzyme.InlineABI
    @test Enzyme.Compiler.aot_abi(Enzyme.NonGenABI) === Enzyme.NonGenABI
end
