using Enzyme, Test
import LLVM

struct TruetypeArgInner
    x::Float64
    v::Vector{Float64}
end

struct TruetypeArgLarge
    pad::NTuple{84, Float64}
    inner::TruetypeArgInner
    n::Int
end

function set_arg_parm_type!(fn::LLVM.Function, idx::Int, @nospecialize(T::Type), cc::Enzyme.Compiler.GPUCompiler.ArgumentCC)
    push!(
        fn.parameter_attributes[idx],
        LLVM.StringAttribute(
            "enzymejl_parmtype",
            string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(T))),
        ),
    )
    push!(
        fn.parameter_attributes[idx],
        LLVM.StringAttribute("enzymejl_parmtype_ref", string(UInt(cc))),
    )
    return nothing
end

function truetype_id_attr(fn::LLVM.Function, idx::Int)
    for attr in collect(fn.parameter_attributes[idx])
        if attr isa LLVM.StringAttribute && attr.kind == "enzyme_truetype_id"
            return parse(Int, attr.value)
        end
    end
    return nothing
end

@testset "enzyme_arg_truetype on functions" begin
    LLVM.Context() do ctx
        world = Base.get_world_counter()
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
        I = "i$(Sys.WORD_SIZE)"
        off_inner = Int(fieldoffset(TruetypeArgLarge, 2))
        off_inner_v = Int(fieldoffset(TruetypeArgInner, 2))
        off_n = Int(fieldoffset(TruetypeArgLarge, 3))

        mod = LLVM.Module("truetype_arg")
        dl = LLVM.datalayout(mod)
        agg_ty = convert(LLVM.LLVMType, TruetypeArgLarge)
        f64_ty = LLVM.DoubleType()
        ptr_ty = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Enzyme.Compiler.Tracked)
        int_ty = LLVM.IntType(Sys.WORD_SIZE)

        fn = LLVM.Function(
            mod,
            "f_arg",
            LLVM.FunctionType(LLVM.VoidType(), [agg_ty, f64_ty, ptr_ty, int_ty, agg_ty]),
        )
        set_arg_parm_type!(fn, 1, TruetypeArgLarge, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
        set_arg_parm_type!(fn, 2, Float64, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
        set_arg_parm_type!(fn, 3, Vector{Float64}, Enzyme.Compiler.GPUCompiler.MUT_REF)
        set_arg_parm_type!(fn, 4, Int, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
        set_arg_parm_type!(fn, 5, TruetypeArgLarge, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
            LLVM.ret!(B)
        end

        # Per-arg "enzyme_truetype_id" attributes indexing into function-level !enzyme_arg_truetype
        Enzyme.Compiler.annotate_arg_truetype!(world, fn, dl, enzyme_ctx)
        @test haskey(fn.metadata, "enzyme_arg_truetype")
        arg_md = fn.metadata["enzyme_arg_truetype"]
        ops = LLVM.operands(arg_md)
        # Only distinct annotated argument layouts are stored (TruetypeArgLarge deduplicated + Int)
        @test length(ops) == 2
        @test truetype_id_attr(fn, 1) == 0
        @test truetype_id_attr(fn, 2) === nothing
        @test truetype_id_attr(fn, 3) === nothing
        @test truetype_id_attr(fn, 4) == 1
        @test truetype_id_attr(fn, 5) == 0
        # Arg 1 / 5: full layout past maxtypeoffset, including Pointer at off_inner + off_inner_v and Integer at off_n
        arg0_str = string(ops[1])
        @test occursin("!\"Float@double\", $I 0", arg0_str)
        @test occursin("!\"Pointer\", $I $(off_inner + off_inner_v)", arg0_str)
        @test occursin("!\"Integer\", $I $off_n", arg0_str)
        # Arg 4 (Int) gets Integer
        @test replace(string(ops[2]), r"^.*= " => "") == "!{!\"Integer\", $I 0}"

        # Function with only float and pointer arguments gets no !enzyme_arg_truetype or param attrs
        fn_none = LLVM.Function(mod, "f_none", LLVM.FunctionType(LLVM.VoidType(), [f64_ty, ptr_ty]))
        set_arg_parm_type!(fn_none, 1, Float64, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
        set_arg_parm_type!(fn_none, 2, Vector{Float64}, Enzyme.Compiler.GPUCompiler.MUT_REF)
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn_none, "entry")))
            LLVM.ret!(B)
        end
        Enzyme.Compiler.annotate_arg_truetype!(world, fn_none, dl, enzyme_ctx)
        @test !haskey(fn_none.metadata, "enzyme_arg_truetype")
        @test truetype_id_attr(fn_none, 1) === nothing
        @test truetype_id_attr(fn_none, 2) === nothing

        LLVM.dispose(mod)
    end
end
