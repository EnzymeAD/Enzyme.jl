using Enzyme, Test
import LLVM

struct TruetypeEVInner
    x::Float64
    v::Vector{Float64}
end

struct TruetypeEVLarge
    pad::NTuple{84, Float64}
    inner::TruetypeEVInner
    n::Int
end

function set_ev_parm_type!(fn::LLVM.Function, idx::Int, @nospecialize(T::Type), cc::Enzyme.Compiler.GPUCompiler.ArgumentCC)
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

@testset "enzyme_truetype on extractvalue" begin
    LLVM.Context() do ctx
        world = Base.get_world_counter()
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
        I = "i$(Sys.WORD_SIZE)"
        off_inner = Int(fieldoffset(TruetypeEVLarge, 2))
        off_inner_v = Int(fieldoffset(TruetypeEVInner, 2))

        mod = LLVM.Module("truetype_extractvalue")
        dl = LLVM.datalayout(mod)
        agg_ty = convert(LLVM.LLVMType, TruetypeEVLarge)

        fn = LLVM.Function(
            mod,
            "f_extract",
            LLVM.FunctionType(LLVM.VoidType(), [agg_ty]),
        )
        set_ev_parm_type!(fn, 1, TruetypeEVLarge, Enzyme.Compiler.GPUCompiler.BITS_VALUE)

        ev_pad0, ev_inner, ev_ptr, ev_nested_ptr, ev_int = LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
            p0 = fn.parameters[1]
            e_pad0 = LLVM.extract_value!(B, p0, [0, 0])
            e_inner = LLVM.extract_value!(B, p0, [1])
            e_ptr = LLVM.extract_value!(B, p0, [1, 1])
            e_nested_ptr = LLVM.extract_value!(B, e_inner, [1])
            e_int = LLVM.extract_value!(B, p0, [2])
            LLVM.ret!(B)
            (e_pad0, e_inner, e_ptr, e_nested_ptr, e_int)
        end

        # Float extractvalue needs no metadata
        @test Enzyme.Compiler.extractvalue_entries(world, ev_pad0, dl, enzyme_ctx) === nothing

        # Sub-aggregate past maxtypeoffset
        inner_entries = Enzyme.Compiler.extractvalue_entries(world, ev_inner, dl, enzyme_ctx)
        @test inner_entries !== nothing
        @test replace(string(Enzyme.Compiler.fullmd_entries_to_md(inner_entries)), r"^.*= " => "") ==
            "!{!\"Float@double\", $I 0, !\"Pointer\", $I $off_inner_v}"

        # Pointer extracted directly and through a nested extractvalue past maxtypeoffset
        for ev in (ev_ptr, ev_nested_ptr)
            ptr_entries = Enzyme.Compiler.extractvalue_entries(world, ev, dl, enzyme_ctx)
            @test ptr_entries !== nothing
            @test replace(string(Enzyme.Compiler.fullmd_entries_to_md(ptr_entries)), r"^.*= " => "") ==
                "!{!\"Pointer\", $I 0}"
        end

        # Integer field past maxtypeoffset
        int_entries = Enzyme.Compiler.extractvalue_entries(world, ev_int, dl, enzyme_ctx)
        @test int_entries !== nothing
        @test replace(string(Enzyme.Compiler.fullmd_entries_to_md(int_entries)), r"^.*= " => "") ==
            "!{!\"Integer\", $I 0}"

        # Aggregate-offset fallback when the extracted scalar has an integer LLVM type (e.g. [N x i64])
        raw_ty = LLVM.ArrayType(LLVM.Int64Type(), cld(sizeof(TruetypeEVLarge), 8))
        fn_raw = LLVM.Function(mod, "f_raw", LLVM.FunctionType(LLVM.VoidType(), [raw_ty]))
        set_ev_parm_type!(fn_raw, 1, TruetypeEVLarge, Enzyme.Compiler.GPUCompiler.BITS_VALUE)
        ev_raw_f64, ev_raw_ptr = LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn_raw, "entry")))
            e0 = LLVM.extract_value!(B, fn_raw.parameters[1], [0])
            ep = LLVM.extract_value!(B, fn_raw.parameters[1], [div(off_inner + off_inner_v, 8)])
            LLVM.ret!(B)
            (e0, ep)
        end
        raw_f64_entries = Enzyme.Compiler.extractvalue_entries(world, ev_raw_f64, dl, enzyme_ctx)
        @test raw_f64_entries !== nothing
        @test replace(string(Enzyme.Compiler.fullmd_entries_to_md(raw_f64_entries)), r"^.*= " => "") ==
            "!{!\"Float@double\", $I 0}"
        raw_ptr_entries = Enzyme.Compiler.extractvalue_entries(world, ev_raw_ptr, dl, enzyme_ctx)
        @test raw_ptr_entries !== nothing
        @test replace(string(Enzyme.Compiler.fullmd_entries_to_md(raw_ptr_entries)), r"^.*= " => "") ==
            "!{!\"Pointer\", $I 0}"

        LLVM.dispose(mod)
    end
end
