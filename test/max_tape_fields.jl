using Enzyme
using EnzymeCore
using LLVM
using Test
import GPUCompiler

# Each read is followed by an overwrite of the same slot so Enzyme must cache
# all 10 scalar values in the tape rather than recomputing them in the reverse pass.
@noinline function mtf_inner!(xs::Vector{Float64})
    @inbounds begin
        v1 = xs[1]; xs[1] = 0.0
        v2 = xs[2]; xs[2] = 0.0
        v3 = xs[3]; xs[3] = 0.0
        v4 = xs[4]; xs[4] = 0.0
        v5 = xs[5]; xs[5] = 0.0
        v6 = xs[6]; xs[6] = 0.0
        v7 = xs[7]; xs[7] = 0.0
        v8 = xs[8]; xs[8] = 0.0
        v9 = xs[9]; xs[9] = 0.0
        v10 = xs[10]; xs[10] = 0.0
        return v1 * v1 + 2.0 * v2 * v2 + 3.0 * v3 * v3 + 4.0 * v4 * v4 + 5.0 * v5 * v5 +
            6.0 * v6 * v6 + 7.0 * v7 * v7 + 8.0 * v8 * v8 + 9.0 * v9 * v9 + 10.0 * v10 * v10
    end
end

function mtf_outer(xs::Vector{Float64})
    buf = copy(xs)
    return mtf_inner!(buf)
end

function mtf_dynamic(fref::Base.RefValue{Any}, xs::Vector{Float64})
    return fref[](xs)::Float64
end

@testset "max_tape_fields" begin
    xs0 = Float64[1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
    expected_val = mtf_outer(xs0)
    expected_grad = Float64[2.0 * i * xs0[i] for i in 1:10]

    @testset "Combined ReverseMode" begin
        for mode in (
                Reverse,
                set_max_tape_fields(Reverse, 32),
                set_max_tape_fields(Reverse, 4),
                set_max_tape_fields(Reverse, 0),
                clear_max_tape_fields(set_max_tape_fields(Reverse, 4)),
            )
            dx = zeros(10)
            autodiff(mode, mtf_outer, Active, Duplicated(copy(xs0), dx))
            @test dx ≈ expected_grad
        end

        dx = zeros(10)
        res = autodiff(set_max_tape_fields(ReverseWithPrimal, 4), mtf_outer, Active, Duplicated(copy(xs0), dx))
        @test dx ≈ expected_grad
        @test res[2] ≈ expected_val

        @test gradient(set_max_tape_fields(Reverse, 4), mtf_outer, copy(xs0))[1] ≈ expected_grad
        dx2 = zeros(10)
        gradient!(set_max_tape_fields(Reverse, 4), dx2, mtf_outer, copy(xs0))
        @test dx2 ≈ expected_grad
    end

    @testset "IR spills subcall tape when threshold exceeded" begin
        function aug_ret_is_spilled(mtf::Int)
            return Enzyme.Compiler.JuliaContext() do _
                fn, _ = Enzyme.Compiler.reflect(
                    mtf_outer,
                    Active,
                    Tuple{Duplicated{Vector{Float64}}};
                    mode = Enzyme.API.DEM_ReverseModeGradient,
                    returnPrimal = true,
                    optimize = false,
                    second_stage = false,
                    MaxTapeFields = mtf,
                )
                mod = LLVM.parent(fn)
                for f in LLVM.functions(mod)
                    nm = LLVM.name(f)
                    if startswith(nm, "augmented_") && occursin("mtf_inner", nm)
                        rt = LLVM.return_type(LLVM.function_type(f))
                        # Return struct is { tape, primal }; when spilled, tape field is a
                        # pointer rather than a multi-field aggregate struct.
                        if rt isa LLVM.StructType && length(LLVM.elements(rt)) >= 1
                            tape_elem = LLVM.elements(rt)[1]
                            return tape_elem isa LLVM.PointerType
                        end
                    end
                end
                error("augmented mtf_inner! function not found in reflected module")
            end
        end

        @test !aug_ret_is_spilled(-1)
        @test !aug_ret_is_spilled(32)
        @test aug_ret_is_spilled(4)
        @test aug_ret_is_spilled(0)

        @static if Enzyme.Compiler.HAS_GPUCOMPILER_2
            job_default = Enzyme.Compiler.get_job(mtf_outer, Active, Tuple{Duplicated{Vector{Float64}}}; MaxTapeFields = -1)
            job_4 = Enzyme.Compiler.get_job(mtf_outer, Active, Tuple{Duplicated{Vector{Float64}}}; MaxTapeFields = 4)
            job_0 = Enzyme.Compiler.get_job(mtf_outer, Active, Tuple{Duplicated{Vector{Float64}}}; MaxTapeFields = 0)
            ns_default = GPUCompiler.relocation_namespace(job_default)
            ns_4 = GPUCompiler.relocation_namespace(job_4)
            ns_0 = GPUCompiler.relocation_namespace(job_0)
            @test ns_default != ns_4
            @test ns_default != ns_0
            @test ns_4 != ns_0
        end
    end

    @testset "Split ReverseMode and deferred codegen" begin
        for mode in (
                ReverseSplitWithPrimal,
                set_max_tape_fields(ReverseSplitWithPrimal, 32),
                set_max_tape_fields(ReverseSplitWithPrimal, 4),
                set_max_tape_fields(ReverseSplitWithPrimal, 0),
            )
            fwd, rev = autodiff_thunk(mode, Const{typeof(mtf_outer)}, Active{Float64}, Duplicated{Vector{Float64}})
            xs = copy(xs0)
            dx = zeros(10)
            tape, val, _ = fwd(Const(mtf_outer), Duplicated(xs, dx))
            @test val ≈ expected_val
            rev(Const(mtf_outer), Duplicated(xs, dx), 1.0, tape)
            @test dx ≈ expected_grad
        end

        # Top-level split tape of mtf_inner! itself is spilled via EnzymeTapeToLoad when
        # threshold is below its cached field count (20 fields).
        tt_default = tape_type(ReverseSplitWithPrimal, Const{typeof(mtf_inner!)}, Active{Float64}, Duplicated{Vector{Float64}})
        tt_32 = tape_type(set_max_tape_fields(ReverseSplitWithPrimal, 32), Const{typeof(mtf_inner!)}, Active{Float64}, Duplicated{Vector{Float64}})
        tt_4 = tape_type(set_max_tape_fields(ReverseSplitWithPrimal, 4), Const{typeof(mtf_inner!)}, Active{Float64}, Duplicated{Vector{Float64}})
        @test tt_default == tt_32
        @test !(tt_default <: Enzyme.Compiler.EnzymeTapeToLoad)
        @test tt_4 != tt_default
        @test tt_4 <: Enzyme.Compiler.EnzymeTapeToLoad

        for mode in (ReverseSplitWithPrimal, set_max_tape_fields(ReverseSplitWithPrimal, 4))
            fwd, rev = autodiff_thunk(mode, Const{typeof(mtf_inner!)}, Active{Float64}, Duplicated{Vector{Float64}})
            xs = copy(xs0)
            dx = zeros(10)
            tape, val, _ = fwd(Const(mtf_inner!), Duplicated(xs, dx))
            @test val ≈ expected_val
            rev(Const(mtf_inner!), Duplicated(xs, dx), 1.0, tape)
            @test dx ≈ expected_grad
        end

        # Deferred combined
        dx_def = zeros(10)
        autodiff_deferred(set_max_tape_fields(Reverse, 4), Const(mtf_outer), Active, Duplicated(copy(xs0), dx_def))
        @test dx_def ≈ expected_grad

        # Deferred split
        m_spilled = set_max_tape_fields(ReverseSplitWithPrimal, 4)
        dfwd, drev = autodiff_deferred_thunk(m_spilled, tt_4, Const{typeof(mtf_inner!)}, Active{Float64}, Duplicated{Vector{Float64}})
        xs_d = copy(xs0)
        dx_d = zeros(10)
        dtape, dval, _ = dfwd(Const(mtf_inner!), Duplicated(xs_d, dx_d))
        @test dval ≈ expected_val
        drev(Const(mtf_inner!), Duplicated(xs_d, dx_d), 1.0, dtape)
        @test dx_d ≈ expected_grad
    end

    @testset "Dynamic dispatch propagation" begin
        fref = Ref{Any}(mtf_outer)
        dx_dyn = zeros(10)
        autodiff(set_max_tape_fields(Reverse, 4), mtf_dynamic, Active, Const(fref), Duplicated(copy(xs0), dx_dyn))
        @test dx_dyn ≈ expected_grad
    end
end
