module EffectsAttrsTests

using Enzyme
using Enzyme.EnzymeRules
using Enzyme.LLVM
using Test

# Function whose body performs an opaque `ccall` / mutation so LLVM's `ReadOnlyOrThrowDetector`
# cannot deduce readonly from the body, yet `has_readonly_rule` promises the function+rule do
# not write caller-visible memory.
const _EFFECTS_SINK = Ref{Float64}(0.0)
@noinline function opaque_ro_ruled(m::Vector{Float64}, x::Vector{Float64})
    _EFFECTS_SINK[] = m[1]
    return sum(x) * m[1]
end
EnzymeRules.has_readonly_rule(::typeof(opaque_ro_ruled), ::Vector{Float64}, ::Vector{Float64}) = true

@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(opaque_ro_ruled)},
        ::Type{<:Active},
        m::Const{Vector{Float64}},
        x::Duplicated{Vector{Float64}},
    )
    primal = EnzymeRules.needs_primal(config) ? sum(x.val) * m.val[1] : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end
@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(opaque_ro_ruled)},
        dret::Active{Float64},
        tape,
        m::Const{Vector{Float64}},
        x::Duplicated{Vector{Float64}},
    )
    x.dval .+= m.val[1] * dret.val
    return (nothing, nothing)
end

# Probe rule whose `overwritten(config)` observes whether a following call may write `m` or `x`.
const _SEEN_OVERWRITTEN = Ref{Any}(nothing)
@noinline probe_ro(m::Vector{Float64}, x::Vector{Float64}) = sum(x) * m[1]
EnzymeRules.has_attribute_preserving_rule(::typeof(probe_ro), ::Vector{Float64}, ::Vector{Float64}) = true
@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        func::Const{typeof(probe_ro)},
        ::Type{<:Active},
        m::Const{Vector{Float64}},
        x::Duplicated{Vector{Float64}},
    )
    _SEEN_OVERWRITTEN[] = EnzymeRules.overwritten(config)
    primal = EnzymeRules.needs_primal(config) ? func.val(m.val, x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end
@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(probe_ro)},
        dret::Active{Float64},
        tape,
        m::Const{Vector{Float64}},
        x::Duplicated{Vector{Float64}},
    )
    x.dval .+= m.val[1] * dret.val
    return (nothing, nothing)
end

# Effect-free functions (pure scalar, pure reading Vector, returning sret+roots, returning pointer) and mutating function.
@noinline pure_sum_vec(x::Vector{Float64}) = sum(x)
@noinline pure_sret_roots(x::Vector{Float64}) = (sum(x), Float64[x[1]])
@noinline Base.@assume_effects :effect_free :notaskstate pure_ret_ptr(x::Vector{Float64}) = pointer(x)
@noinline mut_vec!(out::Vector{Float64}, x::Vector{Float64}) = (out[1] = x[1]; nothing)

struct BareCallableRO
    w::Vector{Float64}
end
(f::BareCallableRO)(x) = opaque_ro_ruled(f.w, x)

@testset "Julia Effects and has_readonly_rule LLVM attribute propagation" begin
    # 1. `has_readonly_rule` propagates LLVM memory + param `readonly` attrs so preceding
    #    calls see `overwritten == (false, false, false)` instead of `(false, true, true)`.
    caller_ro(m, x) = probe_ro(m, x) + opaque_ro_ruled(m, x)
    dx = zeros(3)
    Enzyme.autodiff(Reverse, caller_ro, Active, Const([2.0]), Duplicated([1.0, 2.0, 3.0], dx))
    @test dx ≈ [4.0, 4.0, 4.0]
    @test _SEEN_OVERWRITTEN[] == (false, false, false)

    # 2. Bare callable struct passing a mutable field into a `has_readonly_rule` callee
    #    passes `err_if_func_written`.
    dx2 = zeros(3)
    Enzyme.autodiff(Reverse, BareCallableRO([3.0]), Active, Duplicated([1.0, 2.0, 3.0], dx2))
    @test dx2 ≈ [3.0, 3.0, 3.0]

    # 3. `declare_native!` propagates `Effects` onto native declarations while keeping
    #    `pgcstack` / `sret` / `returnRoots` writable and `inaccessiblemem: readwrite` for GC.
    w = Base.get_world_counter()
    LLVM.@dispose ctx = LLVM.Context() mod = LLVM.Module("effects_test") begin
        mi_sum = first(Base.method_instances(pure_sum_vec, Tuple{Vector{Float64}}, w))
        ci_sum = Enzyme.Compiler.codeinst(mi_sum, w)
        spec_sum, _ = Enzyme.Compiler.Interpreter.codeinst_entry(ci_sum)
        if spec_sum != C_NULL
            fn_sum = Enzyme.Compiler.declare_native!(mod, mi_sum, Float64, spec_sum, "test_sum", w, ci_sum)
            @test haskey(fn_sum.function_attributes, "enzyme_ReadOnlyOrThrow") ||
                haskey(fn_sum.function_attributes, "enzyme_LocalReadOnlyOrThrow")
            gc_idx = Enzyme.Compiler.has_gcstack_arg(fn_sum) ? Enzyme.Compiler.gcstack_arg_index(fn_sum) : 0
            for (i, p) in enumerate(fn_sum.parameters)
                p.value_type isa LLVM.PointerType || continue
                if i == gc_idx
                    @test !haskey(fn_sum.parameter_attributes[i], :readonly)
                else
                    @test haskey(fn_sum.parameter_attributes[i], :readonly)
                end
            end
            @static if LLVM.version() >= v"16"
                me = LLVM.MemoryEffects(fn_sum.memory_effects)
                @test me[:inaccessiblemem] == :readwrite
                @test me[:other] in (:none, :read)
            end
        end

        mi_sret = first(Base.method_instances(pure_sret_roots, Tuple{Vector{Float64}}, w))
        ci_sret = Enzyme.Compiler.codeinst(mi_sret, w)
        spec_sret, _ = Enzyme.Compiler.Interpreter.codeinst_entry(ci_sret)
        if spec_sret != C_NULL
            RT_sret = Tuple{Float64, Vector{Float64}}
            fn_sret = Enzyme.Compiler.declare_native!(mod, mi_sret, RT_sret, spec_sret, "test_sret", w, ci_sret)
            # sret and returnRoots must never be marked readonly
            @test !haskey(fn_sret.parameter_attributes[1], :readonly)
            @test !haskey(fn_sret.parameter_attributes[2], :readonly)
        end

        mi_ptr = first(Base.method_instances(pure_ret_ptr, Tuple{Vector{Float64}}, w))
        ci_ptr = Enzyme.Compiler.codeinst(mi_ptr, w)
        spec_ptr, _ = Enzyme.Compiler.Interpreter.codeinst_entry(ci_ptr)
        if spec_ptr != C_NULL
            fn_ptr = Enzyme.Compiler.declare_native!(mod, mi_ptr, Ptr{Float64}, spec_ptr, "test_ptr", w, ci_ptr)
            # A pointer-returning effect-free function must stay local-only (not full
            # `enzyme_ReadOnlyOrThrow`), since it could hand back a pointer to memory it wrote.
            @test !haskey(fn_ptr.function_attributes, "enzyme_ReadOnlyOrThrow")
            @test haskey(fn_ptr.function_attributes, "enzyme_LocalReadOnlyOrThrow")
        end

        mi_mut = first(Base.method_instances(mut_vec!, Tuple{Vector{Float64}, Vector{Float64}}, w))
        ci_mut = Enzyme.Compiler.codeinst(mi_mut, w)
        spec_mut, _ = Enzyme.Compiler.Interpreter.codeinst_entry(ci_mut)
        if spec_mut != C_NULL
            fn_mut = Enzyme.Compiler.declare_native!(mod, mi_mut, Nothing, spec_mut, "test_mut", w, ci_mut)
            @test !haskey(fn_mut.function_attributes, "enzyme_ReadOnlyOrThrow")
            @test !haskey(fn_mut.function_attributes, "enzyme_LocalReadOnlyOrThrow")
        end
    end

    # 4. Unit test `type_cannot_hold_pointer` boundary cases.
    @test Enzyme.Compiler.type_cannot_hold_pointer(Nothing)
    @test Enzyme.Compiler.type_cannot_hold_pointer(Float64)
    @test Enzyme.Compiler.type_cannot_hold_pointer(ComplexF64)
    @test Enzyme.Compiler.type_cannot_hold_pointer(Tuple{Float64, Bool})
    @test !Enzyme.Compiler.type_cannot_hold_pointer(Ptr{Float64})
    @test !Enzyme.Compiler.type_cannot_hold_pointer(UInt)
    @test !Enzyme.Compiler.type_cannot_hold_pointer(Int)
    @test !Enzyme.Compiler.type_cannot_hold_pointer(Tuple{Float64, Ptr{Float64}})
    @test !Enzyme.Compiler.type_cannot_hold_pointer(Vector{Float64})
    @test !Enzyme.Compiler.type_cannot_hold_pointer(Any)
    @test !Enzyme.Compiler.type_cannot_hold_pointer(Union{})
end

end # module
