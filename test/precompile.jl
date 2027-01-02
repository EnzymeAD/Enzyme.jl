using Enzyme, Test

# Enzyme keeps what it compiles in globals of its own, and a thunk is held as the address of
# the code the JIT emitted for it. Neither survives the process that produced it, so a
# package that differentiates while it precompiles writes an image that refers to a dead
# session (EnzymeAD/Enzyme.jl#1549, EnzymeAD/Enzyme.jl#681). What follows pins down what
# Enzyme does about each.
#
# The caches its own workload fills are emptied before the image is written. The address of a
# thunk, baked into code that was compiled during precompilation, is what no cache can help
# with: the `InlineABI` stands in for the default ABI while an image is generated (see
# `Enzyme.Compiler.aot_abi`), which compiles the thunk into the image along with its caller.
# That needs code that can go into an image from Julia's code generator, which wrote the
# addresses of Julia values into the code before 1.11: the cases are still broken there.
const RELOCATABLE_THUNKS = Enzyme.Compiler.HAS_GPUCOMPILER_2 &&
    Enzyme.Compiler.GPUCompiler.supports_relocatable_ir()

# Write the packages into a directory of their own and put it first on the child's load
# path. The depot is the one this test runs under, so the packages precompile next to the
# Enzyme the parent is testing instead of rebuilding the world in a fresh depot.
function precompile_test_harness(f)
    load_path = mktempdir()
    try
        f(load_path)
    finally
        try
            rm(load_path; recursive = true, force = true)
        catch  # Windows may still hold the image files open
        end
    end
    return nothing
end

# Options under which Julia ignores the package images it has and compiles from source
# instead. The test process may well be running under them, `--check-bounds=yes` and coverage
# being what CI tests with, and `Base.julia_cmd` would pass them on to the children, where
# they would leave nothing here testing what it says it does.
function ignores_pkgimages(arg::AbstractString)
    return startswith(arg, "--check-bounds") || startswith(arg, "--code-coverage") ||
        startswith(arg, "--track-allocation") || startswith(arg, "--inline") ||
        startswith(arg, "--pkgimages")
end

function child_julia_cmd()
    exec = String[arg for arg in Base.julia_cmd().exec if !ignores_pkgimages(arg)]
    push!(exec, "--pkgimages=yes")
    return Cmd(exec)
end

# Each child reports first whether it does have package images, so that a child which never
# loaded one cannot quietly stand in for one that did.
const CHILD_PREAMBLE = """
print(Int(Base.JLOptions().use_pkgimages), " ", Int(Base.JLOptions().code_coverage), " ")
flush(stdout)
"""

function child_command(load_path, code)
    return addenv(
        `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`,
        "JULIA_LOAD_PATH" => join([load_path, "@", "@v#.#", "@stdlib"], Sys.iswindows() ? ";" : ":"),
    )
end

# Run a child, and give back whether it exited cleanly along with the fields it printed. The
# preamble is flushed before anything else runs, so those two come back even from a child
# that dies partway.
function run_child(load_path, code)
    out = IOBuffer()
    err = IOBuffer()
    ok = success(
        pipeline(
            child_command(load_path, CHILD_PREAMBLE * code);
            stdout = out, stderr = err,
        )
    )
    # Show why a child failed; its output is all there is to go by.
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    fields = split(String(take!(out)))
    @test length(fields) >= 2 && fields[1] == "1" && fields[2] == "0"
    return ok, fields[3:end]
end

const USES_AD = """
module EnzymePrecompileUsesAD
using Enzyme

scalar(x) = x * x * x
harmonic(x) = sin(x) / x

# Only differentiated once the package is loaded, never while it precompiles.
rev(x) = Enzyme.autodiff(Reverse, scalar, Active(x))[1][1]
fwd(x) = Enzyme.autodiff(Forward, harmonic, Duplicated(x, 1.0))[1]
end
"""

const AD_WHILE_PRECOMPILING = """
module EnzymePrecompileAtBuild
using Enzyme

scalar(x) = x * x * x
harmonic(x) = sin(x) / x

rev(x) = Enzyme.autodiff(Reverse, scalar, Active(x))[1][1]
fwd(x) = Enzyme.autodiff(Forward, harmonic, Duplicated(x, 1.0))[1]

# Differentiate as the package precompiles, so the thunks are compiled in the process that
# writes the image and whatever refers to them is what the image carries.
const PRECOMPILED = (rev(2.0), fwd(2.0))
end
"""

const rev_at_3 = 3 * 3.0^2
const fwd_at_3 = (cos(3.0) * 3.0 - sin(3.0)) / 3.0^2

@testset "a package that differentiates only once it is loaded" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompileUsesAD.jl"), USES_AD)
        code = """
        using Enzyme, EnzymePrecompileUsesAD
        print(EnzymePrecompileUsesAD.rev(3.0), " ", EnzymePrecompileUsesAD.fwd(3.0))
        """

        # The first child writes the image, the second loads it.
        for _ in 1:2
            ok, fields = run_child(load_path, code)
            @test ok
            if ok
                rev3, fwd3 = fields
                @test parse(Float64, rev3) ≈ rev_at_3
                @test parse(Float64, fwd3) ≈ fwd_at_3
            end
        end
    end
end

@testset "a package that differentiates while it precompiles" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompileAtBuild.jl"), AD_WHILE_PRECOMPILING)

        # Differentiating during precompilation itself works, and the values it computed are
        # in the image: the first child precompiles the package, the second only loads it.
        values_code = """
        using Enzyme, EnzymePrecompileAtBuild
        print(EnzymePrecompileAtBuild.PRECOMPILED[1], " ", EnzymePrecompileAtBuild.PRECOMPILED[2])
        """
        for _ in 1:2
            ok, fields = run_child(load_path, values_code)
            @test ok
            if ok
                rev2, fwd2 = fields
                @test parse(Float64, rev2) ≈ 3 * 2.0^2
                @test parse(Float64, fwd2) ≈ (cos(2.0) * 2.0 - sin(2.0)) / 2.0^2
            end
        end

        # Differentiating again from a loaded image: the thunk the package image refers to
        # was compiled by the process that precompiled it. Called through its address, which
        # means nothing here, the child dies on it.
        call_code = """
        using Enzyme, EnzymePrecompileAtBuild
        print(EnzymePrecompileAtBuild.rev(3.0), " ", EnzymePrecompileAtBuild.fwd(3.0))
        """
        ok, fields = run_child(load_path, call_code)
        if RELOCATABLE_THUNKS
            @test ok
        else
            @test_broken ok
        end
        if ok
            rev3, fwd3 = fields
            @test parse(Float64, rev3) ≈ rev_at_3
            @test parse(Float64, fwd3) ≈ fwd_at_3
        end
    end
end

# The activity of a type is compiled into a package image as a constant. Its edges are to
# the hook calls it was built from, here `eltype` of a pointer type that has no method for
# it while the package precompiles. Julia verifies them against the loaded methods when
# the image loads, so a package loaded first that adds the method is seen.
const ACTIVITY_TYPES = """
module EnzymePrecompileActivityTypes
primitive type DevPtr 64 end
end
"""

const ACTIVITY_AT_BUILD = """
module EnzymePrecompileActivity
using Enzyme, EnzymePrecompileActivityTypes
using EnzymePrecompileActivityTypes: DevPtr

Enzyme.Compiler.is_mutable_array(::Type{DevPtr}) = true
ptr_is_const() = Enzyme.Compiler.guaranteed_const(DevPtr)

# Compiled as the package precompiles, so the image carries the code.
const AT_BUILD = ptr_is_const()
end
"""

const ACTIVITY_ELTYPE = """
module EnzymePrecompileActivityEltype
using EnzymePrecompileActivityTypes: DevPtr
Base.eltype(::Type{DevPtr}) = Nothing
end
"""

@testset "activity compiled into a package image" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompileActivityTypes.jl"), ACTIVITY_TYPES)
        write(joinpath(load_path, "EnzymePrecompileActivity.jl"), ACTIVITY_AT_BUILD)
        write(joinpath(load_path, "EnzymePrecompileActivityEltype.jl"), ACTIVITY_ELTYPE)

        # Without the `eltype` method the elements are `Any`: the first child writes the
        # image, the second loads it.
        code = """
        using Enzyme, EnzymePrecompileActivity
        print(EnzymePrecompileActivity.AT_BUILD, " ", EnzymePrecompileActivity.ptr_is_const())
        """
        for _ in 1:2
            ok, fields = run_child(load_path, code)
            @test ok
            ok && @test fields == ["false", "false"]
        end

        # With the method loaded first, the code in the image no longer holds.
        code = """
        using Enzyme, EnzymePrecompileActivityEltype, EnzymePrecompileActivity
        print(EnzymePrecompileActivity.AT_BUILD, " ", EnzymePrecompileActivity.ptr_is_const())
        """
        ok, fields = run_child(load_path, code)
        @test ok
        ok && @test fields == ["false", "true"]
    end
end

# A hook method may forward to the hook of another type, and the result then depends on the
# call it forwards to as well. Julia verifies an edge on a method instance as a dispatch
# only, which a method for the inner type does not change, so the edge has to be the
# inferred code of the hook call.
const FORWARDING_TYPES = """
module EnzymePrecompileForwardingTypes
struct Inner end
# The parameter is not a field: only the hook reaches `Inner`.
struct Wrap{T}
    x::Float64
end
end
"""

const FORWARDING_AT_BUILD = """
module EnzymePrecompileForwarding
using Enzyme, EnzymePrecompileForwardingTypes
using EnzymePrecompileForwardingTypes: Inner, Wrap

Enzyme.EnzymeRules.inactive_type(::Type{Wrap{T}}) where {T} = Enzyme.EnzymeRules.inactive_type(T)
wrap_is_const() = Enzyme.Compiler.guaranteed_const(Wrap{Inner})

# Compiled as the package precompiles, so the image carries the code.
const AT_BUILD = wrap_is_const()
end
"""

const FORWARDING_INNER = """
module EnzymePrecompileForwardingInner
using Enzyme
using EnzymePrecompileForwardingTypes: Inner
Enzyme.EnzymeRules.inactive_type(::Type{Inner}) = true
end
"""

@testset "a forwarding hook compiled into a package image" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompileForwardingTypes.jl"), FORWARDING_TYPES)
        write(joinpath(load_path, "EnzymePrecompileForwarding.jl"), FORWARDING_AT_BUILD)
        write(joinpath(load_path, "EnzymePrecompileForwardingInner.jl"), FORWARDING_INNER)

        code = """
        using Enzyme, EnzymePrecompileForwarding
        print(EnzymePrecompileForwarding.AT_BUILD, " ", EnzymePrecompileForwarding.wrap_is_const())
        """
        for _ in 1:2
            ok, fields = run_child(load_path, code)
            @test ok
            ok && @test fields == ["false", "false"]
        end

        # With the method for the inner type loaded first, the code in the image no longer
        # holds.
        code = """
        using Enzyme, EnzymePrecompileForwardingInner, EnzymePrecompileForwarding
        print(EnzymePrecompileForwarding.AT_BUILD, " ", EnzymePrecompileForwarding.wrap_is_const())
        """
        ok, fields = run_child(load_path, code)
        @test ok
        ok && @test fields == ["false", "true"]
    end
end

@testset "Enzyme's own precompilation" begin
    precompile_test_harness() do load_path
        # Enzyme differentiates in its `@compile_workload`, and the caches that fills are
        # globals of Enzyme's, so whatever is left in them is serialized into Enzyme's image
        # along with the addresses that session's JIT handed out. `clear_caches!` at the end
        # of the workload is what keeps them out of it.
        code = """
        using Enzyme
        C = Enzyme.Compiler
        sizes = (length(C.cache), length(C.autodiff_cache), length(Enzyme.tape_cache),
                 length(C.aot_module_values), length(C.RuleAnswerCache),
                 length(C.Interpreter.SigCache), length(C.ActivityCache),
                 length(C.JIT.hnd_string_map), length(C.JIT.hnd_int_map))
        print(sum(sizes), " ", Enzyme.autodiff(Reverse, x -> x * x, Active(4.0))[1][1])
        """
        ok, fields = run_child(load_path, code)
        @test ok
        if ok
            cached, grad = fields
            # Nothing the session that built the image compiled or looked up is left.
            @test parse(Int, cached) == 0
            # And a session that starts from nothing differentiates.
            @test parse(Float64, grad) ≈ 8.0
        end

        # An emptied cache is not the whole of it. The workload differentiates a function
        # that stays in Enzyme, and the thunk that call goes through was compiled while
        # Enzyme precompiled, so Enzyme's own image holds it just as a package image does.
        # Asking for that derivative again calls it.
        workload_code = """
        using Enzyme
        mods = [getfield(Enzyme, n) for n in names(Enzyme; all = true) if
                startswith(string(n), "#") && isdefined(Enzyme, n) &&
                getfield(Enzyme, n) isa Module]
        fns = [m.f for m in mods if isdefined(m, :f)]
        if isempty(fns)
            print("none")   # the workload stopped leaving a function behind
        else
            print(Enzyme.autodiff(Reverse, first(fns), Active(2.0))[1][1])
        end
        """
        ok, fields = run_child(load_path, workload_code)
        if ok && fields == ["none"]
            @test_skip ok
        elseif RELOCATABLE_THUNKS
            @test ok
            @test parse(Float64, only(fields)) ≈ 2 * 2.0
        else
            @test_broken ok
        end

        # Custom `EnzymeRules` handlers sit behind `RuleTrampolines` (`infer = false`) and
        # `invoke_callback`, and `_codeinst_impl` sits behind `_invoke_current_world`. They
        # must already be compiled in Enzyme's package image on load, and
        # `enzyme_custom_common_rev` must not re-specialize per concrete `LLVM.Value` tape
        # subtype.
        custom_rules_code = """
        using Enzyme
        const LLVM = Enzyme.LLVM
        const C = Enzyme.Compiler

        function has_valid_code(f, types)
            m = which(f, types)
            sig = Tuple{Core.Typeof(f), types...}
            for s in Base.specializations(m)
                s === nothing && continue
                if s.specTypes == sig
                    isdefined(s, :cache) || return false
                    code = s.cache
                    while code.max_world != typemax(UInt)
                        isdefined(code, :next) || return false
                        code = code.next
                    end
                    return true
                end
            end
            return false
        end

        ptr_val = Ptr{LLVM.API.LLVMValueRef}
        entries = (
            (C.enzyme_custom_fwd, (LLVM.IRBuilder, LLVM.CallInst, C.GradientUtils, ptr_val, ptr_val)),
            (C.enzyme_custom_augfwd, (LLVM.IRBuilder, LLVM.CallInst, C.GradientUtils, ptr_val, ptr_val, ptr_val)),
            (C.enzyme_custom_rev, (LLVM.IRBuilder, LLVM.CallInst, C.GradientUtils, Union{Nothing, LLVM.Value})),
            (C.enzyme_custom_diffuse, (LLVM.CallInst, C.GradientUtils, LLVM.Value, Bool, Enzyme.API.CDerivativeMode)),
            (C.enzyme_custom_common_rev, (Bool, LLVM.IRBuilder, LLVM.CallInst, C.GradientUtils, ptr_val, ptr_val, Union{Nothing, LLVM.Value})),
            (C._codeinst_impl, (Core.MethodInstance, UInt)),
            (Enzyme.typetree, (Type, LLVM.Context, String, Enzyme.TypeTreeTable)),
            (Enzyme.typetree_inner, (Type, LLVM.Context, String, Enzyme.TypeTreeTable)),
            (Enzyme.typetree_inner, (Type{<:Union{Ptr, Core.LLVMPtr}}, LLVM.Context, String, Enzyme.TypeTreeTable)),
            (
                @static if VERSION < v"1.11-"
                    ((Enzyme.typetree_inner, (Type{<:Array}, LLVM.Context, String, Enzyme.TypeTreeTable)),)
                else
                    (
                        (Enzyme.typetree_inner, (Type{<:GenericMemory}, LLVM.Context, String, Enzyme.TypeTreeTable)),
                        (Enzyme.typetree_inner, (Type{<:GenericMemoryRef}, LLVM.Context, String, Enzyme.TypeTreeTable)),
                    )
                end
            )...,
            (C.Interpreter.codeinst_entry, (Core.CodeInstance,)),
            (
                C.julia_error,
                (Cstring, LLVM.API.LLVMValueRef, Enzyme.API.ErrorType, Ptr{Cvoid}, LLVM.API.LLVMValueRef, LLVM.API.LLVMBuilderRef),
            ),
            (
                C.julia_error,
                (String, LLVM.API.LLVMValueRef, Enzyme.API.ErrorType, Ptr{Cvoid}, LLVM.API.LLVMValueRef, LLVM.API.LLVMBuilderRef, Union{Enzyme.EnzymeContext, Nothing}),
            ),
            (
                @static if VERSION >= v"1.12-"
                    (
                        (C.Interpreter.try_stub_custom_rule, (C.Interpreter.EnzymeInterpreter, Core.MethodInstance)),
                        (C.stub_primal_function!, (LLVM.Function, Core.MethodInstance, Type, Core.CodeInstance, Enzyme.EnzymeContext)),
                        (C.lower_primal_stubs!, (LLVM.Module, UInt, Enzyme.EnzymeContext, LLVM.Function, Nothing)),
                    )
                else
                    ()
                end
            )...,
        )
        all_precompiled = all(e -> has_valid_code(e[1], e[2]), entries)

        m_common = only(methods(C.enzyme_custom_common_rev))
        n_common_before = count(!isnothing, Base.specializations(m_common))

        struct _PrecompRuleOp end
        (::_PrecompRuleOp)(x::Vector{Float64}) = sum(x)
        function Enzyme.EnzymeRules.augmented_primal(
                config::Enzyme.EnzymeRules.RevConfigWidth{1},
                ::Const{_PrecompRuleOp},
                ::Type{RT},
                x::Enzyme.Annotation{Vector{Float64}},
            ) where {RT <: Active}
            primal = Enzyme.EnzymeRules.needs_primal(config) ? sum(x.val) : nothing
            return Enzyme.EnzymeRules.AugmentedReturn(primal, nothing, length(x.val))
        end
        function Enzyme.EnzymeRules.reverse(
                config::Enzyme.EnzymeRules.RevConfigWidth{1},
                ::Const{_PrecompRuleOp},
                dret::Active,
                tape::Int,
                x::Enzyme.Annotation{Vector{Float64}},
            )
            !(x isa Const) && (x.dval .+= dret.val)
            return (nothing,)
        end
        _call_precomp_rule(x, op) = op(x)
        g = Enzyme.gradient(Enzyme.ReverseWithPrimal, _call_precomp_rule, [1.0, 2.0], Const(_PrecompRuleOp()))

        n_common_after = count(!isnothing, Base.specializations(m_common))

        _nospec_probe(@nospecialize(T::Type), x::Float64) = (T, x)
        w = Base.get_world_counter()
        mi_probe = first(Base.method_instances(_nospec_probe, (Type{Float64}, Float64), w))
        ci_probe = C._codeinst_impl(mi_probe, w)
        ci_ok = ci_probe isa Core.CodeInstance && C.codeinst_mi(ci_probe) === mi_probe

        print(all_precompiled, " ", n_common_before == n_common_after, " ", g.val, " ", ci_ok)
        """
        ok, fields = run_child(load_path, custom_rules_code)
        @test ok
        if ok
            @test fields[1] == "true"
            @test fields[2] == "true"
            @test parse(Float64, fields[3]) ≈ 3.0
            @test fields[4] == "true"
        end
    end
end

# A generated function runs its generator in the world of its method's definition (Julia
# 1.12+), where a helper defined later in `Enzyme.jl` does not exist yet when Enzyme is loaded
# from source instead of from a package image. `runtime_iterate_rev` calls `vaEltypes` from
# its generator, and iterating a tuple of run-time length is what reaches it.
@testset "Enzyme loaded without a package image" begin
    code = """
    using Enzyme
    apply(v, f) = f(v)
    energy(t, v) = sum(b -> (b[1] - v[1])^2, t)
    closure(m) = v -> energy(Tuple(a for a in Base.inferencebarrier(m) if length(a) == 1), v)
    v = [0.3]
    dv = zero(v)
    autodiff(Reverse, apply, Active, Duplicated(v, dv), Const(closure(([0.8], [1.8], [1.0, 2.0]))))
    print(dv[1])
    """
    exec = String[arg for arg in Base.julia_cmd().exec if !ignores_pkgimages(arg)]
    push!(exec, "--compiled-modules=no")
    out = IOBuffer()
    err = IOBuffer()
    ok = success(
        pipeline(
            `$(Cmd(exec)) --project=$(Base.active_project()) --startup-file=no -e $code`;
            stdout = out, stderr = err,
        )
    )
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
    ok && @test parse(Float64, String(take!(out))) ≈ -4.0
end
