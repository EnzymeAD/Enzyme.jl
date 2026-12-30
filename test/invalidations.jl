module InvalidationTests

using Enzyme
using Test

const LLVM = Enzyme.LLVM
const GPUCompiler = Enzyme.Compiler.GPUCompiler

function ignores_pkgimages(arg::AbstractString)
    return startswith(arg, "--check-bounds") ||
        startswith(arg, "--code-coverage") ||
        startswith(arg, "--track-allocation") ||
        startswith(arg, "--inline") ||
        startswith(arg, "--pkgimages")
end

function child_julia_cmd()
    exec = String[arg for arg in Base.julia_cmd().exec if !ignores_pkgimages(arg)]
    push!(exec, "--pkgimages=yes")
    return Cmd(exec)
end

@testset "show(::IO, ::Type) invalidations" begin
    @testset "lazy error formatting" begin
        err = try
            Enzyme.Compiler.default_adjoint(Int)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("Int", sprint(showerror, err))
    end

    # Packages like AbstractPPL extend `Base.show(::IO, ::Type{...})`. Defining such a
    # method should not invalidate Enzyme's compiler just because cold error paths or
    # internal LLVM names format types.
    @testset "compiled functions stay valid after Base.show(::IO, ::Type)" begin
        code = raw"""
            import Enzyme
            const LLVM = Enzyme.LLVM
            const GPUCompiler = Enzyme.Compiler.GPUCompiler

            function isvalid_code(f, types)
                m = which(f, types)
                sig = Tuple{Core.Typeof(f), types...}
                mi = nothing
                for s in Base.specializations(m)
                    s === nothing && continue
                    if s.specTypes == sig
                        mi = s
                        break
                    end
                end
                mi === nothing && return false
                isdefined(mi, :cache) || return false
                code = mi.cache
                while code.max_world != typemax(UInt)
                    isdefined(code, :next) || return false
                    code = code.next
                end
                return true
            end

            core_functions = [
                "active_reg_inner" => (
                    Enzyme.Compiler.active_reg_inner,
                    (Type, Base.IdSet{Type}, Base.IdSet{Any}, Bool, Bool, Bool),
                ),
                "default_adjoint" => (Enzyme.Compiler.default_adjoint, (Type,)),
            ]

            llvm_functions = [
                "should_recurse" => (
                    Enzyme.Compiler.should_recurse,
                    (Type, LLVM.LLVMType, GPUCompiler.ArgumentCC, LLVM.DataLayout),
                ),
                "create_recursive_stores" => (
                    Enzyme.Compiler.create_recursive_stores,
                    (LLVM.IRBuilder, DataType, LLVM.Value, Nothing),
                ),
                "zero_allocation" => (
                    Enzyme.Compiler.zero_allocation,
                    (
                        LLVM.IRBuilder,
                        DataType,
                        LLVM.LLVMType,
                        LLVM.Value,
                        LLVM.Value,
                        LLVM.Value,
                        Bool,
                        Bool,
                    ),
                ),
                "equivalent_rooted_type" => (
                    Enzyme.Compiler.equivalent_rooted_type,
                    (DataType,),
                ),
                "emit_conditional_throw!" => (
                    Enzyme.Compiler.emit_conditional_throw!,
                    (LLVM.IRBuilder, LLVM.Value, Type, LLVM.Value),
                ),
                "typetree_inner" => (
                    Enzyme.typetree_inner,
                    (Type, LLVM.Context, String, Enzyme.TypeTreeTable),
                ),
            ]

            llvm_probes = [
                (LLVM.triple, (LLVM.Module,)),
                (LLVM.LLVMType, (LLVM.API.LLVMTypeRef,)),
                (LLVM.Instruction, (LLVM.API.LLVMValueRef,)),
            ]
            for probe in llvm_probes
                precompile(probe...)
            end
            for (name, (f, types)) in core_functions
                precompile(f, types) && isvalid_code(f, types) ||
                    error("$name failed to compile")
            end
            for (name, (f, types)) in llvm_functions
                precompile(f, types) && isvalid_code(f, types) ||
                    error("$name failed to compile")
            end

            struct Foo end
            Base.show(io::IO, ::Type{Foo}) = print(io, "Foo")

            invalidated = String[]
            for (name, (f, types)) in core_functions
                isvalid_code(f, types) || push!(invalidated, name)
            end
            # LLVM-calling functions can only stay valid when LLVM.jl itself is not
            # invalidated by `show(::IO, ::Type)` (JuliaLLVM/LLVM.jl#751) and on Julia 1.12+
            # (on Julia < 1.12, `Base.throw_checksize_error` for `AbstractArray[UnitRange]`
            # slices such as `LLVM.UserOperandSet[2:end]` still formats `Base.OneTo` via
            # `show(::IO, ::Type)`).
            if VERSION >= v"1.12" && all(probe -> isvalid_code(probe...), llvm_probes)
                for (name, (f, types)) in llvm_functions
                    isvalid_code(f, types) || push!(invalidated, name)
                end
            end
            isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
        """
        cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
        out = IOBuffer()
        err = IOBuffer()
        ok = success(pipeline(cmd; stdout = out, stderr = err))
        ok || println(stderr, "Child process failed:\n", String(take!(err)))
        @test ok
    end
end

@testset "check_specsig LLVM.Attribute invalidations" begin
    code = raw"""
        import Enzyme
        const LLVM = Enzyme.LLVM

        function isvalid_code(f, types)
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

        sig_types = (LLVM.Function, Core.MethodInstance, Type)
        precompile(Enzyme.Compiler.check_specsig, sig_types)
        isvalid_code(Enzyme.Compiler.check_specsig, sig_types) ||
            error("check_specsig failed to compile")

        struct FakeCmp end
        Base.:(>=)(::FakeCmp, ::Int) = false
        Base.:(==)(::Integer, ::FakeCmp) = false

        isvalid_code(Enzyme.Compiler.check_specsig, sig_types) ||
            error("Invalidated check_specsig")
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "_thunk Base.convert invalidations" begin
    code = raw"""
        import Enzyme
        const GPUCompiler = Enzyme.Compiler.GPUCompiler

        function isvalid_code(f, types)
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

        jobT = GPUCompiler.CompilerJob{
            Enzyme.Compiler.EnzymeTarget{GPUCompiler.NativeCompilerTarget},
            Enzyme.Compiler.EnzymeCompilerParams{Enzyme.Compiler.PrimalCompilerParams},
        }
        specs = Any[
            "_thunk(abstract)" => (Enzyme.Compiler._thunk, (GPUCompiler.CompilerJob, Bool)),
            "_thunk(concrete)" => (Enzyme.Compiler._thunk, (jobT, Bool)),
        ]
        if Enzyme.Compiler.HAS_GPUCOMPILER_2
            call_record_symbolic_slots!(mod, relocs_box, ctx) =
                Enzyme.Compiler.record_symbolic_slots!(mod, relocs_box[1], ctx)
            push!(
                specs,
                "record_symbolic_slots!" => (
                    call_record_symbolic_slots!,
                    (Enzyme.LLVM.Module, Vector{Any}, Enzyme.EnzymeContext),
                ),
            )
        end
        compile_probe = (GPUCompiler.compile, (Symbol, GPUCompiler.CompilerJob))
        precompile(compile_probe...)
        isvalid_code(compile_probe...) ||
            error("GPUCompiler.compile failed to compile")
        for (name, (f, types)) in specs
            precompile(f, types)
            isvalid_code(f, types) || error("$name failed to compile")
        end

        struct FakeConvert end
        Base.convert(::Type{String}, ::FakeConvert) = ""

        # `_thunk` can only stay valid when `GPUCompiler.compile` itself is not
        # invalidated by `Base.convert(::Type{String}, ...)`. On GPUCompiler 2.x,
        # `compile` isolates `compile_unhooked` behind `invoke_compiler`; on
        # GPUCompiler 1.x + Julia 1.12+, `compile` calls `compile_unhooked`
        # directly and inherits `GPUCompiler.emit_llvm`'s `Dict{CompilerJob, String}`
        # `convert` edge.
        if isvalid_code(compile_probe...)
            invalidated = [name for (name, (f, types)) in specs if !isvalid_code(f, types)]
            isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
        end
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "active_reg Base.:| invalidations" begin
    code = raw"""
        import Enzyme

        function isvalid_code(f, types)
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

        specs = [
            "active_reg_inner" => (
                Enzyme.Compiler.active_reg_inner,
                (Type, Base.IdSet{Type}, Base.IdSet{Any}, Bool, Bool, Bool),
            ),
            "active_reg_recur" => (
                Enzyme.Compiler.active_reg_recur,
                (Type, Base.IdSet{Type}, Base.IdSet{Any}, Bool, Bool, Bool),
            ),
        ]
        for (name, (f, types)) in specs
            precompile(f, types)
            isvalid_code(f, types) || error("$name failed to compile")
        end

        struct FakeBitOr end
        Base.:(|)(x, ::FakeBitOr) = x

        invalidated = [name for (name, (f, types)) in specs if !isvalid_code(f, types)]
        isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "enzyme_call generator invalidations" begin
    code = raw"""
        import Enzyme

        function isvalid_mi(mi::Core.MethodInstance)
            isdefined(mi, :cache) || return false
            code = mi.cache
            while code.max_world != typemax(UInt)
                isdefined(code, :next) || return false
                code = code.next
            end
            return true
        end

        gen = only(methods(Enzyme.Compiler.enzyme_call)).generator.gen
        gm = only(methods(gen))
        gen_mis = [s for s in Base.specializations(gm) if s !== nothing && isvalid_mi(s)]
        if isempty(gen_mis)
            precompile(gen, ntuple(_ -> Any, gm.nargs - 1))
            gen_mis = [s for s in Base.specializations(gm) if s !== nothing && isvalid_mi(s)]
        end
        isempty(gen_mis) && error("enzyme_call generator failed to compile")

        struct FakeScalar end
        Base.:(!=)(::Integer, ::FakeScalar) = false
        Base.:(==)(::Integer, ::FakeScalar) = false
        Base.string(::FakeScalar) = "FakeScalar"

        all(isvalid_mi, gen_mis) || error("Invalidated enzyme_call generator")
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "is_memory_instance == invalidations" begin
    code = raw"""
        import Enzyme

        function isvalid_code(f, types)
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

        precompile(Enzyme.Compiler.is_memory_instance, (Any,))
        isvalid_code(Enzyme.Compiler.is_memory_instance, (Any,)) ||
            error("is_memory_instance failed to compile")

        struct FakeEq end
        Base.:(==)(::AbstractArray, ::FakeEq) = false

        isvalid_code(Enzyme.Compiler.is_memory_instance, (Any,)) ||
            error("Invalidated is_memory_instance")
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "typed compiler boundaries isolate upstream invalidations" begin
    code = raw"""
        import Enzyme
        const LLVM = Enzyme.LLVM
        const GPUCompiler = Enzyme.Compiler.GPUCompiler

        function isvalid_code(f, types)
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

        interpT = Enzyme.Compiler.Interpreter.EnzymeInterpreter{Nothing}
        enzymeJobT = GPUCompiler.CompilerJob{
            Enzyme.Compiler.EnzymeTarget{GPUCompiler.NativeCompilerTarget},
            Enzyme.Compiler.EnzymeCompilerParams{Enzyme.Compiler.PrimalCompilerParams},
        }
        specs = Any[
            "return_type" => (Enzyme.Compiler.return_type, (interpT, Core.MethodInstance)),
            "primal_return_type_world(mi)" => (
                Enzyme.Compiler.primal_return_type_world,
                (Enzyme.Mode, UInt, Core.MethodInstance),
            ),
            "primal_return_type_world(TT)" => (
                Enzyme.Compiler.primal_return_type_world,
                (Enzyme.Mode, UInt, Type),
            ),
            "codeinst" => (Enzyme.Compiler.codeinst, (Core.MethodInstance, UInt)),
            "rewrite_union_returns_as_ref" => (
                Enzyme.Compiler.rewrite_union_returns_as_ref,
                (LLVM.Function, Int64, UInt, Int, Enzyme.EnzymeContext),
            ),
            "refers_to" => (Enzyme.Compiler.refers_to, (LLVM.Value, LLVM.GlobalVariable)),
        ]
        if Enzyme.Compiler.HAS_GPUCOMPILER_2
            push!(
                specs,
                "emit_unresolved_llvm" => (Enzyme.Compiler.emit_unresolved_llvm, (GPUCompiler.CompilerJob,)),
                "relocate_julia_value_globals!" => (
                    Enzyme.Compiler.relocate_julia_value_globals!,
                    (LLVM.Module, GPUCompiler.Relocations, Dict{String, Any}, String),
                ),
                "compile_unhooked_impl" => (Enzyme.Compiler.compile_unhooked_impl, (Symbol, enzymeJobT)),
            )
        end
        for (name, (f, types)) in specs
            precompile(f, types)
            isvalid_code(f, types) || error("$name failed to compile")
        end

        struct FakeReal <: Real end
        Base.convert(::Type{T}, ::FakeReal) where {T<:Real} = zero(T)
        Base.convert(::Type{String}, ::FakeReal) = ""
        Base.:(>)(::FakeReal, ::Int) = false
        Base.:(>=)(::FakeReal, ::Int) = false
        Base.:(!=)(::FakeReal, ::Real) = true

        invalidated = [name for (name, (f, types)) in specs if !isvalid_code(f, types)]
        isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "GPUCompiler backend hook invalidations" begin
    enzymeJobT = Enzyme.Compiler.GPUCompiler.CompilerJob{
        Enzyme.Compiler.EnzymeTarget{Enzyme.Compiler.GPUCompiler.NativeCompilerTarget},
        Enzyme.Compiler.EnzymeCompilerParams{Enzyme.Compiler.PrimalCompilerParams},
    }
    @test only(Base.return_types(Enzyme.Compiler.GPUCompiler.get_interpreter, (enzymeJobT,))) ===
        Enzyme.Compiler.Interpreter.EnzymeInterpreter{Nothing}

    code = raw"""
        import Enzyme
        const LLVM = Enzyme.LLVM
        const GPUCompiler = Enzyme.Compiler.GPUCompiler

        function isvalid_code(f, types)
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

        enzymeJobT = GPUCompiler.CompilerJob{
            Enzyme.Compiler.EnzymeTarget{GPUCompiler.NativeCompilerTarget},
            Enzyme.Compiler.EnzymeCompilerParams{Enzyme.Compiler.PrimalCompilerParams},
        }
        specs = Any[
            "exception_site_job" => (Enzyme.Compiler.exception_site_job, ()),
            "emit_error" => (
                (B, s) -> Enzyme.Compiler.emit_error(B, nothing, s, Enzyme.Compiler.EnzymeRuntimeException, nothing),
                (LLVM.IRBuilder, String),
            ),
            "get_interpreter" => (GPUCompiler.get_interpreter, (enzymeJobT,)),
            "method_table_view" => (job -> GPUCompiler.method_table_view(job), (enzymeJobT,)),
            "method_table" => (job -> GPUCompiler.method_table(job), (enzymeJobT,)),
            "bakes_julia_values" => (job -> Enzyme.Compiler.bakes_julia_values(job), (enzymeJobT,)),
        ]
        if isdefined(Enzyme.Compiler, :enzyme_cache_owner)
            push!(specs, "enzyme_cache_owner" => (Enzyme.Compiler.enzyme_cache_owner, (enzymeJobT,)))
        end
        if Enzyme.Compiler.HAS_GPUCOMPILER_2
            push!(specs, "compile_unhooked_impl" => (Enzyme.Compiler.compile_unhooked_impl, (Symbol, enzymeJobT)))
            push!(
                specs,
                "compile_unhooked_impl (abstract)" => (
                    Enzyme.Compiler.compile_unhooked_impl,
                    (Symbol, GPUCompiler.CompilerJob{<:Enzyme.Compiler.EnzymeTarget}),
                ),
            )
            push!(
                specs,
                "compile_unhooked (abstract)" => (
                    GPUCompiler.compile_unhooked,
                    (Symbol, GPUCompiler.CompilerJob{<:Enzyme.Compiler.EnzymeTarget}),
                ),
            )
        end
        for (name, (f, types)) in specs
            precompile(f, types)
            isvalid_code(f, types) || error("$name failed to compile")
        end

        # Simulate loading another GPUCompiler backend (e.g. KernelAbstractions.POCL, Metal, CUDA)
        struct FakeBackendTarget <: GPUCompiler.AbstractCompilerTarget end
        struct FakeBackendParams <: GPUCompiler.AbstractCompilerParams end
        const FakeBackendJob = GPUCompiler.CompilerJob{FakeBackendTarget, FakeBackendParams}
        if isdefined(GPUCompiler, :uses_exception_sites)
            GPUCompiler.uses_exception_sites(::FakeBackendJob) = true
        end
        if isdefined(GPUCompiler, :emit_exception_site!)
            GPUCompiler.emit_exception_site!(::FakeBackendJob, ::LLVM.IRBuilder, ::String, ::String, ::LLVM.Instruction) = nothing
        end
        if isdefined(GPUCompiler, :relocation_lowering)
            GPUCompiler.relocation_lowering(::FakeBackendJob) = :table
        end
        if isdefined(GPUCompiler, :method_tables)
            GPUCompiler.method_tables(::FakeBackendJob) = ()
        end
        GPUCompiler.method_table(::FakeBackendJob) = nothing
        GPUCompiler.prepare_job!(::FakeBackendJob) = nothing
        GPUCompiler.optimize_module!(::FakeBackendJob, ::LLVM.Module) = nothing
        GPUCompiler.runtime_module(::FakeBackendJob) = Main

        invalidated = [name for (name, (f, types)) in specs if !isvalid_code(f, types)]
        isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "sizeof, KeySet, and AbstractString invalidations" begin
    code = raw"""
        import Enzyme
        const LLVM = Enzyme.LLVM
        const GPUCompiler = Enzyme.Compiler.GPUCompiler

        function isvalid_code(f, types)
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

        interpT = Enzyme.Compiler.Interpreter.EnzymeInterpreter{Nothing}
        jobT = GPUCompiler.CompilerJob{GPUCompiler.NativeCompilerTarget, Enzyme.Compiler.PrimalCompilerParams}
        sizeof_specs = Any[
            "union_alloca_info" => (Enzyme.Compiler.union_alloca_info, (Union,)),
            "isghostty" => (Enzyme.Compiler.isghostty, (Type,)),
            "actual_size" => (Enzyme.Compiler.actual_size, (Type,)),
            "typed_fieldoffset" => (Enzyme.typed_fieldoffset, (Type, Int)),
            "typetree_inner" => (Enzyme.typetree_inner, (Type, LLVM.Context, String, Enzyme.TypeTreeTable)),
        ]
        sret_sizeof_specs = Any[
            "emit_allocobj!" => (Enzyme.Compiler.emit_allocobj!, (LLVM.IRBuilder, DataType, String)),
            "julia_allocator" => (
                Enzyme.Compiler.julia_allocator,
                (
                    LLVM.IRBuilder,
                    LLVM.LLVMType,
                    LLVM.Value,
                    LLVM.Value,
                    UInt8,
                    Ptr{Ptr{LLVM.API.LLVMOpaqueValue}},
                ),
            ),
        ]
        llvmbc_specs = Any[
            "try_import_llvmbc" => (
                Enzyme.Compiler.try_import_llvmbc,
                (LLVM.Module, String, String, Set{String}),
            ),
        ]
        validation_specs = Any[
            "check_ir" => (Enzyme.Compiler.check_ir, (interpT, jobT, LLVM.Module, Enzyme.EnzymeContext)),
            "check_ir!" => (
                Enzyme.Compiler.check_ir!,
                (
                    interpT,
                    jobT,
                    Vector{Enzyme.Compiler.IRError},
                    Set{String},
                    LLVM.CallInst,
                    Vector{LLVM.CallInst},
                    LLVM.Module,
                    Enzyme.EnzymeContext,
                ),
            ),
        ]
        bt_probe = (calls -> GPUCompiler.backtrace(calls[1]), (Vector{LLVM.CallInst},))
        sret_probe = (
            (types, llvmts) -> GPUCompiler.deserves_sret(types[1], llvmts[1]),
            (Vector{DataType}, Vector{LLVM.LLVMType}),
        )
        for (name, (f, types)) in vcat(
            sizeof_specs,
            sret_sizeof_specs,
            llvmbc_specs,
            validation_specs,
            Any["bt_probe" => bt_probe, "sret_probe" => sret_probe],
        )
            precompile(f, types)
            isvalid_code(f, types) || error("$name failed to compile")
        end

        struct FakeString <: AbstractString end
        Base.cconvert(::Type{Cstring}, ::FakeString) = Cstring(C_NULL)

        invalidated = [
            "$name (cconvert)" for (name, (f, types)) in vcat(llvmbc_specs, sret_sizeof_specs, validation_specs) if !isvalid_code(f, types)
        ]

        Base.thisind(::FakeString, i::Int) = i

        for (name, (f, types)) in vcat(llvmbc_specs, sret_sizeof_specs)
            isvalid_code(f, types) || push!(invalidated, "$name (thisind)")
        end
        if isvalid_code(bt_probe...)
            for (name, (f, types)) in validation_specs
                isvalid_code(f, types) || push!(invalidated, "$name (thisind)")
            end
        end

        struct FakeDict{K, V} <: AbstractDict{K, V} end
        Base.iterate(::Base.KeySet{<:Any, <:FakeDict}, state = 1) = nothing

        for (name, (f, types)) in vcat(llvmbc_specs, sret_sizeof_specs)
            isvalid_code(f, types) || push!(invalidated, "$name (KeySet)")
        end
        if isvalid_code(bt_probe...)
            for (name, (f, types)) in validation_specs
                isvalid_code(f, types) || push!(invalidated, "$name (KeySet)")
            end
        end

        struct FakeSized end
        Base.sizeof(::Type{FakeSized}) = 8

        for (name, (f, types)) in vcat(sizeof_specs, llvmbc_specs)
            isvalid_code(f, types) || push!(invalidated, "$name (sizeof)")
        end
        if isvalid_code(sret_probe...)
            for (name, (f, types)) in sret_sizeof_specs
                isvalid_code(f, types) || push!(invalidated, "$name (sizeof)")
            end
            if isvalid_code(bt_probe...)
                for (name, (f, types)) in validation_specs
                    isvalid_code(f, types) || push!(invalidated, "$name (sizeof)")
                end
            end
        end
        isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "_link InlineThunk >= invalidations" begin
    t = Enzyme.Compiler.InlineThunk{:mod, :fn}((1, "a"))
    @test t isa Enzyme.Compiler.InlineThunk{:mod, :fn, 2}
    @test t.values == (1, "a")
    @test Enzyme.Compiler.InlineThunk{:mod, :fn}(()) isa Enzyme.Compiler.InlineThunk{:mod, :fn, 0}

    code = raw"""
        import Enzyme
        const LLVM = Enzyme.LLVM
        const GPUCompiler = Enzyme.Compiler.GPUCompiler

        function isvalid_mi(mi::Core.MethodInstance)
            isdefined(mi, :cache) || return false
            code = mi.cache
            while code.max_world != typemax(UInt)
                isdefined(code, :next) || return false
                code = code.next
            end
            return true
        end

        enzymeJobT = GPUCompiler.CompilerJob{
            Enzyme.Compiler.EnzymeTarget{GPUCompiler.NativeCompilerTarget},
            Enzyme.Compiler.EnzymeCompilerParams{Enzyme.Compiler.PrimalCompilerParams},
        }
        sig = (
            enzymeJobT,
            LLVM.Module,
            Vector{Any},
            String,
            String,
            DataType,
            String,
            Vector{Any},
            Vector{Any},
        )
        precompile(Enzyme.Compiler._link, sig)
        mis = Core.MethodInstance[]
        for m in methods(Enzyme.Compiler._link)
            for s in Base.specializations(m)
                s !== nothing && isvalid_mi(s) && push!(mis, s)
            end
        end
        isempty(mis) && error("_link failed to compile")

        struct FakeCmp end
        Base.:(>=)(::FakeCmp, ::Int) = false

        all(isvalid_mi, mis) || error("Invalidated Enzyme.Compiler._link")
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "enzyme_abstract_call_known != / >= invalidations" begin
    code = raw"""
        import Enzyme
        const Interp = Enzyme.Compiler.Interpreter
        const CC = Core.Compiler

        function isvalid_mi(mi::Core.MethodInstance)
            isdefined(mi, :cache) || return false
            code = mi.cache
            while code.max_world != typemax(UInt)
                isdefined(code, :next) || return false
                code = code.next
            end
            return true
        end

        svT = isdefined(CC, :IRInterpretationState) ? CC.IRInterpretationState : CC.InferenceState
        sig = (
            Interp.EnzymeInterpreter,
            Any,
            CC.ArgInfo,
            CC.StmtInfo,
            Nothing,
            svT,
            Int,
        )
        precompile(Interp.enzyme_abstract_call_known, sig)
        all_mis = Core.MethodInstance[]
        abstract_mis = Core.MethodInstance[]
        for m in methods(Interp.enzyme_abstract_call_known)
            for s in Base.specializations(m)
                s !== nothing && isvalid_mi(s) || continue
                push!(all_mis, s)
                if s.specTypes.parameters[2] === Interp.EnzymeInterpreter
                    push!(abstract_mis, s)
                end
            end
        end
        isempty(all_mis) && error("enzyme_abstract_call_known failed to compile")

        struct FakeCmp end
        # Check abstract EnzymeInterpreter specializations against `>=` and `!=`:
        # concrete EnzymeInterpreter{Nothing} specializations on Julia 1.12-1.13.5
        # also pull Compiler.try_resolve_finalizer! (`>=(::Any, 4)`, fixed in
        # julia#66068), and on Julia <= 1.13.6 pull Compiler.narrow_opaque_closure!
        # (`!=(::Any, ::Any)`, fixed in julia#66030).
        Base.:(>=)(::FakeCmp, ::Int) = false
        all(isvalid_mi, abstract_mis) || error("Invalidated abstract enzyme_abstract_call_known after >=")
        if VERSION < v"1.12-" || VERSION >= v"1.13.6"
            all(isvalid_mi, all_mis) || error("Invalidated enzyme_abstract_call_known after >=")
        end

        Base.:(!=)(::FakeCmp, ::Nothing) = true
        all(isvalid_mi, abstract_mis) || error("Invalidated abstract enzyme_abstract_call_known after !=")
        if VERSION >= v"1.14-"
            all(isvalid_mi, all_mis) || error("Invalidated enzyme_abstract_call_known after !=")
        end
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "Julia 1.10-1.14 cross-version invalidations" begin
    # Verify create_fresh_codeinfo produces the exact ssaflags vector type without conversion.
    ci = Enzyme.create_fresh_codeinfo(identity, LineNumberNode(1, :test), UInt(1), Any[:f], Any[:(return nothing)])
    @test typeof(ci.ssaflags) === fieldtype(Core.CodeInfo, :ssaflags)
    @test length(ci.ssaflags) == 1

    code = raw"""
        import Enzyme
        const LLVM = Enzyme.LLVM

        function isvalid_code(f, types)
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

        shadow_probe = (ts -> Enzyme.API.EnzymeGetShadowType(1, ts[1]), (Vector{LLVM.LLVMType},))
        fresh_ci_probe = (
            (world, slots, code) -> Enzyme.create_fresh_codeinfo(identity, LineNumberNode(1, :test), world, slots, code),
            (UInt, Vector{Any}, Vector{Any}),
        )
        specs = Any[
            "abs_typeof" => (
                (vs, ctx) -> Enzyme.Compiler.abs_typeof(vs[1], ctx),
                (Vector{LLVM.Value}, Enzyme.EnzymeContext),
            ),
            "EnzymeGetShadowType" => shadow_probe,
            "memcpy_alloca_to_loadstore" => (
                Enzyme.Compiler.memcpy_alloca_to_loadstore,
                (LLVM.Module, UInt, Enzyme.EnzymeContext),
            ),
            "fixup_metadata!" => (Enzyme.Compiler.fixup_metadata!, (LLVM.Function,)),
            "create_fresh_codeinfo" => fresh_ci_probe,
        ]
        llvm_convert_probe = (T -> convert(LLVM.LLVMType, T), (Type,))
        precompile(llvm_convert_probe...)
        for (name, (f, types)) in specs
            precompile(f, types)
            isvalid_code(f, types) || error("$name failed to compile")
        end

        # Verify fixup_metadata! and create_fresh_codeinfo do not depend on Base.copyto_axcheck!
        for (name, (f, types)) in [
            "fixup_metadata!" => (Enzyme.Compiler.fixup_metadata!, (LLVM.Function,)),
            "create_fresh_codeinfo" => fresh_ci_probe,
        ]
            ir = string(first(code_typed(f, types))[1])
            occursin("copyto_axcheck!", ir) && error("$name unexpectedly calls Base.copyto_axcheck!")
        end

        invalidated = String[]

        struct FakeDict{K, V} <: AbstractDict{K, V} end
        Base.iterate(::Base.KeySet{<:Any, <:FakeDict}, state = 1) = nothing
        for (name, (f, types)) in specs
            isvalid_code(f, types) || push!(invalidated, "$name (KeySet)")
        end

        struct FakePtrArr{T} <: AbstractVector{T} end
        Base.cconvert(::Type{Ptr{T}}, ::FakePtrArr{T}) where {T} = Ptr{T}(C_NULL)
        for (name, (f, types)) in specs
            isvalid_code(f, types) || push!(invalidated, "$name (cconvert Ptr)")
        end

        struct FakeShow end
        Base.show(io::IO, ::Type{FakeShow}) = print(io, "FakeShow")
        llvm_convert_ok = isvalid_code(llvm_convert_probe...)
        for (name, (f, types)) in specs
            # Older LLVM.jl (e.g. v10.5.2 in downgrade CI, pre-LLVM#761) invalidates
            # `convert(LLVMType, ::Type)` on `show(::IO, ::Type)`.
            if !llvm_convert_ok && (name == "abs_typeof" || name == "memcpy_alloca_to_loadstore")
                continue
            end
            isvalid_code(f, types) || push!(invalidated, "$name (show Type)")
        end

        isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "Base.Enum comparison/conversion invalidations" begin
    code = raw"""
        import Enzyme
        const LLVM = Enzyme.LLVM
        const GPUCompiler = Enzyme.Compiler.GPUCompiler

        function isvalid_code(f, types)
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

        jobT = GPUCompiler.CompilerJob{
            Enzyme.Compiler.EnzymeTarget{GPUCompiler.NativeCompilerTarget},
            Enzyme.Compiler.EnzymeCompilerParams{Enzyme.Compiler.PrimalCompilerParams},
        }
        f_deref(inst::LLVM.LoadInst, box::Vector{Any}) =
            Enzyme.Compiler.mark_load_dereferenceable!(
                inst, box[1], box[2]::Union{Nothing, GPUCompiler.ArgumentCC}, nothing
            )

        specs = [
            "active_reg_recur" => (
                Enzyme.Compiler.active_reg_recur,
                (Type, Base.IdSet{Type}, Base.IdSet{Any}, Bool, Bool, Bool),
            ),
            "active_reg_inner" => (
                Enzyme.Compiler.active_reg_inner,
                (Type, Base.IdSet{Type}, Base.IdSet{Any}, Bool, Bool, Bool),
            ),
            "julia_activity_rule" => (
                Enzyme.Compiler.julia_activity_rule,
                (LLVM.Function, Nothing),
            ),
            "lower_convention" => (
                Enzyme.Compiler.lower_convention,
                (
                    Type,
                    LLVM.Module,
                    LLVM.Function,
                    Type,
                    Type,
                    Union{Type, Nothing},
                    Bool,
                    UInt,
                    Core.MethodInstance,
                    Enzyme.EnzymeContext,
                ),
            ),
            "set_module_types!" => (
                Enzyme.Compiler.set_module_types!,
                (
                    Enzyme.Compiler.Interpreter.EnzymeInterpreter{Nothing},
                    LLVM.Module,
                    LLVM.Function,
                    jobT,
                    Vector{Any},
                    Bool,
                    Enzyme.API.LibEnzyme.CDerivativeMode,
                    Enzyme.EnzymeContext,
                ),
            ),
            "enzyme_custom_setup_args" => (
                Enzyme.Compiler.enzyme_custom_setup_args,
                (
                    Nothing,
                    LLVM.CallInst,
                    Enzyme.Compiler.GradientUtils,
                    Core.MethodInstance,
                    Type,
                    Bool,
                    Bool,
                    Nothing,
                ),
            ),
            "mark_load_dereferenceable!" => (
                f_deref,
                (LLVM.LoadInst, Vector{Any}),
            ),
        ]
        for (name, (f, types)) in specs
            precompile(f, types)
            isvalid_code(f, types) || error("$name failed to compile")
        end

        struct FakeEnumWrapper{E <: Base.Enum}
            val::Int
        end
        Base.:(==)(x::FakeEnumWrapper{E}, y::E) where {E <: Base.Enum} = x.val == Int(y)
        Base.:(==)(x::E, y::FakeEnumWrapper{E}) where {E <: Base.Enum} = Int(x) == y.val
        Base.:(!=)(x::FakeEnumWrapper{E}, y::E) where {E <: Base.Enum} = x.val != Int(y)
        Base.:(!=)(x::E, y::FakeEnumWrapper{E}) where {E <: Base.Enum} = Int(x) != y.val
        Base.convert(::Type{E}, x::FakeEnumWrapper{E}) where {E <: Base.Enum} = E(x.val)

        invalidated = [name for (name, (f, types)) in specs if !isvalid_code(f, types)]
        isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "TupleArray does not invalidate Base.collect / Base.ndims / Base.eltype" begin
    ta = Enzyme.TupleArray((1.0, 2.0, 3.0, 4.0), (2, 2))
    @test eltype(ta) === Float64
    @test eltype(typeof(ta)) === Float64
    @test ndims(ta) === 2
    @test ndims(typeof(ta)) === 2

    code = raw"""
        # Load stdlib SparseArrays beforehand so Julia 1.11's `eltype(::SparseArrays.ReadOnly)`
        # does not trigger a false positive when testing Enzyme's own methods.
        import SparseArrays

        function isvalid_mi(mi)
            isdefined(mi, :cache) || return false
            code = mi.cache
            while code.max_world != typemax(UInt)
                isdefined(code, :next) || return false
                code = code.next
            end
            return true
        end

        f_collect(xs::Vector{Any}) = collect(x isa Int ? x : nothing for x in xs)
        f_ndims(box::Vector{Any}) = ndims(box[1]::AbstractArray)
        f_eltype(box::Vector{Any}) = eltype(box[1]::AbstractArray)
        probes = [
            "collect(Generator)" => (f_collect, (Vector{Any},)),
            "ndims(AbstractArray)" => (f_ndims, (Vector{Any},)),
            "eltype(AbstractArray)" => (f_eltype, (Vector{Any},)),
        ]
        mis = map(probes) do (name, (f, types))
            precompile(f, types)
            mi = only(Base.method_instances(f, types, Base.get_world_counter()))
            isvalid_mi(mi) || error("$name failed to compile")
            name => mi
        end

        import Enzyme

        invalidated = [name for (name, mi) in mis if !isvalid_mi(mi)]
        isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "@record_dep hooks do not invalidate active_reg_inner" begin
    code = raw"""
        import Enzyme

        function isvalid_code(f, types)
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

        specs = [
            "active_reg_inner" => (
                Enzyme.Compiler.active_reg_inner,
                (Type, Base.IdSet{Type}, Base.IdSet{Any}, Bool, Bool, Bool),
            ),
            "active_reg_recur" => (
                Enzyme.Compiler.active_reg_recur,
                (Type, Base.IdSet{Type}, Base.IdSet{Any}, Bool, Bool, Bool),
            ),
        ]
        for (name, (f, types)) in specs
            precompile(f, types)
            isvalid_code(f, types) || error("$name failed to compile")
        end

        struct FakeDevicePtr{T} end
        Base.eltype(::Type{FakeDevicePtr{T}}) where {T} = T
        Enzyme.Compiler.active_reg_nothrow(FakeDevicePtr{Float64}) === Enzyme.Compiler.AnyState ||
            error("expected AnyState before is_mutable_array extension")
        Enzyme.Compiler.active_reg_nothrow(Float64) === Enzyme.Compiler.ActiveState ||
            error("expected ActiveState for Float64")

        Enzyme.Compiler.is_mutable_array(::Type{<:FakeDevicePtr}) = true

        struct FakeInactiveType end
        Enzyme.EnzymeRules.inactive_type(::Type{FakeInactiveType}) = true

        Enzyme.Compiler.active_reg_nothrow(FakeDevicePtr{Float64}) === Enzyme.Compiler.DupState ||
            error("expected DupState after is_mutable_array extension")
        Enzyme.Compiler.active_reg_nothrow(FakeInactiveType) === Enzyme.Compiler.AnyState ||
            error("expected AnyState after inactive_type extension")

        invalidated = [name for (name, (f, types)) in specs if !isvalid_code(f, types)]
        isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "Custom rules, set_module_types!, and invoke_codegen! survive Base extensions" begin
    code = raw"""
        using Enzyme
        const LLVM = Enzyme.LLVM
        const GPUCompiler = Enzyme.GPUCompiler

        function isvalid_code(f, types)
            for mi in Base.method_instances(f, types, Base.get_world_counter())
                isdefined(mi, :cache) || continue
                ci = mi.cache
                while true
                    if ci.max_world == typemax(UInt)
                        return true
                    end
                    isdefined(ci, :next) || break
                    ci = ci.next
                end
            end
            return false
        end

        specs = [
            "set_module_types!" => (
                Enzyme.Compiler.set_module_types!,
                (
                    Enzyme.Compiler.Interpreter.EnzymeInterpreter{Nothing},
                    LLVM.Module,
                    Nothing,
                    GPUCompiler.CompilerJob{GPUCompiler.NativeCompilerTarget, Enzyme.Compiler.PrimalCompilerParams},
                    Vector{Any},
                    Bool,
                    Enzyme.API.LibEnzyme.CDerivativeMode,
                    Enzyme.EnzymeContext,
                ),
            ),
            "invoke_codegen!" => (
                Enzyme.Compiler.invoke_codegen!,
                (Enzyme.API.LibEnzyme.CDerivativeMode, LLVM.Module, Core.MethodInstance, Bool),
            ),
            "enzyme_custom_setup_args" => (
                Enzyme.Compiler.enzyme_custom_setup_args,
                (
                    Union{Nothing, LLVM.IRBuilder},
                    LLVM.CallInst,
                    Enzyme.Compiler.GradientUtils,
                    Core.MethodInstance,
                    Type,
                    Bool,
                    Bool,
                    Union{Nothing, LLVM.Value},
                ),
            ),
            "enzyme_custom_setup_ret" => (
                Enzyme.Compiler.enzyme_custom_setup_ret,
                (
                    Enzyme.Compiler.GradientUtils,
                    LLVM.CallInst,
                    Core.MethodInstance,
                    Type,
                    Union{Nothing, LLVM.IRBuilder},
                ),
            ),
            "enzyme_custom_fwd" => (
                Enzyme.Compiler.enzyme_custom_fwd,
                (
                    LLVM.IRBuilder,
                    LLVM.CallInst,
                    Enzyme.Compiler.GradientUtils,
                    Ptr{Ptr{LLVM.API.LLVMOpaqueValue}},
                    Ptr{Ptr{LLVM.API.LLVMOpaqueValue}},
                ),
            ),
            "enzyme_custom_common_rev" => (
                Enzyme.Compiler.enzyme_custom_common_rev,
                (
                    Bool,
                    LLVM.IRBuilder,
                    LLVM.CallInst,
                    Enzyme.Compiler.GradientUtils,
                    Ptr{Ptr{LLVM.API.LLVMOpaqueValue}},
                    Ptr{Ptr{LLVM.API.LLVMOpaqueValue}},
                    Union{Nothing, LLVM.Value},
                ),
            ),
            "_relax_rule_signature" => (
                Enzyme.EnzymeCore.EnzymeRules._relax_rule_signature,
                (Type,),
            ),
        ]
        llvm_convert_probe = (T -> convert(LLVM.LLVMType, T), (Type,))
        show_sym_probe = (repr, (Symbol,))
        precompile(llvm_convert_probe...)
        precompile(show_sym_probe...)
        for (name, (f, types)) in specs
            precompile(f, types)
            isvalid_code(f, types) || error("$name failed to compile")
        end

        struct FakeType end
        struct FakeDim end
        struct FakeTracked <: Real end
        struct FakeOnes <: AbstractVector{Int} end
        struct FakeInit end

        Base.string(::FakeType) = "FakeType"
        Base.show(io::IO, ::Tuple{FakeDim, Vararg{FakeDim}}) = print(io, "FakeDims")
        Base.:(!=)(::Integer, ::FakeTracked) = true
        Base.:(!=)(::FakeTracked, ::Integer) = true
        Base.:(>)(::FakeTracked, ::Number) = true
        Base.reduce_first(::typeof(+), ::FakeOnes) = 0
        Base.convert(::Type{R}, ::FakeTracked) where {R <: Real} = error()
        Base.convert(::Type{T}, ::FakeInit) where {T <: Union{AbstractString, Number}} = error()

        invalidated = [name for (name, (f, types)) in specs if !isvalid_code(f, types)]
        isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))

        Base.show(io::IO, ::Type{FakeType}) = print(io, "FakeType")
        # Gate only the `show(::IO, ::Type)` sub-check on upstream support: older
        # LLVM.jl (pre-LLVM#761, e.g. downgrade CI v10.5.2) invalidates
        # `convert(LLVMType, ::Type)`, and Julia 1.11's `repr(::Symbol)` goes
        # through `StyledStrings` -> `show(::IO, ::Type)`.
        if isvalid_code(llvm_convert_probe...) && isvalid_code(show_sym_probe...)
            invalidated = [name for (name, (f, types)) in specs if !isvalid_code(f, types)]
            isempty(invalidated) || error("Invalidated (show Type): " * join(invalidated, ", "))
        end
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

@testset "EnzymeInterpreter{Nothing} survives hooks on other AbstractInterpreters and handlers" begin
    code = raw"""
        using Enzyme
        const CC = Core.Compiler
        const EI = Enzyme.Compiler.Interpreter.EnzymeInterpreter{Nothing}
        const InfStateT = CC.InferenceState isa UnionAll ? CC.InferenceState{EI} : CC.InferenceState
        const IRStateT = CC.IRInterpretationState isa UnionAll ? CC.IRInterpretationState{EI} : CC.IRInterpretationState

        function isvalid_sig(sig)
            world = Base.get_world_counter()
            for m in Base._methods_by_ftype(sig, -1, world)
                for mi in Base.specializations(m.method)
                    mi === nothing && continue
                    mi.specTypes == sig || continue
                    isdefined(mi, :cache) || continue
                    ci = mi.cache
                    while true
                        if ci.max_world == typemax(UInt)
                            return true
                        end
                        isdefined(ci, :next) || break
                        ci = ci.next
                    end
                end
            end
            return false
        end

        const BCType = typeof(Base.Broadcast.broadcasted(+, [1.0], [2.0]))
        # Each entry is (name, precompile_sig, check_sig)
        specs = Tuple{String, Any, Any}[]
        @static if Enzyme.Compiler.Interpreter.HAS_CALL_VTYPES
            s1 = Tuple{
                typeof(CC.abstract_call_gf_by_type),
                EI, Any, CC.ArgInfo, CC.StmtInfo, Any, Union{Nothing, CC.VarTable}, InfStateT, Int,
            }
            s2 = Tuple{
                typeof(CC.abstract_call_gf_by_type),
                EI, Any, CC.ArgInfo, CC.StmtInfo, Any, Union{Nothing, CC.VarTable}, IRStateT, Int,
            }
            push!(specs, ("abstract_call_gf_by_type(InfState)", s1, s1))
            push!(specs, ("abstract_call_gf_by_type(IRState)", s2, s2))
        else
            s1 = Tuple{
                typeof(CC.abstract_call_gf_by_type),
                EI, Any, CC.ArgInfo, CC.StmtInfo, Any, InfStateT, Int,
            }
            s2 = Tuple{
                typeof(CC.abstract_call_gf_by_type),
                EI, Any, CC.ArgInfo, CC.StmtInfo, Any, IRStateT, Int,
            }
            push!(specs, ("abstract_call_gf_by_type(InfState)", s1, s1))
            push!(specs, ("abstract_call_gf_by_type(IRState)", s2, s2))
        end
        push!(
            specs,
            (
                "ty_broadcast_getindex_eltype(InfState)",
                Tuple{typeof(Enzyme.Compiler.Interpreter.ty_broadcast_getindex_eltype), EI, InfStateT, Int, Core.Typeof(BCType)},
                Tuple{typeof(Enzyme.Compiler.Interpreter.ty_broadcast_getindex_eltype), EI, InfStateT, Int, Type{<:Base.Broadcast.Broadcasted}},
            ),
            (
                "ty_broadcast_getindex_eltype(IRState)",
                Tuple{typeof(Enzyme.Compiler.Interpreter.ty_broadcast_getindex_eltype), EI, IRStateT, Int, Core.Typeof(BCType)},
                Tuple{typeof(Enzyme.Compiler.Interpreter.ty_broadcast_getindex_eltype), EI, IRStateT, Int, Type{<:Base.Broadcast.Broadcasted}},
            ),
        )
        @static if VERSION >= v"1.12"
            s_inf = Tuple{Enzyme.Compiler.Interpreter.SequentialEltypes, EI, InfStateT}
            s_ir = Tuple{Enzyme.Compiler.Interpreter.SequentialEltypes, EI, IRStateT}
            push!(specs, ("SequentialEltypes(InfState)", s_inf, s_inf))
            push!(specs, ("SequentialEltypes(IRState)", s_ir, s_ir))
            !any(T -> T === NamedTuple, fieldtypes(Enzyme.Compiler.Interpreter.SequentialEltypes)) ||
                error("SequentialEltypes must not store an abstract NamedTuple field")
        end

        for (name, psig, csig) in specs
            precompile(psig)
            isvalid_sig(csig) || error("$name failed to compile")
        end

        # On Julia 1.14+, InferenceState{I} is parameterized by the interpreter type
        # (on 1.12-1.13, InferenceState.interp is untyped AbstractInterpreter so any new
        # compiler hook invalidates finish_nocycle(::AbstractInterpreter, ...)).
        @static if CC.InferenceState isa UnionAll
            struct FakeForeignInterp <: CC.AbstractInterpreter end
            @static if isdefined(CC, :codegen_cache)
                CC.codegen_cache(::FakeForeignInterp) = nothing
            end
            CC.OptimizationParams(::FakeForeignInterp) = CC.OptimizationParams()
            CC.get_inference_world(::FakeForeignInterp) = Base.get_world_counter()

            fake_handler(args...) = nothing
            function CC.optimize(
                    interp::Enzyme.Compiler.Interpreter.EnzymeInterpreter{typeof(fake_handler)},
                    opt::CC.OptimizationState,
                    caller::CC.InferenceResult,
                )
                return Base.@invoke CC.optimize(
                    interp::CC.AbstractInterpreter,
                    opt::CC.OptimizationState,
                    caller::CC.InferenceResult,
                )
            end

            invalidated = [name for (name, _, csig) in specs if !isvalid_sig(csig)]
            isempty(invalidated) || error("Invalidated: " * join(invalidated, ", "))
        end
    """
    cmd = `$(child_julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end

end # module InvalidationTests
