import GPUCompiler

function get_job(
        @nospecialize(func),
        @nospecialize(A),
        @nospecialize(types);
        run_enzyme::Bool = true,
        optimize::Bool = true,
        mode::API.CDerivativeMode = API.DEM_ReverseModeCombined,
        dupClosure::Bool = false,
        argwrap::Bool = true,
        width::Int = 1,
        modifiedBetween = nothing,
        returnPrimal::Bool = false,
        augmentedInit = false,
        world = nothing,
        ABI = DefaultABI,
        ErrIfFuncWritten = false,
        RuntimeActivity = false,
        StrongZero = false,
        kwargs...,
    )

    tt = Tuple{map(eltype, types.parameters)...}

    if world isa Nothing
        world = Base.get_world_counter()
    end

    primal, rt = invoke_frozen_world(
        _reflection_lookup, mode, Core.Typeof(func), tt, world
    )::Tuple{Any, Type}

    @assert primal !== nothing
    rt = A{rt}
    target = Compiler.EnzymeTarget()
    if modifiedBetween === nothing
        defaultMod = mode != API.DEM_ReverseModeCombined && mode != API.DEM_ForwardMode
        modifiedBetween = (defaultMod, (defaultMod for _ in types.parameters)...)
    end
    params = Compiler.EnzymeCompilerParams(
        Tuple{(dupClosure ? Duplicated : Const){Core.Typeof(func)}, types.parameters...},
        mode,
        width,
        rt,
        run_enzyme,
        argwrap,
        modifiedBetween,
        returnPrimal,
        augmentedInit,
        Compiler.UnknownTapeType,
        ABI,
        ErrIfFuncWritten,
        RuntimeActivity,
        StrongZero
    )
    return GPUCompiler.CompilerJob(
        primal,
        CompilerConfig(target, params; kernel = false),
        world,
    )
end

function _reflection_lookup(mode::API.CDerivativeMode, @nospecialize(ft::Type), @nospecialize(tt::Type), world::UInt)
    m = mode == API.DEM_ForwardMode ? Forward : Reverse
    primal = my_methodinstance(m, ft, tt, world)
    rt = Compiler.primal_return_type_world(m, world, ft, tt)
    return primal, rt
end

function _reflect_compiled(
        @nospecialize(job::CompilerJob),
        second_stage::Bool,
    )::Tuple{LLVM.Function, LLVM.Module}
    # Run Enzyme's `compile_unhooked` on the job: the primal and every dependency land in
    # one module, differentiated. (GPUCompiler 1.x's `codegen` is a thin alias of this.)
    mod, meta = GPUCompiler.compile_unhooked(:llvm, job)
    # Link the module's Julia values as `_thunk` does, so that what is shown is the code that
    # runs: the slots left symbolic until then would otherwise stay declarations, and the loads
    # through them unfolded.
    link_julia_values!(mod, meta)

    if second_stage
        post_optimize!(mod, JIT.get_tm())
    end

    llvmf = meta.adjointf

    return llvmf, mod
end

function reflect(
        @nospecialize(func),
        @nospecialize(A),
        @nospecialize(types);
        optimize::Bool = true,
        second_stage::Bool = true,
        kwargs...,
    )

    job = get_job(func, A, types; optimize, kwargs...)
    return invoke_compiler_world(_reflect_compiled, job, second_stage)::Tuple{LLVM.Function, LLVM.Module}
end

# This struct must have the layout of `jl_llvmf_dump_t` in Julia's `julia_internal.h`.
# JuliaLang/julia#60698 added the field `pass_output`, which `jl_dump_function_ir` reads.
# `C_NULL` tells Julia that there is no pass output to print.
@static if VERSION >= v"1.14.0-DEV.1823"
    struct jl_llvmf_dump
        TSM::LLVM.API.LLVMOrcThreadSafeModuleRef
        F::LLVM.API.LLVMValueRef
        pass_output::Ptr{UInt8}
    end
    jl_llvmf_dump(TSM, F) = jl_llvmf_dump(TSM, F, C_NULL)
else
    struct jl_llvmf_dump
        TSM::LLVM.API.LLVMOrcThreadSafeModuleRef
        F::LLVM.API.LLVMValueRef
    end
end

function _enzyme_code_llvm_str(
        @nospecialize(job::CompilerJob),
        second_stage::Bool,
        raw::Bool,
        dump_module::Bool,
        debuginfo::Symbol,
    )::String
    ensure_compiler_init!()
    return JuliaContext() do ctx
        entry_fn, ir = _reflect_compiled(job, second_stage)
        ts_mod = LLVM.ThreadSafeModule(ir)
        GC.@preserve entry_fn begin
            # `jl_dump_function_ir` takes ownership of the thread-safe module
            value = Ref(jl_llvmf_dump(LLVM.consume!(ts_mod), entry_fn.ref))
            return ccall(
                :jl_dump_function_ir,
                Ref{String},
                (Ptr{jl_llvmf_dump}, Bool, Bool, Ptr{UInt8}),
                value,
                !raw,
                dump_module,
                debuginfo,
            )
        end
    end
end

function enzyme_code_llvm(
        io::IO,
        @nospecialize(func),
        @nospecialize(A),
        @nospecialize(types);
        optimize::Bool = true,
        run_enzyme::Bool = true,
        second_stage::Bool = true,
        raw::Bool = false,
        debuginfo::Symbol = :default,
        dump_module::Bool = false,
        mode = API.DEM_ReverseModeCombined,
        kwargs...
    )
    if mode == API.DEM_ForwardMode
        if A <: Active
            throw(AssertionError("Active not allowed in forward mode"))
        end
        for T in types.parameters
            if T <: Active
                throw(AssertionError("Active not allowed in forward mode"))
            end
        end
    end
    job = get_job(func, A, types; optimize, run_enzyme, mode, kwargs...)
    str = invoke_compiler_world(
        _enzyme_code_llvm_str, job, second_stage, raw, dump_module, debuginfo
    )::String
    return print(io, str)
end
enzyme_code_llvm(@nospecialize(func), @nospecialize(A), @nospecialize(types); kwargs...) =
    enzyme_code_llvm(stdout, func, A, types; kwargs...)

function _enzyme_code_native_str(@nospecialize(job::CompilerJob))::String
    ensure_compiler_init!()
    return JuliaContext() do ctx
        _, mod = _reflect_compiled(job, true)
        str = String(LLVM.emit(JIT.get_tm(), mod, LLVM.CodeGenFileType.Assembly))
        LLVM.dispose(mod)
        return str
    end
end

function enzyme_code_native(
        io::IO,
        @nospecialize(func),
        @nospecialize(A),
        @nospecialize(types);
        mode = API.DEM_ReverseModeCombined,
    )
    job = get_job(func, A, types; mode)
    str = invoke_compiler_world(_enzyme_code_native_str, job)::String
    return print(io, str)
end
enzyme_code_native(@nospecialize(func), @nospecialize(A), @nospecialize(types); kwargs...) =
    enzyme_code_native(stdout, func, A, types; kwargs...)

function enzyme_code_typed(
        @nospecialize(func),
        @nospecialize(A),
        @nospecialize(types);
        kwargs...,
    )
    job = get_job(func, A, types; kwargs...)
    return GPUCompiler.code_typed(job; kwargs...)
end
