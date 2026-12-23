using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    precompile_module = @eval module $(gensym())
    f(x) = x^2
    end

    Compiler.JIT.setup_globals()

    @compile_workload begin
        Enzyme.autodiff(Reverse, precompile_module.f, Active(2.0))
        # Reflection sits behind dynamic world-age boundaries (`invoke_compiler` /
        # `invoke_frozen`), so precompile its entry points explicitly.
        Compiler.enzyme_code_llvm(devnull, precompile_module.f, Active, Tuple{Active{Float64}})
        Compiler.enzyme_code_native(devnull, precompile_module.f, Active, Tuple{Active{Float64}})
        # `@callback_cfunction` C -> Julia callbacks sit behind dynamic world-age
        # boundaries (`invoke_callback`), so precompile their hot entry points explicitly.
        precompile(
            Compiler.julia_sanitize,
            (
                LLVM.API.LLVMValueRef,
                LLVM.API.LLVMValueRef,
                LLVM.API.LLVMBuilderRef,
                LLVM.API.LLVMValueRef,
            ),
        )
        precompile(
            Compiler.zero_allocation,
            (LLVM.API.LLVMBuilderRef, LLVM.API.LLVMTypeRef, LLVM.API.LLVMValueRef, UInt8),
        )
        precompile(
            Compiler.julia_allocator,
            (
                LLVM.API.LLVMBuilderRef,
                LLVM.API.LLVMTypeRef,
                LLVM.API.LLVMValueRef,
                LLVM.API.LLVMValueRef,
                UInt8,
                Ptr{LLVM.API.LLVMValueRef},
            ),
        )
        precompile(
            Compiler.julia_deallocator,
            (LLVM.API.LLVMBuilderRef, LLVM.API.LLVMValueRef),
        )
        precompile(
            Compiler.julia_default_tape_type,
            (LLVM.API.LLVMContextRef,),
        )
        precompile(
            Compiler.julia_post_cache_store,
            (LLVM.API.LLVMValueRef, LLVM.API.LLVMBuilderRef, Ptr{UInt64}),
        )
        precompile(
            Compiler.fixup_return,
            (LLVM.API.LLVMBuilderRef, LLVM.API.LLVMValueRef),
        )
        precompile(
            Compiler.julia_undef_value_for_type,
            (LLVM.API.LLVMModuleRef, LLVM.API.LLVMTypeRef, UInt8),
        )
        precompile(
            Compiler.shadow_alloc_rewrite,
            (
                LLVM.API.LLVMValueRef,
                API.EnzymeGradientUtilsRef,
                LLVM.API.LLVMValueRef,
                UInt64,
                LLVM.API.LLVMValueRef,
                UInt8,
            ),
        )
        precompile(
            Compiler.array_shadow_handler,
            (
                LLVM.API.LLVMBuilderRef,
                LLVM.API.LLVMValueRef,
                Csize_t,
                Ptr{LLVM.API.LLVMValueRef},
                API.EnzymeGradientUtilsRef,
            ),
        )
    end

    # Everything the workload cached belongs to this process: thunks are held as JIT
    # addresses, the rule and activity memos are keyed on worlds that mean nothing once the
    # image is loaded elsewhere. Serializing them hands every session that loads Enzyme a
    # cache it must not use, so drop them and leave the image with none.
    Compiler.clear_caches!()
end
