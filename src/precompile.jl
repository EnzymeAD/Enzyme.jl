using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    precompile_module = @eval module $(gensym())
    f(x) = x^2
    end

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
        # Custom `EnzymeRules` handlers live behind `RuleTrampolines` (`infer = false`)
        # and `invoke_callback`, so precompile them explicitly to avoid a large one-time
        # compilation hit on the first user custom rule.
        precompile(
            Compiler.enzyme_custom_fwd,
            (
                LLVM.IRBuilder,
                LLVM.CallInst,
                Compiler.GradientUtils,
                Ptr{LLVM.API.LLVMValueRef},
                Ptr{LLVM.API.LLVMValueRef},
            ),
        )
        precompile(
            Compiler.enzyme_custom_augfwd,
            (
                LLVM.IRBuilder,
                LLVM.CallInst,
                Compiler.GradientUtils,
                Ptr{LLVM.API.LLVMValueRef},
                Ptr{LLVM.API.LLVMValueRef},
                Ptr{LLVM.API.LLVMValueRef},
            ),
        )
        precompile(
            Compiler.enzyme_custom_rev,
            (
                LLVM.IRBuilder,
                LLVM.CallInst,
                Compiler.GradientUtils,
                Union{Nothing, LLVM.Value},
            ),
        )
        precompile(
            Compiler.enzyme_custom_diffuse,
            (
                LLVM.CallInst,
                Compiler.GradientUtils,
                LLVM.Value,
                Bool,
                API.CDerivativeMode,
            ),
        )
        # `codeinst` calls `_codeinst_impl` across a dynamic world-age boundary
        # (`_invoke_current_world`), so precompile it explicitly for custom rules.
        precompile(
            Compiler._codeinst_impl,
            (Core.MethodInstance, UInt),
        )
        # `typetree` is invoked via `Core._call_in_world_total` in `typetree_in_world`.
        # Pass concrete type arguments so `precompile` populates each `@nospecialize`
        # method's single unspecialized entry.
        precompile(Enzyme.typetree, (Type{Tuple{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable))
        precompile(Enzyme.typetree_inner, (Type{Tuple{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable))
        precompile(
            Enzyme.typetree_inner,
            (Type{Ptr{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable),
        )
        @static if VERSION < v"1.11-"
            precompile(
                Enzyme.typetree_inner,
                (Type{Vector{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable),
            )
        else
            precompile(
                Enzyme.typetree_inner,
                (Type{Memory{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable),
            )
            precompile(
                Enzyme.typetree_inner,
                (Type{MemoryRef{Float64}}, LLVM.Context, String, Enzyme.TypeTreeTable),
            )
        end
        precompile(
            Compiler.Interpreter.codeinst_entry,
            (Core.CodeInstance,),
        )
        # `julia_error` sits behind `@callback_cfunction` (`invoke_callback`) and handles
        # soft-error/no-shadow recovery during `EnzymeCreatePrimalAndGradient`.
        precompile(
            Compiler.julia_error,
            (
                Cstring,
                LLVM.API.LLVMValueRef,
                API.ErrorType,
                Ptr{Cvoid},
                LLVM.API.LLVMValueRef,
                LLVM.API.LLVMBuilderRef,
            ),
        )
        precompile(
            Compiler.julia_error,
            (
                String,
                LLVM.API.LLVMValueRef,
                API.ErrorType,
                Ptr{Cvoid},
                LLVM.API.LLVMValueRef,
                LLVM.API.LLVMBuilderRef,
                EnzymeContext,
            ),
        )
        @static if VERSION >= v"1.12-"
            interp_t = Compiler.Interpreter.EnzymeInterpreter{Nothing}
            infstate_t = Core.Compiler.InferenceState isa UnionAll ?
                Core.Compiler.InferenceState{interp_t} :
                Core.Compiler.InferenceState
            precompile(
                Compiler.Interpreter.try_stub_custom_rule,
                (interp_t, Core.MethodInstance),
            )
            precompile(
                Compiler.stub_primal_function!,
                (LLVM.Function, Core.MethodInstance, Type{Float64}, Core.CodeInstance, EnzymeContext),
            )
            precompile(
                Compiler.lower_primal_stubs!,
                (LLVM.Module, UInt, EnzymeContext, LLVM.Function, Nothing),
            )
            precompile(
                Compiler.lower_primal_stubs!,
                (LLVM.Module, UInt, EnzymeContext, LLVM.Function, LLVM.Function),
            )
            precompile(
                Core.Compiler.typeinf_ext,
                (interp_t, Core.MethodInstance, UInt8),
            )
            @static if Compiler.Interpreter.HAS_TYPEINF_EDGE_RECURSED
                precompile(
                    Core.Compiler.typeinf_edge,
                    (interp_t, Method, DataType, Core.SimpleVector, infstate_t, Bool, Bool, Bool),
                )
            else
                precompile(
                    Core.Compiler.typeinf_edge,
                    (interp_t, Method, DataType, Core.SimpleVector, infstate_t, Bool, Bool),
                )
            end
            precompile(
                Core.Compiler.bail_out_const_call,
                (
                    interp_t,
                    Core.Compiler.MethodCallResult,
                    Core.Compiler.StmtInfo,
                    Core.MethodMatch,
                    infstate_t,
                ),
            )
            precompile(
                Core.Compiler.concrete_eval_invoke,
                (interp_t, Core.CodeInstance, Vector{Any}, Core.Compiler.IRInterpretationState),
            )
        end
    end

    # Everything the workload cached belongs to this process: thunks are held as JIT
    # addresses, the rule and activity memos are keyed on worlds that mean nothing once the
    # image is loaded elsewhere. Serializing them hands every session that loads Enzyme a
    # cache it must not use, so drop them and leave the image with none.
    Compiler.clear_caches!()
end
