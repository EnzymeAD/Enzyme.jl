# Home of the C-callable trampolines that enzyme-core calls back into.
#
# `@register_aug` and friends pair every rule with a `<rule>_cfunc` shim, and
# `register_llvm_rules` hands enzyme-core a `@cfunction` pointer to each of the
# 115 shims. A `@cfunction` target must be compiled eagerly, and the shims call
# their rule through an `@inline` boundary, so building them in `Compiler` drags
# every rule body through inference and codegen while the package precompiles.
# That is roughly 22 of the 33 seconds Enzyme spends precompiling its module
# body, and it buys very little: the rules are ordinary Julia functions that
# would be compiled on demand anyway, the first time a differentiation reaches
# one.
#
# Defining the shims here instead leaves the `@inline` unresolved, so only the
# shim itself is compiled ahead of time and each rule is compiled on first use,
# at full optimization, in `Compiler` where it is defined. The shims themselves
# are pure argument forwarding, so `optimize = 0` costs nothing measurable, and
# the extra dynamic dispatch is one per call enzyme-core hands to a rule.
module RuleTrampolines

    Base.Experimental.@compiler_options compile = min optimize = 0 infer = false

    import ...Enzyme
    import ...Compiler
    import ..LLVM
    import ..API
    import ..GradientUtils

end # module RuleTrampolines

macro register_aug(expr)
    decl = string(expr.args[1])
    name = decl[1:prevind(decl, findfirst('(', decl))]
    cname = name * "_cfunc"
    name = Symbol(name)
    cname = Symbol(cname)

    expr2 = :(@inline $expr)
    res = quote
        @eval RuleTrampolines function $cname(
                B::LLVM.API.LLVMBuilderRef,
                OrigCI::LLVM.API.LLVMValueRef,
                gutils::API.EnzymeGradientUtilsRef,
                normalR::Ptr{LLVM.API.LLVMValueRef},
                shadowR::Ptr{LLVM.API.LLVMValueRef},
                tapeR::Ptr{LLVM.API.LLVMValueRef},
            )::UInt8
            return UInt8(
                Enzyme.invoke_callback(
                    Compiler.$name,
                    LLVM.IRBuilder(B),
                    LLVM.CallInst(OrigCI),
                    GradientUtils(gutils),
                    normalR,
                    shadowR,
                    tapeR,
                )::Bool,
            )
        end
    end
    return Expr(:block, esc(expr2), esc(res))
end

macro register_rev(expr)
    decl = string(expr.args[1])
    name = decl[1:prevind(decl, findfirst('(', decl))]
    cname = name * "_cfunc"

    name = Symbol(name)
    cname = Symbol(cname)
    expr2 = :(@inline $expr)
    res = quote
        @eval RuleTrampolines function $cname(
                B::LLVM.API.LLVMBuilderRef,
                OrigCI::LLVM.API.LLVMValueRef,
                gutils::API.EnzymeGradientUtilsRef,
                tape::LLVM.API.LLVMValueRef,
            )::Cvoid
            Enzyme.invoke_callback(
                Compiler.$name,
                LLVM.IRBuilder(B),
                LLVM.CallInst(OrigCI),
                GradientUtils(gutils),
                tape == C_NULL ? nothing : LLVM.Value(tape),
            )
            return
        end
    end
    return Expr(:block, esc(expr2), esc(res))
end

macro register_fwd(expr)
    decl = string(expr.args[1])
    name = decl[1:prevind(decl, findfirst('(', decl))]
    cname = name * "_cfunc"
    name = Symbol(name)
    cname = Symbol(cname)
    expr2 = :(@inline $expr)
    res = quote
        @eval RuleTrampolines function $cname(
                B::LLVM.API.LLVMBuilderRef,
                OrigCI::LLVM.API.LLVMValueRef,
                gutils::API.EnzymeGradientUtilsRef,
                normalR::Ptr{LLVM.API.LLVMValueRef},
                shadowR::Ptr{LLVM.API.LLVMValueRef},
            )::UInt8
            return UInt8(
                Enzyme.invoke_callback(
                    Compiler.$name,
                    LLVM.IRBuilder(B),
                    LLVM.CallInst(OrigCI),
                    GradientUtils(gutils),
                    normalR,
                    shadowR,
                )::Bool,
            )
        end
    end
    return Expr(:block, esc(expr2), esc(res))
end

macro register_diffuse(expr)
    decl = string(expr.args[1])
    name = decl[1:prevind(decl, findfirst('(', decl))]
    cname = name * "_cfunc"
    name = Symbol(name)
    cname = Symbol(cname)
    expr2 = :(@inline $expr)
    res = quote
        @eval RuleTrampolines function $cname(
                OrigCI::LLVM.API.LLVMValueRef,
                gutils::API.EnzymeGradientUtilsRef,
                val::LLVM.API.LLVMValueRef,
                shadow::UInt8,
                mode::API.CDerivativeMode,
                useDefault::Ptr{UInt8},
            )::UInt8
            res = Enzyme.invoke_callback(
                Compiler.$name,
                LLVM.CallInst(OrigCI),
                GradientUtils(gutils),
                LLVM.Value(val),
                shadow != 0,
                mode,
            )::Tuple{Bool, Bool}
            unsafe_store!(useDefault, UInt8(res[2]))
            return UInt8(res[1])
        end
    end
    return Expr(:block, esc(expr2), esc(res))
end

include("customrules.jl")
include("jitrules.jl")
include("typeunstablerules.jl")
include("parallelrules.jl")

@register_fwd function jlcall_fwd(B, orig, gutils, normalR, shadowR)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_apply_generic", "jl_apply_generic"))
            return common_generic_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(
                name,
                (
                    "ijl_f__apply_latest",
                    "ijl_f__call_latest",
                    "ijl_f_invokelatest",
                    "jl_f__apply_latest",
                    "jl_f__call_latest",
                    "jl_f_invokelatest",
                ),
            )
            return common_apply_latest_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        # `invoke_in_world(world, f, args...)`: skip the world operand too
        if in(name, ("ijl_f_invoke_in_world", "jl_f_invoke_in_world", "ijl_f__call_in_world", "jl_f__call_in_world"))
            return common_apply_latest_fwd(3, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_new_structv", "jl_new_structv"))
            return common_newstructv_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f_tuple", "jl_f_tuple"))
            return common_f_tuple_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f_getfield", "jl_f_getfield"))
            return common_jl_getfield_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f_setfield", "jl_f_setfield"))
            return common_setfield_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f__apply_iterate", "jl_f__apply_iterate"))
            return common_apply_iterate_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f__svec_ref", "jl_f__svec_ref"))
            return common_f_svec_ref_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f__task", "jl_f__task"))
            return common_newtask_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if in(name, ("ijl_f_finalizer", "jl_f_finalizer"))
            return common_finalizer_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return true
        end
    end

    pf = orig.parent.parent::LLVM.Function
    mi, _ = enzyme_custom_extract_mi(pf, false) #=error=#
    world = enzyme_world()

    if mi !== nothing
        err = emit_error(
            B,
            orig,
            ("Enzyme: jl_call calling convention not implemented in forward for " * string(orig), mi, world),
            EnzymeRuntimeExceptionMI
        )
    else
        err = emit_error(
            B,
            orig,
            "Enzyme: jl_call calling convention not implemented in forward for " * string(orig),
            EnzymeRuntimeException
        )
    end

    newo = new_from_original(gutils, orig)

    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        t_shadow = normal
        width = get_width(gutils)
        if width != 1
            t_shadow = UndefValue(
                LLVM.LLVMType(API.EnzymeGetShadowType(width, normal.value_type)),
            )
            for idx in 1:width
                t_shadow = insert_value!(B, t_shadow, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, t_shadow.ref)
    end
    # Delete the primal code
    if normal !== nothing
        unsafe_store!(normalR, UndefValue(orig.value_type).ref)
    else
        ni = new_from_original(gutils, orig)
        API.EnzymeGradientUtilsErase(gutils, ni)
    end

    return false
end

@register_aug function jlcall_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_apply_generic", "jl_apply_generic"))
            return common_generic_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(
                name,
                (
                    "ijl_f__apply_latest",
                    "ijl_f__call_latest",
                    "ijl_f_invokelatest",
                    "jl_f__apply_latest",
                    "jl_f__call_latest",
                    "jl_f_invokelatest",
                ),
            )
            return common_apply_latest_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        # `invoke_in_world(world, f, args...)`: skip the world operand too
        if in(name, ("ijl_f_invoke_in_world", "jl_f_invoke_in_world", "ijl_f__call_in_world", "jl_f__call_in_world"))
            return common_apply_latest_augfwd(3, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_new_structv", "jl_new_structv"))
            return common_newstructv_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f_tuple", "jl_f_tuple"))
            return common_f_tuple_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f_getfield", "jl_f_getfield"))
            return common_jl_getfield_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f_setfield", "jl_f_setfield"))
            return common_setfield_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f__apply_iterate", "jl_f__apply_iterate"))
            return common_apply_iterate_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f__svec_ref", "jl_f__svec_ref"))
            return common_f_svec_ref_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f__task", "jl_f__task"))
            return common_newtask_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if in(name, ("ijl_f_finalizer", "jl_f_finalizer"))
            return common_finalizer_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return true
        end
    end

    pf = orig.parent.parent::LLVM.Function
    mi, _ = enzyme_custom_extract_mi(pf, false) #=error=#
    world = enzyme_world()

    if mi !== nothing
        err = emit_error(
            B,
            orig,
            ("Enzyme: jl_call calling convention not implemented in aug_forward for " * string(orig), mi, world),
            EnzymeRuntimeExceptionMI
        )
    else
        err = emit_error(
            B,
            orig,
            "Enzyme: jl_call calling convention not implemented in aug_forward for " * string(orig),
            EnzymeRuntimeException
        )
    end

    newo = new_from_original(gutils, orig)

    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if unsafe_load(shadowR) != C_NULL
        t_shadow1 = if normal !== nothing
            normal
        else
            LLVM.null(orig.value_type)
        end
        t_shadow = t_shadow1
        width = get_width(gutils)
        if width != 1
            t_shadow = UndefValue(
                LLVM.LLVMType(API.EnzymeGetShadowType(width, t_shadow1.value_type)),
            )
            for idx in 1:width
                t_shadow = insert_value!(B, t_shadow, t_shadow1, idx - 1)
            end
        end
        unsafe_store!(shadowR, t_shadow.ref)
    end

    return false
end

@register_rev function jlcall_rev(B, orig, gutils, tape)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_apply_generic", "jl_apply_generic"))
            common_generic_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(
                name,
                (
                    "ijl_f__apply_latest",
                    "ijl_f__call_latest",
                    "ijl_f_invokelatest",
                    "jl_f__apply_latest",
                    "jl_f__call_latest",
                    "jl_f_invokelatest",
                ),
            )
            common_apply_latest_rev(2, B, orig, gutils, tape)
            return nothing
        end
        # `invoke_in_world(world, f, args...)`: skip the world operand too
        if in(name, ("ijl_f_invoke_in_world", "jl_f_invoke_in_world", "ijl_f__call_in_world", "jl_f__call_in_world"))
            common_apply_latest_rev(3, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_new_structv", "jl_new_structv"))
            common_newstructv_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f_tuple", "jl_f_tuple"))
            common_f_tuple_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f_getfield", "jl_f_getfield"))
            common_jl_getfield_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f_setfield", "jl_f_setfield"))
            common_setfield_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f__apply_iterate", "jl_f__apply_iterate"))
            common_apply_iterate_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f__svec_ref", "jl_f__svec_ref"))
            common_f_svec_ref_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if in(name, ("ijl_f__task", "jl_f__task"))
            return nothing
        end
        if in(name, ("ijl_f_finalizer", "jl_f_finalizer"))
            common_finalizer_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return nothing
        end
    end

    pf = orig.parent.parent::LLVM.Function
    mi, _ = enzyme_custom_extract_mi(pf, false) #=error=#
    world = enzyme_world()

    if mi !== nothing
        err = emit_error(
            B,
            orig,
            ("Enzyme: jl_call calling convention not implemented in reverse for " * string(orig), mi, world),
            EnzymeRuntimeExceptionMI
        )
    else
        err = emit_error(
            B,
            orig,
            "Enzyme: jl_call calling convention not implemented in reverse for " * string(orig),
            EnzymeRuntimeException
        )
    end

    return nothing
end

@register_diffuse function jlcall_diffuse(orig::LLVM.CallInst, gutils::GradientUtils, @nospecialize(val::LLVM.Value), isshadow::Bool, mode::API.CDerivativeMode)
    if mode != API.DEM_ReverseModeGradient && mode != API.DEM_ReverseModeCombined
        return (false, true)
    end
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_f_getfield", "jl_f_getfield"))
            return common_jl_getfield_diffuse(2, orig, gutils, val, isshadow, mode)
        end
    end
    return (false, true)
end

@register_fwd function jlcall2_fwd(B, orig, gutils, normalR, shadowR)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_invoke", "jl_invoke"))
            return common_invoke_fwd(2, B, orig, gutils, normalR, shadowR)
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return true
        end
    end

    @assert false "jl_call calling convention not implemented yet", orig

    return false
end

@register_aug function jlcall2_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_invoke", "jl_invoke"))
            return common_invoke_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return true
        end
    end

    @assert false "jl_call calling convention not implemented yet", orig

    return false
end

@register_rev function jlcall2_rev(B, orig, gutils, tape)
    F = orig.operands[1]
    if isa(F, LLVM.Function)
        name = F.name
        if in(name, ("ijl_invoke", "jl_invoke"))
            common_invoke_rev(2, B, orig, gutils, tape)
            return nothing
        end
        if haskey(F.function_attributes, "enzyme_inactive")
            return nothing
        end
    end

    @assert false "jl_call calling convention not implemented yet", orig

    return nothing
end


@register_fwd function noop_fwd(B, orig, gutils, normalR, shadowR)
    return true
end

@register_aug function noop_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    return true
end

@register_rev function duplicate_rev(B, orig, gutils, tape)
    origops = orig.arguments
    ops = [new_from_original(gutils, o) for o in origops]

    shadowin = invert_pointer(gutils, origops[1], B)

    batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        [shadowin],
        [API.VT_Primal for _ in 1:length(origops)],
        true,
        "duplicate";
        need_result = false
    )

    return nothing
end

function post_arraycopy_makezero(B, callv, _, _)
    emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, Enzyme.make_zero!), callv])
    return nothing
end

function post_arraycopy_memset(B, callv, _, _)
    i8 = LLVM.IntType(8)
    algn = 0

    elSize = get_array_elsz(B, callv)
    elSize = LLVM.zext!(B, elSize, LLVM.IntType(8 * sizeof(Csize_t)))
    len = get_array_len(B, callv)
    length = LLVM.mul!(B, len, elSize)

    LLVM.memset!(
        B,
        get_array_data(B, callv),
        LLVM.ConstantInt(i8, 0, false),
        length,
        algn,
    )
    return nothing
end

@register_fwd function arraycopy_fwd(B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    ctx = orig.context

    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    origops = orig.operands

    width = get_width(gutils)

    shadowin = invert_pointer(gutils, origops[1], B)

    shadowres =
        UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))

    found, arty, byref = abs_typeof(origops[1], enzyme_ctx)

    needs_runtime_zero = !found && !(eltype(arty) <: Base.IEEEFloat)

    shadowres = batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        [shadowin],
        [API.VT_Shadow],
        false,
        "arraycopy";
        postprocess_const = needs_runtime_zero ? post_arraycopy_makezero : post_arraycopy_memset
    )::LLVM.Value #=lookup=#

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

# Optionally takes a length if requested
# If this is a memory, pass memoryptr=<underlying data>
function arraycopy_common(fwd, B, orig, shadowsrc, gutils, shadowdst, enzyme_ctx::EnzymeContext; len = nothing, memoryptr = nothing)
    memory = memoryptr != nothing
    primalsrc = shadowsrc
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )
    needsPrimal = needsPrimalP[] != 0
    needsShadow = needsShadowP[] != 0
    if !needsShadow
        return nothing
    end

    if !fwd
        shadowdst = invert_pointer(gutils, orig, B)
    end

    tt = TypeTree(API.EnzymeGradientUtilsAllocAndGetTypeTree(gutils, orig))
    mod = orig.parent.parent.parent
    dl = string(mod.datalayout)
    # memory stores the data pointer after a length
    if memory
        API.EnzymeTypeTreeLookupEq(tt, 2 * sizeof(Int), dl)
        API.EnzymeTypeTreeShiftIndiciesEq(tt, dl, sizeof(Int), sizeof(Int), 0)
    else
        API.EnzymeTypeTreeLookupEq(tt, sizeof(Int), dl)
    end
    data0!(tt)
    ct = API.EnzymeTypeTreeInner0(tt)

    if ct == API.DT_Unknown
        # analyzer = API.EnzymeGradientUtilsTypeAnalyzer(gutils)
        # ip = API.EnzymeTypeAnalyzerToString(analyzer)
        # sval = Base.unsafe_string(ip)
        # API.EnzymeStringFree(ip)
        emit_error(
            B,
            orig,
            "Enzyme: Unknown concrete type in arraycopy_common. tt: " * string(tt) * " " * string(orig) * " " * string(abs_typeof(orig, enzyme_ctx)),
        )
        return nothing
    end

    @assert ct != API.DT_Unknown
    ctx = orig.context
    secretty = API.EnzymeConcreteTypeIsFloat(ct)

    actualOp = new_from_original(gutils, shadowsrc)
    if fwd
        B0 = B
    elseif typeof(actualOp) <: LLVM.Argument
        B0 = LLVM.IRBuilder()
        position!(
            B0,
            LLVM.at_begin(new_from_original(gutils, orig.parent.parent.entry)),
        )
    else
        B0 = LLVM.IRBuilder()
        nextInst = actualOp.next
        while isa(nextInst, LLVM.PHIInst)
            nextInst = nextInst.next
        end
        if len != nothing
            nextInst = new_from_original(gutils, orig)
        end
        position!(B0, LLVM.before(nextInst))
    end

    elSize = if memory
        get_memory_elsz(B0, actualOp, enzyme_ctx)
    else
        get_array_elsz(B0, actualOp)
    end

    elSize = LLVM.zext!(B0, elSize, LLVM.IntType(8 * sizeof(Csize_t)))

    if len == nothing
        if memory
            len = get_memory_len(B0, actualOp, enzyme_ctx)
        else
            len = get_array_len(B0, actualOp)
        end
    elseif !fwd
        # len = lookup_value(gutils, len, B)
    end

    if memory
        length = LLVM.mul!(B0, len, elSize)
    else
        length = LLVM.mul!(B0, len, elSize)
    end

    isVolatile = LLVM.ConstantInt(LLVM.IntType(1), 0)

    # forward pass copy already done by underlying call
    allowForward = false
    intrinsic = LLVM.Intrinsic("llvm.memcpy").id

    if !fwd
        shadowdst = lookup_value(gutils, shadowdst, B)
    end


    lookup_src = true

    if memory
        if fwd
            lookup_src = false
            shadowsrc = invert_pointer(gutils, memoryptr, B)
            primalsrc = new_from_original(gutils, memoryptr)
        else
            shadowsrc = invert_pointer(gutils, shadowsrc, B)
            primalsrc = new_from_original(gutils, primalsrc)
            shadowsrc = lookup_value(gutils, shadowsrc, B)
            if get_runtime_activity(gutils)
                primalsrc = lookup_value(gutils, primalsrc, B)
            end
        end
    else
        shadowsrc = invert_pointer(gutils, shadowsrc, B)
        primalsrc = new_from_original(gutils, primalsrc)
        if !fwd
            shadowsrc = lookup_value(gutils, shadowsrc, B)
            if get_runtime_activity(gutils)
                primalsrc = lookup_value(gutils, primalsrc, B)
            end
        end
    end

    width = get_width(gutils)

    # Zero the copy in the forward pass.
    #   initshadow = 2.0
    #   dres = copy(initshadow) # 2.0
    #
    #   This needs to be inserted
    #   memset(dres, 0, ...)
    #
    #   # removed return res[1]
    #   dres[1] += differeturn
    #   dmemcpy aka initshadow += dres
    algn = 0
    i8 = LLVM.IntType(8)

    shadowsrcs = LLVM.Value[]
    shadowdsts = LLVM.Value[]

    # src already has done the lookup from the argument
    primalsrc0 = if get_runtime_activity(gutils)
        if lookup_src
            if memory
                # TODO this may not be at the same offset as the start of the copy, e.g. get_memory_data(src) != memoryptr
                get_memory_data(B, primalsrc)
            else
                get_array_data(B, primalsrc)
            end
        else
            inttoptr!(B, primalsrc, LLVM.PointerType(LLVM.IntType(8)))
        end
    else
        primalsrc
    end

    for i in 1:width

        evsrc = if width == 1
            shadowsrc
        else
            extract_value!(B, shadowsrc, i - 1)
        end
        evdst = if width == 1
            shadowdst
        else
            extract_value!(B, shadowdst, i - 1)
        end

        # src already has done the lookup from the argument
        shadowsrc0 = if lookup_src
            if memory
                # TODO this may not be at the same offset as the start of the copy, e.g. get_memory_data(src) != memoryptr
                get_memory_data(B, evsrc)
            else
                get_array_data(B, evsrc)
            end
        else
            inttoptr!(B, evsrc, LLVM.PointerType(LLVM.IntType(8)))
        end

        shadowdst0 = if memory
            get_memory_data(B, evdst)
        else
            get_array_data(B, evdst)
        end

        if fwd && secretty != nothing
            LLVM.memset!(B, shadowdst0, LLVM.ConstantInt(i8, 0, false), length, algn)
        end

        push!(shadowsrcs, shadowsrc0)
        push!(shadowdsts, shadowdst0)
    end

    for i in 1:width
        shadowsrc0 = shadowsrcs[i]
        shadowdst0 = shadowdsts[i]

        API.sub_transfer(
            gutils,
            fwd ? API.DEM_ReverseModePrimal : API.DEM_ReverseModeGradient,
            secretty,
            intrinsic,
            1,
            1,
            0,
            false,
            shadowdst0,
            nothing,
            false,
            shadowsrc0,
            primalsrc0,
            length,
            isVolatile,
            orig,
            allowForward,
            !fwd,
        ) #=shadowsLookedUp=#
    end

    return nothing
end

@register_aug function arraycopy_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end
    arraycopy_fwd(B, orig, gutils, normalR, shadowR)

    origops = orig.operands

    if !is_constant_value(gutils, origops[1]) && !is_constant_value(gutils, orig)
        shadowres = LLVM.Value(unsafe_load(shadowR))
        arraycopy_common(true, B, orig, origops[1], gutils, shadowres, enzyme_ctx)
    end

    return false
end

@register_rev function arraycopy_rev(B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    origops = orig.operands
    if !is_constant_value(gutils, origops[1]) && !is_constant_value(gutils, orig)
        arraycopy_common(false, B, orig, origops[1], gutils, nothing, enzyme_ctx)
    end

    return nothing
end

function post_genericmemcpy_memset(B, callv, args, _)
    enzyme_ctx = enzyme_context()
    _, _, len = args

    elSize = get_memory_elsz(B, callv, enzyme_ctx)
    elSize = LLVM.zext!(B, elSize, LLVM.IntType(8 * sizeof(Csize_t)))
    length = LLVM.mul!(B, len, elSize)

    i8 = LLVM.IntType(8)
    algn = 0

    return LLVM.memset!(
        B,
        get_memory_data(B, callv),
        LLVM.ConstantInt(i8, 0, false),
        length,
        algn,
    )
end

@register_fwd function genericmemory_copy_slice_fwd(B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    ctx = orig.context

    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    origops = orig.operands

    width = get_width(gutils)

    shadowin = invert_pointer(gutils, origops[1], B)
    shadowdata = invert_pointer(gutils, origops[2], B)
    len = new_from_original(gutils, origops[3])


    found, arty, byref = abs_typeof(origops[1], enzyme_ctx)

    needs_runtime_zero = !found && !(eltype(arty) <: Base.IEEEFloat)

    shadowres = batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        [shadowin, shadowdata, len],
        [API.VT_Shadow, API.VT_Shadow, API.VT_Primal],
        false,
        "genericmemory_copy_slice";
        postprocess_const = needs_runtime_zero ? post_arraycopy_makezero : post_genericmemcpy_memset
    ) #=lookup=#

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_aug function genericmemory_copy_slice_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end
    genericmemory_copy_slice_fwd(B, orig, gutils, normalR, shadowR)

    origops = orig.operands

    if !is_constant_value(gutils, origops[1]) && !is_constant_value(gutils, orig)
        shadowres = LLVM.Value(unsafe_load(shadowR))

        len = new_from_original(gutils, origops[3])
        memoryptr = origops[2]
        arraycopy_common(true, B, orig, origops[1], gutils, shadowres, enzyme_ctx; len, memoryptr)
    end

    return false
end

@register_rev function genericmemory_copy_slice_rev(B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    origops = orig.operands
    if !is_constant_value(gutils, origops[1]) && !is_constant_value(gutils, orig)
        len = new_from_original(gutils, origops[3])
        memoryptr = origops[2]
        arraycopy_common(false, B, orig, origops[1], gutils, nothing, enzyme_ctx; len, memoryptr)
    end

    return nothing
end


@register_fwd function genericmemory_slice_fwd(B, orig, gutils, normalR, shadowR)
    ctx = orig.context

    if is_constant_value(gutils, orig) || unsafe_load(shadowR) == C_NULL
        return true
    end

    origops = orig.operands

    width = get_width(gutils)

    shadowin = invert_pointer(gutils, origops[1], B)
    shadowdata = invert_pointer(gutils, origops[2], B)
    len = new_from_original(gutils, origops[3])

    i8 = LLVM.IntType(8)
    algn = 0

    shadowres =
        UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
    for idx in 1:width
        ev = if width == 1
            shadowin
        else
            extract_value!(B, shadowin, idx - 1)
        end
        ev2 = if width == 1
            shadowdata
        else
            extract_value!(B, shadowdata, idx - 1)
        end
        callv = call_samefunc_with_inverted_bundles!(
            B,
            gutils,
            orig,
            [ev, ev2, len],
            [API.VT_Shadow, API.VT_Shadow, API.VT_Primal],
            false,
        ) #=lookup=#
        if is_constant_value(gutils, origops[1])
            emit_error(B, orig, "ijl_genericmemory_slice memory argument (1st arg) was constant but return was active")
        end
        if is_constant_value(gutils, origops[2])
            emit_error(B, orig, "ijl_genericmemory_slice ptr argument (2nd arg) was constant but return was active")
        end
        if get_runtime_activity(gutils)
            prev = new_from_original(gutils, orig)
            callv = LLVM.select!(
                B,
                LLVM.icmp!(
                    B,
                    LLVM.IntPredicate.NE,
                    ev,
                    new_from_original(gutils, origops[1]),
                ),
                callv,
                prev,
            )
            if idx == 1
                API.moveBefore(prev, callv, B)
            end
        end
        shadowres = if width == 1
            callv
        else
            insert_value!(B, shadowres, callv, idx - 1)
        end
    end

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_aug function genericmemory_slice_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    return genericmemory_slice_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function genericmemory_slice_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function arrayreshape_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    if unsafe_load(shadowR) != C_NULL
        origops = orig.operands
        if is_constant_value(gutils, origops[2])
            emit_error(B, orig, "Enzyme: reshape array has active return, but inactive input")
        end

        width = get_width(gutils)

        shadowin = invert_pointer(gutils, origops[2], B)

        args = LLVM.Value[
            new_from_original(gutils, origops[1])
            shadowin
            new_from_original(gutils, origops[3])
        ]

        shadowres = batch_call_same_with_inverted_arg_if_active!(
            B,
            gutils,
            orig,
            args,
            [API.VT_Primal, API.VT_Shadow, API.VT_Primal],
            false,
            "arrayreshape";
            cmpidx = 2
        ) #=lookup=#
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function arrayreshape_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    arrayreshape_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function arrayreshape_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function gcloaded_fwd(B, orig, gutils, normalR, shadowR)
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0)
        return true
    end

    origops = orig.operands
    if is_constant_value(gutils, origops[1])
        emit_error(B, orig, "Enzyme: gcloaded has active return, but inactive input(1)")
    end
    if is_constant_value(gutils, origops[2])
        emit_error(B, orig, "Enzyme: gcloaded has active return, but inactive input(2)")
    end

    width = get_width(gutils)

    shadowin1 = invert_pointer(gutils, origops[1], B)
    shadowin2 = invert_pointer(gutils, origops[2], B)
    args = LLVM.Value[
        shadowin1,
        shadowin2,
    ]
    shadowres = batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        args,
        [API.VT_Shadow, API.VT_Shadow],
        false,
        "gcloaded",
    ) #=lookup=#

    unsafe_store!(shadowR, shadowres.ref)

    return false
end

@register_aug function gcloaded_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    gcloaded_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function gcloaded_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function boxfloat_fwd(B, orig, gutils, normalR, shadowR)
    width = get_width(gutils)

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return true
    end

    flt = first(orig.operands).value_type
    shadowsin = LLVM.Value[invert_pointer(gutils, first(orig.operands), B)]
    if width == 1
        shadowres = LLVM.call!(B, orig.called_type, orig.called_operand, shadowsin)
        shadowres.callconv = orig.callconv
    else
        shadowres =
            UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            args = LLVM.Value[extract_value!(B, s, idx - 1) for s in shadowsin]
            tmp = LLVM.call!(B, orig.called_type, orig.called_operand, args)
            tmp.callconv = orig.callconv
            shadowres = insert_value!(B, shadowres, tmp, idx - 1)
        end
    end
    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_aug function boxfloat_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    width = get_width(gutils)

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return true
    end

    flt = first(orig.operands).value_type
    TT = tape_type(flt)

    if width == 1
        obj = emit_allocobj!(B, Base.RefValue{TT})
        o2 = bitcast!(B, obj, LLVM.PointerType(flt, obj.value_type.addrspace))
        store!(B, ConstantFP(flt, 0.0), o2)
        shadowres = obj
    else
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, flt)))
        for idx in 1:width
            obj = emit_allocobj!(B, Base.RefValue{TT})
            o2 = bitcast!(B, obj, LLVM.PointerType(flt, obj.value_type.addrspace))
            store!(B, ConstantFP(flt, 0.0), o2)
            shadowres = insert_value!(B, shadowres, obj, idx - 1)
        end
    end
    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_rev function boxfloat_rev(B, orig, gutils, tape)

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return nothing
    end

    width = get_width(gutils)
    ip = lookup_value(gutils, invert_pointer(gutils, orig, B), B)
    flt = first(orig.operands).value_type
    if width == 1
        ipc = bitcast!(B, ip, LLVM.PointerType(flt, orig.value_type.addrspace))
        ld = load!(B, flt, ipc)
        store!(B, ConstantFP(flt, 0.0), ipc)
        if !is_constant_value(gutils, first(orig.operands))
            API.EnzymeGradientUtilsAddToDiffe(gutils, first(orig.operands), ld, B, flt)
        end
    else
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, flt)))
        for idx in 1:width
            ipc = extract_value!(B, ip, idx - 1)
            ipc = bitcast!(B, ipc, LLVM.PointerType(flt, orig.value_type.addrspace))
            ld = load!(B, flt, ipc)
            store!(B, ConstantFP(flt, 0.0), ipc)
            shadowres = insert_value!(B, shadowres, ld, idx - 1)
        end
        if !is_constant_value(gutils, first(orig.operands))
            API.EnzymeGradientUtilsAddToDiffe(gutils, first(orig.operands), shadowres, B, flt)
        end
    end
    return nothing
end

@register_fwd function eqtableget_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig)
        return true
    end

    err = emit_error(B, orig, "Enzyme: Not yet implemented forward for jl_eqtable_get")

    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end

    return false
end

function error_if_active(::Type{T}) where {T}
    areg = active_reg_nothrow(T)
    if areg == ActiveState || areg == MixedState
        throw(
            AssertionError("Found unhandled active variable in tuple splat, jl_eqtable $T"),
        )
    end
    return nothing
end

@register_aug function eqtableget_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig)
        return true
    end

    mode = get_mode(gutils)
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)

    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        mode,
    )
    if needsShadowP[] == 0
        return false
    end

    mod = orig.parent.parent.parent

    width = get_width(gutils)

    origh, origkey, origdflt = orig.arguments

    if is_constant_value(gutils, origh)
        emit_error(
            B,
            orig,
            "Enzyme: Not yet implemented constant table in jl_eqtable_get " *
                string(origh) *
                " " *
                string(orig) *
                " result: " *
                string(absint(orig, enzyme_ctx)) *
                " " *
                string(abs_typeof(orig, enzyme_ctx, true)) *
                " dict: " *
                string(absint(origh, enzyme_ctx)) *
                " " *
                string(abs_typeof(origh, enzyme_ctx, true)) *
                " key " *
                string(absint(origkey, enzyme_ctx)) *
                " " *
                string(abs_typeof(origkey, enzyme_ctx, true)) *
                " dflt " *
                string(absint(origdflt, enzyme_ctx)) *
                " " *
                string(abs_typeof(origdflt, enzyme_ctx, true)),
        )
    end

    shadowh = invert_pointer(gutils, origh, B)

    shadowdflt = if is_constant_value(gutils, origdflt)
        shadowdflt2 = julia_error(
            "Mixed activity for default of jl_eqtable_get " *
                string(orig) *
                " " *
                string(origdflt),
            orig.ref,
            API.ET_MixedActivityError,
            gutils.ref,
            origdflt.ref,
            B.ref,
            enzyme_ctx,
        )
        if shadowdflt2 != C_NULL
            LLVM.Value(shadowdflt2)
        else
            nop = new_from_original(gutils, origdflt)
            if width == 1
                nop
            else
                ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, nop.value_type))
                shadowm = LLVM.UndefValue(ST)
                for j in 1:width
                    shadowm = insert_value!(B, shadowm, nop, j - 1)
                end
                shadowm
            end
        end
    else
        invert_pointer(gutils, origdflt, B)
    end

    newvals = API.CValueType[API.VT_Shadow, API.VT_Primal, API.VT_Shadow]

    function post_err_if_active(B, cal, args)
        enzyme_ctx = enzyme_context()
        emit_apply_generic!(
            B,
            LLVM.Value[unsafe_to_llvm(B, error_if_active), emit_jltypeof!(B, cal, enzyme_ctx)],
        )
    end

    newops = LLVM.Value[
        shadowh,
        new_from_original(gutils, origkey),
        shadowdflt,
    ]
    shadowres = batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        newops,
        newvals,
        false,
        "eqtableget",
    )

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_rev function eqtableget_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function eqtableput_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(B, orig, "Enzyme: Not yet implemented forward for jl_eqtable_put")
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)

    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end

    return false
end

function eqtable_shadow_active(B, args)
    enzyme_ctx = enzyme_context()
    _, _, shadowval, _ = args
    emit_apply_generic!(
        B,
        LLVM.Value[unsafe_to_llvm(B, error_if_active), emit_jltypeof!(B, shadowval, enzyme_ctx)],
    )
    return nothing
end

@register_aug function eqtableput_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end

    width = get_width(gutils)

    origh, origkey, origval, originserted = orig.arguments

    @assert !is_constant_value(gutils, origh)

    shadowh = invert_pointer(gutils, origh, B)
    shadowval = invert_pointer(gutils, origval, B)

    shadowval = if is_constant_value(gutils, origval)
        shadowdflt2 = julia_error(
            "Mixed activity for val of jl_eqtable_put " *
                string(orig) *
                " " *
                string(origval),
            orig.ref,
            API.ET_MixedActivityError,
            gutils.ref,
            origval.ref,
            B.ref,
            enzyme_ctx,
        )
        if shadowdflt2 != C_NULL
            LLVM.Value(shadowdflt2)
        else
            nop = new_from_original(gutils, origval)
            if width == 1
                nop
            else
                ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, nop.value_type))
                shadowm = LLVM.UndefValue(ST)
                for j in 1:width
                    shadowm = insert_value!(B, shadowm, nop, j - 1)
                end
                shadowm
            end
        end
    else
        invert_pointer(gutils, origval, B)
    end

    mod = orig.parent.parent.parent

    newvals = API.CValueType[API.VT_Shadow, API.VT_Primal, API.VT_Shadow, API.VT_None]

    newops = LLVM.Value[
        shadowh,
        new_from_original(gutils, origkey),
        shadowval,
        LLVM.null(originserted.value_type),
    ]

    shadowres = batch_call_same_with_inverted_arg_if_active!(
        B, gutils, orig, newops, newvals, false, "eqtableput";
        preprocess = eqtable_shadow_active
    ) #=lookup=#

    unsafe_store!(shadowR, shadowres.ref)
    return false
end

@register_rev function eqtableput_rev(B, orig, gutils, tape)
    return nothing
end


@register_fwd function idtablerehash_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(B, orig, "Enzyme: Not yet implemented forward for jl_idtable_rehash")

    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)

    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end

    return false
end

@register_aug function idtablerehash_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(
        B,
        orig,
        "Enzyme: Not yet implemented augmented forward for jl_idtable_rehash",
    )
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)

    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end

    return false
end

@register_rev function idtablerehash_rev(B, orig, gutils, tape)
    emit_error(B, orig, "Enzyme: Not yet implemented reverse for jl_idtable_rehash")
    return nothing
end

@register_fwd function jl_array_grow_end_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig.operands[1])
        return true
    end

    width = get_width(gutils)

    shadowin = invert_pointer(gutils, orig.operands[1], B)
    args = LLVM.Value[
        shadowin
        new_from_original(gutils, orig.operands[2])
    ]
    batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        args,
        [API.VT_Shadow, API.VT_Primal],
        false,
        "array_grow_end";
        need_result = false
    ) #=lookup=#
    return false
end

function pre_shadow_array_grow!(B, args)
    anti, inc = args

    idx = get_array_nrows(B, anti)

    return idx
end

function post_shadow_array_grow!(B, _, args, pre)
    al = 0
    anti, inc = args

    idx = pre

    i8 = LLVM.IntType(8)

    elsz = zext!(B, get_array_elsz(B, anti), idx.value_type)
    off = mul!(B, idx, elsz)
    tot = mul!(B, inc, elsz)

    toset = get_array_data(B, anti)
    toset = gep!(B, i8, toset, LLVM.Value[off])
    return mcall = LLVM.memset!(B, toset, LLVM.ConstantInt(i8, 0, false), tot, al)

end

@register_aug function jl_array_grow_end_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig.operands[1])
        return true
    end

    width = get_width(gutils)

    shadowin = invert_pointer(gutils, orig.operands[1], B)
    ctx = orig.context


    inc = new_from_original(gutils, orig.operands[2])

    args = LLVM.Value[shadowin, inc]
    batch_call_same_with_inverted_arg_if_active!(
        B,
        gutils,
        orig,
        args,
        [API.VT_Shadow, API.VT_Primal],
        false,
        "array_grow_end";
        preprocess = pre_shadow_array_grow!,
        postprocess = post_shadow_array_grow!,
        need_result = false
    ) #=lookup=#


    return false
end

@register_rev function jl_array_grow_end_rev(B, orig, gutils, tape)
    if !is_constant_value(gutils, orig.operands[1])

        width = get_width(gutils)

        called_value = orig.called_operand
        funcT = orig.called_type
        mod = orig.parent.parent.parent
        delF, fty = get_function!(mod, "jl_array_del_end", funcT)

        shadowin = invert_pointer(gutils, orig.operands[1], B)
        shadowin = lookup_value(gutils, shadowin, B)

        offset = new_from_original(gutils, orig.operands[2])
        offset = lookup_value(gutils, offset, B)

        fval = if get_runtime_activity(gutils)
            lookup_value(gutils, new_from_original(gutils, orig.operands[1]), B)
        else
            nothing
        end

        endB = nothing

        for idx in 1:width
            args = LLVM.Value[
                shadowin
                offset
            ]
            if width > 1
                args[1] = extract_value!(B, args[1], idx - 1)
            end

            if get_runtime_activity(gutils) && endB === nothing
                cond = icmp!(B, LLVM.IntPredicate.NE, fval, args[1])

                currentBlock = B.insert_block
                ogname = currentBlock.name

                nextB = add_reverse_block!(gutils, currentBlock, ogname * "_active")

                endB = add_reverse_block!(gutils, nextB, ogname * "_end", true, false)

                br!(B, cond, nextB, endB)

                position!(B, LLVM.at_end(nextB))
            end

            LLVM.call!(B, fty, delF, args)
        end

        if endB !== nothing
            br!(B, endB)
            set_reverse_block!(gutils, endB)
            position!(B, LLVM.at_end(endB))
            currentBlock = endB
        end
    end
    return nothing
end

@register_fwd function jl_array_del_end_fwd(B, orig, gutils, normalR, shadowR)
    jl_array_grow_end_fwd(B, orig, gutils, normalR, shadowR)
end

@register_aug function jl_array_del_end_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    jl_array_del_end_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function jl_array_del_end_rev(B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    if !is_constant_value(gutils, orig.operands[1])
        width = get_width(gutils)
        origops = orig.arguments

        called_value = orig.called_operand
        funcT = orig.called_type
        mod = orig.parent.parent.parent
        delF, fty = get_function!(mod, "jl_array_grow_end", funcT)

        shadowin = invert_pointer(gutils, orig.operands[1], B)
        shadowin = lookup_value(gutils, shadowin, B)

        offset = new_from_original(gutils, orig.operands[2])
        offset = lookup_value(gutils, offset, B)

        # TODO get actual alignment
        algn = 0

        i8 = LLVM.IntType(8)

        fval = if get_runtime_activity(gutils)
            lookup_value(gutils, new_from_original(gutils, orig.operands[1]), B)
        else
            nothing
        end

        endB = nothing

        for idx in 1:width
            anti = if width == 1
                shadowin
            else
                extract_value!(B, shadowin, idx - 1)
            end

            if get_runtime_activity(gutils)
                cond = icmp!(B, LLVM.IntPredicate.NE, fval, anti)

                currentBlock = B.insert_block
                ogname = currentBlock.name

                nextB = add_reverse_block!(gutils, currentBlock, ogname * "_active")

                endB = add_reverse_block!(gutils, nextB, ogname * "_end", true, false)

                br!(B, cond, nextB, endB)

                position!(B, LLVM.at_end(nextB))
            end

            args = LLVM.Value[anti, offset]

            found, arty, byref = abs_typeof(origops[1], enzyme_ctx)
            anti = shadowin
            elSize = if found
                LLVM.ConstantInt(Csize_t(actual_size(eltype(arty))))
            else
                elSize = LLVM.zext!(
                    B,
                    get_array_elsz(B, anti),
                    LLVM.IntType(8 * sizeof(Csize_t)),
                )
            end
            len = get_array_len(B, anti)

            LLVM.call!(B, fty, delF, args)

            length = LLVM.mul!(B, len, elSize)

            if !found && !(eltype(arty) <: Base.IEEEFloat)
                bt = GPUCompiler.backtrace(orig)
                btstr = sprint() do io
                    print(io, "\nCaused by:")
                    Base.show_backtrace(io, bt)
                end
                GPUCompiler.@safe_warn "TODO reverse jl_array_del_end zero-set used memset rather than runtime type of $((found, arty)) in $(string(origops[1])) $btstr"
            end
            toset = get_array_data(B, anti)
            toset = gep!(B, i8, toset, LLVM.Value[length])
            LLVM.memset!(B, toset, LLVM.ConstantInt(i8, 0, false), elSize, algn)

            if get_runtime_activity(gutils)
                br!(B, endB)
                set_reverse_block!(gutils, endB)
                position!(B, LLVM.at_end(endB))
                currentBlock = endB
            end
        end
    end
    return nothing
end

@register_fwd function jl_array_ptr_copy_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_inst(gutils, orig)
        return true
    end
    ops = orig.arguments

    args = LLVM.Value[]
    for a in ops[1:(end - 1)]
        v = invert_pointer(gutils, a, B)
        push!(args, v)
    end
    push!(args, new_from_original(gutils, ops[end]))
    valTys = API.CValueType[
        API.VT_Shadow,
        API.VT_Shadow,
        API.VT_Shadow,
        API.VT_Shadow,
        API.VT_Primal,
    ]

    batch_call_same_with_inverted_arg_if_active!(
        B, gutils, orig, args, valTys, false, "array_ptr_copy";
        need_result = false
    ) #=lookup=#

    return false
end
@register_aug function jl_array_ptr_copy_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    jl_array_ptr_copy_fwd(B, orig, gutils, normalR, shadowR)
end
@register_rev function jl_array_ptr_copy_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function jl_ptr_to_array_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    if unsafe_load(shadowR) != C_NULL
        width = get_width(gutils)
        shadowin = if is_constant_value(gutils, orig.operands[2])
            new_from_original(gutils, orig.operands[2])
        else
            invert_pointer(gutils, orig.operands[2], B)
        end

        valTys = API.CValueType[
            API.VT_Primal,
            API.VT_Shadow,
            API.VT_Primal,
            API.VT_Primal,
        ]

        args = LLVM.Value[
            new_from_original(gutils, orig.operands[1]),
            shadowin, # data
            new_from_original(gutils, orig.operands[3]),
            new_from_original(gutils, orig.operands[4]),
        ]

        shadowres = batch_call_same_with_inverted_arg_if_active!(B, gutils, orig, args, valTys, false, "ptr_to_array"; cmpidx = 2)::LLVM.Value

        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function jl_ptr_to_array_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    jl_ptr_to_array_fwd(B, orig, gutils, normalR, shadowR)
end
@register_rev function jl_ptr_to_array_rev(B, orig, gutils, tape)
    return nothing
end

@static if VERSION >= v"1.11-"
    # Allocate a fresh, non-interned zero shadow box for `x` when populating a
    # boxed pointer slot from a constant source. Calling `Enzyme.make_zero`
    # generically on an `isbitstype` value like `Float64` can return Julia's
    # globally interned `0.0` box, which reverse mode would then mutate in place.
    function gm_make_zero_boxed(@nospecialize(x))
        T = Core.Typeof(x)
        if Base.isbitstype(T) && !guaranteed_const(T)
            z = Ref{T}(Enzyme.make_zero(x))
            return GC.@preserve z ccall(
                :jl_new_bits,
                Any,
                (Any, Ptr{Cvoid}),
                T,
                Base.unsafe_convert(Ptr{Cvoid}, z),
            )
        end
        return Enzyme.make_zero(x)
    end

    struct GMUnionGroup
        data_offset::Int   # byte offset of union payload within element (0 for outer union)
        data_size::Int     # byte size of union payload (elsz for outer union, maxsz for inline)
        tag_offset::Int    # -1 for top-level Memory{Union{...}}, >= 0 for inline union field
        saved_slot::Int    # 0 if no src tag needed in rev, else 1-based slot in saved_tag_offsets
        restore_slot::Int  # 1-based slot in restore_tag_offsets (for restoring d_dest tags in rev)
        # (tag_byte, branch_floats, branch_raw_ptrs, sub_unions)
        branches::Vector{Tuple{UInt8, Vector{Tuple{Int, DataType}}, Vector{Int}, Vector{GMUnionGroup}}}
    end

    struct GenericMemoryElemLayout
        elsz::Int
        is_boxed::Bool
        is_outer_union::Bool
        ptr_offsets::Vector{Int}
        raw_ptr_offsets::Vector{Int}
        memref_offsets::Vector{Tuple{Int, Int}}
        static_floats::Vector{Tuple{Int, DataType}}
        unions::Vector{GMUnionGroup}
        saved_tag_offsets::Vector{Int}
        restore_tag_offsets::Vector{Int}
    end

    @inline function gm_is_ieee_float(@nospecialize(T))
        return T === Float16 || T === Float32 || T === Float64 ||
            (isdefined(Core, :BFloat16) && T === Core.BFloat16)
    end

    function gm_llvm_float_type(@nospecialize(FT::DataType))
        if FT === Float64
            return LLVM.DoubleType()
        elseif FT === Float32
            return LLVM.FloatType()
        elseif FT === Float16
            return LLVM.HalfType()
        elseif isdefined(Core, :BFloat16) && FT === Core.BFloat16
            return LLVM.BFloatType()
        end
        error("Unsupported float type $FT in genericmemory_copyto")
    end

    gm_group_has_floats(grp::GMUnionGroup) =
        any(b -> !isempty(b[2]) || any(gm_group_has_floats, b[4]), grp.branches)

    gm_group_has_raw_ptrs(grp::GMUnionGroup) =
        any(b -> !isempty(b[3]) || any(gm_group_has_raw_ptrs, b[4]), grp.branches)

    gm_has_inline_ptrs(layout::GenericMemoryElemLayout) =
        !isempty(layout.ptr_offsets) || !isempty(layout.raw_ptr_offsets) || !isempty(layout.memref_offsets)

    gm_has_rev_floats(layout::GenericMemoryElemLayout) =
        !isempty(layout.static_floats) || !isempty(layout.saved_tag_offsets)

    function gm_intern_tag_slot!(offsets::Vector{Int}, tag_offset::Int)
        idx = findfirst(==(tag_offset), offsets)
        if idx === nothing
            push!(offsets, tag_offset)
            return length(offsets)
        end
        return idx
    end

    function gm_collect_type_layout!(
            @nospecialize(T),
            base_offset::Int,
            is_top_level::Bool,
            outer_elsz::Int,
            floats::Vector{Tuple{Int, DataType}},
            ptrs::Vector{Int},
            raw_ptrs::Vector{Int},
            memrefs::Vector{Tuple{Int, Int}},
            unions::Vector{GMUnionGroup},
            saved_tag_offsets::Vector{Int},
            restore_tag_offsets::Vector{Int},
        )
        if gm_is_ieee_float(T)
            push!(floats, (base_offset, T::DataType))
            return nothing
        end

        if T <: Ptr || T <: Core.LLVMPtr
            push!(raw_ptrs, base_offset)
            return nothing
        end

        if Base.isbitsunion(T)
            _, maxsz, _ = Base.uniontype_layout(T)
            data_size = is_top_level ? outer_elsz : Int(maxsz)
            tag_off = is_top_level ? -1 : base_offset + Int(maxsz)
            members = Base.uniontypes(T)

            branch_floats = Vector{Vector{Tuple{Int, DataType}}}(undef, length(members))
            branch_raw_ptrs = Vector{Vector{Int}}(undef, length(members))
            branch_unions = Vector{Vector{GMUnionGroup}}(undef, length(members))
            for (idx, Tm) in enumerate(members)
                mf = Tuple{Int, DataType}[]
                mp = Int[]
                mrp = Int[]
                mmr = Tuple{Int, Int}[]
                mu = GMUnionGroup[]
                gm_collect_type_layout!(
                    Tm, base_offset, false, outer_elsz, mf, mp, mrp, mmr, mu,
                    saved_tag_offsets, restore_tag_offsets,
                )
                sort!(mf; by = first)
                unique!(mf)
                sort!(mrp)
                unique!(mrp)
                branch_floats[idx] = mf
                branch_raw_ptrs[idx] = mrp
                branch_unions[idx] = mu
            end

            # A float is statically present regardless of variant iff every union member has it
            # at the exact same offset with the exact same type. Raw pointers stay per-branch so
            # union payload zeroing on variant change never clobbers an overlapping copy's source.
            common = Set{Tuple{Int, DataType}}(branch_floats[1])
            for idx in 2:length(members)
                intersect!(common, branch_floats[idx])
            end
            for f in branch_floats[1]
                f in common && push!(floats, f)
            end

            branches = Tuple{UInt8, Vector{Tuple{Int, DataType}}, Vector{Int}, Vector{GMUnionGroup}}[]
            needs_rev_tag = false
            for idx in eachindex(members)
                rem_f = Tuple{Int, DataType}[f for f in branch_floats[idx] if !(f in common)]
                mrp = branch_raw_ptrs[idx]
                sub_u = branch_unions[idx]
                if !isempty(rem_f) || any(gm_group_has_floats, sub_u)
                    needs_rev_tag = true
                end
                if !isempty(rem_f) || !isempty(mrp) || !isempty(sub_u)
                    push!(branches, (UInt8(idx - 1), rem_f, mrp, sub_u))
                end
            end

            saved_slot = needs_rev_tag ? gm_intern_tag_slot!(saved_tag_offsets, tag_off) : 0
            restore_slot = gm_intern_tag_slot!(restore_tag_offsets, tag_off)
            push!(unions, GMUnionGroup(base_offset, data_size, tag_off, saved_slot, restore_slot, branches))
            return nothing
        end

        if isconcretetype(T) && T <: GenericMemoryRef
            ptr_off = base_offset + Int(fieldoffset(T, 1))
            mem_off = base_offset + Int(fieldoffset(T, 2))
            if Enzyme.is_memory_ref_field2_an_offset(T)
                push!(raw_ptrs, ptr_off)
                push!(ptrs, mem_off)
            else
                push!(memrefs, (ptr_off, mem_off))
            end
            return nothing
        end

        if isconcretetype(T) && Base.allocatedinline(T)
            for i in 1:fieldcount(T)
                fT = fieldtype(T, i)
                fOff = base_offset + Int(fieldoffset(T, i))
                if !Base.allocatedinline(fT)
                    push!(ptrs, fOff)
                else
                    gm_collect_type_layout!(
                        fT, fOff, false, outer_elsz, floats, ptrs, raw_ptrs, memrefs, unions,
                        saved_tag_offsets, restore_tag_offsets,
                    )
                end
            end
            return nothing
        end

        # Non-concrete or heap-allocated field is stored boxed as a GC pointer
        push!(ptrs, base_offset)
        return nothing
    end

    function collect_genericmemory_elem_layout(@nospecialize(memty::Type{<:GenericMemory}))
        ae = Base.datatype_arrayelem(memty)
        if ae == 1
            return GenericMemoryElemLayout(
                sizeof(Ptr{Cvoid}),
                true,
                false,
                Int[0],
                Int[],
                Tuple{Int, Int}[],
                Tuple{Int, DataType}[],
                GMUnionGroup[],
                Int[],
                Int[],
            )
        end
        is_outer_union = ae == 2
        elsz = Int(datatype_layoutsize(memty))
        floats = Tuple{Int, DataType}[]
        ptrs = Int[]
        raw_ptrs = Int[]
        memrefs = Tuple{Int, Int}[]
        unions = GMUnionGroup[]
        saved_tag_offsets = Int[]
        restore_tag_offsets = Int[]
        gm_collect_type_layout!(
            eltype(memty), 0, is_outer_union, elsz, floats, ptrs, raw_ptrs, memrefs, unions,
            saved_tag_offsets, restore_tag_offsets,
        )
        sort!(floats; by = first)
        unique!(floats)
        sort!(ptrs)
        unique!(ptrs)
        sort!(raw_ptrs)
        unique!(raw_ptrs)
        sort!(memrefs; by = first)
        unique!(memrefs)
        return GenericMemoryElemLayout(
            elsz, false, is_outer_union, ptrs, raw_ptrs, memrefs, floats, unions,
            saved_tag_offsets, restore_tag_offsets,
        )
    end

    function gm_deduce_memory_type(orig::LLVM.CallInst, enzyme_ctx::EnzymeContext)
        for op_idx in (1, 3)
            legal, ty, _ = abs_typeof(orig.operands[op_idx], enzyme_ctx)
            if legal && ty <: GenericMemory && isconcretetype(ty)
                return true, ty
            end
        end
        return false, nothing
    end

    function gm_callee_name(orig::LLVM.CallInst)
        callee = orig.called_operand
        while isa(callee, LLVM.ConstantExpr)
            callee = callee.operands[1]
        end
        return (callee::LLVM.Function).name
    end

    @inline function gm_extract_lane(
            B::LLVM.IRBuilder,
            val::LLVM.Value,
            is_const::Bool,
            width::Integer,
            idx::Integer,
        )
        return (width == 1 || is_const) ? val : extract_value!(B, val, idx - 1)
    end

    @inline function gm_to_p8!(b::LLVM.IRBuilder, v::LLVM.Value)
        T_p8 = LLVM.PointerType(LLVM.Int8Type())
        v.value_type == T_p8 && return v
        isa(v.value_type, LLVM.IntegerType) && return inttoptr!(b, v, T_p8)
        return bitcast!(b, v, T_p8)
    end

    @inline function gm_cast_ptr!(b::LLVM.IRBuilder, p::LLVM.Value, elem_ty::LLVM.LLVMType)
        target = LLVM.PointerType(elem_ty, p.value_type.addrspace)
        return p.value_type == target ? p : bitcast!(b, p, target)
    end

    @inline function gm_byte_gep!(b::LLVM.IRBuilder, ptr::LLVM.Value, off::Int, sizeT::LLVM.IntegerType)
        return off == 0 ? ptr : inbounds_gep!(b, LLVM.Int8Type(), ptr, LLVM.Value[LLVM.ConstantInt(sizeT, off, false)])
    end

    @inline function gm_elem_ptr!(b::LLVM.IRBuilder, base::LLVM.Value, idx::LLVM.Value, elsz::Int, sizeT::LLVM.IntegerType)
        byte_off = elsz == 1 ? idx : LLVM.mul!(b, idx, LLVM.ConstantInt(sizeT, elsz, false))
        return inbounds_gep!(b, LLVM.Int8Type(), base, LLVM.Value[byte_off])
    end

    @inline function gm_load_saved_tag!(
            b::LLVM.IRBuilder,
            tags_gc::LLVM.Value,
            slot0::Int,
            idx::LLVM.Value,
            n::LLVM.Value,
            sizeT::LLVM.IntegerType,
        )
        slot_off = slot0 == 0 ? idx :
            LLVM.add!(b, LLVM.mul!(b, LLVM.ConstantInt(sizeT, slot0, false), n), idx)
        return LLVM.load!(b, LLVM.Int8Type(), inbounds_gep!(b, LLVM.Int8Type(), tags_gc, LLVM.Value[slot_off]))
    end

    function gm_emit_gcloaded!(
            builder::LLVM.IRBuilder,
            mod::LLVM.Module,
            owner::LLVM.Value,
            raw_ptr::LLVM.Value,
        )
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
        T_p8 = LLVM.PointerType(LLVM.Int8Type())
        T_p8_13 = LLVM.PointerType(LLVM.Int8Type(), 13)
        GTy = LLVM.FunctionType(T_p8_13, LLVM.LLVMType[T_prjlvalue, T_p8])
        gcloaded, _ = get_function!(mod, "julia.gc_loaded", GTy)
        owner_cast = owner.value_type == T_prjlvalue ? owner : bitcast!(builder, owner, T_prjlvalue)
        return call!(builder, GTy, gcloaded, LLVM.Value[owner_cast, gm_to_p8!(builder, raw_ptr)])
    end

    function gm_emit_union_data_ptr!(
            builder::LLVM.IRBuilder,
            mem::LLVM.Value,
            idx_ptr::LLVM.Value,
            elsz::Int,
            sizeT::LLVM.IntegerType,
        )
        base = gm_to_p8!(builder, get_memory_data(builder, mem))
        off_idx = isa(idx_ptr.value_type, LLVM.PointerType) ? ptrtoint!(builder, idx_ptr, sizeT) : idx_ptr
        return gm_elem_ptr!(builder, base, off_idx, elsz, sizeT)
    end

    @inline function gm_emit_data_ptr!(
            builder::LLVM.IRBuilder,
            mem::LLVM.Value,
            data::LLVM.Value,
            layout::GenericMemoryElemLayout,
            sizeT::LLVM.IntegerType,
        )
        return layout.is_outer_union ? gm_emit_union_data_ptr!(builder, mem, data, layout.elsz, sizeT) : data
    end

    function gm_emit_union_tag_ptr!(
            builder::LLVM.IRBuilder,
            mem::LLVM.Value,
            idx_ptr::LLVM.Value,
            elsz::Int,
            sizeT::LLVM.IntegerType,
        )
        base = gm_to_p8!(builder, get_memory_data(builder, mem))
        mem_len = get_memory_len(builder, mem, nothing)
        off_idx = isa(idx_ptr.value_type, LLVM.PointerType) ? ptrtoint!(builder, idx_ptr, sizeT) : idx_ptr
        tag_off = add!(builder, mul!(builder, mem_len, LLVM.ConstantInt(sizeT, elsz, false)), off_idx)
        return inbounds_gep!(builder, LLVM.Int8Type(), base, LLVM.Value[tag_off])
    end

    # Emit an `n`-iteration loop (caller guarantees `n > 0`).
    # `go_back`: `nothing` for forward `0..n-1`, or an `i1` LLVM.Value (`true` => `n-1` down to `0`).
    function gm_emit_elem_loop!(
            body_fn,
            builder::LLVM.IRBuilder,
            fn::LLVM.Function,
            n::LLVM.Value,
            sizeT::LLVM.IntegerType,
            go_back::Union{LLVM.Value, Nothing},
            prefix::String,
        )
        pre_bb = builder.insert_block
        loop_bb = BasicBlock(fn, "$(prefix)_loop")
        done_bb = BasicBlock(fn, "$(prefix)_done")

        zero_v = LLVM.ConstantInt(sizeT, 0, false)
        one_v = LLVM.ConstantInt(sizeT, 1, false)
        if go_back !== nothing
            n_m1 = LLVM.sub!(builder, n, one_v)
            start_v = LLVM.select!(builder, go_back, n_m1, zero_v)
            step_v = LLVM.select!(builder, go_back, LLVM.ConstantInt(sizeT, -1, true), one_v)
        end
        LLVM.br!(builder, loop_bb)

        position!(builder, LLVM.at_end(loop_bb))
        cnt = LLVM.phi!(builder, sizeT, "$(prefix)_cnt")
        append!(cnt.incoming, [(zero_v, pre_bb)])
        idx = if go_back === nothing
            cnt
        else
            iv = LLVM.phi!(builder, sizeT, "$(prefix)_idx")
            append!(iv.incoming, [(start_v, pre_bb)])
            iv
        end

        body_fn(builder, idx)

        latch_bb = builder.insert_block
        cnt_next = LLVM.add!(builder, cnt, one_v)
        append!(cnt.incoming, [(cnt_next, latch_bb)])
        if go_back !== nothing
            idx_next = LLVM.add!(builder, idx, step_v)
            append!(idx.incoming, [(idx_next, latch_bb)])
        end
        LLVM.br!(builder, LLVM.icmp!(builder, LLVM.IntPredicate.EQ, cnt_next, n), done_bb, loop_bb)
        position!(builder, LLVM.at_end(done_bb))
        return nothing
    end

    function gm_emit_union_switch!(
            body_fn,
            builder::LLVM.IRBuilder,
            fn::LLVM.Function,
            tag_v::LLVM.Value,
            branches,
            prefix::String,
        )
        isempty(branches) && return nothing
        i8 = LLVM.Int8Type()
        done_bb = BasicBlock(fn, "$(prefix)_done")
        sw = LLVM.switch!(builder, tag_v, done_bb, length(branches))
        for br in branches
            btag = br[1]
            case_bb = BasicBlock(fn, "$(prefix)_$btag")
            LLVM.API.LLVMAddCase(sw, LLVM.ConstantInt(i8, btag, false), case_bb)
            position!(builder, LLVM.at_end(case_bb))
            body_fn(builder, br)
            LLVM.br!(builder, done_bb)
        end
        position!(builder, LLVM.at_end(done_bb))
        return nothing
    end

    # Shared boilerplate for internal void helpers with entry guard `n == 0 || (rt_act && d_dest == primal_dest)`.
    function gm_build_void_helper!(
            body_fn,
            mod::LLVM.Module,
            fname::String,
            param_tys::Vector{LLVM.LLVMType},
            sizeT::LLVM.IntegerType;
            rt_act::Bool,
            can_alloc::Bool,
            nounwind::Bool = false,
            n_idx::Int = length(param_tys),
        )
        FT = LLVM.FunctionType(LLVM.VoidType(), param_tys)
        haskey(mod.functions, fname) && return mod.functions[fname], FT

        fn = LLVM.Function(mod, fname, FT)
        fn.linkage = LLVM.Linkage.Internal
        if !can_alloc
            push!(fn.function_attributes, EnumAttribute(:nofree))
            push!(fn.function_attributes, EnumAttribute(:willreturn))
            push!(fn.function_attributes, EnumAttribute(:mustprogress))
            nounwind && push!(fn.function_attributes, EnumAttribute(:nounwind))
        end

        builder = IRBuilder()
        entry = BasicBlock(fn, "entry")
        body_bb = BasicBlock(fn, "body")
        exit_bb = BasicBlock(fn, "exit")

        position!(builder, LLVM.at_end(entry))
        params = collect(fn.parameters)
        d_dest, primal_dest, n = params[1], params[5], params[n_idx]
        is_zero = LLVM.icmp!(builder, LLVM.IntPredicate.EQ, n, LLVM.ConstantInt(sizeT, 0, false))
        skip = rt_act ? LLVM.or!(builder, is_zero, LLVM.icmp!(builder, LLVM.IntPredicate.EQ, d_dest, primal_dest)) : is_zero
        LLVM.br!(builder, skip, exit_bb, body_bb)

        position!(builder, LLVM.at_end(body_bb))
        body_fn(builder, fn, params, exit_bb)

        position!(builder, LLVM.at_end(exit_bb))
        LLVM.ret!(builder)
        dispose(builder)
        return fn, FT
    end

    function gm_coalesce_float_runs(floats::Vector{Tuple{Int, DataType}})
        runs = Tuple{Int, DataType, Int}[]
        i = 1
        while i <= length(floats)
            off0, FT = floats[i]
            sz = sizeof(FT)
            cnt = 1
            while i + cnt <= length(floats) &&
                    floats[i + cnt][2] === FT &&
                    floats[i + cnt][1] == off0 + cnt * sz
                cnt += 1
            end
            push!(runs, (off0, FT, cnt))
            i += cnt
        end
        return runs
    end

    function gm_emit_float_slot!(
            builder::LLVM.IRBuilder,
            ft::LLVM.LLVMType,
            zfp::LLVM.Value,
            al::Int,
            dst_p::LLVM.Value,
            src_p::Union{LLVM.Value, Nothing},
        )
        dst_fp = gm_cast_ptr!(builder, dst_p, ft)
        if src_p === nothing
            st = LLVM.store!(builder, zfp, dst_fp)
            LLVM.alignment!(st, al)
        else
            src_fp = gm_cast_ptr!(builder, src_p, ft)
            ld_d = LLVM.load!(builder, ft, dst_fp)
            LLVM.alignment!(ld_d, al)
            st_d = LLVM.store!(builder, zfp, dst_fp)
            LLVM.alignment!(st_d, al)
            ld_s = LLVM.load!(builder, ft, src_fp)
            LLVM.alignment!(ld_s, al)
            st_s = LLVM.store!(builder, LLVM.fadd!(builder, ld_s, ld_d), src_fp)
            LLVM.alignment!(st_s, al)
        end
        return nothing
    end

    function gm_emit_float_op_for_elem!(
            builder::LLVM.IRBuilder,
            fn::LLVM.Function,
            dst_elem::LLVM.Value,
            src_elem::Union{LLVM.Value, Nothing},
            floats::Vector{Tuple{Int, DataType}},
            elsz::Int,
            sizeT::LLVM.IntegerType,
        )
        i8 = LLVM.Int8Type()
        for (start_off, FT, cnt) in gm_coalesce_float_runs(floats)
            ft = gm_llvm_float_type(FT)
            fsz = sizeof(FT)
            zfp = LLVM.null(ft)
            al = max(1, min(fsz, gcd(elsz, start_off == 0 ? elsz : start_off)))
            if cnt <= 8
                for k in 0:(cnt - 1)
                    off = start_off + k * fsz
                    dst_p = gm_byte_gep!(builder, dst_elem, off, sizeT)
                    src_p = src_elem === nothing ? nothing : gm_byte_gep!(builder, src_elem, off, sizeT)
                    gm_emit_float_slot!(builder, ft, zfp, al, dst_p, src_p)
                end
            else
                gm_emit_elem_loop!(builder, fn, LLVM.ConstantInt(sizeT, cnt, false), sizeT, nothing, "gm_frun") do b, k
                    off_v = LLVM.add!(
                        b,
                        LLVM.ConstantInt(sizeT, start_off, false),
                        LLVM.mul!(b, k, LLVM.ConstantInt(sizeT, fsz, false)),
                    )
                    dst_p = inbounds_gep!(b, i8, dst_elem, LLVM.Value[off_v])
                    src_p = src_elem === nothing ? nothing : inbounds_gep!(b, i8, src_elem, LLVM.Value[off_v])
                    gm_emit_float_slot!(b, ft, zfp, al, dst_p, src_p)
                end
            end
        end
        return nothing
    end

    function gm_emit_tagged_float_ops!(
            builder::LLVM.IRBuilder,
            fn::LLVM.Function,
            dst_elem::LLVM.Value,
            src_elem::Union{LLVM.Value, Nothing},
            tags_gc::LLVM.Value,
            elem_idx::LLVM.Value,
            n::LLVM.Value,
            unions::Vector{GMUnionGroup},
            elsz::Int,
            sizeT::LLVM.IntegerType,
        )
        for grp in unions
            grp.saved_slot == 0 && continue
            tag_v = gm_load_saved_tag!(builder, tags_gc, grp.saved_slot - 1, elem_idx, n, sizeT)
            active = [b for b in grp.branches if !isempty(b[2]) || any(gm_group_has_floats, b[4])]
            gm_emit_union_switch!(builder, fn, tag_v, active, "gm_tag") do b, (_, bfloats, _, sub_u)
                if !isempty(bfloats)
                    gm_emit_float_op_for_elem!(b, fn, dst_elem, src_elem, bfloats, elsz, sizeT)
                end
                if !isempty(sub_u)
                    gm_emit_tagged_float_ops!(b, fn, dst_elem, src_elem, tags_gc, elem_idx, n, sub_u, elsz, sizeT)
                end
            end
        end
        return nothing
    end

    function gm_emit_copy_raw_word!(
            b::LLVM.IRBuilder,
            dst_el::LLVM.Value,
            src_el::LLVM.Value,
            off::Int,
            elsz::Int,
            sizeT::LLVM.IntegerType,
        )
        al = max(1, min(sizeof(Ptr{Cvoid}), gcd(elsz, off == 0 ? elsz : off)))
        sp = gm_cast_ptr!(b, gm_byte_gep!(b, src_el, off, sizeT), sizeT)
        dp = gm_cast_ptr!(b, gm_byte_gep!(b, dst_el, off, sizeT), sizeT)
        ld = LLVM.load!(b, sizeT, sp)
        LLVM.alignment!(ld, al)
        st = LLVM.store!(b, ld, dp)
        LLVM.alignment!(st, al)
        return nothing
    end

    # Write union tags into `d_dest` for element `idx` using `read_tag_fn(b, grp)`.
    # Used for both syncing tags from `primal_src` (fwd/augfwd, optionally zeroing payload
    # on tag change and copying union-branch raw pointers) and restoring `primal_dest` tags (rev).
    function gm_emit_write_unions_for_elem!(
            read_tag_fn,
            builder::LLVM.IRBuilder,
            fn::LLVM.Function,
            d_dest_el::Union{LLVM.Value, Nothing},
            raw_src_el::Union{LLVM.Value, Nothing},
            d_outer_tags_gc::Union{LLVM.Value, Nothing},
            idx::LLVM.Value,
            unions::Vector{GMUnionGroup},
            zero_on_change::Bool,
            copy_raw_ptrs::Bool,
            elsz::Int,
            sizeT::LLVM.IntegerType,
            prefix::String,
        )
        i8 = LLVM.Int8Type()
        for grp in unions
            new_tag = read_tag_fn(builder, grp)
            dp = grp.tag_offset == -1 ?
                inbounds_gep!(builder, i8, d_outer_tags_gc, LLVM.Value[idx]) :
                gm_byte_gep!(builder, d_dest_el, grp.tag_offset, sizeT)
            if zero_on_change && grp.data_size > 0
                old_tag = LLVM.load!(builder, i8, dp)
                LLVM.store!(builder, new_tag, dp)
                zero_bb = BasicBlock(fn, "gm_utag_zero")
                after_bb = BasicBlock(fn, "gm_utag_after")
                LLVM.br!(builder, LLVM.icmp!(builder, LLVM.IntPredicate.NE, old_tag, new_tag), zero_bb, after_bb)

                position!(builder, LLVM.at_end(zero_bb))
                LLVM.memset!(
                    builder,
                    gm_byte_gep!(builder, d_dest_el, grp.data_offset, sizeT),
                    LLVM.ConstantInt(i8, 0, false),
                    LLVM.ConstantInt(sizeT, grp.data_size, false),
                    1,
                )
                LLVM.br!(builder, after_bb)
                position!(builder, LLVM.at_end(after_bb))
            else
                LLVM.store!(builder, new_tag, dp)
            end

            sub_branches = [b for b in grp.branches if (copy_raw_ptrs && !isempty(b[3])) || !isempty(b[4])]
            gm_emit_union_switch!(builder, fn, new_tag, sub_branches, prefix) do b, (_, _, b_raw_ptrs, sub_u)
                if copy_raw_ptrs && !isempty(b_raw_ptrs)
                    for roff in b_raw_ptrs
                        gm_emit_copy_raw_word!(b, d_dest_el, raw_src_el, roff, elsz, sizeT)
                    end
                end
                if !isempty(sub_u)
                    gm_emit_write_unions_for_elem!(
                        read_tag_fn, b, fn, d_dest_el, raw_src_el, nothing,
                        idx, sub_u, zero_on_change, copy_raw_ptrs, elsz, sizeT, prefix,
                    )
                end
            end
        end
        return nothing
    end

    function gm_emit_sync_all_unions!(
            builder::LLVM.IRBuilder,
            mod::LLVM.Module,
            fn::LLVM.Function,
            d_dest::LLVM.Value,
            d_destdata::LLVM.Value,
            primal_src::LLVM.Value,
            primal_srcdata::LLVM.Value,
            raw_src::LLVM.Value,
            raw_srcdata::LLVM.Value,
            raw_may_alias::Bool,
            n::LLVM.Value,
            layout::GenericMemoryElemLayout,
            zero_on_change::Bool,
            copy_raw_ptrs::Bool,
            sizeT::LLVM.IntegerType,
        )
        i8 = LLVM.Int8Type()
        do_raw = copy_raw_ptrs && any(gm_group_has_raw_ptrs, layout.unions)
        has_sub_unions = any(g -> any(b -> !isempty(b[4]), g.branches), layout.unions)
        need_d_data = layout.elsz > 0 && (zero_on_change || do_raw || !layout.is_outer_union || has_sub_unions)
        need_s_data = layout.elsz > 0 && (!layout.is_outer_union || has_sub_unions)

        d_raw = (need_d_data || (do_raw && raw_may_alias)) ?
            gm_to_p8!(builder, gm_emit_data_ptr!(builder, d_dest, d_destdata, layout, sizeT)) : nothing
        r_raw = (do_raw && layout.elsz > 0) ?
            gm_to_p8!(builder, gm_emit_data_ptr!(builder, raw_src, raw_srcdata, layout, sizeT)) : nothing

        after_all_bb = nothing
        go_back = nothing
        if do_raw && raw_may_alias && d_raw !== nothing && r_raw !== nothing
            sync_bb = BasicBlock(fn, "gm_usync")
            after_all_bb = BasicBlock(fn, "gm_usync_done")
            LLVM.br!(builder, LLVM.icmp!(builder, LLVM.IntPredicate.EQ, d_raw, r_raw), after_all_bb, sync_bb)
            position!(builder, LLVM.at_end(sync_bb))
            go_back = LLVM.icmp!(builder, LLVM.IntPredicate.UGT, d_raw, r_raw)
        end

        d_outer_tags_gc = layout.is_outer_union ?
            gm_emit_gcloaded!(builder, mod, d_dest, gm_emit_union_tag_ptr!(builder, d_dest, d_destdata, layout.elsz, sizeT)) :
            nothing
        s_outer_tags_gc = layout.is_outer_union ?
            gm_emit_gcloaded!(builder, mod, primal_src, gm_emit_union_tag_ptr!(builder, primal_src, primal_srcdata, layout.elsz, sizeT)) :
            nothing
        d_data_gc = need_d_data ? gm_emit_gcloaded!(builder, mod, d_dest, d_raw) : nothing
        s_data_gc = need_s_data ?
            gm_emit_gcloaded!(builder, mod, primal_src, gm_emit_data_ptr!(builder, primal_src, primal_srcdata, layout, sizeT)) :
            nothing
        r_data_gc = if r_raw !== nothing
            (raw_src === primal_src && s_data_gc !== nothing) ? s_data_gc : gm_emit_gcloaded!(builder, mod, raw_src, r_raw)
        else
            nothing
        end

        gm_emit_elem_loop!(builder, fn, n, sizeT, go_back, "gm_utag") do b, idx
            d_el = d_data_gc === nothing ? nothing : gm_elem_ptr!(b, d_data_gc, idx, layout.elsz, sizeT)
            s_el = s_data_gc === nothing ? nothing : gm_elem_ptr!(b, s_data_gc, idx, layout.elsz, sizeT)
            r_el = r_data_gc === nothing ? nothing : gm_elem_ptr!(b, r_data_gc, idx, layout.elsz, sizeT)
            gm_emit_write_unions_for_elem!(
                b, fn, d_el, r_el, d_outer_tags_gc, idx, layout.unions,
                zero_on_change, do_raw, layout.elsz, sizeT, "gm_usub",
            ) do lb, grp
                sp = grp.tag_offset == -1 ?
                    inbounds_gep!(lb, i8, s_outer_tags_gc, LLVM.Value[idx]) :
                    gm_byte_gep!(lb, s_el, grp.tag_offset, sizeT)
                LLVM.load!(lb, i8, sp)
            end
        end

        if after_all_bb !== nothing
            LLVM.br!(builder, after_all_bb)
            position!(builder, LLVM.at_end(after_all_bb))
        end
        return nothing
    end

    function gm_emit_gc_ptr_store!(
            b::LLVM.IRBuilder,
            d_dest::LLVM.Value,
            dp::LLVM.Value,
            val::LLVM.Value,
            ptr_align::Int,
            emit_wb::Bool,
        )
        st = LLVM.store!(b, val, dp)
        LLVM.alignment!(st, ptr_align)
        LLVM.ordering!(st, LLVM.API.LLVMAtomicOrderingUnordered)
        emit_wb && emit_writebarrier!(b, LLVM.Value[d_dest, val])
        return nothing
    end

    # Emit overlap-safe forward copy of GC pointers, raw pointers, and GenericMemoryRef pairs.
    # When `make_zero_src` is true, creates a fresh zero shadow via `gm_make_zero_boxed` (and
    # rebases GenericMemoryRef `ptr_or_offset` into the zeroed shadow memory).
    function gm_emit_copy_ptr_and_ref_fields!(
            builder::LLVM.IRBuilder,
            fn::LLVM.Function,
            d_dest::LLVM.Value,
            dst_gc::LLVM.Value,
            dst_raw::LLVM.Value,
            src_gc::LLVM.Value,
            src_raw::LLVM.Value,
            n::LLVM.Value,
            layout::GenericMemoryElemLayout,
            make_zero_src::Bool,
            sizeT::LLVM.IntegerType,
        )
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
        ptr_align = sizeof(Ptr{Cvoid})
        dst_p8 = gm_to_p8!(builder, dst_raw)
        src_p8 = gm_to_p8!(builder, src_raw)

        after_all_bb = nothing
        if !make_zero_src
            copy_bb = BasicBlock(fn, "gm_ptr_copy")
            after_all_bb = BasicBlock(fn, "gm_ptr_done")
            LLVM.br!(builder, LLVM.icmp!(builder, LLVM.IntPredicate.EQ, dst_p8, src_p8), after_all_bb, copy_bb)
            position!(builder, LLVM.at_end(copy_bb))
        end

        go_back = make_zero_src ? nothing : LLVM.icmp!(builder, LLVM.IntPredicate.UGT, dst_p8, src_p8)
        gm_emit_elem_loop!(builder, fn, n, sizeT, go_back, "gm_ptr") do b, idx
            dst_el = gm_elem_ptr!(b, dst_gc, idx, layout.elsz, sizeT)
            src_el = gm_elem_ptr!(b, src_gc, idx, layout.elsz, sizeT)

            for roff in layout.raw_ptr_offsets
                gm_emit_copy_raw_word!(b, dst_el, src_el, roff, layout.elsz, sizeT)
            end

            for poff in layout.ptr_offsets
                sp = gm_cast_ptr!(b, gm_byte_gep!(b, src_el, poff, sizeT), T_prjlvalue)
                dp = gm_cast_ptr!(b, gm_byte_gep!(b, dst_el, poff, sizeT), T_prjlvalue)
                ld = LLVM.load!(b, T_prjlvalue, sp)
                LLVM.alignment!(ld, ptr_align)
                LLVM.ordering!(ld, LLVM.API.LLVMAtomicOrderingUnordered)

                null_bb = BasicBlock(fn, "gm_ptr_null")
                nonnull_bb = BasicBlock(fn, "gm_ptr_nonnull")
                after_bb = BasicBlock(fn, "gm_ptr_after")
                LLVM.br!(b, LLVM.icmp!(b, LLVM.IntPredicate.EQ, ld, LLVM.null(T_prjlvalue)), null_bb, nonnull_bb)

                position!(b, LLVM.at_end(null_bb))
                gm_emit_gc_ptr_store!(b, d_dest, dp, LLVM.null(T_prjlvalue), ptr_align, false)
                LLVM.br!(b, after_bb)

                position!(b, LLVM.at_end(nonnull_bb))
                val_to_store = make_zero_src ?
                    emit_apply_generic!(b, LLVM.Value[unsafe_to_llvm(b, gm_make_zero_boxed), ld]) : ld
                gm_emit_gc_ptr_store!(b, d_dest, dp, val_to_store, ptr_align, true)
                LLVM.br!(b, after_bb)

                position!(b, LLVM.at_end(after_bb))
            end

            for (ptr_off, mem_off) in layout.memref_offsets
                sp_mem = gm_cast_ptr!(b, gm_byte_gep!(b, src_el, mem_off, sizeT), T_prjlvalue)
                dp_mem = gm_cast_ptr!(b, gm_byte_gep!(b, dst_el, mem_off, sizeT), T_prjlvalue)
                sp_ptr = gm_cast_ptr!(b, gm_byte_gep!(b, src_el, ptr_off, sizeT), sizeT)
                dp_ptr = gm_cast_ptr!(b, gm_byte_gep!(b, dst_el, ptr_off, sizeT), sizeT)
                ld_mem = LLVM.load!(b, T_prjlvalue, sp_mem)
                LLVM.alignment!(ld_mem, ptr_align)
                LLVM.ordering!(ld_mem, LLVM.API.LLVMAtomicOrderingUnordered)

                null_bb = BasicBlock(fn, "gm_mr_null")
                nonnull_bb = BasicBlock(fn, "gm_mr_nonnull")
                after_bb = BasicBlock(fn, "gm_mr_after")
                LLVM.br!(b, LLVM.icmp!(b, LLVM.IntPredicate.EQ, ld_mem, LLVM.null(T_prjlvalue)), null_bb, nonnull_bb)

                position!(b, LLVM.at_end(null_bb))
                st_null_p = LLVM.store!(b, LLVM.ConstantInt(sizeT, 0, false), dp_ptr)
                LLVM.alignment!(st_null_p, ptr_align)
                gm_emit_gc_ptr_store!(b, d_dest, dp_mem, LLVM.null(T_prjlvalue), ptr_align, false)
                LLVM.br!(b, after_bb)

                position!(b, LLVM.at_end(nonnull_bb))
                ld_ptr = LLVM.load!(b, sizeT, sp_ptr)
                LLVM.alignment!(ld_ptr, ptr_align)
                if make_zero_src
                    new_mem = emit_apply_generic!(b, LLVM.Value[unsafe_to_llvm(b, gm_make_zero_boxed), ld_mem])
                    src_base = ptrtoint!(b, gm_to_p8!(b, get_memory_data(b, ld_mem)), sizeT)
                    dst_base = ptrtoint!(b, gm_to_p8!(b, get_memory_data(b, new_mem)), sizeT)
                    new_ptr = LLVM.add!(b, dst_base, LLVM.sub!(b, ld_ptr, src_base))
                else
                    new_mem = ld_mem
                    new_ptr = ld_ptr
                end
                st_p = LLVM.store!(b, new_ptr, dp_ptr)
                LLVM.alignment!(st_p, ptr_align)
                gm_emit_gc_ptr_store!(b, d_dest, dp_mem, new_mem, ptr_align, true)
                LLVM.br!(b, after_bb)

                position!(b, LLVM.at_end(after_bb))
            end
        end

        if after_all_bb !== nothing
            LLVM.br!(builder, after_all_bb)
            position!(builder, LLVM.at_end(after_all_bb))
        end
        return nothing
    end

    function emit_gm_copyto_save_tags_helper!(
            mod::LLVM.Module,
            @nospecialize(memty::Type{<:GenericMemory}),
            layout::GenericMemoryElemLayout,
            data_ty::LLVM.LLVMType,
            sizeT::LLVM.IntegerType,
        )
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
        i8 = LLVM.Int8Type()

        FT = LLVM.FunctionType(T_prjlvalue, LLVM.LLVMType[T_prjlvalue, data_ty, T_prjlvalue, data_ty, sizeT])
        dtag = isa(data_ty, LLVM.IntegerType) ? "i" : "p"
        fname = "enzyme_gm_copyto_savetags.$(objectid(memty)).$dtag"
        haskey(mod.functions, fname) && return mod.functions[fname], FT

        fn = LLVM.Function(mod, fname, FT)
        fn.linkage = LLVM.Linkage.Internal

        builder = IRBuilder()
        entry = BasicBlock(fn, "entry")
        copy_bb = BasicBlock(fn, "copy")
        exit_bb = BasicBlock(fn, "exit")

        position!(builder, LLVM.at_end(entry))
        primal_dest, primal_destdata, primal_src, primal_srcdata, n = collect(fn.parameters)
        n_src = length(layout.saved_tag_offsets)
        nslots = n_src + length(layout.restore_tag_offsets)
        total_bytes = nslots == 1 ? n : LLVM.mul!(builder, n, LLVM.ConstantInt(sizeT, nslots, false))
        alloc_ft = LLVM.FunctionType(T_prjlvalue, LLVM.LLVMType[T_prjlvalue, sizeT])
        alloc_fn, _ = get_function!(mod, "jl_alloc_genericmemory", alloc_ft)
        tags_mem = call!(
            builder,
            alloc_ft,
            alloc_fn,
            LLVM.Value[unsafe_to_llvm(builder, Memory{UInt8}), total_bytes],
        )
        LLVM.br!(builder, LLVM.icmp!(builder, LLVM.IntPredicate.EQ, n, LLVM.ConstantInt(sizeT, 0, false)), exit_bb, copy_bb)

        position!(builder, LLVM.at_end(copy_bb))
        tags_gc = gm_emit_gcloaded!(builder, mod, tags_mem, get_memory_data(builder, tags_mem))

        save_tag_list = function (mem_v, data_v, tag_offsets, slot_base)
            isempty(tag_offsets) && return nothing
            data_gc = any(>=(0), tag_offsets) ?
                gm_emit_gcloaded!(builder, mod, mem_v, gm_emit_data_ptr!(builder, mem_v, data_v, layout, sizeT)) :
                nothing
            for (k, tag_off) in enumerate(tag_offsets)
                slot = slot_base + k - 1
                dst_tags = slot == 0 ? tags_gc :
                    inbounds_gep!(builder, i8, tags_gc, LLVM.Value[LLVM.mul!(builder, LLVM.ConstantInt(sizeT, slot, false), n)])
                if tag_off == -1
                    src_tags_gc = gm_emit_gcloaded!(builder, mod, mem_v, gm_emit_union_tag_ptr!(builder, mem_v, data_v, layout.elsz, sizeT))
                    LLVM.memmove!(builder, dst_tags, 1, src_tags_gc, 1, n)
                else
                    gm_emit_elem_loop!(builder, fn, n, sizeT, nothing, "save_itag") do b, i
                        sp = gm_byte_gep!(b, gm_elem_ptr!(b, data_gc, i, layout.elsz, sizeT), tag_off, sizeT)
                        dp = inbounds_gep!(b, i8, dst_tags, LLVM.Value[i])
                        LLVM.store!(b, LLVM.load!(b, i8, sp), dp)
                    end
                end
            end
            return nothing
        end

        save_tag_list(primal_src, primal_srcdata, layout.saved_tag_offsets, 0)
        save_tag_list(primal_dest, primal_destdata, layout.restore_tag_offsets, n_src)
        LLVM.br!(builder, exit_bb)

        position!(builder, LLVM.at_end(exit_bb))
        LLVM.ret!(builder, tags_mem)
        dispose(builder)
        return fn, FT
    end

    function emit_gm_copyto_fwd_helper!(
            mod::LLVM.Module,
            @nospecialize(memty::Type{<:GenericMemory}),
            layout::GenericMemoryElemLayout,
            src_const::Bool,
            rt_act::Bool,
            is_augfwd_boxed::Bool,
            orig_callee_name::String,
            orig_ft::LLVM.FunctionType,
            data_ty::LLVM.LLVMType,
            sizeT::LLVM.IntegerType,
        )
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
        i8 = LLVM.Int8Type()
        param_tys = LLVM.LLVMType[
            T_prjlvalue, data_ty, T_prjlvalue, data_ty, T_prjlvalue, T_prjlvalue, data_ty, sizeT,
        ]
        dtag = isa(data_ty, LLVM.IntegerType) ? "i" : "p"
        fname = "enzyme_gm_copyto_fwd.$(objectid(memty)).$(Int(src_const)).$(Int(rt_act)).$(Int(is_augfwd_boxed)).$dtag.$(orig_callee_name)"
        has_gc_ptrs = layout.is_boxed || !isempty(layout.ptr_offsets) || !isempty(layout.memref_offsets)
        can_alloc = has_gc_ptrs && (src_const || rt_act) && !(is_augfwd_boxed && rt_act)

        return gm_build_void_helper!(mod, fname, param_tys, sizeT; rt_act, can_alloc) do builder, fn, params, exit_bb
            d_dest, d_destdata, d_src, d_srcdata, _, primal_src, primal_srcdata, n = params
            callee_fn, _ = get_function!(mod, orig_callee_name, orig_ft)

            emit_const_src_branch = function (b)
                if layout.is_boxed
                    if is_augfwd_boxed && rt_act
                        # Under runtime activity in augfwd, copying primal pointers keeps
                        # d_dest[i] === dest[i] (runtime-inactive) with zero allocation.
                        call!(b, orig_ft, callee_fn, LLVM.Value[d_dest, d_destdata, primal_src, primal_srcdata, n])
                    else
                        dst_gc = gm_emit_gcloaded!(b, mod, d_dest, d_destdata)
                        src_gc = gm_emit_gcloaded!(b, mod, primal_src, primal_srcdata)
                        gm_emit_copy_ptr_and_ref_fields!(
                            b, fn, d_dest, dst_gc, d_destdata, src_gc, primal_srcdata,
                            n, layout, true, sizeT,
                        )
                    end
                else
                    if layout.elsz > 0
                        d_raw = gm_emit_data_ptr!(b, d_dest, d_destdata, layout, sizeT)
                        d_gc = gm_emit_gcloaded!(b, mod, d_dest, d_raw)
                        total = LLVM.mul!(b, n, LLVM.ConstantInt(sizeT, layout.elsz, false))
                        LLVM.memset!(b, d_gc, LLVM.ConstantInt(i8, 0, false), total, 1)
                        if gm_has_inline_ptrs(layout)
                            s_gc = gm_emit_gcloaded!(b, mod, primal_src, primal_srcdata)
                            gm_emit_copy_ptr_and_ref_fields!(
                                b, fn, d_dest, d_gc, d_raw, s_gc, primal_srcdata,
                                n, layout, true, sizeT,
                            )
                        end
                    end
                    if !isempty(layout.unions)
                        gm_emit_sync_all_unions!(
                            b, mod, fn, d_dest, d_destdata, primal_src, primal_srcdata,
                            primal_src, primal_srcdata, false, n, layout, false, true, sizeT,
                        )
                    end
                end
            end

            emit_active_src_branch = function (b)
                call!(b, orig_ft, callee_fn, LLVM.Value[d_dest, d_destdata, d_src, d_srcdata, n])
                if !isempty(layout.unions)
                    gm_emit_sync_all_unions!(
                        b, mod, fn, d_dest, d_destdata, primal_src, primal_srcdata,
                        d_src, d_srcdata, false, n, layout, false, false, sizeT,
                    )
                end
            end

            if src_const
                emit_const_src_branch(builder)
                LLVM.br!(builder, exit_bb)
            elseif rt_act
                const_src_bb = BasicBlock(fn, "rt_const_src")
                act_src_bb = BasicBlock(fn, "rt_active_src")
                LLVM.br!(builder, LLVM.icmp!(builder, LLVM.IntPredicate.EQ, d_src, primal_src), const_src_bb, act_src_bb)

                position!(builder, LLVM.at_end(const_src_bb))
                emit_const_src_branch(builder)
                LLVM.br!(builder, exit_bb)

                position!(builder, LLVM.at_end(act_src_bb))
                emit_active_src_branch(builder)
                LLVM.br!(builder, exit_bb)
            else
                emit_active_src_branch(builder)
                LLVM.br!(builder, exit_bb)
            end
        end
    end

    # Reverse-mode augfwd helper for inline elements: syncs union tags (zeroing payload only on
    # variant changes) and copies inline GC pointers, raw pointers, and MemoryRefs, while
    # preserving pre-existing float cotangents in `d_dest`.
    function emit_gm_copyto_augfwd_inline_helper!(
            mod::LLVM.Module,
            @nospecialize(memty::Type{<:GenericMemory}),
            layout::GenericMemoryElemLayout,
            src_const::Bool,
            rt_act::Bool,
            data_ty::LLVM.LLVMType,
            sizeT::LLVM.IntegerType,
        )
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
        param_tys = LLVM.LLVMType[
            T_prjlvalue, data_ty, T_prjlvalue, data_ty, T_prjlvalue, T_prjlvalue, data_ty, sizeT,
        ]
        dtag = isa(data_ty, LLVM.IntegerType) ? "i" : "p"
        fname = "enzyme_gm_copyto_augfwd.$(objectid(memty)).$(Int(src_const)).$(Int(rt_act)).$dtag"
        has_gc_ptrs = !isempty(layout.ptr_offsets) || !isempty(layout.memref_offsets)
        can_alloc = has_gc_ptrs && src_const && !rt_act

        return gm_build_void_helper!(mod, fname, param_tys, sizeT; rt_act, can_alloc, nounwind = true) do builder, fn, params, exit_bb
            d_dest, d_destdata, d_src, d_srcdata, _, primal_src, primal_srcdata, n = params
            if !isempty(layout.unions)
                raw_src = src_const ? primal_src : d_src
                raw_srcdata = src_const ? primal_srcdata : d_srcdata
                gm_emit_sync_all_unions!(
                    builder, mod, fn, d_dest, d_destdata, primal_src, primal_srcdata,
                    raw_src, raw_srcdata, !src_const, n, layout, true, true, sizeT,
                )
            end

            if gm_has_inline_ptrs(layout)
                d_gc = gm_emit_gcloaded!(builder, mod, d_dest, d_destdata)
                src_m, src_d, mk_zero = src_const ? (primal_src, primal_srcdata, !rt_act) : (d_src, d_srcdata, false)
                s_gc = gm_emit_gcloaded!(builder, mod, src_m, src_d)
                gm_emit_copy_ptr_and_ref_fields!(
                    builder, fn, d_dest, d_gc, d_destdata, s_gc, src_d,
                    n, layout, mk_zero, sizeT,
                )
            end
            LLVM.br!(builder, exit_bb)
        end
    end

    # Reverse-mode adjoint helper for inline elements: accumulates active floats from d_dest
    # into d_src, zeros them in d_dest (handling overlapping ranges without allocation),
    # and restores d_dest's pre-copyto union tags.
    function emit_gm_copyto_rev_inline_helper!(
            mod::LLVM.Module,
            @nospecialize(memty::Type{<:GenericMemory}),
            layout::GenericMemoryElemLayout,
            src_const::Bool,
            rt_act::Bool,
            has_tape::Bool,
            data_ty::LLVM.LLVMType,
            sizeT::LLVM.IntegerType,
        )
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
        i8 = LLVM.Int8Type()
        param_tys = LLVM.LLVMType[
            T_prjlvalue, data_ty, T_prjlvalue, data_ty, T_prjlvalue, T_prjlvalue, sizeT,
        ]
        has_tape && push!(param_tys, T_prjlvalue)
        dtag = isa(data_ty, LLVM.IntegerType) ? "i" : "p"
        fname = "enzyme_gm_copyto_rev.$(objectid(memty)).$(Int(src_const)).$(Int(rt_act)).$(Int(has_tape)).$dtag"

        return gm_build_void_helper!(mod, fname, param_tys, sizeT; rt_act, can_alloc = false, nounwind = true, n_idx = 7) do builder, fn, params, exit_bb
            d_dest, d_destdata, d_src, d_srcdata, _, primal_src, n = params[1:7]
            tape_mem = has_tape ? params[8] : nothing

            d_dest_raw = gm_to_p8!(builder, gm_emit_data_ptr!(builder, d_dest, d_destdata, layout, sizeT))
            d_dest_gc = gm_emit_gcloaded!(builder, mod, d_dest, d_dest_raw)
            tags_gc = has_tape ? gm_emit_gcloaded!(builder, mod, tape_mem, get_memory_data(builder, tape_mem)) : nothing
            n_src_slots = length(layout.saved_tag_offsets)

            emit_elem_rev = function (b, idx, d_src_gc)
                dst_el = gm_elem_ptr!(b, d_dest_gc, idx, layout.elsz, sizeT)
                src_el = d_src_gc === nothing ? nothing : gm_elem_ptr!(b, d_src_gc, idx, layout.elsz, sizeT)
                if !isempty(layout.static_floats)
                    gm_emit_float_op_for_elem!(b, fn, dst_el, src_el, layout.static_floats, layout.elsz, sizeT)
                end
                # Skip tagged float ops when zeroing only (`d_src_gc === nothing`) because the
                # union payload memset right below clears every union float byte in `dst_el`.
                if d_src_gc !== nothing && !isempty(layout.saved_tag_offsets)
                    gm_emit_tagged_float_ops!(b, fn, dst_el, src_el, tags_gc, idx, n, layout.unions, layout.elsz, sizeT)
                end
                # Clear the full union payload in `dst_el` after consuming its active floats so
                # uninitialized padding from a smaller variant cannot corrupt `d_dest` once
                # pre-copyto union tags are restored.
                for grp in layout.unions
                    grp.data_size == 0 && continue
                    LLVM.memset!(
                        b,
                        gm_byte_gep!(b, dst_el, grp.data_offset, sizeT),
                        LLVM.ConstantInt(i8, 0, false),
                        LLVM.ConstantInt(sizeT, grp.data_size, false),
                        1,
                    )
                end
            end

            emit_restore_dest_tags = function (b)
                isempty(layout.restore_tag_offsets) && return nothing
                if layout.is_outer_union && length(layout.restore_tag_offsets) == 1
                    d_tags_gc = gm_emit_gcloaded!(b, mod, d_dest, gm_emit_union_tag_ptr!(b, d_dest, d_destdata, layout.elsz, sizeT))
                    saved_dst_tags = n_src_slots == 0 ? tags_gc :
                        inbounds_gep!(b, i8, tags_gc, LLVM.Value[LLVM.mul!(b, LLVM.ConstantInt(sizeT, n_src_slots, false), n)])
                    LLVM.memmove!(b, d_tags_gc, 1, saved_dst_tags, 1, n)
                else
                    d_outer_tags_gc = layout.is_outer_union ?
                        gm_emit_gcloaded!(b, mod, d_dest, gm_emit_union_tag_ptr!(b, d_dest, d_destdata, layout.elsz, sizeT)) :
                        nothing
                    gm_emit_elem_loop!(b, fn, n, sizeT, nothing, "gm_rtag") do lb, idx
                        d_el = layout.elsz > 0 ? gm_elem_ptr!(lb, d_dest_gc, idx, layout.elsz, sizeT) : nothing
                        gm_emit_write_unions_for_elem!(
                            lb, fn, d_el, nothing, d_outer_tags_gc, idx, layout.unions,
                            false, false, layout.elsz, sizeT, "gm_rsub",
                        ) do rb, grp
                            gm_load_saved_tag!(rb, tags_gc, n_src_slots + grp.restore_slot - 1, idx, n, sizeT)
                        end
                    end
                end
                return nothing
            end

            emit_zero_only = function (b)
                gm_emit_elem_loop!(b, fn, n, sizeT, nothing, "gm_rev_z") do lb, idx
                    emit_elem_rev(lb, idx, nothing)
                end
                emit_restore_dest_tags(b)
                LLVM.br!(b, exit_bb)
            end

            emit_accum_and_zero = function (b)
                d_src_raw = gm_to_p8!(b, gm_emit_data_ptr!(b, d_src, d_srcdata, layout, sizeT))
                setup_bb = BasicBlock(fn, "gm_rev_setup")
                LLVM.br!(b, LLVM.icmp!(b, LLVM.IntPredicate.EQ, d_dest_raw, d_src_raw), exit_bb, setup_bb)

                position!(b, LLVM.at_end(setup_bb))
                d_src_gc = gm_emit_gcloaded!(b, mod, d_src, d_src_raw)
                # Adjoint of overlapping memmove:
                #   d_dest < d_src => iterate backwards (n-1 down to 0)
                #   d_dest > d_src => iterate forwards (0 up to n-1)
                go_back = LLVM.icmp!(b, LLVM.IntPredicate.ULT, d_dest_raw, d_src_raw)
                gm_emit_elem_loop!(b, fn, n, sizeT, go_back, "gm_rev_a") do lb, idx
                    emit_elem_rev(lb, idx, d_src_gc)
                end
                emit_restore_dest_tags(b)
                LLVM.br!(b, exit_bb)
            end

            if src_const
                emit_zero_only(builder)
            elseif rt_act
                z_bb = BasicBlock(fn, "rt_const_src")
                a_bb = BasicBlock(fn, "rt_active_src")
                LLVM.br!(builder, LLVM.icmp!(builder, LLVM.IntPredicate.EQ, d_src, primal_src), z_bb, a_bb)
                position!(builder, LLVM.at_end(z_bb))
                emit_zero_only(builder)
                position!(builder, LLVM.at_end(a_bb))
                emit_accum_and_zero(builder)
            else
                emit_accum_and_zero(builder)
            end
        end
    end

    function gm_resolve_copyto_args(
            B::LLVM.IRBuilder,
            orig::LLVM.CallInst,
            gutils::GradientUtils,
            layout::GenericMemoryElemLayout,
            is_rev::Bool,
        )
        width = get_width(gutils)
        rt_act = get_runtime_activity(gutils)
        orig_dest, orig_destdata, orig_src, orig_srcdata, orig_n =
            orig.operands[1], orig.operands[2], orig.operands[3], orig.operands[4], orig.operands[5]
        src_const = is_constant_value(gutils, orig_src)
        destdata_const = layout.is_outer_union || is_constant_value(gutils, orig_destdata)
        srcdata_const = src_const || layout.is_outer_union || is_constant_value(gutils, orig_srcdata)

        get_val = is_rev ? (v -> lookup_value(gutils, v, B)) : identity
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Tracked)
        data_ty = orig_destdata.value_type

        d_dest = get_val(invert_pointer(gutils, orig_dest, B))
        d_destdata = get_val(destdata_const ? new_from_original(gutils, orig_destdata) : invert_pointer(gutils, orig_destdata, B))
        primal_dest = (!is_rev || rt_act) ? get_val(new_from_original(gutils, orig_dest)) : LLVM.null(T_prjlvalue)
        primal_src = (!is_rev || (rt_act && !src_const)) ? get_val(new_from_original(gutils, orig_src)) : LLVM.null(T_prjlvalue)
        primal_srcdata = is_rev ? LLVM.null(data_ty) : new_from_original(gutils, orig_srcdata)
        d_src = src_const ? primal_src : get_val(invert_pointer(gutils, orig_src, B))
        d_srcdata = if is_rev && src_const
            LLVM.null(data_ty)
        else
            get_val(srcdata_const ? new_from_original(gutils, orig_srcdata) : invert_pointer(gutils, orig_srcdata, B))
        end
        n = get_val(new_from_original(gutils, orig_n))
        return (;
            width, rt_act, src_const, destdata_const, srcdata_const, data_ty,
            d_dest, d_destdata, d_src, d_srcdata, primal_dest, primal_src, primal_srcdata, n,
        )
    end

    function gm_emit_direct_copyto!(
            B::LLVM.IRBuilder,
            gutils::GradientUtils,
            orig::LLVM.CallInst,
            a,
        )
        valTys = API.CValueType[
            API.VT_Shadow,
            a.destdata_const ? API.VT_Primal : API.VT_Shadow,
            API.VT_Shadow,
            a.srcdata_const ? API.VT_Primal : API.VT_Shadow,
            API.VT_Primal,
        ]
        for idx in 1:a.width
            vargs = LLVM.Value[
                gm_extract_lane(B, a.d_dest, false, a.width, idx),
                gm_extract_lane(B, a.d_destdata, a.destdata_const, a.width, idx),
                gm_extract_lane(B, a.d_src, false, a.width, idx),
                gm_extract_lane(B, a.d_srcdata, a.srcdata_const, a.width, idx),
                a.n,
            ]
            cal = call_samefunc_with_inverted_bundles!(B, gutils, orig, vargs, valTys, false) #=lookup=#
            debug_from_orig!(gutils, cal, orig)
            cal.callconv = orig.callconv
        end
        return nothing
    end

    function gm_call_helper_lanes!(
            B::LLVM.IRBuilder,
            gutils::GradientUtils,
            orig::LLVM.CallInst,
            helper_ft::LLVM.FunctionType,
            helper_fn::LLVM.Function,
            a,
            extra_args::Vector{LLVM.Value} = LLVM.Value[];
            include_primal_srcdata::Bool = true,
        )
        for idx in 1:a.width
            vargs = LLVM.Value[
                gm_extract_lane(B, a.d_dest, false, a.width, idx),
                gm_extract_lane(B, a.d_destdata, a.destdata_const, a.width, idx),
                gm_extract_lane(B, a.d_src, a.src_const, a.width, idx),
                gm_extract_lane(B, a.d_srcdata, a.srcdata_const, a.width, idx),
                a.primal_dest,
                a.primal_src,
            ]
            include_primal_srcdata && push!(vargs, a.primal_srcdata)
            push!(vargs, a.n)
            append!(vargs, extra_args)
            cal = call!(B, helper_ft, helper_fn, vargs)
            debug_from_orig!(gutils, cal, orig)
        end
        return nothing
    end
end

@register_fwd function genericmemory_copyto_fwd(B, orig, gutils, normalR, shadowR)
    @static if VERSION < v"1.11-"
        return true
    else
        enzyme_ctx = enzyme_context()
        if is_constant_inst(gutils, orig) || is_constant_value(gutils, orig.operands[1])
            return true
        end

        legal, dest_ty = gm_deduce_memory_type(orig, enzyme_ctx)
        if !legal
            emit_error(
                B,
                orig,
                "Enzyme: could not deduce element type of value within jl_genericmemory_copyto of " *
                    string(orig.operands[1]) * " within " * string(orig),
            )
            return false
        end

        layout = collect_genericmemory_elem_layout(dest_ty)
        a = gm_resolve_copyto_args(B, orig, gutils, layout, false)
        if !a.src_const && !a.rt_act && isempty(layout.unions)
            gm_emit_direct_copyto!(B, gutils, orig, a)
            return false
        end

        mod = orig.parent.parent.parent
        sizeT = a.n.value_type::LLVM.IntegerType
        helper_fn, helper_ft = emit_gm_copyto_fwd_helper!(
            mod, dest_ty, layout, a.src_const, a.rt_act, false, gm_callee_name(orig), orig.called_type, a.data_ty, sizeT,
        )
        gm_call_helper_lanes!(B, gutils, orig, helper_ft, helper_fn, a)
        return false
    end
end

@register_aug function genericmemory_copyto_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    @static if VERSION < v"1.11-"
        return true
    else
        enzyme_ctx = enzyme_context()
        if is_constant_inst(gutils, orig) || is_constant_value(gutils, orig.operands[1])
            return true
        end

        legal, dest_ty = gm_deduce_memory_type(orig, enzyme_ctx)
        if !legal
            emit_error(
                B,
                orig,
                "Enzyme: could not deduce element type of value within jl_genericmemory_copyto of " *
                    string(orig.operands[1]) * " within " * string(orig),
            )
            return false
        end

        layout = collect_genericmemory_elem_layout(dest_ty)
        mod = orig.parent.parent.parent

        if layout.is_boxed
            a = gm_resolve_copyto_args(B, orig, gutils, layout, false)
            if !a.src_const && !a.rt_act
                gm_emit_direct_copyto!(B, gutils, orig, a)
            else
                sizeT = a.n.value_type::LLVM.IntegerType
                helper_fn, helper_ft = emit_gm_copyto_fwd_helper!(
                    mod, dest_ty, layout, a.src_const, a.rt_act, true, gm_callee_name(orig), orig.called_type, a.data_ty, sizeT,
                )
                gm_call_helper_lanes!(B, gutils, orig, helper_ft, helper_fn, a)
            end
            return false
        end

        if gm_has_rev_floats(layout) && !isempty(layout.unions)
            primal_dest = new_from_original(gutils, orig.operands[1])
            primal_destdata = new_from_original(gutils, orig.operands[2])
            primal_src = new_from_original(gutils, orig.operands[3])
            primal_srcdata = new_from_original(gutils, orig.operands[4])
            n = new_from_original(gutils, orig.operands[5])
            data_ty = orig.operands[2].value_type
            sizeT = n.value_type::LLVM.IntegerType
            save_fn, save_ft = emit_gm_copyto_save_tags_helper!(mod, dest_ty, layout, data_ty, sizeT)
            tags_mem = call!(
                B, save_ft, save_fn,
                LLVM.Value[primal_dest, primal_destdata, primal_src, primal_srcdata, n],
            )
            debug_from_orig!(gutils, tags_mem, orig)
            unsafe_store!(tapeR, tags_mem.ref)
        end

        if !isempty(layout.unions) || gm_has_inline_ptrs(layout)
            a = gm_resolve_copyto_args(B, orig, gutils, layout, false)
            sizeT = a.n.value_type::LLVM.IntegerType
            helper_fn, helper_ft = emit_gm_copyto_augfwd_inline_helper!(
                mod, dest_ty, layout, a.src_const, a.rt_act, a.data_ty, sizeT,
            )
            gm_call_helper_lanes!(B, gutils, orig, helper_ft, helper_fn, a)
        end

        return false
    end
end

@register_rev function genericmemory_copyto_rev(B, orig, gutils, tape)
    @static if VERSION < v"1.11-"
        return nothing
    else
        enzyme_ctx = enzyme_context()
        if is_constant_inst(gutils, orig) || is_constant_value(gutils, orig.operands[1])
            return nothing
        end

        legal, dest_ty = gm_deduce_memory_type(orig, enzyme_ctx)
        legal || return nothing

        layout = collect_genericmemory_elem_layout(dest_ty)
        if layout.is_boxed || !gm_has_rev_floats(layout)
            return nothing
        end

        has_tape = !isempty(layout.unions)
        a = gm_resolve_copyto_args(B, orig, gutils, layout, true)
        sizeT = a.n.value_type::LLVM.IntegerType
        mod = orig.parent.parent.parent
        helper_fn, helper_ft = emit_gm_copyto_rev_inline_helper!(
            mod, dest_ty, layout, a.src_const, a.rt_act, has_tape, a.data_ty, sizeT,
        )
        extra = has_tape ? LLVM.Value[tape] : LLVM.Value[]
        gm_call_helper_lanes!(B, gutils, orig, helper_ft, helper_fn, a, extra; include_primal_srcdata = false)
        return nothing
    end
end

@register_fwd function jl_array_sizehint_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig.operands[1])
        return true
    end
    width = get_width(gutils)

    shadowin = invert_pointer(gutils, orig.operands[1], B)
    if width == 1
        args = LLVM.Value[
            shadowin
            new_from_original(gutils, orig.operands[2])
        ]
        call_samefunc_with_inverted_bundles!(
            B,
            gutils,
            orig,
            args,
            [API.VT_Shadow, API.VT_Primal],
            false,
        ) #=lookup=#
    else
        shadowres =
            UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            args = LLVM.Value[
                extract_value!(B, shadowin, idx - 1)
                new_from_original(gutils, orig.operands[2])
            ]
            call_samefunc_with_inverted_bundles!(
                B,
                gutils,
                orig,
                args,
                [API.VT_Shadow, API.VT_Primal],
                false,
            ) #=lookup=#
        end
    end
    return false
end

@register_aug function jl_array_sizehint_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    jl_array_sizehint_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function jl_array_sizehint_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function jl_unhandled_fwd(B, orig, gutils, normalR, shadowR)
    newo = new_from_original(gutils, orig)
    err = emit_error(B, orig, "Enzyme: unhandled forward for " * string(orig.called_operand))
    move!(newo, LLVM.before(err))
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing

    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        if width == 1
            shadowres = normal
        else
            position!(B, LLVM.after(normal))
            shadowres = UndefValue(
                LLVM.LLVMType(API.EnzymeGetShadowType(width, normal.value_type)),
            )
            for idx in 1:width
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end
@register_aug function jl_unhandled_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    jl_unhandled_fwd(B, orig, gutils, normalR, shadowR)
end
@register_rev function jl_unhandled_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function get_binding_or_error_fwd(B, orig, gutils, normalR, shadowR)
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return true
    end

    newo = new_from_original(gutils, orig)
    cmp = icmp!(B, LLVM.IntPredicate.NE, newo, LLVM.null(newo.value_type))

    err = emit_error(
        B,
        orig,
        "Enzyme: unhandled forward for jl_get_binding_or_error",
        EnzymeRuntimeException,
        cmp
    )

    API.moveBefore(newo, cmp, B)

    if unsafe_load(shadowR) != C_NULL
        valTys = API.CValueType[]
        args = LLVM.Value[]
        for i in 1:(length(orig.operands) - 1)
            push!(valTys, API.VT_Primal)
            push!(args, new_from_original(gutils, orig.operands[i]))
        end
        normal = call_samefunc_with_inverted_bundles!(B, gutils, orig, args, valTys, false) #=lookup=#
        width = get_width(gutils)
        if width == 1
            shadowres = normal
        else
            shadowres = UndefValue(
                LLVM.LLVMType(API.EnzymeGetShadowType(width, normal.value_type)),
            )
            for idx in 1:width
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function get_binding_or_error_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    return get_binding_or_error_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function get_binding_or_error_rev(B, orig, gutils, tape)
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if is_constant_value(gutils, orig) || needsShadowP[] == 0
        return nothing
    end

    emit_error(B, orig, "Enzyme: unhandled reverse for jl_get_binding_or_error")
    return nothing
end

@register_fwd function finalizer_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(
        B,
        orig,
        "Enzyme: unhandled forward for jl_gc_add_finalizer_th or jl_gc_add_ptr_finalizer",
    )
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function finalizer_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(
        B,
        orig,
        "Enzyme: unhandled augmented forward for jl_gc_add_finalizer_th",
    )
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    # Delete the primal code
    if normal !== nothing
        unsafe_store!(normalR, UndefValue(orig.value_type).ref)
    else
        ni = new_from_original(gutils, orig)
        API.EnzymeGradientUtilsErase(gutils, ni)
    end
    return false
end

@register_rev function finalizer_rev(B, orig, gutils, tape)
    # emit_error(B, orig, "Enzyme: unhandled reverse for jl_gc_add_finalizer_th")
    return nothing
end


@register_fwd function deferred_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(
        B,
        orig,
        "There is a known issue in GPUCompiler.jl which is preventing higher-order AD of this code.\nPlease see https://github.com/JuliaGPU/GPUCompiler.jl/issues/629 for more information and to alert the GPUCompiler authors of your use case and need.",
    )
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function deferred_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    err = emit_error(
        B,
        orig,
        "There is a known issue in GPUCompiler.jl which is preventing higher-order AD of this code.\nPlease see https://github.com/JuliaGPU/GPUCompiler.jl/issues/629 for more information and to alert the GPUCompiler authors of your use case and need.",
    )
    newo = new_from_original(gutils, orig)
    API.moveBefore(newo, err, B)
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    # Delete the primal code
    if normal !== nothing
        unsafe_store!(normalR, UndefValue(orig.value_type).ref)
    else
        ni = new_from_original(gutils, orig)
        API.EnzymeGradientUtilsErase(gutils, ni)
    end
    return false
end

@register_rev function deferred_rev(B, orig, gutils, tape)
    return nothing
end


function register_handler!(variants, augfwd_handler, rev_handler, fwd_handler = nothing, diffuse_handler = nothing)
    for variant in variants
        if augfwd_handler !== nothing && rev_handler !== nothing
            API.EnzymeRegisterCallHandler(variant, augfwd_handler, rev_handler)
        end
        if fwd_handler !== nothing
            API.EnzymeRegisterFwdCallHandler(variant, fwd_handler)
        end
        if diffuse_handler !== nothing
            API.EnzymeRegisterDiffUseCallHandler(variant, diffuse_handler)
        end
    end
    return
end

macro augfunc(f)
    cname = Symbol(string(f) * "_cfunc")
    return :(
        @cfunction(
            RuleTrampolines.$cname,
            UInt8,
            (
                LLVM.API.LLVMBuilderRef,
                LLVM.API.LLVMValueRef,
                API.EnzymeGradientUtilsRef,
                Ptr{LLVM.API.LLVMValueRef},
                Ptr{LLVM.API.LLVMValueRef},
                Ptr{LLVM.API.LLVMValueRef},
            )
        )
    )
end

macro revfunc(f)
    cname = Symbol(string(f) * "_cfunc")
    return :(
        @cfunction(
            RuleTrampolines.$cname,
            Cvoid,
            (
                LLVM.API.LLVMBuilderRef,
                LLVM.API.LLVMValueRef,
                API.EnzymeGradientUtilsRef,
                LLVM.API.LLVMValueRef,
            )
        )
    )
end

macro fwdfunc(f)
    cname = Symbol(string(f) * "_cfunc")
    return :(
        @cfunction(
            RuleTrampolines.$cname,
            UInt8,
            (
                LLVM.API.LLVMBuilderRef,
                LLVM.API.LLVMValueRef,
                API.EnzymeGradientUtilsRef,
                Ptr{LLVM.API.LLVMValueRef},
                Ptr{LLVM.API.LLVMValueRef},
            )
        )
    )
end

macro diffusefunc(f)
    cname = Symbol(string(f) * "_cfunc")
    return :(
        @cfunction(
            RuleTrampolines.$cname,
            UInt8,
            (
                LLVM.API.LLVMValueRef,
                API.EnzymeGradientUtilsRef,
                LLVM.API.LLVMValueRef,
                UInt8,
                API.CDerivativeMode,
                Ptr{UInt8},
            )
        )
    )
end

@noinline function register_llvm_rules()
    API.EnzymeRegisterDiffUseCallHandler(
        "enzyme_custom",
        @diffusefunc(enzyme_custom_diffuse)
    )
    register_handler!(
        ("julia.call",),
        @augfunc(jlcall_augfwd),
        @revfunc(jlcall_rev),
        @fwdfunc(jlcall_fwd),
        @diffusefunc(jlcall_diffuse),
    )
    register_handler!(
        ("julia.call2",),
        @augfunc(jlcall2_augfwd),
        @revfunc(jlcall2_rev),
        @fwdfunc(jlcall2_fwd),
    )
    register_handler!(
        ("jl_apply_generic", "ijl_apply_generic"),
        @augfunc(generic_augfwd),
        @revfunc(generic_rev),
        @fwdfunc(generic_fwd),
    )
    register_handler!(
        ("jl_invoke", "ijl_invoke", "jl_f_invoke"),
        @augfunc(invoke_augfwd),
        @revfunc(invoke_rev),
        @fwdfunc(invoke_fwd),
    )
    register_handler!(
        ("jl_f__apply_latest", "jl_f__call_latest", "jl_f_invokelatest"),
        @augfunc(apply_latest_augfwd),
        @revfunc(apply_latest_rev),
        @fwdfunc(apply_latest_fwd),
    )
    register_handler!(
        ("jl_f_invoke_in_world", "jl_f__call_in_world"),
        @augfunc(invoke_in_world_augfwd),
        @revfunc(invoke_in_world_rev),
        @fwdfunc(invoke_in_world_fwd),
    )
    register_handler!(
        ("jl_threadsfor",),
        @augfunc(threadsfor_augfwd),
        @revfunc(threadsfor_rev),
        @fwdfunc(threadsfor_fwd),
    )
    register_handler!(
        ("jl_new_task", "ijl_new_task"),
        @augfunc(newtask_augfwd),
        @revfunc(newtask_rev),
        @fwdfunc(newtask_fwd),
    )
    register_handler!(
        ("jl_set_task_threadpoolid", "ijl_set_task_threadpoolid"),
        @augfunc(set_task_tid_augfwd),
        @revfunc(set_task_tid_rev),
        @fwdfunc(set_task_tid_fwd),
    )
    register_handler!(
        ("jl_enq_work",),
        @augfunc(enq_work_augfwd),
        @revfunc(enq_work_rev),
        @fwdfunc(enq_work_fwd)
    )
    register_handler!(
        ("enzyme_custom",),
        @augfunc(enzyme_custom_augfwd),
        @revfunc(enzyme_custom_rev),
        @fwdfunc(enzyme_custom_fwd)
    )
    register_handler!(
        ("jl_wait",),
        @augfunc(wait_augfwd),
        @revfunc(wait_rev),
        @fwdfunc(wait_fwd),
    )
    register_handler!(
        ("jl_", "jl_breakpoint"),
        @augfunc(noop_augfwd),
        @revfunc(duplicate_rev),
        @fwdfunc(noop_fwd),
    )
    register_handler!(
        ("jl_array_copy", "ijl_array_copy"),
        @augfunc(arraycopy_augfwd),
        @revfunc(arraycopy_rev),
        @fwdfunc(arraycopy_fwd),
    )
    register_handler!(
        ("jl_genericmemory_copy_slice", "ijl_genericmemory_copy_slice"),
        @augfunc(genericmemory_copy_slice_augfwd),
        @revfunc(genericmemory_copy_slice_rev),
        @fwdfunc(genericmemory_copy_slice_fwd),
    )
    register_handler!(
        ("jl_genericmemory_copyto", "ijl_genericmemory_copyto"),
        @augfunc(genericmemory_copyto_augfwd),
        @revfunc(genericmemory_copyto_rev),
        @fwdfunc(genericmemory_copyto_fwd),
    )
    register_handler!(
        ("jl_genericmemory_slice", "ijl_genericmemory_slice"),
        @augfunc(genericmemory_slice_augfwd),
        @revfunc(genericmemory_slice_rev),
        @fwdfunc(genericmemory_slice_fwd),
    )
    register_handler!(
        ("jl_reshape_array", "ijl_reshape_array"),
        @augfunc(arrayreshape_augfwd),
        @revfunc(arrayreshape_rev),
        @fwdfunc(arrayreshape_fwd),
    )
    register_handler!(
        ("jl_f_setfield", "ijl_f_setfield"),
        @augfunc(setfield_augfwd),
        @revfunc(setfield_rev),
        @fwdfunc(setfield_fwd),
    )
    register_handler!(
        ("jl_box_float32", "ijl_box_float32", "jl_box_float64", "ijl_box_float64"),
        @augfunc(boxfloat_augfwd),
        @revfunc(boxfloat_rev),
        @fwdfunc(boxfloat_fwd),
    )
    register_handler!(
        ("jl_f_tuple", "ijl_f_tuple"),
        @augfunc(f_tuple_augfwd),
        @revfunc(f_tuple_rev),
        @fwdfunc(f_tuple_fwd),
    )
    register_handler!(
        ("jl_eqtable_get", "ijl_eqtable_get"),
        @augfunc(eqtableget_augfwd),
        @revfunc(eqtableget_rev),
        @fwdfunc(eqtableget_fwd),
    )
    register_handler!(
        ("jl_eqtable_put", "ijl_eqtable_put"),
        @augfunc(eqtableput_augfwd),
        @revfunc(eqtableput_rev),
        @fwdfunc(eqtableput_fwd),
    )
    register_handler!(
        ("jl_idtable_rehash", "ijl_idtable_rehash"),
        @augfunc(idtablerehash_augfwd),
        @revfunc(idtablerehash_rev),
        @fwdfunc(idtablerehash_fwd),
    )
    register_handler!(
        ("jl_f__apply_iterate", "ijl_f__apply_iterate"),
        @augfunc(apply_iterate_augfwd),
        @revfunc(apply_iterate_rev),
        @fwdfunc(apply_iterate_fwd),
    )
    register_handler!(
        ("jl_f__svec_ref", "ijl_f__svec_ref"),
        @augfunc(f_svec_ref_augfwd),
        @revfunc(f_svec_ref_rev),
        @fwdfunc(f_svec_ref_fwd),
    )
    register_handler!(
        ("jl_new_structv", "ijl_new_structv"),
        @augfunc(new_structv_augfwd),
        @revfunc(new_structv_rev),
        @fwdfunc(new_structv_fwd),
    )
    register_handler!(
        ("jl_new_structt", "ijl_new_structt"),
        @augfunc(new_structt_augfwd),
        @revfunc(new_structt_rev),
        @fwdfunc(new_structt_fwd),
    )
    register_handler!(
        (
            "jl_get_binding_or_error", "ijl_get_binding_or_error",
            "jl_get_binding_value_seqcst", "ijl_get_binding_value_seqcst",
            "jl_eval_globalref", "ijl_eval_globalref",
        ),
        @augfunc(get_binding_or_error_augfwd),
        @revfunc(get_binding_or_error_rev),
        @fwdfunc(get_binding_or_error_fwd),
    )
    register_handler!(
        (
            "jl_gc_add_finalizer_th",
            "ijl_gc_add_finalizer_th",
            "jl_gc_add_ptr_finalizer",
            "ijl_gc_add_ptr_finalizer",
        ),
        @augfunc(finalizer_augfwd),
        @revfunc(finalizer_rev),
        @fwdfunc(finalizer_fwd),
    )
    register_handler!(
        ("deferred_codegen",),
        @augfunc(deferred_augfwd),
        @revfunc(deferred_rev),
        @fwdfunc(deferred_fwd),
    )
    register_handler!(
        ("jl_array_grow_end", "ijl_array_grow_end"),
        @augfunc(jl_array_grow_end_augfwd),
        @revfunc(jl_array_grow_end_rev),
        @fwdfunc(jl_array_grow_end_fwd),
    )
    register_handler!(
        ("jl_array_del_end", "ijl_array_del_end"),
        @augfunc(jl_array_del_end_augfwd),
        @revfunc(jl_array_del_end_rev),
        @fwdfunc(jl_array_del_end_fwd),
    )
    register_handler!(
        ("jl_f_getfield", "ijl_f_getfield"),
        @augfunc(jl_getfield_augfwd),
        @revfunc(jl_getfield_rev),
        @fwdfunc(jl_getfield_fwd),
        @diffusefunc(jl_getfield_diffuse),
    )
    register_handler!(
        ("ijl_get_nth_field_checked", "jl_get_nth_field_checked"),
        @augfunc(jl_nthfield_augfwd),
        @revfunc(jl_nthfield_rev),
        @fwdfunc(jl_nthfield_fwd),
        @diffusefunc(jl_nthfield_diffuse),
    )
    register_handler!(
        ("jl_array_sizehint", "ijl_array_sizehint"),
        @augfunc(jl_array_sizehint_augfwd),
        @revfunc(jl_array_sizehint_rev),
        @fwdfunc(jl_array_sizehint_fwd),
    )
    register_handler!(
        ("jl_array_ptr_copy", "ijl_array_ptr_copy"),
        @augfunc(jl_array_ptr_copy_augfwd),
        @revfunc(jl_array_ptr_copy_rev),
        @fwdfunc(jl_array_ptr_copy_fwd),
    )
    register_handler!(
        ("jl_ptr_to_array_1d", "ijl_ptr_to_array_1d", "jl_ptr_to_array", "ijl_ptr_to_array"),
        @augfunc(jl_ptr_to_array_augfwd),
        @revfunc(jl_ptr_to_array_rev),
        @fwdfunc(jl_ptr_to_array_fwd),
    )
    return register_handler!(
        (),
        @augfunc(jl_unhandled_augfwd),
        @revfunc(jl_unhandled_rev),
        @fwdfunc(jl_unhandled_fwd),
    )
end

precompile(register_llvm_rules, ())
