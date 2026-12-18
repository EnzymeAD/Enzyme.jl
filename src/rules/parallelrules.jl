function runtime_newtask_fwd(
        fn::FT1,
        dfn::FT2,
        post::Any,
        ssize::Int,
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        ::Val{width},
    ) where {FT1, FT2, width, RuntimeActivity, StrongZero}
    FT = Core.Typeof(fn)
    const_fn = dfn === nothing || guaranteed_const(FT)
    FA = if const_fn
        Const{FT}
    elseif width == 1
        Duplicated{FT}
    else
        BatchDuplicated{FT, Int(width)}
    end
    forward = thunk(
        Val(0),
        FA,
        Const,
        Tuple{},
        Val(API.DEM_ForwardMode),
        Val(Int(width)),
        Val((false,)),
        Val(true),
        Val(false),
        FFIABI,
        Val(false),
        runtimeActivity,
        strongZero
    ) #=erriffuncwritten=#
    ft = if const_fn
        Const(fn)
    elseif width == 1
        Duplicated(fn, dfn)
    else
        BatchDuplicated(fn, dfn)
    end
    function fclosure()
        res = forward(ft)
        return res[1]
    end

    return ccall(:jl_new_task, Ref{Task}, (Any, Any, Int), fclosure, post, ssize)
end

struct Return2
    ret1::Any
    ret2::Any
end

function runtime_newtask_augfwd(
        fn::FT1,
        dfn::FT2,
        post::Any,
        ssize::Int,
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        ::Val{width},
        ::Val{ModifiedBetween},
    ) where {FT1, FT2, width, ModifiedBetween, RuntimeActivity, StrongZero}
    # TODO make this AD subcall type stable
    FT = Core.Typeof(fn)
    const_fn = dfn === nothing || guaranteed_const(FT)
    is_mixed = if const_fn
        false
    elseif width == 1
        dfn isa Base.RefValue && !(fn isa Base.RefValue)
    else
        dfn isa Tuple && !isempty(dfn) && first(dfn) isa Base.RefValue && !(fn isa Base.RefValue)
    end
    FA = if const_fn
        Const{FT}
    elseif width == 1
        is_mixed ? MixedDuplicated{FT} : Duplicated{FT}
    else
        is_mixed ? BatchMixedDuplicated{FT, Int(width)} : BatchDuplicated{FT, Int(width)}
    end
    forward, adjoint = thunk(
        Val(0),
        FA,
        Const,
        Tuple{},
        Val(API.DEM_ReverseModePrimal),
        Val(Int(width)),
        Val(ModifiedBetween),
        Val(true),
        Val(false),
        FFIABI,
        Val(false),
        runtimeActivity,
        strongZero
    ) #=erriffuncwritten=#
    ft = if const_fn
        Const(fn)
    elseif width == 1
        is_mixed ? MixedDuplicated(fn, dfn) : Duplicated(fn, dfn)
    else
        is_mixed ? BatchMixedDuplicated(fn, dfn) : BatchDuplicated(fn, dfn)
    end
    taperef = Ref{Any}()

    function fclosure()
        res = forward(ft)
        taperef[] = res[1]
        return res[2]
    end

    ftask = ccall(:jl_new_task, Ref{Task}, (Any, Any, Int), fclosure, post, ssize)

    function rclosure()
        adjoint(ft, taperef[])
        return 0
    end

    rtask = ccall(:jl_new_task, Ref{Task}, (Any, Any, Int), rclosure, post, ssize)

    return Return2(ftask, rtask)
end


function referenceCaller(fn::Ref{Clos}, args...) where {Clos}
    fval = fn[]
    fval = fval::Clos
    return fval(args...)
end

function runtime_pfor_fwd(
        thunk::ThunkTy,
        ft::FT,
        threading_args...,
    )::Cvoid where {ThunkTy, FT}
    function fwd(tid_args...)
        return if length(tid_args) == 0
            thunk(ft)
        else
            thunk(ft, Const(tid_args[1]))
        end
    end
    Base.Threads.threading_run(fwd, threading_args...)
    return
end

function runtime_pfor_augfwd(
        thunk::ThunkTy,
        ft::FT,
        ::Val{AnyJL},
        ::Val{byRef},
        threading_args...,
    ) where {ThunkTy, FT, AnyJL, byRef}
    TapeType = EnzymeRules.tape_type(ThunkTy)

    n = Base.Threads.threadpoolsize()
    tapes = if AnyJL
        Vector{TapeType}(undef, n)
    else
        Base.unsafe_convert(
            Ptr{TapeType},
            Libc.malloc(sizeof(TapeType) * n),
        )
    end

    function fwd(tid_args...)
        tid = tid_args[1]
        if byRef
            tres = thunk(Const(referenceCaller), ft, Const(tid))
        else
            tres = thunk(ft, Const(tid))
        end

        return if !AnyJL
            unsafe_store!(tapes, tres[1], tid)
        else
            @inbounds tapes[tid] = tres[1]
        end
    end
    Base.Threads.threading_run(fwd, threading_args...)
    return tapes
end

struct ReversePFor{ThunkTy, FT, AnyJL, byRef, TT}
    thunk::ThunkTy
    ft::FT
    tapes::TT
end

function (st::ReversePFor{ThunkTy, FT, AnyJL, byRef, TT})(tid) where {ThunkTy, FT, AnyJL, byRef, TT}
    tres = if !AnyJL
        unsafe_load(st.tapes, tid)
    else
        @inbounds st.tapes[tid]
    end

    if byRef
        st.thunk(Const(referenceCaller), st.ft, Const(tid), tres)
    else
        st.thunk(st.ft, Const(tid), tres)
    end

    return nothing
end

function runtime_pfor_rev(
        thunk::ThunkTy,
        ft::FT,
        ::Val{AnyJL},
        ::Val{byRef},
        tapes,
        threading_args...,
    ) where {ThunkTy, FT, AnyJL, byRef}
    Base.Threads.threading_run(ReversePFor{ThunkTy, FT, AnyJL, byRef, typeof(tapes)}(thunk, ft, tapes), threading_args...)
    if !AnyJL
        Libc.free(tapes)
    end
    return nothing
end

@inline function threadsfor_common(orig, gutils, B, mode, enzyme_ctx, tape = nothing)

    mod = orig.parent.parent.parent

    llvmfn = orig.called_operand
    mi = nothing
    fwdmodenm = nothing
    augfwdnm = nothing
    adjointnm = nothing
    TapeType = nothing
    attributes = llvmfn.function_attributes
    for fattr in collect(attributes)
        if isa(fattr, LLVM.StringAttribute)
            if fattr.kind == "enzymejl_mi"
                ptr = reinterpret(Ptr{Cvoid}, parse(UInt, fattr.value))
                mi = Base.unsafe_pointer_to_objref(ptr)
            end
            if fattr.kind == "enzymejl_tapetype"
                ptr = reinterpret(Ptr{Cvoid}, parse(UInt, fattr.value))
                TapeType = Base.unsafe_pointer_to_objref(ptr)
            end
            if fattr.kind == "enzymejl_forward"
                fwdmodenm = fattr.value
            end
            if fattr.kind == "enzymejl_augforward"
                augfwdnm = fattr.value
            end
            if fattr.kind == "enzymejl_adjoint"
                adjointnm = fattr.value
            end
        end
    end

    funcT = mi.specTypes.parameters[2]

    # Since JuliaLang/julia#63184, `threading_run` does not specialize on the loop
    # body, so the body is passed boxed and its type is only known at the call site.
    # One `threading_run` is then shared by every loop, so the derivatives compiled
    # for this loop are recorded on the call rather than on the function.
    boxed = funcT === Any
    if boxed
        legal, funcT, _ = abs_typeof(orig.operands[1], enzyme_ctx)
        if !legal || !Base.isconcretetype(funcT)
            return nothing
        end
        fwdmodenm = nothing
        augfwdnm = nothing
        adjointnm = nothing
        TapeType = nothing
        attributes = orig.function_attributes
        for fattr in collect(attributes)
            if isa(fattr, LLVM.StringAttribute)
                if fattr.kind == "enzymejl_tapetype"
                    ptr = reinterpret(Ptr{Cvoid}, parse(UInt, fattr.value))
                    TapeType = Base.unsafe_pointer_to_objref(ptr)
                end
                if fattr.kind == "enzymejl_forward"
                    fwdmodenm = fattr.value
                end
                if fattr.kind == "enzymejl_augforward"
                    augfwdnm = fattr.value
                end
                if fattr.kind == "enzymejl_adjoint"
                    adjointnm = fattr.value
                end
            end
        end
    end


    # TODO actually do modifiedBetween
    e_tt = Tuple{Const{Int}}
    modifiedBetween = (mode != API.DEM_ForwardMode, false)

    world = enzyme_world()

    pfuncT = funcT

    mi2 = my_methodinstance(mode == API.DEM_ForwardMode ? Forward : Reverse, funcT, Tuple{map(eltype, e_tt.parameters)...}, world)
    @assert mi2 !== nothing

    refed = false

    # TODO: Clean this up and add to `nested_codegen!` asa feature
    width = Int(get_width(gutils))

    dupClosure = !guaranteed_const_nongen(funcT, world)
    if dupClosure
        if is_constant_value(gutils, orig.operands[1])
            dupClosure = false
            if !boxed && inline_roots_type(funcT) != 0
                if !is_constant_value(gutils, orig.operands[2])
                    dupClosure = true
                end
            end
        end
    end

    pdupClosure = dupClosure

    subfunc = nothing

    dFT = (dupClosure ? (width == 1 ? Duplicated : (BatchDuplicated{T, Int(width)} where {T})) : Const){funcT}

    if mode == API.DEM_ForwardMode
        if fwdmodenm === nothing
            etarget = Compiler.EnzymeTarget()
            eparams = Compiler.EnzymeCompilerParams(
                Tuple{dFT, e_tt.parameters...},
                API.DEM_ForwardMode,
                width,
                Const{Nothing},
                true,
                true,
                modifiedBetween,
                false,
                false,
                UnknownTapeType,
                FFIABI,
                false,
                get_runtime_activity(gutils),
                get_strong_zero(gutils),
            ) #=ErrIfFuncWritten=#
            ejob = Compiler.CompilerJob(
                mi2,
                CompilerConfig(etarget, eparams; kernel = false),
                world,
            )

            cmod, edges, fwdmodenm, _, _, _, value_table = _thunk(ejob, false) #=postopt=#

            merge_julia_value_table!(enzyme_ctx, cmod, value_table)
            LLVM.link!(mod, cmod)

            push!(attributes, StringAttribute("enzymejl_forward", fwdmodenm))
            push!(
                mod.functions[fwdmodenm].function_attributes,
                EnumAttribute(:alwaysinline),
            )
            permit_inlining!(mod.functions[fwdmodenm])
        end
        thunkTy = ForwardModeThunk{
            Ptr{Cvoid},
            dFT,
            Const{Nothing},
            e_tt,
            width,
            false,
        }  #=returnPrimal=#
        subfunc = mod.functions[fwdmodenm]

    elseif mode == API.DEM_ReverseModePrimal || mode == API.DEM_ReverseModeGradient
        if dupClosure
            if !guaranteed_nonactive(funcT, world)
                refed = true
                e_tt = Tuple{width == 1 ? Duplicated{Base.RefValue{funcT}} : BatchDuplicated{Base.RefValue{funcT}, Int(width)}, e_tt.parameters...}
                funcT = Core.Typeof(referenceCaller)
                dupClosure = false
                modifiedBetween = (false, modifiedBetween...)
                mi2 = my_methodinstance(mode == API.DEM_ForwardMode ? Forward : Reverse, funcT, Tuple{map(eltype, e_tt.parameters)...}, world)
                @assert mi2 !== nothing
                dFT = (dupClosure ? (width == 1 ? Duplicated : (BatchDuplicated{T, Int(width)} where {T})) : Const){funcT}
            end
        end

        if augfwdnm === nothing || adjointnm === nothing
            etarget = Compiler.EnzymeTarget()
            # TODO modifiedBetween
            eparams = Compiler.EnzymeCompilerParams(
                Tuple{dFT, e_tt.parameters...},
                API.DEM_ReverseModePrimal,
                width,
                Const{Nothing},
                true,
                true,
                modifiedBetween,
                false,
                false,
                UnknownTapeType,
                FFIABI,
                false,
                get_runtime_activity(gutils),
                get_strong_zero(gutils),
            ) #=ErrIfFuncWritten=#
            ejob = Compiler.CompilerJob(
                mi2,
                CompilerConfig(etarget, eparams; kernel = false),
                world,
            )

            cmod, edges, adjointnm, augfwdnm, TapeType, _, value_table = _thunk(ejob, false) #=postopt=#

            merge_julia_value_table!(enzyme_ctx, cmod, value_table)
            LLVM.link!(mod, cmod)

            push!(attributes, StringAttribute("enzymejl_augforward", augfwdnm))
            push!(
                mod.functions[augfwdnm].function_attributes,
                EnumAttribute(:alwaysinline),
            )
            permit_inlining!(mod.functions[augfwdnm])

            push!(attributes, StringAttribute("enzymejl_adjoint", adjointnm))
            push!(
                mod.functions[adjointnm].function_attributes,
                EnumAttribute(:alwaysinline),
            )
            permit_inlining!(mod.functions[adjointnm])

            push!(
                attributes,
                StringAttribute(
                    "enzymejl_tapetype",
                    string(convert(UInt, unsafe_to_pointer(TapeType))),
                ),
            )

        end

        if mode == API.DEM_ReverseModePrimal
            thunkTy = AugmentedForwardThunk{
                Ptr{Cvoid},
                dFT,
                Const{Nothing},
                e_tt,
                width,
                true,
                TapeType,
            } #=returnPrimal=#
            subfunc = mod.functions[augfwdnm]
        else
            thunkTy = AdjointThunk{
                Ptr{Cvoid},
                dFT,
                Const{Nothing},
                e_tt,
                width,
                TapeType,
            }
            subfunc = mod.functions[adjointnm]
        end
    else
        @assert "Unknown mode"
    end

    ppfuncT = pfuncT
    dpfuncT = width == 1 ? pfuncT : NTuple{Int(width), pfuncT}

    if refed
        dpfuncT = Base.RefValue{dpfuncT}
        pfuncT = Base.RefValue{pfuncT}
    end

    dfuncT = pfuncT
    if pdupClosure
        if width == 1
            dfuncT = Duplicated{dfuncT}
        else
            dfuncT = BatchDuplicated{dfuncT, Int(width)}
        end
    else
        dfuncT = Const{dfuncT}
    end

    vals = LLVM.Value[]

    alloctx = LLVM.IRBuilder()
    position!(alloctx, LLVM.at_end(LLVM.BasicBlock(API.EnzymeGradientUtilsAllocationBlock(gutils))))
    ll_th = convert(LLVMType, thunkTy)
    al = alloca!(alloctx, ll_th)
    al = addrspacecast!(B, al, LLVM.PointerType(ll_th, Tracked))
    al = addrspacecast!(B, al, LLVM.PointerType(ll_th, Derived))
    push!(vals, al)
    @assert inline_roots_type(thunkTy) == 0

    copies = Tuple{LLVM.Value, LLVM.Value, LLVM.LLVMType}[]
    if !isghostty(dfuncT)

        llty = convert(LLVMType, dfuncT)

        num_arg_roots = inline_roots_type(llty)

        alloctx = LLVM.IRBuilder()
        position!(alloctx, LLVM.at_end(LLVM.BasicBlock(API.EnzymeGradientUtilsAllocationBlock(gutils))))

        llty_foralloca = if VERSION >= v"1.12" && num_arg_roots != 0
            strip_tracked_pointers(llty)
        else
            llty
        end

        al = alloca!(alloctx, llty_foralloca)
        al2 = if num_arg_roots != 0
            create_rooted_array(alloctx, num_arg_roots)
        end

        if !isghostty(ppfuncT)
            v = new_from_original(gutils, orig.operands[1])
            pllty = convert(LLVMType, ppfuncT)

            pv = nothing

            fwdbuilder = if mode == API.DEM_ReverseModeGradient
                B2 = LLVM.IRBuilder()
                position!(B2, LLVM.before(new_from_original(gutils, orig)))
                B2
            else
                B
            end

            if v.value_type != pllty
                if boxed
                    v = addrspacecast!(fwdbuilder, v, LLVM.PointerType(pllty, Derived))
                end
                pv = v
                v = load!(fwdbuilder, pllty, v)
            end

            if !boxed && inline_roots_type(ppfuncT) != 0
                v2 = new_from_original(gutils, orig.operands[2])
                v = recombine_value!(fwdbuilder, v, v2)
            end

            if mode == API.DEM_ReverseModeGradient
                v = lookup_value(gutils, v, B)
            end

        else
            v = makeInstanceOf(B, ppfuncT)
        end

        if refed
            val0 = val = emit_allocobj!(B, pfuncT)
            val = bitcast!(B, val, LLVM.PointerType(pllty, val.value_type.addrspace))
            val = addrspacecast!(B, val, LLVM.PointerType(pllty, Derived))

            if !(pv isa Nothing)
                push!(copies, (pv, val, pllty))
            end

            store!(B, v, val)

            if any_jltypes(pllty)
                emit_writebarrier!(B, get_julia_inner_types(B, val0, v))
            end
        else
            val0 = v
        end

        ptr = inbounds_gep!(
            B,
            llty,
            al,
            [LLVM.ConstantInt(LLVM.IntType(64), 0), LLVM.ConstantInt(LLVM.IntType(32), 0)],
        )

        if al2 !== nothing
            extract_roots_from_value!(B, val0, al2)
            T_jlvalue = LLVM.StructType(LLVMType[])
            T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
            al3 = gep!(B, T_prjlvalue, al2, LLVM.Value[ConstantInt(CountTrackedPointers(val0.value_type).count)])
        end

        store!(B, val0, ptr)

        if pdupClosure

            if !isghostty(ppfuncT)
                dv = invert_pointer(gutils, orig.operands[1], B)

                fwdbuilder = if mode == API.DEM_ReverseModeGradient
                    B2 = LLVM.IRBuilder()
                    position!(B2, LLVM.before(new_from_original(gutils, orig)))
                    B2
                else
                    B
                end

                spllty = LLVM.LLVMType(API.EnzymeGetShadowType(width, pllty))
                pv = nothing

                dv2 = if !boxed && inline_roots_type(ppfuncT) != 0
                    invert_pointer(gutils, orig.operands[2], B)
                end

                # The closure's tracked pointers live in the roots array, so its bits
                # fields alone can make it inactive. Its shadow is then the primal
                # itself, so in forward mode start from zero rather than copying the
                # primal floats.
                const_bits = mode == API.DEM_ForwardMode && dv2 !== nothing &&
                    is_constant_value(gutils, orig.operands[1])

                if const_bits
                    if width == 1
                        dv = recombine_value!(fwdbuilder, LLVM.null(spllty), dv2)
                    else
                        shadowres = UndefValue(spllty)
                        for idx in 1:width
                            arg2 = extract_value!(fwdbuilder, dv2, idx - 1)
                            arg = recombine_value!(fwdbuilder, LLVM.null(pllty), arg2)
                            shadowres = insert_value!(fwdbuilder, shadowres, arg, idx - 1)
                        end
                        dv = shadowres
                    end
                elseif dv.value_type != spllty
                    pv = dv
                    if width == 1
                        if boxed
                            dv = addrspacecast!(fwdbuilder, dv, LLVM.PointerType(spllty, Derived))
                            pv = dv
                        end
                        dv = load!(fwdbuilder, spllty, dv)
                        if dv2 !== nothing
                            dv = recombine_value!(fwdbuilder, dv, dv2)
                        end
                    else
                        shadowres = UndefValue(spllty)
                        for idx in 1:width
                            arg = extract_value!(fwdbuilder, dv, idx - 1)
                            if boxed
                                arg = addrspacecast!(fwdbuilder, arg, LLVM.PointerType(pllty, Derived))
                            end
                            arg = load!(fwdbuilder, pllty, arg)
                            if dv2 !== nothing
                                arg2 = extract_value!(fwdbuilder, dv2, idx - 1)
                                arg = recombine_value!(fwdbuilder, arg, arg2)
                            end
                            shadowres = insert_value!(fwdbuilder, shadowres, arg, idx - 1)
                        end
                        dv = shadowres
                    end
                end

                if mode == API.DEM_ReverseModeGradient
                    dv = lookup_value(gutils, dv, B)
                end
            else
                @assert false
            end

            if refed
                dval0 = dval = emit_allocobj!(B, dpfuncT)
                dval =
                    bitcast!(B, dval, LLVM.PointerType(spllty, dval.value_type.addrspace))
                dval = addrspacecast!(B, dval, LLVM.PointerType(spllty, Derived))
                store!(B, dv, dval)
                if any_jltypes(spllty)
                    emit_writebarrier!(B, get_julia_inner_types(B, dval0, dv))
                end
                pvl = lookup_value(gutils, pv, B)
                if mode == API.DEM_ReverseModeGradient
                    if width == 1
                        copy_floats_into!(B, spllty, dval, pvl)
                    else
                        for idx in 1:width
                            arg = extract_value!(B, pvl, idx - 1)
                            g0 = inbounds_gep!(B, spllty, dval, LLVM.Value[LLVM.ConstantInt(Int64(0)), LLVM.ConstantInt(Int32(idx - 1))])
                            copy_floats_into!(B, pllty, g0, arg)
                        end
                    end
                end
                if pv !== nothing
                    push!(copies, (pv, dval, spllty))
                end
            else
                dval0 = dv
            end

            dptr = inbounds_gep!(
                B,
                llty,
                al,
                [
                    LLVM.ConstantInt(LLVM.IntType(64), 0),
                    LLVM.ConstantInt(LLVM.IntType(32), 1),
                ],
            )

            if al2 !== nothing
                extract_roots_from_value!(B, dval0, al3)
            end
            store!(B, dval0, dptr)
        end

        al = addrspacecast!(B, al, LLVM.PointerType(llty, Derived))

        push!(vals, al)

        if num_arg_roots != 0
            push!(vals, al2)

        end
    end

    if tape !== nothing
        push!(vals, tape)
    end

    lastarg = new_from_original(gutils, orig.arguments[end])
    if mode == API.DEM_ReverseModeGradient
        lastarg = lookup_value(gutils, lastarg, B)
    end
    push!(vals, lastarg)

    return refed, subfunc.name, dfuncT, vals, thunkTy, TapeType, copies
end

@noinline _typed_threading_run(fun::F) where {F} = Base.Threads.threading_run(fun)
@noinline _typed_threading_run(fun::F, static::Bool) where {F} =
    Base.Threads.threading_run(fun, static)

# When `threading_run` does not specialize on its closure argument (JuliaLang/julia#63184)
# and the closure's concrete type is only known at runtime (e.g. a type-unstable loop),
# dispatch dynamically through `runtime_generic_*` to `_typed_threading_run`, which
# specializes on `typeof(fun)` so the inner `threading_run` call has a known concrete type.
function threadsfor_dynamic_setup(
        orig,
        func,
        ReturnType,
        gutils,
        B::LLVM.IRBuilder,
        lookup::Bool,
        enzyme_ctx::EnzymeContext;
        tape = nothing,
    )
    width = get_width(gutils)
    mode = get_mode(gutils)
    fill_val = unsafe_to_llvm(B, nothing)

    nargs = length(orig.arguments)
    @assert nargs == 1 || nargs == 2 "Unexpected argument count $nargs for threading_run: $(string(orig))"
    has_static = nargs == 2

    fun_op = orig.arguments[1]
    fun_val = new_from_original(gutils, fun_op)
    if lookup
        fun_val = lookup_value(gutils, fun_val, B)
    end

    inverted = nothing
    if is_constant_value(gutils, fun_op)
        fun_act = unsafe_to_llvm(B, false)
    else
        inverted = invert_pointer(gutils, fun_op, B)
        if lookup
            inverted = lookup_value(gutils, inverted, B)
        end
        if get_runtime_activity(gutils)
            any_act = if width == 1
                icmp!(B, LLVM.IntPredicate.NE, fun_val, inverted)
            else
                acc = icmp!(B, LLVM.IntPredicate.NE, fun_val, extract_value!(B, inverted, 0))
                for w in 2:width
                    acc = or!(B, acc, icmp!(B, LLVM.IntPredicate.NE, fun_val, extract_value!(B, inverted, w - 1)))
                end
                acc
            end
            fun_act = select!(B, any_act, unsafe_to_llvm(B, true), unsafe_to_llvm(B, false))
        else
            fun_act = unsafe_to_llvm(B, true)
        end
    end

    ActivityList = LLVM.Value[unsafe_to_llvm(B, false), fun_act]
    if has_static
        push!(ActivityList, unsafe_to_llvm(B, false))
    end

    etup0 = emit_tuple!(B, ActivityList, enzyme_ctx)
    etup = emit_apply_type!(B, Base.Val, LLVM.Value[etup0], enzyme_ctx)
    if isa(etup, LLVM.Instruction)
        @assert length(collect(etup0.uses)) == 1
    end

    vals = LLVM.Value[
        unsafe_to_llvm(B, func),
        etup,
        unsafe_to_llvm(B, Val(get_runtime_activity(gutils))),
        unsafe_to_llvm(B, Val(get_strong_zero(gutils))),
        unsafe_to_llvm(B, Val(Int(width))),
    ]

    if mode != API.DEM_ForwardMode
        uncacheable = get_uncacheable(gutils, orig)
        mb = has_static ? (false, uncacheable[1] != 0, false) : (false, uncacheable[1] != 0)
        push!(vals, unsafe_to_llvm(B, Val(mb)))
        if func == runtime_generic_rev
            push!(vals, unsafe_to_llvm(B, Val(get_atomic_add(gutils))))
        end
    end

    if tape !== nothing
        push!(vals, tape)
    else
        push!(vals, unsafe_to_llvm(B, Val(ReturnType)))
    end

    # Callee: `_typed_threading_run` (constant)
    push!(vals, unsafe_to_llvm(B, _typed_threading_run))
    for _ in 1:width
        push!(vals, fill_val)
    end

    # Argument 1: loop body closure
    push!(vals, fun_val)
    for w in 1:width
        if inverted === nothing
            push!(vals, fill_val)
        elseif width == 1
            push!(vals, inverted)
        else
            push!(vals, extract_value!(B, inverted, w - 1))
        end
    end

    # Argument 2 (if present): `static::Bool`, boxed via singleton select
    if has_static
        static_val = new_from_original(gutils, orig.arguments[2])
        if lookup
            static_val = lookup_value(gutils, static_val, B)
        end
        is_true = icmp!(
            B,
            LLVM.IntPredicate.NE,
            static_val,
            LLVM.ConstantInt(static_val.value_type, 0),
        )
        boxed_static = select!(B, is_true, unsafe_to_llvm(B, true), unsafe_to_llvm(B, false))
        push!(vals, boxed_static)
        for _ in 1:width
            push!(vals, fill_val)
        end
    end

    cal = emit_apply_generic!(B, vals)
    debug_from_orig!(gutils, cal, orig)

    if func == runtime_generic_augfwd
        T_jlvalue = LLVM.StructType(LLVMType[])
        llty = convert(LLVMType, ReturnType)
        cal = LLVM.addrspacecast!(B, cal, LLVM.PointerType(T_jlvalue, Derived))
        cal = LLVM.pointercast!(B, cal, LLVM.PointerType(llty, Derived))
    end

    return cal
end

function erase_threadsfor_primal!(gutils, orig, normal, normalR, repl)
    if normal !== nothing
        unsafe_store!(normalR, C_NULL)
    else
        ni = new_from_original(gutils, orig)
        API.EnzymeReplaceOriginalToNew(gutils, orig, repl)
        API.EnzymeGradientUtilsErase(gutils, ni)
    end
    return nothing
end

@register_fwd function threadsfor_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    mod = orig.parent.parent.parent
    enzyme_ctx = enzyme_context()

    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    shadow =
        (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) : nothing

    common = threadsfor_common(orig, gutils, B, API.DEM_ForwardMode, enzyme_ctx)
    if common === nothing
        width = get_width(gutils)
        cal = threadsfor_dynamic_setup(
            orig,
            runtime_generic_fwd,
            AnyArray(1 + Int(width)),
            gutils,
            B,
            false,
            enzyme_ctx,
        )
        erase_threadsfor_primal!(gutils, orig, normal, normalR, cal)
        return false
    end

    _, sname, dfuncT, vals, thunkTy, _, _ = common

    tt = Tuple{thunkTy, dfuncT, Bool}
    mode = get_mode(gutils)
    entry = nested_codegen!(mode, mod, runtime_pfor_fwd, tt)
    push!(entry.function_attributes, EnumAttribute(:alwaysinline))

    pval = mod.functions[sname]
    if VERSION < v"1.12"
        pval = const_ptrtoint(pval, convert(LLVMType, Ptr{Cvoid}))
    end
    pval = LLVM.ConstantArray(pval.value_type, [pval])
    store!(B, pval, vals[1])

    cal = LLVM.call!(B, entry.function_type, entry, vals)
    debug_from_orig!(gutils, cal, orig)

    # Delete the primal code
    erase_threadsfor_primal!(gutils, orig, normal, normalR, cal)
    return false
end

@register_aug function threadsfor_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    mod = orig.parent.parent.parent
    enzyme_ctx = enzyme_context()

    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end

    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    shadow =
        (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) : nothing

    common = threadsfor_common(orig, gutils, B, API.DEM_ReverseModePrimal, enzyme_ctx)
    if common === nothing
        width = get_width(gutils)
        T_jlvalue = LLVM.StructType(LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
        sret = threadsfor_dynamic_setup(
            orig,
            runtime_generic_augfwd,
            AnyArray(2 + Int(width)),
            gutils,
            B,
            false,
            enzyme_ctx,
        )
        AT = LLVM.ArrayType(T_prjlvalue, 2 + Int(width))
        tape = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1 + width)]),
        )
        erase_threadsfor_primal!(gutils, orig, normal, normalR, tape)
        unsafe_store!(tapeR, tape.ref)
        return false
    end

    byRef, sname, dfuncT, vals, thunkTy, _, copies = common

    tt = Tuple{
        thunkTy,
        dfuncT,
        Val{any_jltypes(EnzymeRules.tape_type(thunkTy))},
        Val{byRef},
        Bool,
    }
    mode = get_mode(gutils)
    entry = nested_codegen!(mode, mod, runtime_pfor_augfwd, tt)
    push!(entry.function_attributes, EnumAttribute(:alwaysinline))

    pval = mod.functions[sname]
    if VERSION < v"1.12"
        pval = const_ptrtoint(pval, convert(LLVMType, Ptr{Cvoid}))
    end
    pval = LLVM.ConstantArray(pval.value_type, [pval])
    store!(B, pval, vals[1])

    tape = LLVM.call!(B, entry.function_type, entry, vals)
    debug_from_orig!(gutils, tape, orig)

    if !any_jltypes(EnzymeRules.tape_type(thunkTy))
        if tape.value_type != convert(LLVMType, Ptr{Cvoid})
            tape = LLVM.ConstantInt(0)
            GPUCompiler.@safe_warn "Illegal calling convention for threadsfor augfwd"
        end
    end

    # Delete the primal code
    erase_threadsfor_primal!(gutils, orig, normal, normalR, tape)

    unsafe_store!(tapeR, tape.ref)

    return false
end

@register_rev function threadsfor_rev(B, orig, gutils, tape)
    mod = orig.parent.parent.parent
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return
    end

    common = threadsfor_common(orig, gutils, B, API.DEM_ReverseModeGradient, enzyme_ctx, tape)
    if common === nothing
        @assert tape !== C_NULL
        threadsfor_dynamic_setup(
            orig,
            runtime_generic_rev,
            Nothing,
            gutils,
            B,
            true,
            enzyme_ctx;
            tape,
        )
        return nothing
    end

    byRef, sname, dfuncT, vals, thunkTy, TapeType, copies = common

    STT = if !any_jltypes(TapeType)
        Ptr{TapeType}
    else
        Vector{TapeType}
    end

    tt = Tuple{
        thunkTy,
        dfuncT,
        Val{any_jltypes(EnzymeRules.tape_type(thunkTy))},
        Val{byRef},
        STT,
        Bool,
    }
    mode = get_mode(gutils)
    entry = nested_codegen!(mode, mod, runtime_pfor_rev, tt)
    push!(entry.function_attributes, EnumAttribute(:alwaysinline))

    pval = mod.functions[sname]
    if VERSION < v"1.12"
        pval = const_ptrtoint(pval, convert(LLVMType, Ptr{Cvoid}))
    end
    pval = LLVM.ConstantArray(pval.value_type, [pval])
    store!(B, pval, vals[1])

    cal = LLVM.call!(B, entry.function_type, entry, vals)
    debug_from_orig!(gutils, cal, orig)

    for (pv, val, pllty) in copies
        ld = load!(B, pllty, val)
        pv = lookup_value(gutils, pv, B)
        store!(B, ld, pv)
    end
    return nothing
end

# Return the `fn`, `post` and `ssize` operands of a call that makes a task.
# If `offset === nothing`, the call is `ccall(:jl_new_task, ..., fn, post, ssize)`.
# Julia 1.14 and later use the builtin `Core._task(fn, ssize[, invoked])` through
# `julia.call`. Then `offset` is the index of the operand before the arguments.
# The builtin has no `post` argument. Thus `post` is `nothing`.
# The optional `invoked` operand refers to the original closure.
# The rules do not use it.
function newtask_operands(B, orig, gutils, offset)
    if offset === nothing
        fn = orig.operands[1]
        post = new_from_original(gutils, orig.operands[2])
        ssize = (sizeof(Int) == sizeof(Int64) ? emit_box_int64! : emit_box_int32!)(
            B,
            new_from_original(gutils, orig.operands[3]),
        )
    else
        fn = orig.operands[offset + 1]
        post = unsafe_to_llvm(B, nothing)
        ssize = new_from_original(gutils, orig.operands[offset + 2])
    end
    return fn, post, ssize
end

function newtask_fn_shadow(B, orig, gutils, fn, width)
    if is_constant_value(gutils, fn)
        return unsafe_to_llvm(B, nothing)
    end
    inv_fn = invert_pointer(gutils, fn, B)
    if width == 1
        return inv_fn
    end
    dfns = LLVM.Value[extract_value!(B, inv_fn, idx - 1) for idx in 1:width]
    dfn = emit_tuple!(B, dfns, enzyme_context())
    if isa(dfn, LLVM.Instruction)
        debug_from_orig!(gutils, dfn, orig)
    end
    return dfn
end

function store_task_shadow!(B, orig, gutils, shadowR, shadow, width)
    if shadowR != C_NULL && unsafe_load(shadowR) != C_NULL
        if width == 1
            unsafe_store!(shadowR, shadow.ref)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadowres = UndefValue(ST)
            for idx in 1:width
                shadowres = insert_value!(B, shadowres, shadow, idx - 1)
            end
            unsafe_store!(shadowR, shadowres.ref)
        end
    end
    return nothing
end

function common_newtask_fwd(offset, B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end

    width = get_width(gutils)
    mode = get_mode(gutils)

    fn, post, ssize = newtask_operands(B, orig, gutils, offset)
    vals = LLVM.Value[
        unsafe_to_llvm(B, runtime_newtask_fwd),
        new_from_original(gutils, fn),
        newtask_fn_shadow(B, orig, gutils, fn, width),
        post,
        ssize,
        unsafe_to_llvm(B, Val(get_runtime_activity(gutils))),
        unsafe_to_llvm(B, Val(get_strong_zero(gutils))),
        unsafe_to_llvm(B, Val(width)),
    ]

    ntask = emit_apply_generic!(B, vals)
    debug_from_orig!(gutils, ntask, orig)

    # TODO: GC, ret
    store_task_shadow!(B, orig, gutils, shadowR, ntask, width)

    if normalR != C_NULL
        unsafe_store!(normalR, ntask.ref)
    end

    return false
end

function common_newtask_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    # fn, dfn = augmentAndGradient(fn)
    # t = jl_new_task(fn)
    # # shadow t
    # dt = jl_new_task(dfn)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    GPUCompiler.@safe_warn "active variables passed by value to jl_new_task are not yet supported"
    width = get_width(gutils)
    mode = get_mode(gutils)

    uncacheable = get_uncacheable(gutils, orig)
    fn_idx = offset === nothing ? 1 : offset + 1
    ModifiedBetween = (uncacheable[fn_idx] != 0,)

    fn, post, ssize = newtask_operands(B, orig, gutils, offset)
    vals = LLVM.Value[
        unsafe_to_llvm(B, runtime_newtask_augfwd),
        new_from_original(gutils, fn),
        newtask_fn_shadow(B, orig, gutils, fn, width),
        post,
        ssize,
        unsafe_to_llvm(B, Val(get_runtime_activity(gutils))),
        unsafe_to_llvm(B, Val(get_strong_zero(gutils))),
        unsafe_to_llvm(B, Val(width)),
        unsafe_to_llvm(B, Val(ModifiedBetween)),
    ]

    ntask = emit_apply_generic!(B, vals)
    debug_from_orig!(gutils, ntask, orig)
    sret = ntask

    AT = LLVM.ArrayType(T_prjlvalue, 2)
    sret = LLVM.addrspacecast!(B, sret, LLVM.PointerType(T_jlvalue, Derived))
    sret = LLVM.pointercast!(B, sret, LLVM.PointerType(AT, Derived))

    if shadowR != C_NULL && unsafe_load(shadowR) != C_NULL
        shadow = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)]),
        )
        store_task_shadow!(B, orig, gutils, shadowR, shadow, width)
    end

    if normalR != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    end

    return false
end

@register_fwd function newtask_fwd(B, orig, gutils, normalR, shadowR)
    return common_newtask_fwd(nothing, B, orig, gutils, normalR, shadowR)
end

@register_aug function newtask_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    return common_newtask_augfwd(nothing, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function newtask_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function set_task_tid_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig.operands[1])
        return true
    end

    inv = invert_pointer(gutils, orig.operands[1], B)
    width = get_width(gutils)
    if width == 1
        nops = LLVM.Value[inv, new_from_original(gutils, orig.operands[2])]
        valTys = API.CValueType[API.VT_Shadow, API.VT_Primal]
        cal = call_samefunc_with_inverted_bundles!(B, gutils, orig, nops, valTys, false) #=lookup=#
        debug_from_orig!(gutils, cal, orig)
        cal.callconv = orig.callconv
    else
        for idx in 1:width
            nops = LLVM.Value[
                extract_value!(B, inv, idx - 1),
                new_from_original(gutils, orig.operands[2]),
            ]
            valTys = API.CValueType[API.VT_Shadow, API.VT_Primal]
            cal = call_samefunc_with_inverted_bundles!(B, gutils, orig, nops, valTys, false) #=lookup=#

            debug_from_orig!(gutils, cal, orig)
            cal.callconv = orig.callconv
        end
    end

    return false
end

@register_aug function set_task_tid_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    set_task_tid_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function set_task_tid_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function enq_work_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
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

@register_aug function enq_work_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enq_work_fwd(B, orig, gutils, normalR, shadowR)
end

function find_match(mod, name)
    for f in mod.functions
        at = get(f.function_attributes, "enzyme_math", nothing)
        if at !== nothing && at.value == name
            return f
        end
    end
    return nothing
end

@register_rev function enq_work_rev(B, orig, gutils, tape)
    # jl_wait(shadow(t))
    origops = orig.operands
    if (is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)) ||
            is_constant_value(gutils, origops[1])
        return nothing
    end
    mod = orig.parent.parent.parent
    waitfn = find_match(mod, "jl_wait")
    if waitfn === nothing
        emit_error(
            B,
            orig,
            "Enzyme: could not find jl_wait fn to create shadow of jl_enq_work",
        )
        return nothing
    end
    @assert waitfn !== nothing
    shadowtask = lookup_value(gutils, invert_pointer(gutils, origops[1], B), B)
    if get_width(gutils) > 1
        shadowtask = extract_value!(B, shadowtask, 0)
    end
    cal = LLVM.call!(B, waitfn.function_type, waitfn, [shadowtask])
    debug_from_orig!(gutils, cal, orig)
    cal.callconv = orig.callconv
    return nothing
end

@register_fwd function wait_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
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

@register_aug function wait_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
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

@register_rev function wait_rev(B, orig, gutils, tape)
    # jl_enq_work(shadow(t))
    origops = orig.operands
    if (is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)) ||
            is_constant_value(gutils, origops[1])
        return nothing
    end
    mod = orig.parent.parent.parent
    enq_work_fn = find_match(mod, "jl_enq_work")
    if enq_work_fn === nothing
        emit_error(
            B,
            orig,
            "Enzyme: could not find jl_enq_work fn to create shadow of wait",
        )
        return nothing
    end
    @assert enq_work_fn !== nothing
    shadowtask = lookup_value(gutils, invert_pointer(gutils, origops[1], B), B)
    if get_width(gutils) > 1
        shadowtask = extract_value!(B, shadowtask, 0)
    end
    cal = LLVM.call!(B, enq_work_fn.function_type, enq_work_fn, [shadowtask])
    debug_from_orig!(gutils, cal, orig)
    cal.callconv = orig.callconv
    return nothing
end
