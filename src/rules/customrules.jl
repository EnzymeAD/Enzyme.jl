import LinearAlgebra

@inline add_fwd(prev, post) = recursive_add(prev, post)

@generated function EnzymeCore.EnzymeRules.multiply_fwd_into(prev, partial::Union{AbstractArray, Number}, dx::Union{AbstractArray, Number})
    if partial <: Number || dx isa Number
        if !(prev <: Type)
            return quote
                Base.@_inline_meta
                add_fwd(prev, EnzymeCore.EnzymeRules.multiply_fwd_into(Core.Typeof(prev), partial, dx))
            end
        end
        return quote
            Base.@_inline_meta
            prev(partial * dx)
        end
    end

    @assert partial <: AbstractArray
    if dx <: Number
        if !(prev <: Type)
            return quote
                Base.@_inline_meta
                LinearAlgebra.axpy!(dx, partial, prev)
                prev
            end
        else
            return quote
                Base.@_inline_meta
                prev(partial * dx)
            end
        end
    end
    @assert dx <: AbstractArray
    N = ndims(partial)
    M = ndims(dx)

    if N == M
        if !(prev <: Type)
            return quote
                Base.@_inline_meta
                add_fwd(prev, EnzymeCore.EnzymeRules.multiply_fwd_into(typeof(prev), partial, dx))
            end
        end

        res = if partial <: AbstractFloat || partial <: AbstractArray{<:AbstractFloat}
            :(LinearAlgebra.dot(partial, dx))
        elseif dx <: AbstractFloat || dx <: AbstractArray{<:AbstractFloat}
            :(LinearAlgebra.dot(dx, partial))
        elseif partial <: AbstractVector
            :(LinearAlgebra.dot(adjoint(partial), dx))
        else
            :(LinearAlgebra.dot(conj(partial), dx))
        end
        return quote
            Base.@_inline_meta
            prev($res)
        end
    end

    if N < M
        return quote
            Base.@_inline_meta
            throw(MethodError(EnzymeCore.EnzymeRules.multiply_fwd_into, (prev, partial, dx)))
        end
    end

    init = if prev <: Type
        :(prev = similar(prev, size(partial)[1:$(N - M)]...))
    end

    idxs = Symbol[]
    for i in 1:(N - M)
        push!(idxs, Symbol("i_$i"))
    end
    others = Symbol[]
    for i in 1:M
        push!(others, :(:))
    end

    outp = :prev
    if N - M != 1
        outp = Expr(:call, Base.reshape, outp, Expr(:call, Base.length, outp))
    end
    inp = :dx
    if M != 1
        inp = Expr(:call, Base.reshape, inp, Expr(:call, Base.length, inp))
    end

    matp = :partial
    if N - M != 1 || M != 1
        matp = Expr(:call, Base.reshape, matp, Expr(:call, Base.length, outp), Expr(:call, Base.length, inp))
    end

    outexpr = if prev <: Type
        Expr(:call, LinearAlgebra.mul!, outp, matp, inp)
    else
        Expr(:call, LinearAlgebra.mul!, outp, matp, inp, true, true)
    end

    return quote
        Base.@_inline_meta
        @assert size(partial)[$(N - M + 1):end] == size(dx)
        $init
        @inbounds $outexpr
        return prev
    end
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::Real, dx)
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, partial, dx)
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::Complex, dx)
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, conj(partial), dx)
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::AbstractArray{<:Real}, dx::Number)
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, partial, dx)
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::AbstractArray{<:Complex}, dx::Number)
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, conj(partial), dx)
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::AbstractArray{<:Real, N}, dx::AbstractArray{<:Any, N}) where {N}
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, partial, dx)
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::AbstractArray{<:Complex, N}, dx::AbstractArray{<:Any, N}) where {N}
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, conj(partial), dx)
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::AbstractVector{<:Complex}, dx::AbstractVector{<:Any})
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, adjoint(partial), dx)
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::AbstractMatrix{<:Real}, dx::AbstractVector)
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, transpose(partial), dx)
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::AbstractMatrix{<:Complex}, dx::AbstractVector)
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, adjoint(partial), dx)
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::AbstractArray{<:Real}, dx::AbstractArray)
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, Base.permutedims(partial, (((ndims(dx) + 1):ndims(partial))..., Base.OneTo(ndims(dx))...)), dx)
end

@inline function EnzymeCore.EnzymeRules.multiply_rev_into(prev, partial::AbstractArray{<:Complex}, dx::AbstractArray)
    pd = Base.permutedims(partial, (((ndims(dx) + 1):ndims(partial))..., Base.OneTo(ndims(dx))...))
    Base.conj!(pd)
    return EnzymeCore.EnzymeRules.multiply_fwd_into(prev, pd, dx)
end

function push_box_for_argument!(
        @nospecialize(alloctx::LLVM.IRBuilder),
        @nospecialize(B::LLVM.IRBuilder),
        @nospecialize(Ty::Type),
        @nospecialize(val::Union{LLVM.Value, Nothing}),
        @nospecialize(roots_val::Union{Nothing, LLVM.Value}),
        arg,
        args::Vector{LLVM.Value},
        overwritten::Vector{UInt8},
        activity_wrap::Bool,
        ogval::LLVM.Value,
        @nospecialize(roots_cache::Union{LLVM.Value, Nothing}),
        @nospecialize(shadow_roots::Union{Nothing, LLVM.Value}) = nothing,
        just_primal_rooting::Bool = false
    )::Union{Nothing, LLVM.Value}

    if !activity_wrap
        @assert arg.typ == Ty
    else
        @assert Ty <: Annotation
        @assert arg.typ == eltype(Ty)
    end

    num_inline_roots = inline_roots_type(Ty)
    if num_inline_roots != 0
        @assert roots_val isa LLVM.Value
    else
        @assert roots_cache === nothing
        @assert roots_val === nothing
    end

    if shadow_roots !== nothing
        if num_inline_roots < inline_roots_type(arg.typ)
            throw(AssertionError("inline_roots_type(Ty = $Ty) [ $num_inline_roots ] < inline_roots_type(arg.typ = $(arg.typ))  [ $(inline_roots_type(arg.typ)) ]"))
        end
    else
        @assert num_inline_roots == inline_roots_type(arg.typ)
    end

    arty = convert(LLVMType, arg.typ; allow_boxed = true)

    # if either not a bits ref, or the data was not overwritten, the data is left
    # in the primal pointer.
    if val isa Nothing
        # If we just want the primal pointer, we can simply push the old data as per usual.

        if !activity_wrap
            push!(args, ogval)

            if roots_val !== nothing
                if roots_cache !== nothing
                    ral = create_rooted_array(alloctx, num_inline_roots)
                    store!(B, roots_cache, ral)
                    push!(args, ral)
                else
                    push!(args, roots_val)
                end
            end
            @assert shadow_roots === nothing
            return nothing
        else
            arty_foralloca = if VERSION >= v"1.12" && num_inline_roots != 0
                strip_tracked_pointers(arty)
            else
                arty
            end
            val = load!(B, arty_foralloca, ogval, "rule_val_load_v1_")
            val.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])
        end

    end


    root_ptr = nothing

    if roots_cache !== nothing
        root_ty = convert(LLVMType, AnyArray(num_inline_roots))
        if shadow_roots === nothing
            ral = create_rooted_array(alloctx, num_inline_roots)
            store!(B, roots_cache, ral)
            root_ptr = ral
        else
            sr2 = bitcast!(B, shadow_roots, LLVM.PointerType(root_ty), "customrule_bitcast_to_shadowroots_v1")
            store!(B, roots_cache, sr2)
            root_ptr = shadow_roots
        end
    elseif roots_val !== nothing
        if shadow_roots === nothing
            root_ptr = roots_val
        else
            cur_inline_roots, eTy = if just_primal_rooting
                @assert activity_wrap
                inline_roots_type(eltype(Ty)), "primal.$(eltype(Ty))"
            else
                num_inline_roots, string(Ty)
            end

            if cur_inline_roots != 0
                root_ty = convert(LLVMType, AnyArray(cur_inline_roots))
                ld = load!(B, root_ty, roots_val, "loaded.roots.$eTy")
                sr2 = bitcast!(B, shadow_roots, LLVM.PointerType(root_ty), "customrule_bitcast_to_shadowroots_v2")
                store!(B, ld, sr2)
            end
            root_ptr = shadow_roots
        end
    end

    # Val now currently contains the reverse pass version of BITS_VALUE data.
    # We form the boxed object to contain it.

    llty = convert(LLVMType, Ty; allow_boxed = true)

    llty_foralloca = if VERSION >= v"1.12" && num_inline_roots != 0
        strip_tracked_pointers(llty)
    else
        llty
    end

    al0 = alloca!(alloctx, llty_foralloca, "arg.$Ty")

    ptr = if activity_wrap
        inbounds_gep!(
            B,
            llty_foralloca,
            al0,
            [
                LLVM.ConstantInt(LLVM.IntType(64), 0),
                LLVM.ConstantInt(LLVM.IntType(32), 0),
            ],
        )
    else
        @assert llty == arty
        al0
    end

    if VERSION >= v"1.12" && num_inline_roots != 0
        extract_nonjlvalues_into!(B, arty, ptr, val)
    else
        store!(B, val, ptr)
    end

    al = addrspacecast!(B, al0, LLVM.PointerType(llty_foralloca, Derived))
    push!(args, al)

    if root_ptr !== nothing
        push!(args, root_ptr)
    end

    return al0
end

"""
    zero_floating_point_values!(B, val)

Return the first-class value `val` with each floating point value in it replaced
by zero. This makes the shadow of an inactive value that has fields of active
type: in forward mode its tangent is zero, and in reverse mode its derivative
starts at zero.
"""
function zero_floating_point_values!(B::LLVM.IRBuilder, val::LLVM.Value)
    ty = LLVM.value_type(val)
    if ty isa LLVM.FloatingPointType
        return LLVM.null(ty)
    elseif ty isa LLVM.VectorType
        return ty.element_type isa LLVM.FloatingPointType ? LLVM.null(ty) : val
    elseif ty isa LLVM.ArrayType
        for i in 1:ty.length
            elt = extract_value!(B, val, i - 1)
            zelt = zero_floating_point_values!(B, elt)
            if zelt !== elt
                val = insert_value!(B, val, zelt, i - 1)
            end
        end
    elseif ty isa LLVM.StructType
        for i in 1:length(ty.elements)
            elt = extract_value!(B, val, i - 1)
            zelt = zero_floating_point_values!(B, elt)
            if zelt !== elt
                val = insert_value!(B, val, zelt, i - 1)
            end
        end
    end
    return val
end

function enzyme_custom_setup_args(
        @nospecialize(B::Union{Nothing, LLVM.IRBuilder}),
        orig::LLVM.CallInst,
        gutils::GradientUtils,
        mi::Core.MethodInstance,
        @nospecialize(RT::Type),
        reverse::Bool,
        isKWCall::Bool,
        @nospecialize(tape::Union{Nothing, LLVM.Value}),
    )
    called = orig.operands[end]
    ops = orig.arguments
    width = get_width(gutils)
    kwtup = nothing

    args = LLVM.Value[]
    activity = Type[]
    overwritten = Bool[]

    actives = LLVM.Value[]

    mixeds = Tuple{LLVM.Value, Type, LLVM.Value}[]
    uncacheable = get_uncacheable(gutils, orig)
    mode = get_mode(gutils)

    retRemoved, parmsRemoved = removed_ret_parms(orig)

    @assert length(parmsRemoved) == 0

    _, sret, returnRoots = get_return_info(RT)
    sret = sret !== nothing
    returnRoots = returnRoots !== nothing

    cv = orig.called_operand
    swiftself = has_swiftself(cv)

    alloctx = LLVM.IRBuilder()
    position!(alloctx, LLVM.at_end(LLVM.BasicBlock(API.EnzymeGradientUtilsAllocationBlock(gutils))))

    ofn = orig.parent.parent
    world = enzyme_world()

    jlargs = classify_arguments(
        mi.specTypes,
        orig.called_type,
        sret,
        returnRoots,
        swiftself,
        parmsRemoved,
        mi,
        world,
    )

    byval_tapes = LLVM.Value[]

    for arg in jlargs
        @assert arg.cc != RemovedParam

        if arg.rooted_typ !== nothing
            continue
        end

        roots = inline_roots_type(arg.typ)
        # TODO(wmoses,vchuravy) if a parameter is removed, it is not possible to know if it was byref or not, we will assume it is byref for now.
        # Note that getting this wrong can result in segfaults, invalid IR, or worse.
        if arg.cc == GPUCompiler.BITS_VALUE
            roots = false
        end

        if arg.cc == GPUCompiler.GHOST
            @assert roots == 0
            @assert guaranteed_const_nongen(arg.typ, world)
            if isKWCall && arg.arg_i == 2
                Ty = arg.typ
                kwtup = Ty
                continue
            end
            push!(activity, Const{arg.typ})
            # Don't push overwritten for Core.kwcall
            if !(isKWCall && arg.arg_i == 1)
                push!(overwritten, false)
            end

            if B !== nothing
                if Core.Compiler.isconstType(arg.typ) &&
                        !Core.Compiler.isconstType(Const{arg.typ})
                    val = unsafe_to_llvm(B, arg.typ.parameters[1])
                    roots_val = nothing
                    push_box_for_argument!(alloctx, B, Const{arg.typ}, val, roots_val, arg, args, uncacheable, true, val, nothing)
                else
                    @assert isghostty(Const{arg.typ}) ||
                        Core.Compiler.isconstType(Const{arg.typ})
                end
            end
            continue
        end

        @assert !(isghostty(arg.typ) || Core.Compiler.isconstType(arg.typ))

        op = ops[arg.codegen.i]
        roots_op = nothing

        activity_state = active_reg(arg.typ, world)

        activep = API.EnzymeGradientUtilsGetDiffeType(gutils, op, false) #=isforeign=#
        orig_activep = activep
        any_active_data = mode != API.DEM_ForwardMode && (activity_state == ActiveState || activity_state == MixedState)

        roots_activep = nothing

        # Whether the shadow is made from constant by-ref memory that has active
        # non-rooted fields, which then are zero in the shadow.
        zero_nonrooted = false

        if roots != 0
            roots_op = ops[arg.codegen.i + 1]
            roots_activep = API.EnzymeGradientUtilsGetDiffeType(gutils, roots_op, false)

            kwarg_inactive = isKWCall && arg.arg_jl_i == 2 && EnzymeRules.is_inactive_kwarg_from_sig(Interpreter.simplify_kw(mi.specTypes); world)

            if kwarg_inactive
                roots_activep = API.DFT_CONSTANT
            end

            any_active = false
            for ty in non_rooted_types(arg.typ)
                if active_reg(ty, world) != Compiler.AnyState
                    any_active = true
                    break
                end
            end

            # The by-ref memory is constant, but the roots are not. The argument
            # then has the activity of its roots. Its shadow is made from the
            # primal memory and the shadow roots below, with zeros in place of any
            # active non-rooted fields: they hold inactive data here.
            if roots_activep != activep && activep == API.DFT_CONSTANT && (!any_active || (roots_activep == API.DFT_DUP_ARG && (width == 1 || mode == API.DEM_ForwardMode)))
                if roots_activep != API.DFT_DUP_ARG
                    if B !== nothing
                        bt = GPUCompiler.backtrace(orig)
                        arg_idx = isKWCall ? (arg.arg_jl_i >= 3 ? arg.arg_jl_i - 2 : arg.arg_jl_i) : (arg.arg_jl_i >= 2 ? arg.arg_jl_i - 1 : arg.arg_jl_i)
                        msg_info = """
                        Custom rule for method argument $arg_idx of type $(arg.typ) has constant non-rooted types ($(tuple_non_rooted_types(arg.typ))) but active rooted types ($(tuple_rooted_types(arg.typ))).
                        """
                        msg2 = msg_info * "\n" * sprint(Base.Fix2(Base.show_backtrace, bt))
                        emit_error(B, orig, (msg2, mi, world), CallingConventionMismatchError{Cstring})
                        return args, activity, (overwritten...,), actives, kwtup, mixeds, byval_tapes
                    else
                        throw(AssertionError("v1 roots_activep ($roots_activep) != activep ($activep) arg.typ=$(arg.typ) equivalent_rooted_type=$(equivalent_rooted_type(arg.typ)) non_rooted_types=$(non_rooted_types(arg.typ))"))
                    end
                end
                activep = roots_activep
                if any_active
                    zero_nonrooted = true
                else
                    any_active_data = false
                end
            end

            if roots_activep != activep && roots_activep == API.DFT_CONSTANT && !any_active
                # The non-rooted fields hold only inactive data, so the activity of the
                # argument is that of its roots. Enzyme may still report the by-ref memory
                # as non-constant, in which case its shadow need not hold those fields.
                activep = roots_activep
                any_active_data = false
            end

            if roots_activep != activep && !kwarg_inactive
                if roots_activep == API.DFT_CONSTANT
                    runtime_activity = API.EnzymeGradientUtilsGetRuntimeActivity(gutils) != 0
                    if !runtime_activity
                        if B !== nothing
                            bt = GPUCompiler.backtrace(orig)
                            arg_idx = isKWCall ? (arg.arg_jl_i >= 3 ? arg.arg_jl_i - 2 : arg.arg_jl_i) : (arg.arg_jl_i >= 2 ? arg.arg_jl_i - 1 : arg.arg_jl_i)
                            msg_info = """
                            Custom rule was passed an argument with mismatched activity between its rooted and non-rooted fields.
                            Argument $arg_idx of type $(arg.typ):
                              - Non-rooted types: $(tuple_non_rooted_types(arg.typ)) (differentiable / active)
                              - Rooted types: $(tuple_rooted_types(arg.typ)) (constant / inactive)

                            To fix this, either:
                              a) Pass this argument as Duplicated(...) or Active(...) instead of Const(...), or
                              b) Enable runtime activity on the autodiff mode, e.g.: autodiff(set_runtime_activity(Forward), ...).
                            """
                            msg2 = msg_info * "\n" * sprint(Base.Fix2(Base.show_backtrace, bt))
                            emit_error(B, orig, (msg2, mi, world), EnzymeRuntimeActivityError{Cstring, Core.MethodInstance, UInt})
                            return args, activity, (overwritten...,), actives, kwtup, mixeds, byval_tapes
                        else
                            throw(AssertionError("roots_activep ($roots_activep) != activep ($activep) arg.typ=$(arg.typ) equivalent_rooted_type=$(equivalent_rooted_type(arg.typ)) non_rooted_types=$(non_rooted_types(arg.typ))"))
                        end
                    end
                else
                    if B !== nothing
                        bt = GPUCompiler.backtrace(orig)
                        arg_idx = isKWCall ? (arg.arg_jl_i >= 3 ? arg.arg_jl_i - 2 : arg.arg_jl_i) : (arg.arg_jl_i >= 2 ? arg.arg_jl_i - 1 : arg.arg_jl_i)
                        msg_info = """
                        Custom rule for method argument $arg_idx of type $(arg.typ) has mismatch between roots_activep ($roots_activep) and activep ($activep).
                          - Non-rooted types: $(tuple_non_rooted_types(arg.typ))
                          - Rooted types: $(tuple_rooted_types(arg.typ))
                        """
                        msg2 = msg_info * "\n" * sprint(Base.Fix2(Base.show_backtrace, bt))
                        emit_error(B, orig, (msg2, mi, world), CallingConventionMismatchError{Cstring})
                        return args, activity, (overwritten...,), actives, kwtup, mixeds, byval_tapes
                    else
                        throw(AssertionError("roots_activep ($roots_activep) != activep ($activep) arg.typ=$(arg.typ) equivalent_rooted_type=$(equivalent_rooted_type(arg.typ)) non_rooted_types=$(non_rooted_types(arg.typ))"))
                    end
                end
            end
        end

        # Don't push the keyword args to uncacheable
        if !(isKWCall && arg.arg_jl_i == 2)
            uncache_arg = uncacheable[arg.codegen.i] != 0
            if roots_op !== nothing
                uncache_arg |= uncacheable[arg.codegen.i + 1] != 0
            end
            push!(overwritten, uncache_arg)
        end

        val = new_from_original(gutils, op)

        root_ty = nothing
        roots_val = if roots_op !== nothing
            root_ty = convert(LLVMType, AnyArray(roots))
            new_from_original(gutils, roots_op)
        end


        arty = convert(LLVMType, arg.typ; allow_boxed = true)

        # Val will contain the literal data inside (aka bits_value), properly
        # cached from fwd to reverse.
        # Val may also contain nothing, if it can be equally recreated by loading from ogval.


        # In the case that the argument is a bits_ref whose data is not overwritten,
        # val will contain nothing
        ogval = val
        roots_cache = nothing
        if arg.cc == GPUCompiler.BITS_REF
            @assert val.value_type == LLVM.PointerType(arty, Derived)

            if uncacheable[arg.codegen.i] != 0
                # If is overwritten
                if !reverse
                    if B !== nothing
                        val = load!(B, arty, val, "rules_load_ref_unc")
                        val.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])

                        # Since we will be caching this value (and thus GC pointers need to be valid),
                        # if the roots aren't here, we need to recombine before we stash on tape.
                        # However, as an optimization, if the roots aren't overwritten we don't need to actually
                        # recombine, we can get away with filling with any valid gc pointer
                        if roots_op != nothing
                            if uncacheable[arg.codegen.i + 1] != 0
                                # Roots are overwritten, recombine with root
                                val = recombine_value!(B, val, roots_val; must_cache = true)
                            else
                                # Roots are not overwritten, put placeholder valid GC value
                                val = nullify_rooted_values!(B, val)
                            end
                        end

                        push!(byval_tapes, val)

                    end
                else
                    if B !== nothing
                        @assert tape isa LLVM.Value
                        val = extract_value!(B, tape, length(byval_tapes), "roots_op_extract_v1_")
                        @assert val.value_type == arty
                        push!(byval_tapes, val)

                        if roots_val !== nothing
                            if uncacheable[arg.codegen.i + 1] != 0
                                # The roots were overwritten, so the forward pass recombined
                                # them into the cached value. Rebuild the roots array from
                                # that cached value rather than reading the live roots
                                # memory, which by now holds whatever was last stored there
                                # (e.g. the final iteration of a loop).
                                roots_val = create_rooted_array(alloctx, roots, "roots_op_from_tape_")
                                extract_roots_from_value!(B, val, roots_val)
                            else
                                roots_val = lookup_value(gutils, roots_val, B)
                            end
                        end
                    end
                end
            else
                # Don't perform the lookup here as we may be able to optimize it away
                # The corresponding load would look like:
                #
                # val = load!(B, arty, val)
                #
                # However we still have the same rooting issue re caching from forward to reverse
                # As a result, we may need to take care of rooting before performing lookups
                #
                # Let's also check if we need to cache the rooting, storing it if so.
                if roots_op !== nothing
                    if uncacheable[arg.codegen.i + 1] != 0
                        # Roots are is overwritten

                        if !reverse
                            if B !== nothing
                                root_cache = load!(B, root_ty, roots_val, "rules_load_ref_cache")
                                root_cache.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])
                                push!(byval_tapes, root_cache)
                            end
                        else
                            if B !== nothing
                                @assert tape isa LLVM.Value
                                root_cache = extract_value!(B, tape, length(byval_tapes), "roots_op_extract_v1_")
                                @assert root_cache.value_type == root_ty
                                push!(byval_tapes, root_cache)

                                al = create_rooted_array(alloctx, roots, "roots_op_cache_v2_")
                                store!(B, root_cache, al)
                                roots_val = al
                            end
                        end
                    else
                        if reverse && B !== nothing
                            roots_val = lookup_value(gutils, roots_val, B)
                        end
                    end
                end

                # We still need to ensure the pointer of val is itself accessible in the reverse pass location,
                # even if val itself is not

                val = nothing
                if reverse && B !== nothing
                    ogval = lookup_value(gutils, ogval, B)
                end
            end
        else
            @assert val.value_type == arty
            if reverse && B !== nothing
                val = lookup_value(gutils, val, B)
                if roots_val !== nothing
                    roots_val = lookup_value(gutils, roots_val, B)
                end
            end
        end

        if isKWCall && arg.arg_jl_i == 2

            if EnzymeRules.is_inactive_kwarg_from_sig(Interpreter.simplify_kw(mi.specTypes); world)
                activep = API.DFT_CONSTANT
            end

            # Only constant kw arg tuple's are currently supported
            if activep == API.DFT_CONSTANT
                kwtup0 = arg.typ
                if B !== nothing
                    push_box_for_argument!(alloctx, B, kwtup0, val, roots_val, arg, args, uncacheable, false, ogval, roots_cache)
                end
            else
                @assert activep == API.DFT_DUP_ARG
                kwtup0 = Duplicated{arg.typ}
                if B !== nothing
                    push_box_for_argument!(alloctx, B, kwtup0, val, roots_val, arg, args, uncacheable, true, ogval, roots_cache)
                end
            end

            kwtup = kwtup0


            continue
        end

        # TODO type analysis deduce if duplicated vs active
        if activep == API.DFT_CONSTANT
            Ty = Const{arg.typ}

            if B !== nothing
                push_box_for_argument!(alloctx, B, Ty, val, roots_val, arg, args, uncacheable, true, ogval, roots_cache)
            end

            push!(activity, Ty)

        elseif activep == API.DFT_OUT_DIFF || (any_active_data && activity_state == ActiveState)
            Ty = Active{arg.typ}

            if B !== nothing
                push_box_for_argument!(alloctx, B, Ty, val, roots_val, arg, args, uncacheable, true, ogval, roots_cache)
            end

            push!(activity, Ty)
            push!(actives, op)
        else

            shadowty = arg.typ
            mixed = false
            if width == 1
                if any_active_data && activity_state == MixedState
                    # TODO mixedupnoneed
                    shadowty = Base.RefValue{shadowty}
                    Ty = MixedDuplicated{arg.typ}
                    mixed = true
                else
                    if activep == API.DFT_DUP_ARG
                        Ty = Duplicated{arg.typ}
                    else
                        @assert activep == API.DFT_DUP_NONEED
                        Ty = DuplicatedNoNeed{arg.typ}
                    end
                end
            else
                if any_active_data && activity_state == MixedState
                    # TODO batchmixedupnoneed
                    shadowty = Base.RefValue{shadowty}
                    Ty = BatchMixedDuplicated{arg.typ, Int(width)}
                    mixed = true
                else
                    if activep == API.DFT_DUP_ARG
                        Ty = BatchDuplicated{arg.typ, Int(width)}
                    else
                        @assert activep == API.DFT_DUP_NONEED
                        Ty = BatchDuplicatedNoNeed{arg.typ, Int(width)}
                    end
                end
            end

            llty = convert(LLVMType, Ty)
            arty = convert(LLVMType, arg.typ; allow_boxed = true)
            iarty = convert(LLVMType, shadowty; allow_boxed = true)
            sarty = LLVM.LLVMType(API.EnzymeGetShadowType(width, arty))
            siarty = LLVM.LLVMType(API.EnzymeGetShadowType(width, iarty))

            if mixed
                @assert arg.cc == GPUCompiler.BITS_REF
            end

            ival = nothing
            roots_ival = nothing
            if B !== nothing
                ival = if is_constant_value(gutils, op)
                    @assert orig_activep != activep
                    @assert orig_activep == API.DFT_CONSTANT
                    if val == nothing
                        ld = load!(B, mixed ? arty : iarty, ogval, "rules_ival_load")
                        ld.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])
                        if roots_op !== nothing
                            ld = nullify_rooted_values!(B, ld)
                        end
                        ld
                    else
                        val
                    end
                else
                    invert_pointer(gutils, op, B)
                end
                @assert ival !== nothing

                uncache_arg = uncacheable[arg.codegen.i] != 0
                if roots_op !== nothing
                    uncache_arg |= uncacheable[arg.codegen.i + 1] != 0
                end
                if uncache_arg
                    # TODO we will are not restoring the bits_ref data of the
                    # shadow value (though now we are at least doing so properly for primal)
                    # x/ref https://github.com/EnzymeAD/Enzyme.jl/issues/2304
                end

                if reverse && !is_constant_value(gutils, op)
                    ival = lookup_value(gutils, ival, B)
                end
                if roots_op !== nothing
                    roots_ival = if is_constant_value(gutils, roots_op)
                        if width == 1
                            roots_val
                        else
                            b_ival = UndefValue(LLVM.ArrayType(roots_val.value_type, Int(width)))
                            for idx in 1:width
                                b_ival = insert_value!(B, b_ival, roots_val, idx - 1)
                            end
                            b_ival
                        end
                    else
                        roots_ival0 = invert_pointer(gutils, roots_op, B)
                        if uncacheable[arg.codegen.i + 1] != 0
                            # The shadow roots live in memory that is overwritten after
                            # this call (e.g. a stack slot reused by every loop
                            # iteration), so cache their contents in the forward pass
                            # and rebuild the roots array from the tape in the reverse
                            # pass. Otherwise the rule would see whatever was stored
                            # there last, not the roots of this call.
                            if !reverse
                                sroot_cache = if width == 1
                                    ld = load!(B, root_ty, roots_ival0, "rules_shadow_roots_cache")
                                    ld.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])
                                    ld
                                else
                                    b_ival = UndefValue(LLVM.ArrayType(root_ty, Int(width)))
                                    for idx in 1:width
                                        ld = load!(B, root_ty, extract_value!(B, roots_ival0, idx - 1), "rules_shadow_roots_cache")
                                        ld.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])
                                        b_ival = insert_value!(B, b_ival, ld, idx - 1)
                                    end
                                    b_ival
                                end
                                push!(byval_tapes, sroot_cache)
                            else
                                @assert tape isa LLVM.Value
                                sroot_cache = extract_value!(B, tape, length(byval_tapes), "shadow_roots_cache_extract_")
                                push!(byval_tapes, sroot_cache)
                                if width == 1
                                    al = create_rooted_array(alloctx, roots, "shadow_roots_from_tape_")
                                    store!(B, sroot_cache, al)
                                    roots_ival0 = al
                                else
                                    b_ival = UndefValue(roots_ival0.value_type)
                                    for idx in 1:width
                                        al = create_rooted_array(alloctx, roots, "shadow_roots_from_tape_")
                                        store!(B, extract_value!(B, sroot_cache, idx - 1), al)
                                        b_ival = insert_value!(B, b_ival, al, idx - 1)
                                    end
                                    roots_ival0 = b_ival
                                end
                            end
                        elseif reverse
                            roots_ival0 = lookup_value(gutils, roots_ival0, B)
                        end
                        roots_ival0
                    end
                end
                @assert ival !== nothing
            end

            if B !== nothing
                @assert ival !== nothing

                n_shadow_roots = inline_roots_type(Ty)
                n_primal_roots = inline_roots_type(arg.typ)
                if n_primal_roots != 0
                    @assert arg.cc != GPUCompiler.BITS_VALUE "Unimplemented: byval arguments with rooting on the type (but not call) not yet supported"
                end

                sroots_ty = nothing
                shadow_roots = if n_shadow_roots != 0
                    sroots_ty = convert(LLVMType, AnyArray(n_shadow_roots))
                    create_rooted_array(alloctx, n_shadow_roots, "roots.arg.$Ty")
                end


                T_jlvalue = LLVM.StructType(LLVMType[])
                T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

                if arg.cc == GPUCompiler.BITS_REF && !mixed
                    @assert n_shadow_roots == (width + 1) * n_primal_roots

                    ptr_val = if !is_constant_value(gutils, op)
                        @assert ival !== nothing
                        ival
                    else
                        ld = if val == nothing
                            ld = load!(B, iarty, ogval, "rules_bitsref_nonmixed")
                            ld.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])
                            if roots_op !== nothing
                                ld = nullify_rooted_values!(B, ld)
                            end
                            ld
                        else
                            val
                        end
                        zero_nonrooted ? zero_floating_point_values!(B, ld) : ld
                    end
                    @assert ptr_val !== nothing
                    ival = UndefValue(siarty)
                    @assert ival !== nothing

                    for idx in 1:width
                        local_shadow_root = if roots_ival !== nothing
                            (width == 1) ? roots_ival : extract_value!(B, roots_ival, idx - 1)
                        end

                        if !is_constant_value(gutils, op)
                            ev =
                                (width == 1) ? ptr_val : extract_value!(B, ptr_val, idx - 1)

                            ld = if uncache_arg
                                if !reverse
                                    ld0 = load!(B, iarty, ev, "rules_shadow_load")
                                    ld0.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])
                                    if roots_op != nothing
                                        if uncacheable[arg.codegen.i + 1] != 0
                                            ld0 = recombine_value!(B, ld0, local_shadow_root; must_cache = true)
                                        else
                                            ld0 = nullify_rooted_values!(B, ld0)
                                        end
                                    end
                                    push!(byval_tapes, ld0)
                                    ld0
                                else
                                    @assert tape isa LLVM.Value
                                    ld0 = extract_value!(B, tape, length(byval_tapes), "shadow_roots_op_extract_v1_")
                                    @assert ld0.value_type == iarty
                                    push!(byval_tapes, ld0)
                                    ld0
                                end
                            else
                                ld0 = load!(B, iarty, ev, "rules_shadow_load")
                                ld0.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])
                                # As above, the shadow by-ref memory has no valid
                                # inline-rooted pointer fields.
                                if roots_op != nothing
                                    if uncacheable[arg.codegen.i + 1] != 0
                                        ld0 = recombine_value!(B, ld0, local_shadow_root)
                                    else
                                        ld0 = nullify_rooted_values!(B, ld0)
                                    end
                                end
                                ld0
                            end

                            ival = (width == 1) ? ld : insert_value!(B, ival, ld, idx - 1)
                            @assert ival !== nothing
                        else
                            ival = (width == 1) ? ptr_val : insert_value!(B, ival, ptr_val, idx - 1)
                            @assert ival !== nothing
                        end

                        if shadow_roots !== nothing

                            for r in 1:n_primal_roots
                                rptr = inbounds_gep!(
                                    B,
                                    sroots_ty,
                                    shadow_roots,
                                    [
                                        LLVM.ConstantInt(LLVM.IntType(64), 0),
                                        LLVM.ConstantInt(LLVM.IntType(32), idx * n_primal_roots + r - 1),
                                    ],
                                )

                                ld = load!(
                                    B, T_prjlvalue, inbounds_gep!(
                                        B,
                                        LLVM.ArrayType(T_prjlvalue, n_primal_roots),
                                        local_shadow_root,
                                        [
                                            LLVM.ConstantInt(LLVM.IntType(64), 0),
                                            LLVM.ConstantInt(LLVM.IntType(32), r - 1),
                                        ]
                                    ), "rules_shadow_root_load_$(r)_"
                                )
                                stv = store!(B, ld, rptr)
                            end
                        end

                    end
                    @assert ival !== nothing
                elseif !mixed && is_constant_value(gutils, op)
                    @assert n_shadow_roots == (width + 1) * n_primal_roots

                    ptr_val = val
                    ival = UndefValue(siarty)

                    for idx in 1:width
                        ival = (width == 1) ? ptr_val : insert_value!(B, ptr_val, ld, idx - 1)
                    end
                    @assert ival !== nothing
                end
                @assert ival !== nothing


                if mixed
                    mixed_const = is_constant_value(gutils, op)
                    @assert !mixed_const || (zero_nonrooted && width == 1)
                    @assert arg.cc == GPUCompiler.BITS_REF
                    RefTy = arg.typ
                    if width != 1
                        RefTy = NTuple{Int(width), RefTy}
                    end
                    llrty = convert(LLVMType, RefTy)
                    RefTy = Base.RefValue{RefTy}
                    refal0 = refal = emit_allocobj!(B, RefTy, "mixed.$RefTy")
                    refal = bitcast!(
                        B,
                        refal,
                        LLVM.PointerType(llrty, refal.value_type.addrspace),
                    )

                    ptr_val = ival
                    ival = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, llrty)))
                    for idx in 1:width
                        ev = (width == 1) ? ptr_val : extract_value!(B, ptr_val, idx - 1)
                        ld = if mixed_const
                            # The by-ref memory is constant and has no shadow: `ev` is
                            # the primal value, whose active fields start at zero.
                            zero_floating_point_values!(B, ev)
                        else
                            ld = load!(B, llrty, ev, "rules_mixed_shadow_load")
                            ld.metadata["enzyme_mustcache"] = MDNode(LLVM.Metadata[])
                            ld
                        end
                        if n_primal_roots > 0
                            sroots = (width == 1) ? roots_ival : extract_value!(B, roots_ival, idx - 1)
                            ld = recombine_value!(B, ld, sroots)
                        end
                        ival = (width == 1) ? ld : insert_value!(B, ival, ld, idx - 1)
                    end
                    store!(B, ival, refal)

                    emit_writebarrier!(B, get_julia_inner_types(B, refal0, ival))

                    if n_shadow_roots != 0
                        @assert n_shadow_roots == n_primal_roots + 1

                        rptr = inbounds_gep!(
                            B,
                            LLVM.ArrayType(T_prjlvalue, n_primal_roots),
                            shadow_roots,
                            [
                                LLVM.ConstantInt(LLVM.IntType(64), 0),
                                LLVM.ConstantInt(LLVM.IntType(32), n_shadow_roots - 1),
                            ]
                        )
                        store!(B, refal0, rptr)
                    end

                    ival = refal0
                    # What the rule adds to the active fields of constant memory is
                    # dropped, there is no shadow memory to add it to.
                    if !mixed_const
                        push!(mixeds, (ptr_val, arg.typ, refal))
                    end
                end

                @assert ival !== nothing
                just_primal_rooting = true
                al = push_box_for_argument!(alloctx, B, Ty, val, roots_val, arg, args, uncacheable, true, ogval, roots_cache, shadow_roots, just_primal_rooting)

                llty_foralloca = if VERSION >= v"1.12" && n_shadow_roots != 0
                    strip_tracked_pointers(llty)
                else
                    llty
                end

                iptr = inbounds_gep!(
                    B,
                    llty_foralloca,
                    al,
                    [
                        LLVM.ConstantInt(LLVM.IntType(64), 0),
                        LLVM.ConstantInt(LLVM.IntType(32), 1),
                    ],
                )

                store!(B, ival, iptr)
            end
            push!(activity, Ty)
        end

    end
    return args, activity, (overwritten...,), actives, kwtup, mixeds, byval_tapes
end

function enzyme_custom_setup_ret(
        gutils::GradientUtils,
        orig::LLVM.CallInst,
        mi::Core.MethodInstance,
        @nospecialize(RealRt::Type),
        @nospecialize(B::Union{LLVM.IRBuilder, Nothing})
    )
    width = get_width(gutils)
    mode = get_mode(gutils)

    world = enzyme_world()

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)

    # Conditionally use the get return. This is done because EnzymeGradientUtilsGetReturnDiffeType
    # calls differential use analysis to determine needsprimal/shadow. However, since now this function
    # is used as part of differential use analysis, we need to avoid an infinite recursion. Thus use
    # the version without differential use if actual unreachable results are not available anyways.
    uncacheable = Vector{UInt8}(undef, length(collect(orig.operands)) - 1)
    cmode = mode
    if cmode == API.DEM_ReverseModeGradient
        cmode = API.DEM_ReverseModePrimal
    end
    activep =
    if mode == API.DEM_ForwardMode ||
            API.EnzymeGradientUtilsGetUncacheableArgs(
            gutils,
            orig,
            uncacheable,
            length(uncacheable),
        ) == 1
        res = API.EnzymeGradientUtilsGetReturnDiffeType(
            gutils,
            orig,
            needsPrimalP,
            needsShadowP,
            cmode,
        )
        if mode == API.DEM_ReverseModeGradient
            # The rule's config and return activity must be the ones the
            # augmented pass chose, as they select the rule method and the
            # tape layout. This pass's own analysis can differ from it.
            needsPrimalP[] = API.EnzymeGradientUtilsGetAugmentedPrimalReturnUsed(gutils, orig)
        end
        res
    else
        actv = API.EnzymeGradientUtilsGetDiffeType(gutils, orig, false)
        if !isghostty(RealRt)
            needsPrimalP[] = 1
            if actv == API.DFT_DUP_ARG || actv == API.DFT_DUP_NONEED
                needsShadowP[] = 1
            end
        end
        actv
    end
    needsPrimal = needsPrimalP[] != 0
    origNeedsPrimal = needsPrimal
    _, sret, returnRoots = get_return_info(RealRt)
    cv = orig.called_operand
    swiftself = has_swiftself(cv)

    may_have_active_reg = mode != API.DEM_ForwardMode && !guaranteed_nonactive(RealRt, world)

    if sret !== nothing
        activep = API.EnzymeGradientUtilsGetDiffeType(gutils, orig.operands[1 + swiftself], false) #=isforeign=#
        needsPrimal = activep == API.DFT_DUP_ARG || activep == API.DFT_CONSTANT
        needsShadowP[] = activep == API.DFT_DUP_ARG || activep == API.DFT_DUP_NONEED
        if returnRoots !== nothing && VERSION >= v"1.12"
            roots_activep = API.EnzymeGradientUtilsGetDiffeType(gutils, orig.operands[2 + swiftself], false) #=isforeign=#
            may_have_active_reg = false
            if activep == API.DFT_CONSTANT
                activep = roots_activep
                needsPrimal |= activep == API.DFT_DUP_ARG || activep == API.DFT_CONSTANT
                needsShadowP[] = activep == API.DFT_DUP_ARG || activep == API.DFT_DUP_NONEED
            elseif roots_activep == API.DFT_CONSTANT && is_sret_union(RealRt)
                # julia#55045: a split union keeps the data of a member in the buffer
                # and its GC pointers in the roots, and either one can be inactive, as
                # for `Union{Nothing, Tuple{Float64, Vector{Int}}}`. The inactive one
                # gets a scratch shadow (see `union_return_operand`).
                roots_activep = activep
            end
            if roots_activep != activep
                if B !== nothing
                    bt = GPUCompiler.backtrace(orig)
                    msg_info = "Custom rule for method return value of type $(RealRt) has mismatch between returned roots_activep ($roots_activep) and activep ($activep).\n"
                    if RealRt isa DataType
                        msg_info *= """
                          - Non-rooted types: $(tuple_non_rooted_types(RealRt))
                          - Rooted types: $(tuple_rooted_types(RealRt))
                        """
                    end
                    msg2 = msg_info * "\n" * sprint(Base.Fix2(Base.show_backtrace, bt))
                    emit_error(B, orig, (msg2, mi, world), CallingConventionMismatchError{Cstring})
                    # The error is thrown at run time. Continue with a constant
                    # return, for which the buffer and the roots agree.
                    activep = roots_activep = API.DFT_CONSTANT
                    needsPrimal = true
                    needsShadowP[] = false
                else
                    msg = "Returned roots_activep ($roots_activep) != activep ($activep) arg.typ=$(RealRt)"
                    if RealRt isa DataType
                        msg *= " equivalent_rooted_type=$(equivalent_rooted_type(RealRt)) non_rooted_types=$(non_rooted_types(RealRt))"
                    end
                    throw(msg)
                end
            end
            roots_needsPrimal = roots_activep == API.DFT_DUP_ARG || roots_activep == API.DFT_CONSTANT
            roots_needsShadowP = roots_activep == API.DFT_DUP_ARG || roots_activep == API.DFT_DUP_NONEED
        end
    end

    if !needsPrimal && activep == API.DFT_DUP_ARG
        activep = API.DFT_DUP_NONEED
    end

    if activep == API.DFT_CONSTANT
        RT = Const{RealRt}

    elseif activep == API.DFT_OUT_DIFF || may_have_active_reg
        if active_reg(RealRt, world) == MixedState && B !== nothing
            bt = GPUCompiler.backtrace(orig)
            msg2 = sprint(Base.Fix2(Base.show_backtrace, bt))
            mi, _ = enzyme_custom_extract_mi(orig)
            emit_error(
                B,
                orig,
                (msg2, mi, world),
                MixedReturnException{RealRt}
            )
        end
        RT = Active{RealRt}

    elseif activep == API.DFT_DUP_ARG
        if width == 1
            RT = Duplicated{RealRt}
        else
            RT = BatchDuplicated{RealRt, Int(width)}
        end
    else
        @assert activep == API.DFT_DUP_NONEED
        if width == 1
            RT = DuplicatedNoNeed{RealRt}
        else
            RT = BatchDuplicatedNoNeed{RealRt, Int(width)}
        end
    end
    return RT, needsPrimal, needsShadowP[] != 0, origNeedsPrimal
end

function custom_rule_method_error(world::UInt, @nospecialize(fn), @nospecialize(args::Vararg))
    throw(MethodError(fn, (args...,), world))
end

"""
    union_return_operand(gutils, orig, B, alloctx, i, primal) -> Union{Nothing, LLVM.Value}

Return an operand of the call `orig`, which returns a split union: the union
buffer if `i == 1`, or the return roots if `i == 2` (`nothing` if the call has
no return roots). Return the new primal operand if `primal`, else its shadow.
A constant operand has no shadow. Its shadow is then a scratch buffer for each
batch lane, as a value of the shadow type of the pointer.
"""
function union_return_operand(gutils::GradientUtils, orig::LLVM.CallInst, B::LLVM.IRBuilder, alloctx::LLVM.IRBuilder, i::Int, primal::Bool)
    _, RealRt = enzyme_custom_extract_mi(orig)
    nbytes, align, roots, _ = union_alloca_info(RealRt)
    i == 2 && roots == 0 && return nothing
    op = orig.operands[i + has_swiftself(orig.called_operand)]
    primal && return new_from_original(gutils, op)
    is_constant_value(gutils, op) || return invert_pointer(gutils, op, B)
    width = get_width(gutils)
    scratch = LLVM.Value[]
    for _ in 1:width
        if i == 1
            buffer = alloca!(alloctx, LLVM.ArrayType(LLVM.Int8Type(), nbytes))
            LLVM.alignment!(buffer, align)
            push!(scratch, buffer)
        else
            # The roots are GC roots of the call (`mark_return_roots!`), so they start as null.
            push!(scratch, create_rooted_array(alloctx, roots))
        end
    end
    width == 1 && return scratch[1]
    lanes = LLVM.UndefValue(LLVM.ArrayType(scratch[1].value_type, Int(width)))
    for (idx, lane) in enumerate(scratch)
        lanes = insert_value!(B, lanes, lane, idx - 1)
    end
    return lanes
end

"""
    union_return_kind(RealRt, orig) -> Symbol

Say how a rule result holds the return value of `orig` in a field, as in a
`Duplicated{RealRt}` rule result, if `orig` returns the split union `RealRt`:

- `:inline`: `RealRt` is an isbits union, and the field stores it inline. Use
  [`inline_union_value!`](@ref) to read such a field.
- `:boxed`: the field holds a pointer to the boxed value. (Since Julia 1.14,
  julia#55045, a split union can also hold members with GC pointers.)
- `:none`: `orig` does not return a split union.
"""
function union_return_kind(@nospecialize(RealRt::Type), orig::LLVM.CallInst)::Symbol
    (is_sret_union(RealRt) && orig.value_type isa LLVM.StructType) || return :none
    return Base.isbitsunion(RealRt) ? :inline : :boxed
end

"""
    inline_union_field!(B, src, offset, UT) -> (payload, selector)

`src` points to memory that holds a field of the isbits union `UT` inline at byte
`offset`: the data of one component, then a selector byte with the 0-based index of
the component in `Base.uniontypes` order. Return a pointer to the data and the
loaded selector.
"""
function inline_union_field!(B::LLVM.IRBuilder, src::LLVM.Value, offset::Integer, @nospecialize(UT::Union))::Tuple{LLVM.Value, LLVM.Value}
    T_int8 = LLVM.Int8Type()
    T_int64 = LLVM.Int64Type()
    base = bitcast!(B, src, LLVM.PointerType(T_int8, LLVM.addrspace(src.value_type)))
    payload = gep!(B, T_int8, base, LLVM.Value[LLVM.ConstantInt(T_int64, offset)])
    selp = gep!(B, T_int8, base, LLVM.Value[LLVM.ConstantInt(T_int64, offset + union_alloca_type(UT))])
    return payload, load!(B, T_int8, selp)
end

"""
    inline_union_value!(B, uty, src, offset, buffer, UT) -> LLVM.Value

Copy a struct field of the isbits union `UT`, stored at byte `offset` of `src`,
into the union buffer `buffer` of a call that returns `UT`. Return the `{ptr, i8}`
value of type `uty` that returns it unboxed: field 0 is null, and the selector is
the 1-based index of the component, the 0-based selector of the field plus one.
"""
function inline_union_value!(B::LLVM.IRBuilder, uty::LLVM.LLVMType, src::LLVM.Value, offset::Integer, buffer::LLVM.Value, @nospecialize(UT::Union))::LLVM.Value
    T_int8 = LLVM.Int8Type()
    T_int64 = LLVM.Int64Type()
    field, sel = inline_union_field!(B, src, offset, UT)
    memcpy!(B, buffer, 0, field, 0, LLVM.ConstantInt(T_int64, union_alloca_type(UT)))
    v = insert_value!(B, LLVM.UndefValue(uty), LLVM.null(LLVM.elements(uty)[1]), 0)
    return insert_value!(B, v, add!(B, sel, LLVM.ConstantInt(T_int8, 1)), 1)
end

"""
    outlined_function!(build, B, name, key, RT, args) -> LLVM.Value

Call the internal function `name` with `args`, and return its result of type `RT`.
If the module does not have the function, `build(B2, func)` makes its body, with the
builder `B2` at the end of the entry block of `func`. `key` tells functions of the
same `name` apart: there is one function for each `key` and function type.

A rule handler must not add basic blocks to the function that Enzyme differentiates.
Thus code with control flow goes into such a function, which is inlined later.
"""
function outlined_function!(@nospecialize(build), B::LLVM.IRBuilder, name::String, @nospecialize(key), RT::LLVM.LLVMType, args::Vector{LLVM.Value})::LLVM.Value
    mod = LLVM.parent(LLVM.parent(B.insert_block))
    fty = LLVM.FunctionType(RT, LLVMType[arg.value_type for arg in args])
    func, _ = get_function!(mod, "$name.$(hash((key, string(fty))))", fty, LLVM.Attribute[EnumAttribute("alwaysinline")])
    if isempty(func.blocks)
        func.linkage = LLVM.Linkage.Internal
        @dispose B2 = IRBuilder() begin
            position!(B2, LLVM.at_end(BasicBlock(func, "entry")))
            build(B2, func)
        end
    end
    return call!(B, fty, func, args)
end

"""
    union_member_dispatch!(member, B, name, uty, args, UT) -> LLVM.Value

Return a `{ptr, i8}` split union return of type `uty` for `args[1]`, a boxed value of
the split union `UT`. An internal function (see [`outlined_function!`](@ref)) with the
parameters `args` compares the type of the value with each member that `UT` holds
unboxed. `member(B2, k, T, params)` makes the result for the member `T`, whose 1-based
position in `for_each_uniontype_small` order is `k`. `Union{}` is returned boxed with
its index, as Julia does. A value of any other type is returned boxed, with the selector
`union_box_selector(0)`.
"""
function union_member_dispatch!(@nospecialize(member), B::LLVM.IRBuilder, name::String, uty::LLVM.LLVMType, args::Vector{LLVM.Value}, @nospecialize(UT::Type))::LLVM.Value
    T_int8 = LLVM.Int8Type()
    return outlined_function!(B, name, UT, uty, args) do B2, func
        params = collect(LLVM.Value, func.parameters)
        obj = params[1]
        tag = emit_jltypeof!(B2, obj, nothing)
        boxed_bottom = any(is_typeofbottom_typealias, Base.uniontypes(UT))
        for (k, T) in enumerate(uniontype_small_members(UT)[1])
            bb = BasicBlock(func, "member")
            next = BasicBlock(func, "next")
            br!(B2, icmp!(B2, LLVM.IntPredicate.EQ, tag, unsafe_to_llvm(B2, T)), bb, next)
            position!(B2, LLVM.at_end(bb))
            if T === Core.TypeofBottom && boxed_bottom
                # `Union{}` has an index, but Julia returns it boxed (see `for_each_uniontype_small`).
                v = insert_value!(B2, LLVM.UndefValue(uty), obj, 0)
                ret!(B2, insert_value!(B2, v, LLVM.ConstantInt(T_int8, union_box_selector(k)), 1))
            else
                ret!(B2, member(B2, k, T, params))
            end
            position!(B2, LLVM.at_end(next))
        end
        v = insert_value!(B2, LLVM.UndefValue(uty), obj, 0)
        ret!(B2, insert_value!(B2, v, LLVM.ConstantInt(T_int8, union_box_selector(0)), 1))
    end
end

"""
    boxed_union_value!(B, uty, boxed, roots, UT) -> LLVM.Value

Return the `{ptr, i8}` value of type `uty` that returns `boxed`, a value of the
split union `UT`, boxed: field 0 is `boxed`, and the selector is the index of
its type in `UT` as a boxed value has it (see `union_box_selector`). As Julia 1.14 does (julia#55045),
store the GC pointers of `boxed` in the return roots `roots` too: a caller reads
the pointers of a member from the roots even if the member is boxed. `roots` is
`nothing` if the call has no return roots.
"""
function boxed_union_value!(B::LLVM.IRBuilder, uty::LLVM.LLVMType, boxed::LLVM.Value, roots::Union{Nothing, LLVM.Value}, @nospecialize(UT::Type))::LLVM.Value
    T_int8 = LLVM.Int8Type()
    args = roots === nothing ? LLVM.Value[boxed] : LLVM.Value[boxed, roots]
    return union_member_dispatch!(B, "enzyme.boxed_union_return", uty, args, UT) do B2, k, T, params
        obj = params[1]
        if !Base.issingletontype(T) && datatype_npointers(T) != 0
            @assert length(params) == 2
            llty = convert(LLVMType, T)
            val = load!(B2, llty, bitcast!(B2, obj, LLVM.PointerType(llty, Tracked)))
            extract_roots_from_value!(B2, val, params[2]; all_roots = true)
        end
        v = insert_value!(B2, LLVM.UndefValue(uty), obj, 0)
        insert_value!(B2, v, LLVM.ConstantInt(T_int8, union_box_selector(k)), 1)
    end
end

"""
    boxed_union_shadow!(B, uty, dval, droots, UT, width) -> LLVM.Value

Return the shadow of a split-union return of type `uty` from `dval`, the boxed
shadow (or an `NTuple` of `width` of them), with [`boxed_union_value!`](@ref).
`droots` holds the shadow return roots, or is `nothing` if there are none.

An `NTuple` of such unions is not a concrete type, so a rule returns it (or a
`BatchDuplicated` holds it) as a boxed tuple, which [`batched_shadow!`](@ref)
unpacks.
"""
function boxed_union_shadow!(B::LLVM.IRBuilder, uty::LLVM.LLVMType, dval::LLVM.Value, droots::Union{Nothing, LLVM.Value}, @nospecialize(UT::Type), width::Integer)::LLVM.Value
    width == 1 && return boxed_union_value!(B, uty, dval, droots, UT)
    dval = batched_shadow!(B, dval, LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked), width)
    shadowV = LLVM.UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, uty)))
    for idx in 1:width
        lane = boxed_union_value!(B, uty, extract_value!(B, dval, idx - 1), droots === nothing ? nothing : extract_value!(B, droots, idx - 1), UT)
        shadowV = insert_value!(B, shadowV, lane, idx - 1)
    end
    return shadowV
end

"""
    unboxed_union_value!(B, uty, boxed, buffer, UT) -> LLVM.Value

Copy `boxed`, a boxed value of the isbits union `UT`, into the union buffer
`buffer` of a call that returns `UT`. Return the `{ptr, i8}` value of type `uty`
that returns it unboxed: field 0 is null, and the selector is the index of its
type in `UT`, without the box bit.
"""
function unboxed_union_value!(B::LLVM.IRBuilder, uty::LLVM.LLVMType, boxed::LLVM.Value, buffer::LLVM.Value, @nospecialize(UT::Union))::LLVM.Value
    T_int8 = LLVM.Int8Type()
    T_int64 = LLVM.Int64Type()
    return union_member_dispatch!(B, "enzyme.unboxed_union_return", uty, LLVM.Value[boxed, buffer], UT) do B2, k, T, params
        obj, bufp = params
        if sizeof(T) != 0
            memcpy!(B2, bufp, 0, obj, 0, LLVM.ConstantInt(T_int64, sizeof(T)))
        end
        v = insert_value!(B2, LLVM.UndefValue(uty), LLVM.null(LLVM.elements(uty)[1]), 0)
        insert_value!(B2, v, LLVM.ConstantInt(T_int8, k), 1)
    end
end

"""
    inline_union_shadow!(B, uty, dtup, dbuf, UT, width) -> LLVM.Value

Return the `[width x uty]` shadow of a call that returns the isbits union `UT`
from `dtup`, the boxed `NTuple` of shadows of a batched rule. As the primal of
such a call is unboxed, copy each shadow into its lane of the shadow buffers
`dbuf` with [`unboxed_union_value!`](@ref).
"""
function inline_union_shadow!(B::LLVM.IRBuilder, uty::LLVM.LLVMType, dtup::LLVM.Value, dbuf::LLVM.Value, @nospecialize(UT::Union), width::Integer)::LLVM.Value
    shadowV = LLVM.UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, uty)))
    for idx in 1:width
        dlane = emit_nthfield!(B, dtup, Int(idx - 1))
        lane = unboxed_union_value!(B, uty, dlane, extract_value!(B, dbuf, idx - 1), UT)
        shadowV = insert_value!(B, shadowV, lane, idx - 1)
    end
    return shadowV
end

"""
    only_tracked_field!(B, val) -> LLVM.Value

Return the only element of the struct value `val` that is a GC pointer.
"""
function only_tracked_field!(B::LLVM.IRBuilder, val::LLVM.Value)::LLVM.Value
    found = nothing
    for (idx, ty) in enumerate(LLVM.elements(val.value_type))
        if ty isa LLVM.PointerType && LLVM.addrspace(ty) == Tracked
            @assert found === nothing
            found = idx - 1
        end
    end
    @assert found !== nothing
    return extract_value!(B, val, found)
end

"""
    batched_shadow!(B, dval, uty, width) -> LLVM.Value

Return the shadows `dval` of a batched rule as the `[width x uty]` shadow of a
call that returns `uty`. If the element type of the shadows is not concrete, the
`NTuple` of shadows is not either, and the rule returns it (or a `BatchDuplicated`
holds it) as a boxed tuple: each shadow is then read from it, boxed, at run time.
Such a `dval` has the type `uty` of one boxed shadow. The function returns any
other `dval` unchanged.
"""
function batched_shadow!(B::LLVM.IRBuilder, dval::LLVM.Value, uty::LLVM.LLVMType, width::Integer)::LLVM.Value
    (width == 1 || dval.value_type != uty || !(uty isa LLVM.PointerType)) && return dval
    shadowV = LLVM.UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, uty)))
    for idx in 1:width
        shadowV = insert_value!(B, shadowV, emit_nthfield!(B, dval, Int(idx - 1)), idx - 1)
    end
    return shadowV
end

@register_fwd function enzyme_custom_fwd(B::LLVM.IRBuilder, orig::LLVM.CallInst, gutils::GradientUtils, normalR::Ptr{LLVM.API.LLVMValueRef}, shadowR::Ptr{LLVM.API.LLVMValueRef})
    if is_constant_value(gutils, orig) &&
            is_constant_inst(gutils, orig) &&
            !has_rule(orig, gutils)
        return false
    end

    width = get_width(gutils)

    if shadowR != C_NULL
        unsafe_store!(
            shadowR,
            UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))).ref,
        )
    end

    current_bb = B.insert_block
    fn = current_bb.parent
    world = enzyme_world()

    # TODO: don't inject the code multiple times for multiple calls

    fmi, (args, TT, fwd_RT, kwtup, RT, needsPrimal, RealRt, origNeedsPrimal, activity, C) = fwd_mi(orig, gutils, B)

    if kwtup !== nothing && kwtup <: Duplicated
        mi, _ = enzyme_custom_extract_mi(orig)

        bt = GPUCompiler.backtrace(orig)
        msg2 = sprint(Base.Fix2(Base.show_backtrace, bt))
        emit_error(B, orig, (msg2, mi, world), NonConstantKeywordArgException)
        return false
    end

    alloctx = LLVM.IRBuilder()
    position!(alloctx, LLVM.at_end(LLVM.BasicBlock(API.EnzymeGradientUtilsAllocationBlock(gutils))))
    mode = get_mode(gutils)
    mod = orig.parent.parent.parent
    width = get_width(gutils)


    llvmf = invoke_codegen!(mode, mod, fmi, true)

    orig_swiftself = has_swiftself(orig.called_operand)

    gcstack_arg = has_gcstack_arg(llvmf)
    if gcstack_arg
        pushfirst!(args, reinsert_gcmarker!(fn, B))
    end
    fwd_miRT = enzyme_custom_extract_mi(llvmf)[2]
    _, sret, returnRoots0 = get_return_info(fwd_miRT)
    returnRoots = returnRoots0
    rule_sret_union = sret !== nothing && is_sret_union(fwd_miRT)
    if rule_sret_union
        # The rule returns the split union `RealRt` itself, the primal or the
        # shadow. Let it write straight into the union buffer and roots of the
        # original call or of its shadow. In batch mode only the primal is a
        # single union: the shadows are an `NTuple`, which holds them boxed.
        if fwd_RT != RealRt || (width != 1 && !(RT <: Const))
            bt = GPUCompiler.backtrace(orig)
            msg2 = sprint(Base.Fix2(Base.show_backtrace, bt))
            emit_error(B, orig, (msg2, fmi, world), ForwardRuleReturnError{C, RT, fwd_RT})
            return false
        end
        sret = union_return_operand(gutils, orig, B, alloctx, 1, RT <: Const)
        returnRoots = union_return_operand(gutils, orig, B, alloctx, 2, RT <: Const)
        pushfirst!(args, sret)
        if returnRoots !== nothing
            insert!(args, 2, returnRoots)
        end
    elseif sret !== nothing
        sret_lty = convert(LLVMType, eltype(sret))
        esret = eltype(sret)

        sret_lty_foralloca = if VERSION >= v"1.12" && returnRoots !== nothing
            strip_tracked_pointers(sret_lty)
        else
            sret_lty
        end
        sret = alloca!(alloctx, sret_lty_foralloca)
        sret.metadata["enzymejl_allocart"] = MDNode(LLVM.Metadata[MDString(string(convert(UInt, unsafe_to_pointer(esret))))])
        pushfirst!(args, sret)
        if returnRoots !== nothing
            returnRoots = alloca!(alloctx, convert(LLVMType, eltype(returnRoots)))
            insert!(args, 2, returnRoots)
        else
            returnRoots = nothing
        end
    else
        sret = nothing
    end

    if length(args) != length(llvmf.parameters)
        bt = GPUCompiler.backtrace(orig)
        msg2 = sprint() do io
            if startswith(llvmf.name, "japi3") || startswith(llvmf.name, "japi1") || startswith(llvmf.name, "jlcapi")
                Base.println(io, "Function uses the japi/jlcapi convention, which is not supported yet: ", llvmf.name)
            else
                Base.println(io, "args = ", args)
                Base.println(io, "llvmf = ", string(llvmf))
                Base.println(io, "value_type(llvmf) = ", string(llvmf.value_type))
                Base.println(io, "orig = ", string(orig))
                Base.println(io, "kwtup = ", string(kwtup))
                Base.println(io, "TT = ", string(TT))
                Base.println(io, "sret = ", string(sret))
                Base.println(io, "returnRoots = ", string(returnRoots))
            end
            Base.show_backtrace(io, bt)
        end
        emit_error(B, orig, (msg2, fmi, world), CallingConventionMismatchError{Cstring})
        return false
    end

    for i in eachindex(args)
        party = llvmf.parameters[i].value_type
        if args[i].value_type == party
            continue
        end
        # Fix calling convention within julia that Tuple{Float,Float} ->[2 x float] rather than {float, float}
        args[i] = calling_conv_fixup(B, args[i], party)
    end

    res = LLVM.call!(B, llvmf.function_type, llvmf, args)
    debug_from_orig!(gutils, res, orig)
    res.callconv = llvmf.callconv
    copy_abi_attrs!(res, llvmf)

    hasNoRet = haskey(llvmf.function_attributes, :noreturn)

    if hasNoRet
        return false
    end

    if rule_sret_union
        # `res` is the `{ptr, i8}` union return, its data already in place.
        if returnRoots !== nothing
            push!(res.argument_attributes[2], StringAttribute("enzymejl_returnRoots", string(length(eltype(returnRoots0).parameters[1]))))
        end
    elseif sret !== nothing
        sty = sret_ty(llvmf, 1)
        attr = TypeAttribute(:sret, sty)
        push!(res.argument_attributes[1], attr)
        if returnRoots !== nothing
            push!(res.argument_attributes[2], StringAttribute("enzymejl_returnRoots", string(length(eltype(returnRoots0).parameters[1]))))
        end

        if returnRoots !== nothing && VERSION >= v"1.12"
            res = recombine_value_ptr!(B, sty, sret, returnRoots)
        else
            res = load!(B, sty, sret, "rules_sret_load_to_res")
        end
    end

    shadowV = C_NULL
    normalV = C_NULL

    ExpRT = EnzymeRules.forward_rule_return_type(C, RT)
    if ExpRT != fwd_RT
        bt = GPUCompiler.backtrace(orig)
        msg2 = sprint(Base.Fix2(Base.show_backtrace, bt))
        emit_error(
            B,
            orig,
            (msg2, fmi, world),
            ForwardRuleReturnError{C, RT, fwd_RT}
        )
        return false
    end

    if RT <: Const
        if needsPrimal
            @assert RealRt == fwd_RT
            _, prim_sret, prim_roots = get_return_info(RealRt)
            if rule_sret_union
                normalV = res.ref
            elseif prim_sret !== nothing
                val = new_from_original(gutils, orig.operands[1 + orig_swiftself])

                if prim_roots !== nothing && VERSION >= v"1.12"
                    extract_nonjlvalues_into!(B, res.value_type, val, res)

                    rval = new_from_original(gutils, orig.operands[2 + orig_swiftself])

                    extract_roots_from_value!(B, res, rval)
                else
                    store!(B, res, val)
                end
            else
                normalV = res.ref
            end
        else
            @assert Nothing == fwd_RT
        end
    else
        if !needsPrimal
            ST = RealRt
            if width != 1
                ST = NTuple{Int(width), ST}
            end
            @assert ST == fwd_RT
            _, prim_sret, prim_roots = get_return_info(RealRt)
            if rule_sret_union
                shadowV = res.ref
            elseif union_return_kind(RealRt, orig) === :boxed
                # Each shadow is boxed in the `NTuple`.
                droots = union_return_operand(gutils, orig, B, alloctx, 2, false)
                shadowV = boxed_union_shadow!(B, orig.value_type, res, droots, RealRt, width).ref
            elseif union_return_kind(RealRt, orig) === :inline
                # Each shadow is boxed in the `NTuple`, and unboxed like the primal.
                dbuf = union_return_operand(gutils, orig, B, alloctx, 1, false)
                shadowV = inline_union_shadow!(B, orig.value_type, res, dbuf, RealRt, width).ref
            elseif prim_sret !== nothing
                dval_ptr = if !is_constant_value(gutils, orig.operands[1 + orig_swiftself])
                    @assert prim_roots !== nothing && VERSION >= v"1.12"
                    @assert !is_constant_value(gutils, orig.operands[2 + orig_swiftself])
                    nothing
                else
                    invert_pointer(gutils, orig.operands[1 + orig_swiftself], B)
                end
                dval = extract_value!(B, res, 1)

                droots = if prim_roots !== nothing && VERSION >= v"1.12"
                    @assert !is_constant_value(gutils, orig.operands[2 + orig_swiftself])
                    invert_pointer(gutils, orig.operands[2 + orig_swiftself], B)
                end

                for idx in 1:width
                    ev = (width == 1) ? dval : extract_value!(B, dval, idx - 1)

                    if prim_roots !== nothing && VERSION >= v"1.12"
                        if !is_constant_value(gutils, orig.operands[1 + orig_swiftself])
                            pev = (width == 1) ? dval_ptr : extract_value!(B, dval_ptr, idx - 1)
                            extract_nonjlvalues_into!(B, ev.value_type, pev, ev)
                        end

                        rval = (width == 1) ? droots : extract_value!(B, droots, idx - 1)

                        extract_roots_from_value!(B, ev, rval)
                    else
                        @assert dval_ptr !== nothing
                        pev = (width == 1) ? dval_ptr : extract_value!(B, dval_ptr, idx - 1)
                        store!(B, ev, pev)
                    end
                end
            else
                shadowV = batched_shadow!(B, res, orig.value_type, width).ref
            end
        else
            ST = if width == 1
                Duplicated{RealRt}
            else
                BatchDuplicated{RealRt, Int(width)}
            end
            @assert ST == fwd_RT

            _, prim_sret, prim_roots = get_return_info(RealRt)
            if union_return_kind(RealRt, orig) === :boxed
                proots = union_return_operand(gutils, orig, B, alloctx, 2, true)
                droots = union_return_operand(gutils, orig, B, alloctx, 2, false)
                normalV = boxed_union_value!(B, orig.value_type, extract_value!(B, res, 0), proots, RealRt).ref
                shadowV = boxed_union_shadow!(B, orig.value_type, extract_value!(B, res, 1), droots, RealRt, width).ref
            elseif union_return_kind(RealRt, orig) === :inline
                # The primal, and for width 1 the shadow, are isbits-union fields of
                # the rule result, stored inline. Read them from its memory.
                rule_mem = if sret !== nothing
                    sret
                else
                    mem = alloca!(alloctx, res.value_type)
                    store!(B, res, mem)
                    mem
                end
                pbuf = union_return_operand(gutils, orig, B, alloctx, 1, true)
                normalV = inline_union_value!(B, orig.value_type, rule_mem, fieldoffset(fwd_RT, 1), pbuf, RealRt).ref
                dbuf = union_return_operand(gutils, orig, B, alloctx, 1, false)
                if width == 1
                    shadowV = inline_union_value!(B, orig.value_type, rule_mem, fieldoffset(fwd_RT, 2), dbuf, RealRt).ref
                else
                    # The `NTuple` of shadows is not concrete: the rule result holds
                    # it as its only GC pointer, and the tuple holds each shadow boxed.
                    shadowV = inline_union_shadow!(B, orig.value_type, only_tracked_field!(B, res), dbuf, RealRt, width).ref
                end
            elseif prim_sret !== nothing
                val = new_from_original(gutils, orig.operands[1 + orig_swiftself])

                res0 = extract_value!(B, res, 0)
                if prim_roots !== nothing && VERSION >= v"1.12"
                    extract_nonjlvalues_into!(B, res0.value_type, val, res0)

                    rval = new_from_original(gutils, orig.operands[2 + orig_swiftself])

                    extract_roots_from_value!(B, res0, rval)
                else
                    store!(B, res0, val)
                end

                dval_ptr = if is_constant_value(gutils, orig.operands[1 + orig_swiftself])
                    @assert prim_roots !== nothing && VERSION >= v"1.12"
                    @assert !is_constant_value(gutils, orig.operands[2 + orig_swiftself])
                    nothing
                else
                    invert_pointer(gutils, orig.operands[1 + orig_swiftself], B)
                end
                dval = extract_value!(B, res, 1)

                droots = if prim_roots !== nothing && VERSION >= v"1.12"
                    @assert !is_constant_value(gutils, orig.operands[2 + orig_swiftself])
                    invert_pointer(gutils, orig.operands[2 + orig_swiftself], B)
                end

                for idx in 1:width
                    ev = (width == 1) ? dval : extract_value!(B, dval, idx - 1)
                    if prim_roots !== nothing && VERSION >= v"1.12"
                        if !is_constant_value(gutils, orig.operands[1 + orig_swiftself])
                            pev = (width == 1) ? dval_ptr : extract_value!(B, dval_ptr, idx - 1)
                            extract_nonjlvalues_into!(B, ev.value_type, pev, ev)
                        end

                        rval = (width == 1) ? droots : extract_value!(B, droots, idx - 1)

                        extract_roots_from_value!(B, ev, rval)
                    else
                        @assert dval_ptr !== nothing
                        pev = (width == 1) ? dval_ptr : extract_value!(B, dval_ptr, idx - 1)
                        store!(B, ev, pev)
                    end
                end
            else
                normalV = extract_value!(B, res, 0).ref
                shadowV = batched_shadow!(B, extract_value!(B, res, 1), orig.value_type, width).ref
            end
        end
    end

    if shadowR != C_NULL
        unsafe_store!(shadowR, shadowV)
    end

    # Delete the primal code
    if origNeedsPrimal
        unsafe_store!(normalR, normalV)
    else
        ni = new_from_original(gutils, orig)
        if ni.value_type != LLVM.VoidType()
            API.EnzymeGradientUtilsReplaceAWithB(
                gutils,
                ni,
                LLVM.UndefValue(ni.value_type),
            )
        end
        API.EnzymeGradientUtilsErase(gutils, ni)
    end

    return false
end

# On Julia 1.14, a type argument `S` has the annotation `Const{TypeEgal{S}}`. A rule that
# was written before Julia 1.14 has a `Const{Type{S}}` argument. An annotation is
# invariant, so that rule does not accept the call. Enzyme does not ignore such a rule,
# because the derivative would then change without a message. Enzyme throws a
# `TypeArgumentRuleError`.
#
# `relaxed` is `EnzymeRules._relax_rule_signature(TT)`: each `Const{TypeEgal{S}}` of `TT`
# is `Union{Const{TypeEgal{S}}, Const{Type{S}}}`. Find the rule methods that match
# `relaxed`. For each method, make the signature that the method accepts: `Const{Type{S}}`
# at the positions where the method has that type, and `TT` at all other positions. Then
# select one method, as Julia dispatch did before Julia 1.14:
# 1. The more specific method.
# 2. If no method is more specific, the method with fewer `Const{Type{S}}` positions.
#    Thus a rule for `Const{TypeEgal{S}}` has priority over the same rule for `Const{Type{S}}`.
# Return the selected method and its number of `Const{Type{S}}` positions.
# Return `nothing, 0` if no method matches.
@static if isdefined(Core, :TypeEgal)
    function select_rule_method(
            @nospecialize(mode::Union{EnzymeCore.ForwardMode, EnzymeCore.ReverseMode}),
            @nospecialize(functy::Type), @nospecialize(TT::Type), @nospecialize(relaxed::Type),
            world::UInt
        )
        interp = Compiler.primal_interp_world(mode, world)
        sig = Tuple{functy, relaxed.parameters...}
        result = Core.Compiler.findall(sig, Core.Compiler.method_table(interp); limit = -1)
        (result === nothing || result === missing) && return nothing, 0

        best = nothing
        best_legacy = 0
        for match in result.matches
            match = match::Core.MethodMatch
            spec = Base.unwrap_unionall(match.spec_types)
            params = collect(Any, TT.parameters)
            legacy = 0
            for i in 1:length(params)
                relaxed.parameters[i] === params[i] && continue
                # The first parameter of `spec` is the type of the rule function.
                length(spec.parameters) > i || continue
                S = spec.parameters[i + 1]
                if S isa DataType && isconcretetype(S) && S !== params[i]
                    params[i] = S
                    legacy += 1
                end
            end
            method = match.method
            Tuple{functy, params...} <: method.sig || continue
            if best === nothing || Base.morespecific(method.sig, best.sig) ||
                    (legacy < best_legacy && !Base.morespecific(best.sig, method.sig))
                best = method
                best_legacy = legacy
            end
        end
        return best, best_legacy
    end
end

# Find the rule method instance for the rule signature `TT`. Return `nothing` if no rule
# method accepts `TT`. On Julia 1.14, throw a `TypeArgumentRuleError` if the rule for this
# call has a `Const{Type{S}}` argument.
function rule_methodinstance(
        @nospecialize(mode::Union{EnzymeCore.ForwardMode, EnzymeCore.ReverseMode}),
        @nospecialize(functy::Type), @nospecialize(TT::Type), world::UInt
    )
    @static if isdefined(Core, :TypeEgal)
        relaxed = EnzymeRules._relax_rule_signature(TT)
        if relaxed !== nothing
            method, legacy = select_rule_method(mode, functy, TT, relaxed, world)
            if method !== nothing && legacy > 0
                throw(TypeArgumentRuleError(method, Tuple{functy, TT.parameters...}))
            end
        end
    end
    return my_methodinstance(mode, functy, TT, world)
end

@inline function aug_fwd_mi(
        orig::LLVM.CallInst,
        gutils::GradientUtils,
        forward::Bool = false,
        @nospecialize(B::Union{Nothing, LLVM.IRBuilder}) = nothing,
        @nospecialize(tape::Union{Nothing, LLVM.Value}) = nothing,
    )
    width = get_width(gutils)

    # 1) extract out the MI from attributes
    mi, RealRt = enzyme_custom_extract_mi(orig)
    isKWCall = isKWCallSignature(mi.specTypes)

    # 2) Create activity, and annotate function spec
    args, activity, overwritten, actives, kwtup, mixeds, byval_tapes =
        enzyme_custom_setup_args(B, orig, gutils, mi, RealRt, !forward, isKWCall, tape) #=reverse=#
    RT, needsPrimal, needsShadow, origNeedsPrimal =
        enzyme_custom_setup_ret(gutils, orig, mi, RealRt, B)

    needsShadowJL = if RT <: Active
        false
    else
        needsShadow
    end

    fn = orig.parent.parent
    world = enzyme_world()

    C = EnzymeRules.RevConfig{
        Bool(needsPrimal),
        Bool(needsShadowJL),
        Int(width),
        overwritten,
        get_runtime_activity(gutils),
        get_strong_zero(gutils),
    }

    mode = get_mode(gutils)


    augprimal_tt = copy(activity)
    functy = if isKWCall
        popfirst!(augprimal_tt)
        @assert kwtup !== nothing
        insert!(augprimal_tt, 1, kwtup)
        insert!(augprimal_tt, 2, Core.typeof(EnzymeRules.augmented_primal))
        insert!(augprimal_tt, 3, C)
        insert!(augprimal_tt, 5, TypeEgal{RT})

        augprimal_TT = Tuple{augprimal_tt...}
        Core.Typeof(Core.kwfunc(EnzymeRules.augmented_primal))
    else
        @assert kwtup === nothing
        insert!(augprimal_tt, 1, C)
        insert!(augprimal_tt, 3, TypeEgal{RT})

        augprimal_TT = Tuple{augprimal_tt...}
        typeof(EnzymeRules.augmented_primal)
    end

    ami = rule_methodinstance(Reverse, functy, augprimal_TT, world)
    if ami === nothing
        augprimal_TT = Tuple{typeof(world), functy, augprimal_TT.parameters...}
        ami = my_methodinstance(
            Reverse,
            typeof(custom_rule_method_error),
            augprimal_TT,
            world,
        )
        if forward
            pushfirst!(args, LLVM.ConstantInt(world))
        end
        ami
    end

    ami = ami::Core.MethodInstance
    @safe_debug "Applying custom augmented_primal rule" TT = augprimal_TT, functy = functy
    return ami,
        augprimal_TT,
        (
            args,
            activity,
            overwritten,
            actives,
            kwtup,
            RT,
            needsPrimal,
            needsShadow,
            origNeedsPrimal,
            mixeds,
            byval_tapes,
        )
end

@inline function fwd_mi(
        orig::LLVM.CallInst,
        gutils::GradientUtils,
        @nospecialize(B::Union{Nothing, LLVM.IRBuilder}) = nothing,
    )
    # 1) extract out the MI from attributes
    mi, RealRt = enzyme_custom_extract_mi(orig)

    kwfunc = nothing

    isKWCall = isKWCallSignature(mi.specTypes)
    if isKWCall
        kwfunc = Core.kwfunc(EnzymeRules.forward)
    end

    # 2) Create activity, and annotate function spec
    args, activity, overwritten, actives, kwtup, _, byval_tapes =
        enzyme_custom_setup_args(B, orig, gutils, mi, RealRt, false, isKWCall, nothing) #=reverse=#
    @assert length(byval_tapes) == 0
    RT, needsPrimal, needsShadow, origNeedsPrimal =
        enzyme_custom_setup_ret(gutils, orig, mi, RealRt, B)
    width = get_width(gutils)

    C = EnzymeRules.FwdConfig{
        Bool(needsPrimal),
        Bool(needsShadow),
        Int(width),
        get_runtime_activity(gutils),
        get_strong_zero(gutils),
    }

    tt = copy(activity)
    if isKWCall
        popfirst!(tt)
        @assert kwtup !== nothing
        insert!(tt, 1, kwtup)
        insert!(tt, 2, Core.typeof(EnzymeRules.forward))
        insert!(tt, 3, C)
        insert!(tt, 5, TypeEgal{RT})
    else
        @assert kwtup === nothing
        insert!(tt, 1, C)
        insert!(tt, 3, TypeEgal{RT})
    end
    TT = Tuple{tt...}

    fn = orig.parent.parent
    world = enzyme_world()
    @safe_debug "Trying to apply custom forward rule" TT isKWCall

    functy = if isKWCall
        rkwfunc = typeof(Core.kwfunc(EnzymeRules.forward))
    else
        typeof(EnzymeRules.forward)
    end
    @safe_debug "Applying custom forward rule" TT = TT, functy = functy
    fmi = rule_methodinstance(Forward, functy, TT, world)
    if fmi === nothing
        TT = Tuple{typeof(world), functy, TT.parameters...}
        fmi = my_methodinstance(Forward, typeof(custom_rule_method_error), TT, world)
        pushfirst!(args, LLVM.ConstantInt(world))
        fwd_RT = Union{}
    else
        fwd_RT = primal_return_type_world(Forward, world, fmi)
    end

    fmi = fmi::Core.MethodInstance
    fwd_RT = fwd_RT::Type
    return fmi, (args, TT, fwd_RT, kwtup, RT, needsPrimal, RealRt, origNeedsPrimal, activity, C)
end

@inline function has_readonly_rule_from_call(orig::LLVM.CallInst, gutils::GradientUtils)::Bool
    world = enzyme_world()
    mi, _ = enzyme_custom_extract_mi(orig)
    specTypes = Interpreter.simplify_kw(mi.specTypes)
    return cached_has_readonly_rule(specTypes, world)
end

@inline function has_rule(orig::LLVM.CallInst, gutils::GradientUtils)::Bool
    if get_mode(gutils) == API.DEM_ForwardMode
        tup = fwd_mi(orig, gutils)
        if tup[1] === nothing
            return false
        end
    else
        if aug_fwd_mi(orig, gutils)[1] === nothing
            return false
        end
    end

    # Having a readonly rule for a constant instruction -> no rule override
    if has_readonly_rule_from_call(orig, gutils) && is_constant_inst(gutils, orig)
        return false
    end

    return true
end

function sret_union_tape_type(@nospecialize(aug_RT))
    InnerTypes = Type[]
    for_each_uniontype_small(aug_RT) do T
        TapeT = EnzymeRules.tape_type(T)
        push!(InnerTypes, TapeT)
    end
    return Union{InnerTypes...}
end

"""
    box_inline_union!(B, alloctx, val, offset, UT) -> LLVM.Value

`val` is an aggregate that holds an isbits `Union` field of type `UT`
inline at byte `offset`: the payload, then a selector byte with the 0-based
index of the member in `Base.uniontypes` order. Return the selected member
boxed, as a tracked pointer; a singleton member is its instance. The tape
slot of a `Union` tape holds the union boxed, as `jl_type_to_llvm` declares
it, and the reverse rule takes such a tape boxed too.
"""
function box_inline_union!(B::LLVM.IRBuilder, alloctx::LLVM.IRBuilder, val::LLVM.Value, offset::Int, @nospecialize(UT::Type))::LLVM.Value
    T_int8 = LLVM.Int8Type()
    T_int64 = LLVM.Int64Type()
    slot = alloca!(alloctx, val.value_type, "union.tape")
    store!(B, val, slot)
    payload, sel = inline_union_field!(B, slot, offset, UT)
    members = Base.uniontypes(UT)
    boxed = LLVM.Value[]
    for T in members
        if Base.issingletontype(T)
            push!(boxed, unsafe_to_llvm(B, T.instance))
        else
            box = emit_allocobj!(B, T, "union.tape.$T")
            memcpy!(B, box, 0, payload, 0, LLVM.ConstantInt(T_int64, sizeof(T)))
            push!(boxed, box)
        end
    end
    result = boxed[end]
    for k in (length(members) - 1):-1:1
        is_k = icmp!(B, LLVM.IntPredicate.EQ, sel, LLVM.ConstantInt(T_int8, k - 1))
        result = select!(B, is_k, boxed[k], result)
    end
    return result
end

"""
    sret_union_tape_bitsunion(T) -> Bool

Return `true` if the tape type `T` of a member of a split `AugmentedReturn` union
is an isbits union. The member stores such a tape inline: the data of one of its
components, then a selector byte (see `union_alloca_type`).
"""
sret_union_tape_bitsunion(@nospecialize(T)) = T isa Union && Base.isbitsunion(T)

"""
    bitsunion_tape_select!(B, sret, offset, U) -> (jlty, size, singleton, singleton_val)

Read the selector byte of a tape of the isbits union `U` that is stored at byte
`offset` of the union buffer `sret`. Return, as LLVM values, the component of `U`
that the selector names: its type tag, its size, if it is a singleton, and its
instance (`nothing` if it is not a singleton).
"""
function bitsunion_tape_select!(B::LLVM.IRBuilder, sret::LLVM.Value, offset::Int, @nospecialize(U::Union))
    T_int1 = LLVM.Int1Type()
    T_int8 = LLVM.Int8Type()
    # If the union return holds a different member, these bytes are not a selector,
    # and the caller discards the result.
    sel = freeze!(B, inline_union_field!(B, sret, offset, U)[2])
    jlty = nothing
    size = nothing
    singleton = nothing
    singleton_val = nothing
    for (j, S) in enumerate(Base.uniontypes(U))
        is_singleton = Base.issingletontype(S)
        S_jlty = type_tag_to_llvm(B, S)
        S_size = LLVM.ConstantInt(sizeof(S))
        S_singleton = LLVM.ConstantInt(T_int1, is_singleton)
        S_singleton_val = unsafe_to_llvm(B, is_singleton ? S.instance : nothing)
        if jlty === nothing
            jlty, size, singleton, singleton_val = S_jlty, S_size, S_singleton, S_singleton_val
        else
            is_j = icmp!(B, LLVM.IntPredicate.EQ, sel, LLVM.ConstantInt(T_int8, j - 1))
            jlty = select!(B, is_j, S_jlty, jlty)
            size = select!(B, is_j, S_size, size)
            singleton = select!(B, is_j, S_singleton, singleton)
            singleton_val = select!(B, is_j, S_singleton_val, singleton_val)
        end
    end
    return jlty, size, singleton, singleton_val
end

"""
    fill_sret_union_tape!(B, tape, sret, roots, idxv, aug_UT) -> LLVM.Value

The union buffer `sret` holds a member of the split union `aug_UT` (a union of
`AugmentedReturn`s). Since Julia 1.14 (julia#55045) a member with GC pointers keeps
its data in `sret` and its pointers in the return roots `roots`. `roots` is `nothing`
if the call has no return roots; then no member has GC pointers. Return the tape of
the member that the selector `idxv` names:

- A tape stored inline is copied into `tape`, a new object of the tape type, and
  `tape` is returned.
- A tape stored as a pointer is loaded from `roots` and returned.
- For a boxed member (see `union_unboxed_selector!`) or a singleton tape, `tape` is
  returned unchanged.

The selection is in a separate internal function, see [`outlined_function!`](@ref).
"""
function fill_sret_union_tape!(B::LLVM.IRBuilder, tape::LLVM.Value, sret::LLVM.Value, roots::Union{Nothing, LLVM.Value}, idxv::LLVM.Value, @nospecialize(aug_UT::Type))::LLVM.Value
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_int8 = LLVM.Int8Type()
    T_int64 = LLVM.Int64Type()

    args = LLVM.Value[tape, sret, idxv]
    roots === nothing || push!(args, roots)
    return outlined_function!(B, "enzyme.sret_union_tape", aug_UT, T_prjlvalue, args) do B2, func
        params = collect(LLVM.Value, func.parameters)
        obj, sretp, sel = params
        rootsp = roots === nothing ? nothing : params[4]
        sretp = bitcast!(B2, sretp, LLVM.PointerType(T_int8, LLVM.addrspace(sretp.value_type)))
        objp = bitcast!(B2, obj, LLVM.PointerType(T_int8, Tracked))

        entry = B2.insert_block
        def = BasicBlock(func, "default")
        position!(B2, LLVM.at_end(def))
        ret!(B2, obj)

        position!(B2, LLVM.at_end(entry))
        sw = switch!(B2, sel, def)

        # The selector of a member is its 1-based position in `for_each_uniontype_small` order.
        for (k, M) in enumerate(uniontype_small_members(aug_UT)[1])
            T = EnzymeRules.tape_type(M)
            Base.issingletontype(T) && continue
            offset = Int(fieldoffset(M, 3))
            # An isbits union tape is stored inline, and has no GC pointers. A tape that Julia
            # boxes is a pointer in the member (julia#55045 also unboxes such members since
            # Julia 1.14). Any other tape is stored inline.
            bitsunion = sret_union_tape_bitsunion(T)
            inline = !deserves_argbox(T)
            tape_roots = bitsunion ? 0 : inline ? datatype_npointers(T) : 1
            if rootsp === nothing
                @assert tape_roots == 0 "Split union member $M has GC pointers, but the call has no return roots"
            end

            bb = BasicBlock(func, "member")
            push!(sw.cases, (LLVM.ConstantInt(sel.value_type, k), bb))
            position!(B2, LLVM.at_end(bb))
            src = gep!(B2, T_int8, sretp, LLVM.Value[LLVM.ConstantInt(T_int64, offset)])

            if bitsunion
                # The tape has no GC pointers: copy the data of the component that
                # its selector names. A singleton copies no bytes.
                _, size, _, _ = bitsunion_tape_select!(B2, sretp, offset, T)
                memcpy!(B2, objp, 0, src, 0, size)
            elseif tape_roots == 0
                memcpy!(B2, objp, 0, src, 0, LLVM.ConstantInt(T_int64, sizeof(T)))
            else
                # The tape is the last field, so its roots are the last roots of the member.
                r0 = datatype_npointers(M) - tape_roots
                rsrc = inbounds_gep!(B2, T_prjlvalue, rootsp, LLVM.Value[LLVM.ConstantInt(T_int64, r0)])
                if !inline
                    ret!(B2, load!(B2, T_prjlvalue, rsrc))
                    continue
                end
                llty = convert(LLVMType, T)
                val = recombine_value_ptr!(B2, llty, bitcast!(B2, src, LLVM.PointerType(llty)), rsrc; all_roots = true)
                store!(B2, val, bitcast!(B2, obj, LLVM.PointerType(llty, Tracked)))
                emit_writebarrier!(B2, get_julia_inner_types(B2, obj, val))
            end
            ret!(B2, obj)
        end
    end
end

function nthfield_if_byref!(B, isboxed, sret_union_type, res)
    mod = B.insert_block.parent.parent

    # Types
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_int8 = LLVM.Int8Type()
    T_int1 = LLVM.Int1Type()
    T_res = LLVM.StructType([T_prjlvalue, T_int8])

    # Function name
    func_name = "enzyme.nthfield_if_byref"

    # Get or create declaration
    fty = LLVM.FunctionType(T_prjlvalue, [T_int1, T_prjlvalue, T_res])
    func, _ = get_function!(mod, func_name, fty)

    if isempty(func.blocks)
        func.linkage = LLVM.Linkage.Internal

        # Build body
        B2 = LLVM.IRBuilder()
        entry = BasicBlock(func, "entry")
        then = BasicBlock(func, "then")
        merge = BasicBlock(func, "merge")

        position!(B2, LLVM.at_end(entry))

        # Extract arguments
        isboxed2 = func.parameters[1]
        sret_union_type2 = func.parameters[2]
        res2 = func.parameters[3]

        br!(B2, isboxed2, then, merge)

        position!(B2, LLVM.at_end(then))
        obj = extract_value!(B2, res2, 0)
        boxed_tape = emit_nthfield!(B2, obj, LLVM.ConstantInt(LLVM.IntType(8 * sizeof(Int)), 2))
        br!(B2, merge)

        position!(B2, LLVM.at_end(merge))
        ret = phi!(B2, T_prjlvalue)
        append!(ret.incoming, [(sret_union_type2, entry), (boxed_tape, then)])

        ret!(B2, ret)
    end

    return call!(B, fty, func, [isboxed, sret_union_type, res])
end

function enzyme_custom_common_rev(
        forward::Bool,
        B::LLVM.IRBuilder,
        orig::LLVM.CallInst,
        gutils::GradientUtils,
        normalR::Ptr{LLVM.API.LLVMValueRef},
        shadowR::Ptr{LLVM.API.LLVMValueRef},
        tape::Union{Nothing, LLVM.Value},
    )::LLVM.API.LLVMValueRef

    ctx = orig.context

    width = get_width(gutils)

    shadowType = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
    if shadowR != C_NULL
        unsafe_store!(shadowR, UndefValue(shadowType).ref)
    end

    # TODO: don't inject the code multiple times for multiple calls

    # 1) extract out the MI from attributes
    mi, RealRt = enzyme_custom_extract_mi(orig)
    isKWCall = isKWCallSignature(mi.specTypes)

    # 2) Create activity, and annotate function spec
    ami, augprimal_TT, setup = aug_fwd_mi(orig, gutils, forward, B, tape)
    args,
        activity,
        overwritten,
        actives,
        kwtup,
        RT,
        needsPrimal,
        needsShadow,
        origNeedsPrimal,
        mixeds,
        byval_tapes = setup

    needsShadowJL = if RT <: Active
        false
    else
        needsShadow
    end

    C = EnzymeRules.RevConfig{
        Bool(needsPrimal),
        Bool(needsShadowJL),
        Int(width),
        overwritten,
        get_runtime_activity(gutils),
        get_strong_zero(gutils),
    }

    alloctx = LLVM.IRBuilder()
    position!(alloctx, LLVM.at_end(LLVM.BasicBlock(API.EnzymeGradientUtilsAllocationBlock(gutils))))

    current_bb = B.insert_block
    fn = current_bb.parent
    world = enzyme_world()

    mode = get_mode(gutils)

    @assert ami !== nothing
    target = DefaultCompilerTarget()
    params = PrimalCompilerParams(mode)
    interp = GPUCompiler.get_interpreter(
        CompilerJob(ami, CompilerConfig(target, params; kernel = false), world),
    )
    mod = orig.parent.parent.parent

    # The tape type comes from the augmented primal's return type. Take it
    # from the inference that produces the code `invoke_codegen!` calls.
    aug_RT = native_return_type(mod, ami, world)
    if aug_RT === nothing
        aug_RT = return_type(interp, ami)
    end
    aug_RT = aug_RT::Type
    if kwtup !== nothing && kwtup <: Duplicated
        mi, _ = enzyme_custom_extract_mi(orig)
        bt = GPUCompiler.backtrace(orig)
        msg2 = sprint(Base.Fix2(Base.show_backtrace, bt))
        emit_error(B, orig, (msg2, mi, world), NonConstantKeywordArgException)
        # The reverse pass reads the cached arguments from the tape before it
        # reaches this check, so they must still be passed to it.
        if !forward || length(byval_tapes) == 0
            return C_NULL
        end
        tapeV = LLVM.UndefValue(LLVM.StructType(LLVM.LLVMType[v.value_type for v in byval_tapes]))
        for (i, v) in enumerate(byval_tapes)
            tapeV = LLVM.insert_value!(B, tapeV, v, i - 1)
        end
        return tapeV.ref
    end

    rev_TT = nothing

    TapeT = Nothing


    if (
            aug_RT <: EnzymeRules.AugmentedReturn ||
                aug_RT <: EnzymeRules.AugmentedReturnFlexShadow
        ) &&
            !(aug_RT isa UnionAll) &&
            !(aug_RT isa Union) &&
            !(aug_RT === Union{})
        TapeT = EnzymeRules.tape_type(aug_RT)
    elseif (
            aug_RT <: EnzymeRules.AugmentedReturn ||
                aug_RT <: EnzymeRules.AugmentedReturnFlexShadow
        ) && is_sret_union(aug_RT)
        TapeT = sret_union_tape_type(aug_RT)
    elseif (aug_RT isa UnionAll) &&
            (aug_RT <: EnzymeRules.AugmentedReturn) && hasfield(typeof(aug_RT.body), :name) &&
            aug_RT.body.name == EnzymeCore.EnzymeRules.AugmentedReturn.body.body.body.name
        if aug_RT.body.parameters[3] isa TypeVar
            TapeT = aug_RT.body.parameters[3].ub
        else
            TapeT = Any
        end
    elseif (aug_RT isa UnionAll) &&
            (aug_RT <: EnzymeRules.AugmentedReturnFlexShadow) && hasfield(typeof(aug_RT.body), :name) &&
            aug_RT.body.name ==
            EnzymeCore.EnzymeRules.AugmentedReturnFlexShadow.body.body.body.name
        if aug_RT.body.parameters[3] isa TypeVar
            TapeT = aug_RT.body.parameters[3].ub
        else
            TapeT = Any
        end
    else
        TapeT = Any
    end

    llvmf = nothing
    applicablefn = true

    final_mi = nothing

    if forward
        llvmf = invoke_codegen!(mode, mod, ami, true)
        @assert llvmf !== nothing
        rev_RT = nothing
        final_mi = ami
    else
        tt = copy(activity)
        if isKWCall
            popfirst!(tt)
            @assert kwtup !== nothing
            insert!(tt, 1, kwtup)
            insert!(tt, 2, Core.typeof(EnzymeRules.reverse))
            insert!(tt, 3, C)
            insert!(tt, 5, RT <: Active ? (width == 1 ? RT : NTuple{Int(width), RT}) : TypeEgal{RT})
            insert!(tt, 6, TapeT)
        else
            @assert kwtup === nothing
            insert!(tt, 1, C)
            insert!(tt, 3, RT <: Active ? (width == 1 ? RT : NTuple{Int(width), RT}) : TypeEgal{RT})
            insert!(tt, 4, TapeT)
        end
        rev_TT = Tuple{tt...}

        functy = if isKWCall
            rkwfunc = typeof(Core.kwfunc(EnzymeRules.reverse))
        else
            typeof(EnzymeRules.reverse)
        end

        @safe_debug "Applying custom reverse rule" TT = rev_TT, functy = functy
        rmi = rule_methodinstance(Reverse, functy, rev_TT, world)

        if rmi === nothing
            rev_TT = Tuple{typeof(world), functy, rev_TT.parameters...}
            rmi = my_methodinstance(Reverse, typeof(custom_rule_method_error), rev_TT, world)
            pushfirst!(args, LLVM.ConstantInt(world))
            rev_RT = Union{}
            applicablefn = false
        else
            rev_RT = native_return_type(mod, rmi, world)
            if rev_RT === nothing
                rev_RT = return_type(interp, rmi)
            end
        end

        rmi = rmi::Core.MethodInstance
        rev_RT = rev_RT::Type
        llvmf = invoke_codegen!(mode, mod, rmi, true)
        final_mi = rmi
    end

    needsTape = !isghostty(TapeT) && !Core.Compiler.isconstType(TapeT)

    tapeV = C_NULL
    if forward
        if length(byval_tapes) == 0
            if needsTape
                tapeV = LLVM.UndefValue(convert(LLVMType, TapeT; allow_boxed = true)).ref
            else
                tapeV = C_NULL
            end
        else
            tapetys = LLVM.LLVMType[]
            for v in byval_tapes
                push!(tapetys, v.value_type)
            end
            if needsTape
                jltapeType = convert(LLVMType, TapeT; allow_boxed = true)
                push!(tapetys, jltapeType)
            end
            tapeV = LLVM.UndefValue(LLVM.StructType(tapetys))
            for (i, v) in enumerate(byval_tapes)
                tapeV = LLVM.insert_value!(B, tapeV, v, i - 1)
            end
            tapeV = tapeV.ref
        end
    elseif tape isa LLVM.Value && length(byval_tapes) != 0
        if needsTape
            @assert length(tape.value_type.elements) == length(byval_tapes) + 1
            tape = extract_value!(B, tape, length(byval_tapes))
        else
            tape = nothing
        end
    end

    # if !forward
    #     argTys = copy(activity)
    #     if RT <: Active
    #         if width == 1
    #             push!(argTys, RealRt)
    #         else
    #             push!(argTys, NTuple{RealRt, (Int)width})
    #         end
    #     end
    #     push!(argTys, tapeType)
    #     llvmf = nested_codegen!(mode, mod, rev_func, Tuple{argTys...}, world)
    # end

    orig_swiftself = has_swiftself(orig.called_operand)
    gcstack_arg = has_gcstack_arg(llvmf)

    miRT = enzyme_custom_extract_mi(llvmf)[2]
    _, sret, returnRoots0 = get_return_info(miRT)
    returnRoots = returnRoots0
    sret_union = is_sret_union(miRT)

    if sret_union
        @assert sret !== nothing
        # Since julia#55045 a split union also has return roots.
        @assert UNION_INLINE_ROOTS || returnRoots === nothing
    end

    if !forward
        funcTy = rev_TT.parameters[isKWCall ? 4 : 2]
        if needsTape
            @assert tape isa LLVM.Value
            tape_idx = 1

            if kwtup !== nothing && !isghostty(kwtup)
                tape_idx += 1
                if inline_roots_type(kwtup) != 0
                    tape_idx += 1
                end
            end

            if !isghostty(funcTy)
                tape_idx += 1
                if inline_roots_type(funcTy) != 0
                    tape_idx += 1
                end
            end

            if !applicablefn
                tape_idx += 1
            end

            trueidx = tape_idx +
                (sret !== nothing) +
                (returnRoots !== nothing) +
                gcstack_arg

            if (RT <: Active)
                trueidx += 1
                if inline_roots_type(RT) != 0
                    trueidx += 1
                end
            end

            innerTy = llvmf.parameters[trueidx].value_type
            tape_al = nothing
            if innerTy != tape.value_type
                if isabstracttype(TapeT) ||
                        TapeT isa UnionAll ||
                        TapeT == Tuple ||
                        TapeT.layout == C_NULL ||
                        TapeT == Array
                    msg = sprint() do io
                        println(
                            io,
                            "Enzyme : mismatch between innerTy $innerTy and tape type $(tape.value_type)",
                        )
                        println(io, "tape_idx=", tape_idx)
                        println(io, "true_idx=", trueidx)
                        println(io, "isKWCall=", isKWCall)
                        println(io, "kwtup=", kwtup)
                        println(io, "funcTy=", funcTy)
                        println(io, "isghostty(funcTy)=", isghostty(funcTy))
                        println(io, "miRT=", miRT)
                        println(io, "sret=", sret)
                        println(io, "returnRoots=", returnRoots)
                        println(io, "gcstack_arg=", gcstack_arg)
                        println(io, "RT=", RT)
                        println(io, "rev_RT=", rev_RT)
                        println(io, "applicablefn=", applicablefn)
                        println(io, "tape=", tape)
                        println(io, "llvmf=", string(llvmf.function_type))
                        println(io, "TapeT=", TapeT)
                        println(io, "mi=", mi)
                        println(io, "ami=", ami)
                        println(io, "rev_TT =", rev_TT)
                    end
                    throw(AssertionError(msg))
                end
                llty = convert(LLVMType, TapeT; allow_boxed = true)

                # The rule takes the tape by reference as readonly nocapture, so
                # the tape goes in a stack slot, like every argument. On 1.12+
                # the tracked pointers go through a rooted array, and the slot
                # holds the layout with the pointer fields stripped.
                tape_roots = inline_roots_type(TapeT)
                if tape_roots != 0
                    tape_al = create_rooted_array(alloctx, tape_roots)
                    extract_roots_from_value!(B, tape, tape_al)
                    llty_foralloca = strip_tracked_pointers(llty)
                    al = alloca!(alloctx, llty_foralloca, "tape.$TapeT")
                    extract_nonjlvalues_into!(B, llty, al, tape)
                else
                    llty_foralloca = llty
                    al = alloca!(alloctx, llty, "tape.$TapeT")
                    store!(B, tape, al)
                end
                tape = addrspacecast!(B, al, LLVM.PointerType(llty_foralloca, Derived))
            end
            insert!(args, tape_idx, tape)
            if tape_al !== nothing
                insert!(args, tape_idx + 1, tape_al)
            end
        end
        if RT <: Active
            nRT = if width == 1
                RT
            else
                NTuple{Int(width), RT}
            end

            llty = convert(LLVMType, nRT)

            active_roots = inline_roots_type(RT)

            ral = nothing

            if API.EnzymeGradientUtilsGetDiffeType(gutils, orig, false) == API.DFT_OUT_DIFF #=isforeign=#
                @assert active_roots == 0
                val = LLVM.Value(API.EnzymeGradientUtilsDiffe(gutils, orig, B))
                API.EnzymeGradientUtilsSetDiffe(gutils, orig, LLVM.null(val.value_type), B)
            else
                llety = convert(LLVMType, eltype(RT); allow_boxed = true)
                if active_roots != 0
                    msg2 = "Unimplemented in 1.12 (use 1.10 or 1.11): Active Return with rooted types, RT=$RT"
                    emit_error(B, orig, (msg2, final_mi, world), CallingConventionMismatchError{Cstring})
                    return tapeV
                end
                # The return value is in the `sret` operand. Julia does not pass a function
                # of type `Type{T}` as an argument, but `isghostty` is false for this type.
                # Thus find the operand through its attribute.
                sret_idx = sret_operand_index(orig)
                if sret_idx === nothing
                    sret_idx = 1 + !isghostty(funcTy) + orig_swiftself
                end
                @assert !is_constant_value(gutils, orig.operands[sret_idx]) "Handle constant RT, but active roots"
                ptr_val = invert_pointer(gutils, orig.operands[sret_idx], B)

                if active_roots != 0
                    ptr_val = nullify_rooted_values!(ptr_val, B) # TODO this should be fwdB
                    @assert !is_constant_value(gutils, orig.operands[sret_idx + 1])
                    roots_ty = convert(LLVMType, AnyArray(width * active_roots))
                    ral = create_rooted_array(alloctx, width * active_roots)
                    rptr_val = invert_pointer(gutils, orig.operands[sret_idx + 1], B)
                    rptr_val = lookup_value(gutils, rptr_val, B)
                    # TODO actually cache the roots in the forward for use in the reverse here
                    for idx in 1:width
                        ev = (width == 1) ? rptr_val : extract_value!(B, rptr_val, idx - 1)
                        ld = load!(B, roots_ty, ev, "rules_active_roots_nonzero")
                        pv = gep!(B, T_prjlvalue, ral, [LLVM.ConstantInt(Int32((idx - 1) * active_roots))])
                        store!(B, ld, pv)
                    end
                end

                shadow_type = LLVM.LLVMType(API.EnzymeGetShadowType(width, llety))
                ptr_val = lookup_value(gutils, ptr_val, B)
                val = UndefValue(shadow_type)
                for idx in 1:width
                    ev = (width == 1) ? ptr_val : extract_value!(B, ptr_val, idx - 1)
                    ld = load!(B, llety, ev, "rules_shadow_ex_$(idx)_")
                    extract_nonjlvalues_into!(B, llety, ev, LLVM.null(llety))
                    val = (width == 1) ? ld : insert_value!(B, val, ld, idx - 1)
                end
            end

            al0 = al = emit_allocobj!(B, nRT, "activeRT.$RT")
            al = bitcast!(B, al, LLVM.PointerType(llty, al.value_type.addrspace))
            al = addrspacecast!(B, al, LLVM.PointerType(llty, Derived))

            if width == 1
                ptr = inbounds_gep!(
                    B,
                    llty,
                    al,
                    [
                        LLVM.ConstantInt(LLVM.IntType(64), 0),
                        LLVM.ConstantInt(LLVM.IntType(32), 0),
                    ],
                )
            else
                llety = convert(LLVMType, eltype(RT); allow_boxed = true)
                pty = LLVM.LLVMType(API.EnzymeGetShadowType(width, llety))
                ptr = bitcast!(B, al, LLVM.PointerType(pty, Derived))
            end
            store!(B, val, ptr)

            if active_roots == 0 && any_jltypes(llty)
                emit_writebarrier!(B, get_julia_inner_types(B, al0, val))
            end

            active_idx = 1

            if kwtup !== nothing && !isghostty(kwtup)
                active_idx += 1
                if inline_roots_type(kwtup) != 0
                    active_idx += 1
                end
            end

            if !isghostty(funcTy)
                active_idx += 1
                if inline_roots_type(funcTy) != 0
                    active_idx += 1
                end
            end

            if !applicablefn
                active_idx += 1
            end

            insert!(args, active_idx, al)

            if ral !== nothing
                insert!(args, active_idx + 1, ral)
            end

        end
    end

    if gcstack_arg
        pushfirst!(args, reinsert_gcmarker!(fn, B))
    end

    if sret !== nothing
        sret_lty, esret = if sret_union
            LLVM.ArrayType(LLVM.Int8Type(), union_alloca_type(miRT)), miRT
        else
            convert(LLVMType, eltype(sret)), eltype(sret)
        end

        sret_lty_foralloca = if VERSION >= v"1.12" && returnRoots !== nothing
            strip_tracked_pointers(sret_lty)
        else
            sret_lty
        end
        sret = alloca!(alloctx, sret_lty_foralloca)
        if sret_union
            # The rule stores each member with the alignment of its type.
            LLVM.alignment!(sret, union_alloca_info(miRT)[2])
        end
        sret.metadata["enzymejl_allocart"] = MDNode(LLVM.Metadata[MDString(string(convert(UInt, unsafe_to_pointer(esret))))])
        pushfirst!(args, sret)
        if returnRoots !== nothing
            returnRoots = alloca!(alloctx, convert(LLVMType, eltype(returnRoots)))
            insert!(args, 2, returnRoots)
        else
            returnRoots = nothing
        end
    else
        sret = nothing
    end

    if length(args) != length(llvmf.parameters)
        bt = GPUCompiler.backtrace(orig)
        msg2 = sprint() do io
            if startswith(llvmf.name, "japi3") || startswith(llvmf.name, "japi1") || startswith(llvmf.name, "jlcapi")
                Base.println(io, "Function uses the japi/jlcapi convention, which is not supported yet: ", llvmf.name)
            else
                Base.println(io, "args = ", args)
                Base.println(io, "llvmf = ", string(llvmf))
                Base.println(io, "value_type(llvmf) = ", string(llvmf.value_type))
                Base.println(io, "orig = ", string(orig))
                Base.println(io, "isKWCall = ", string(isKWCall))
                Base.println(io, "kwtup = ", string(kwtup))
                Base.println(io, "augprimal_TT = ", string(augprimal_TT))
                Base.println(io, "rev_TT = ", string(rev_TT))
                Base.println(io, "fn = ", string(fn))
                Base.println(io, "sret = ", string(sret))
                Base.println(io, "returnRoots = ", string(returnRoots))
            end
            Base.show_backtrace(io, bt)
        end
        emit_error(B, orig, (msg2, final_mi, world), CallingConventionMismatchError{Cstring})
        return tapeV
    end


    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    for i in 1:length(args)
        party = llvmf.parameters[i].value_type
        if args[i].value_type != party
            if party == T_prjlvalue
                while true
                    if isa(args[i], LLVM.BitCastInst)
                        args[i] = args[i].operands[1]
                        continue
                    end
                    if isa(args[i], LLVM.AddrSpaceCastInst)
                        args[i] = args[i].operands[1]
                        continue
                    end
                    break
                end
            end
        end

        if args[i].value_type == party
            continue
        end
        # Fix calling convention within julia that Tuple{Float,Float} ->[2 x float] rather than {float, float}
        function msg(io)
            println(io, string(llvmf))
            println(io, "args = ", args)
            println(io, "i = ", i)
            println(io, "args[i] = ", args[i])
            return println(io, "party = ", party)
        end
        args[i] = calling_conv_fixup(
            B,
            args[i],
            party,
            LLVM.UndefValue(party),
            Cuint[],
            Cuint[],
            msg,
        )
    end

    res = LLVM.call!(B, llvmf.function_type, llvmf, args)
    ncall = res
    debug_from_orig!(gutils, res, orig)

    res.callconv = llvmf.callconv
    copy_abi_attrs!(res, llvmf)

    hasNoRet = haskey(llvmf.function_attributes, :noreturn)

    if hasNoRet
        return tapeV
    end

    sret_union_tape = nothing

    if sret_union && forward

        ShadT = RealRt
        if width != 1
            ShadT = NTuple{Int(width), RealRt}
        end
        ST = EnzymeRules.AugmentedReturn{
            needsPrimal ? RealRt : Nothing,
            needsShadowJL ? ShadT : Nothing,
            TapeT,
        }
        if ST != EnzymeRules.augmented_rule_return_type(C, RT, TapeT)
            throw(AssertionError("Unexpected augmented rule return computation\nST = $ST\nER = $(EnzymeRules.augmented_rule_return_type(C, RT, TapeT))\nC = $C\nRT = $RT\nTapeT = $TapeT"))
        end
        if !(aug_RT <: EnzymeRules.AugmentedReturnFlexShadow) && !(
                aug_RT <: EnzymeRules.AugmentedReturn{
                    needsPrimal ? RealRt : Nothing,
                    needsShadowJL ? ShadT : Nothing,
                }
            )

            bt = GPUCompiler.backtrace(orig)
            msg2 = sprint(Base.Fix2(Base.show_backtrace, bt))
            emit_error(B, orig, (msg2, ami, world), AugmentedRuleReturnError{C, RT, aug_RT})
            return tapeV
        end

        if ST != EnzymeRules.augmented_rule_return_type(C, RT, TapeT)
            throw(AssertionError("Unexpected augmented rule return computation\nST = $ST\nER = $(EnzymeRules.augmented_rule_return_type(C, RT, TapeT))\nC = $C\nRT = $RT\nTapeT = $TapeT"))
        end

        cur = nothing
        cur_size = nothing
        # A singleton tape, such as `nothing`, is its instance and must not
        # be allocated: `tape === nothing` compares identities.
        T_int1 = LLVM.Int1Type()
        cur_singleton = nothing
        cur_singleton_val = nothing
        any_singleton = false

        counter = 1

        idxv = union_unboxed_selector!(B, res)

        function inner(@nospecialize(aug_RT::Type))
            jlrettype = EnzymeRules.tape_type(aug_RT)
            if sret_union_tape_bitsunion(jlrettype)
                # The tape is the component of the isbits union that its selector names.
                m_ty, m_size, m_singleton, m_singleton_val =
                    bitsunion_tape_select!(B, sret, Int(fieldoffset(aug_RT, 3)), jlrettype)
                any_singleton |= any(Base.issingletontype, Base.uniontypes(jlrettype))
            else
                if deserves_argbox(jlrettype)
                    # julia#55045: the member holds a pointer to the boxed tape, which
                    # `fill_sret_union_tape!` returns. Allocate a placeholder.
                    jlrettype = UInt8
                end
                singleton = Base.issingletontype(jlrettype)
                any_singleton |= singleton
                m_ty = type_tag_to_llvm(B, jlrettype)
                m_size = LLVM.ConstantInt(sizeof(jlrettype))
                m_singleton = LLVM.ConstantInt(T_int1, singleton)
                m_singleton_val = unsafe_to_llvm(B, singleton ? jlrettype.instance : nothing)
            end

            if cur === nothing
                cur = m_ty
                cur_size = m_size
                cur_singleton = m_singleton
                cur_singleton_val = m_singleton_val
            else
                cmpv = icmp!(B, LLVM.IntPredicate.EQ, idxv, LLVM.ConstantInt(idxv.value_type, counter))
                cur = select!(B, cmpv, m_ty, cur)
                cur_size = select!(B, cmpv, m_size, cur_size)
                cur_singleton = select!(B, cmpv, m_singleton, cur_singleton)
                cur_singleton_val = select!(B, cmpv, m_singleton_val, cur_singleton_val)
            end

            counter += 1
            return
        end
        for_each_uniontype_small(inner, miRT)

        isboxed = union_return_isboxed!(B, res)
        cur = select!(B, isboxed, type_tag_to_llvm(B, UInt8), cur)
        cur_size = select!(B, isboxed, LLVM.ConstantInt(sizeof(UInt8)), cur_size)

        sret_union_tape = emit_allocobj!(B, cur, cur_size, false)
        sret_union_tape = fill_sret_union_tape!(B, sret_union_tape, sret, returnRoots, idxv, miRT)

        sret_union_tape = nthfield_if_byref!(B, isboxed, sret_union_tape, res)
        if any_singleton
            use_singleton = and!(B, cur_singleton, not!(B, isboxed))
            sret_union_tape = select!(B, use_singleton, cur_singleton_val, sret_union_tape)
        end
        if returnRoots !== nothing
            push!(res.argument_attributes[2], StringAttribute("enzymejl_returnRoots", string(length(eltype(returnRoots0).parameters[1]))))
        end

        res = sret

    elseif sret !== nothing
        sty = sret_ty(llvmf, 1)
        attr = TypeAttribute(:sret, sty)
        push!(res.argument_attributes[1], attr)
        if returnRoots !== nothing
            push!(res.argument_attributes[2], StringAttribute("enzymejl_returnRoots", string(length(eltype(returnRoots0).parameters[1]))))
        end
        if returnRoots !== nothing && VERSION >= v"1.12"
            res = recombine_value_ptr!(B, sty, sret, returnRoots; must_cache = true)
        else
            res = load!(B, sty, sret, "rules_sret_not_nothing")
            API.SetMustCache!(res)
        end
    end


    shadowV = C_NULL
    normalV = C_NULL


    if forward
        ShadT = RealRt
        if width != 1
            ShadT = NTuple{Int(width), RealRt}
        end
        ST = EnzymeRules.AugmentedReturn{
            needsPrimal ? RealRt : Nothing,
            needsShadowJL ? ShadT : Nothing,
            TapeT,
        }
        if ST != EnzymeRules.augmented_rule_return_type(C, RT, TapeT)
            throw(AssertionError("Unexpected augmented rule return computation\nST = $ST\nER = $(EnzymeRules.augmented_rule_return_type(C, RT, TapeT))\nC = $C\nRT = $RT\nTapeT = $TapeT"))
        end
        if !(aug_RT <: EnzymeRules.AugmentedReturnFlexShadow) && !(
                aug_RT <: EnzymeRules.AugmentedReturn{
                    needsPrimal ? RealRt : Nothing,
                    needsShadowJL ? ShadT : Nothing,
                }
            )

            bt = GPUCompiler.backtrace(orig)
            msg2 = sprint(Base.Fix2(Base.show_backtrace, bt))
            emit_error(B, orig, (msg2, ami, world), AugmentedRuleReturnError{C, RT, aug_RT})
            return tapeV
        end


        if aug_RT != ST
            if aug_RT <: EnzymeRules.AugmentedReturnFlexShadow
                if convert(LLVMType, EnzymeRules.shadow_type(aug_RT); allow_boxed = true) !=
                        convert(LLVMType, EnzymeRules.shadow_type(ST); allow_boxed = true)
                    emit_error(
                        B,
                        orig,
                        "Enzyme: Augmented forward pass custom rule " *
                            string(augprimal_TT) *
                            " flex shadow ABI return type mismatch, expected " *
                            string(ST) *
                            " found " *
                            string(aug_RT),
                    )
                    return tapeV
                end
                ST = EnzymeRules.AugmentedReturnFlexShadow{
                    needsPrimal ? RealRt : Nothing,
                    needsShadowJL ? EnzymeRules.shadow_type(aug_RT) : Nothing,
                    TapeT,
                }
            end
        end
        abstract = false
        if aug_RT != ST
            abs = (
                EnzymeRules.AugmentedReturn{
                    needsPrimal ? RealRt : Nothing,
                    needsShadowJL ? ShadT : Nothing,
                    T,
                } where {T}
            )
            if aug_RT <: abs
                abstract = true
            else
                @assert false
            end
        end

        resV = if abstract
            StructTy = convert(
                LLVMType,
                EnzymeRules.AugmentedReturn{
                    needsPrimal ? RealRt : Nothing,
                    needsShadowJL ? ShadT : Nothing,
                    Nothing,
                },
            )
            if StructTy != LLVM.VoidType() && sret_union && returnRoots !== nothing &&
                    CountTrackedPointers(StructTy).count > 0
                # julia#55045: the primal and the shadow come before the tape, so in
                # every member their GC pointers are the first return roots.
                recombine_value_ptr!(B, StructTy, bitcast!(B, res, LLVM.PointerType(StructTy)), returnRoots; must_cache = true, all_roots = true)
            elseif StructTy != LLVM.VoidType()
                lresV = load!(
                    B,
                    StructTy,
                    bitcast!(
                        B,
                        res,
                        LLVM.PointerType(StructTy, res.value_type.addrspace),
                    ),
                    "rules_nonvoid_struct"
                )
                API.SetMustCache!(lresV)
                lresV
            else
                res
            end
        else
            res
        end

        # The primal, and for width 1 the shadow, of an isbits union return are
        # fields of the rule result that it stores inline, as payload and selector.
        # Read them from its memory, at the offsets of `inline_union_RT`.
        inline_union_mem = nothing
        inline_union_RT = nothing
        if union_return_kind(RealRt, orig) === :inline && (needsPrimal || needsShadowJL)
            if abstract
                # `res` points to the rule result: it is boxed, or in the union buffer.
                inline_union_mem = res
                inline_union_RT = EnzymeRules.AugmentedReturn{
                    needsPrimal ? RealRt : Nothing,
                    needsShadowJL ? ShadT : Nothing,
                    Nothing,
                }
            else
                inline_union_mem = alloca!(alloctx, res.value_type)
                store!(B, res, inline_union_mem)
                inline_union_RT = aug_RT
            end
        end

        idx = 0
        if needsPrimal
            @assert !isghostty(RealRt)
            normalV = extract_value!(B, resV, idx)
            _, prim_sret, prim_roots = get_return_info(RealRt)
            if union_return_kind(RealRt, orig) === :boxed
                proots = union_return_operand(gutils, orig, B, alloctx, 2, true)
                normalV = boxed_union_value!(B, orig.value_type, normalV, proots, RealRt).ref
            elseif inline_union_mem !== nothing
                pbuf = union_return_operand(gutils, orig, B, alloctx, 1, true)
                normalV = inline_union_value!(B, orig.value_type, inline_union_mem, fieldoffset(inline_union_RT, 1), pbuf, RealRt).ref
            elseif prim_sret !== nothing
                val = new_from_original(gutils, orig.operands[1 + orig_swiftself])

                if prim_roots !== nothing && VERSION >= v"1.12"
                    extract_nonjlvalues_into!(B, normalV.value_type, val, normalV)

                    rval = new_from_original(gutils, orig.operands[2 + orig_swiftself])

                    extract_roots_from_value!(B, normalV, rval)
                else
                    store!(B, normalV, val)
                end
            else
                @assert normalV.value_type == orig.value_type
                normalV = normalV.ref
            end
            idx += 1
        end
        if needsShadow
            if needsShadowJL
                @assert !isghostty(RealRt)
                shadowV = extract_value!(B, resV, idx)
                _, prim_sret, prim_roots = get_return_info(RealRt)
                if union_return_kind(RealRt, orig) === :boxed
                    droots = union_return_operand(gutils, orig, B, alloctx, 2, false)
                    shadowV = boxed_union_shadow!(B, orig.value_type, shadowV, droots, RealRt, width).ref
                elseif inline_union_mem !== nothing
                    dbuf = union_return_operand(gutils, orig, B, alloctx, 1, false)
                    if width == 1
                        shadowV = inline_union_value!(B, orig.value_type, inline_union_mem, fieldoffset(inline_union_RT, 2), dbuf, RealRt).ref
                    else
                        # The `NTuple` of shadows is not concrete: the rule result holds
                        # it as a GC pointer, and the tuple holds each shadow boxed.
                        dtup = if abstract
                            # The tuple is the only GC pointer of `resV`, which has no tape.
                            only_tracked_field!(B, resV)
                        else
                            T_int8 = LLVM.Int8Type()
                            T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
                            dtupp = gep!(B, T_int8, bitcast!(B, inline_union_mem, LLVM.PointerType(T_int8)), LLVM.Value[LLVM.ConstantInt(LLVM.Int64Type(), fieldoffset(inline_union_RT, 2))])
                            load!(B, T_prjlvalue, bitcast!(B, dtupp, LLVM.PointerType(T_prjlvalue)))
                        end
                        shadowV = inline_union_shadow!(B, orig.value_type, dtup, dbuf, RealRt, width).ref
                    end
                elseif prim_sret !== nothing
                    dval = if is_constant_value(gutils, orig.operands[1 + orig_swiftself])
                        @assert prim_roots !== nothing && VERSION >= v"1.12"
                        @assert !is_constant_value(gutils, orig.operands[2 + orig_swiftself])
                        nothing
                    else
                        invert_pointer(gutils, orig.operands[1 + orig_swiftself], B)
                    end

                    droots = if prim_roots !== nothing && VERSION >= v"1.12"
                        @assert !is_constant_value(gutils, orig.operands[2 + orig_swiftself])
                        invert_pointer(gutils, orig.operands[2 + orig_swiftself], B)
                    end

                    for idx in 1:width
                        to_store =
                            (width == 1) ? shadowV : extract_value!(B, shadowV, idx - 1)


                        if prim_roots !== nothing && VERSION >= v"1.12"
                            if !is_constant_value(gutils, orig.operands[1 + orig_swiftself])
                                store_ptr = (width == 1) ? dval : extract_value!(B, dval, idx - 1)
                                extract_nonjlvalues_into!(B, to_store.value_type, store_ptr, to_store)
                            end

                            rval = (width == 1) ? droots : extract_value!(B, droots, idx - 1)

                            extract_roots_from_value!(B, to_store, rval)
                        else
                            @assert dval !== nothing
                            store_ptr = (width == 1) ? dval : extract_value!(B, dval, idx - 1)
                            store!(B, to_store, store_ptr)
                        end
                    end
                    shadowV = C_NULL
                else
                    shadowV = batched_shadow!(B, shadowV, orig.value_type, width)
                    @assert shadowV.value_type == shadowType
                    shadowV = shadowV.ref
                end
                idx += 1
            end
        end
        if needsTape

            tapeV0 = if sret_union
                sret_union_tape
            elseif abstract
                emit_nthfield!(B, res, LLVM.ConstantInt(2))
            elseif TapeT isa Union && Base.isbitsunion(TapeT)
                # The struct holds the tape inline as payload and selector.
                box_inline_union!(B, alloctx, res, Int(fieldoffset(aug_RT, 3)), TapeT)
            elseif inline_union_mem !== nothing
                # An inline union field is more than one element of `res`, so `idx`
                # is not the element of the tape. The tape is the last field.
                extract_value!(B, res, length(LLVM.elements(res.value_type)) - 1)
            else
                extract_value!(B, res, idx)
            end
            if length(byval_tapes) == 0
                tapeV = tapeV0.ref
            else
                tapeV = insert_value!(B, LLVM.Value(tapeV), tapeV0, length(byval_tapes)).ref
            end
            idx += 1
        end
    else
        Tys = (
            A <: Active ? (width == 1 ? eltype(A) : NTuple{Int(width), eltype(A)}) : Nothing for A in activity[(2 + isKWCall):end]
        )
        ST = Tuple{Tys...}
        if rev_RT != ST
            bt = GPUCompiler.backtrace(orig)
            msg2 = sprint(Base.Fix2(Base.show_backtrace, bt))
            emit_error(B, orig, (msg2, rmi, world), ReverseRuleReturnError{C, Tuple{activity[(2 + isKWCall):end]...}, rev_RT})
            return tapeV
        end
        if length(actives) >= 1 &&
                !isa(res.value_type, LLVM.StructType) &&
                !isa(res.value_type, LLVM.ArrayType)
            GPUCompiler.@safe_error "Shadow arg calling convention mismatch found return ",
                res
            return tapeV
        end

        idx = 0
        dl = string(orig.parent.parent.parent.datalayout)
        Tys2 = (eltype(A) for A in activity[(2 + isKWCall):end] if A <: Active)
        seen = TypeTreeTable()
        for (v, Ty) in zip(actives, Tys2)
            TT = typetree_in_world(world, Ty, ctx, dl, seen)
            Typ = C_NULL
            ext = extract_value!(B, res, idx)
            shadowVType = LLVM.LLVMType(API.EnzymeGetShadowType(width, v.value_type))
            if ext.value_type != shadowVType
                size = sizeof(Ty)
                align = Base.datatype_alignment(Ty)
                premask = C_NULL
                API.EnzymeGradientUtilsAddToInvertedPointerDiffeTT(
                    gutils,
                    orig,
                    C_NULL,
                    TT,
                    size,
                    v,
                    ext,
                    B,
                    align,
                    premask,
                )
            else
                @assert ext.value_type == shadowVType
                API.EnzymeGradientUtilsAddToDiffe(gutils, v, ext, B, Typ)
            end
            idx += 1
        end

        for (ptr_val, argTyp, refal) in mixeds
            RefTy = argTyp
            if width != 1
                RefTy = NTuple{Int(width), RefTy}
            end
            curs = load!(B, convert(LLVMType, RefTy), refal, "rules_mixed_prestore")

            for idx in 1:width
                evp = (width == 1) ? ptr_val : extract_value!(B, ptr_val, idx - 1)
                evcur = (width == 1) ? curs : extract_value!(B, curs, idx - 1)
                store_nonjl_types!(B, evcur, evp)
            end
        end
    end

    if forward
        if shadowR != C_NULL && shadowV != C_NULL
            unsafe_store!(shadowR, shadowV)
        end

        # Delete the primal code
        if origNeedsPrimal
            unsafe_store!(normalR, normalV)
        else
            ni = new_from_original(gutils, orig)
            erase_with_placeholder(gutils, ni, orig)
        end
    end

    return tapeV
end


@register_aug function enzyme_custom_augfwd(B::LLVM.IRBuilder, orig::LLVM.CallInst, gutils::GradientUtils, normalR::Ptr{LLVM.API.LLVMValueRef}, shadowR::Ptr{LLVM.API.LLVMValueRef}, tapeR::Ptr{LLVM.API.LLVMValueRef})
    if is_constant_value(gutils, orig) &&
            is_constant_inst(gutils, orig) &&
            !has_rule(orig, gutils)
        return true
    end
    tape = enzyme_custom_common_rev(true, B, orig, gutils, normalR, shadowR, nothing) #=tape=#
    if tape != C_NULL
        unsafe_store!(tapeR, tape)
    end
    return false
end

@register_rev function enzyme_custom_rev(B::LLVM.IRBuilder, orig::LLVM.CallInst, gutils::GradientUtils, @nospecialize(tape::Union{Nothing, LLVM.Value}))
    if is_constant_value(gutils, orig) &&
            is_constant_inst(gutils, orig) &&
            !has_rule(orig, gutils)
        return
    end
    enzyme_custom_common_rev(false, B, orig, gutils, reinterpret(Ptr{LLVM.API.LLVMValueRef}, C_NULL), reinterpret(Ptr{LLVM.API.LLVMValueRef}, C_NULL), tape) #=tape=#
    return nothing
end

@register_diffuse function enzyme_custom_diffuse(orig::LLVM.CallInst, gutils::GradientUtils, @nospecialize(val::LLVM.Value), isshadow::Bool, mode::API.CDerivativeMode)
    # use default
    if is_constant_value(gutils, orig) &&
            is_constant_inst(gutils, orig) &&
            !has_rule(orig, gutils)
        return (false, true)
    end
    non_rooting_use = false
    fop = orig.called_operand::LLVM.Function
    for (i, v) in enumerate(orig.arguments)
        if v == val
            if true || !haskey(fop.parameter_attributes[i], "enzymejl_returnRoots")
                non_rooting_use = true
                break
            end
        end
    end

    # If the operand is just rooting, we don't need it and should override defaults
    if !non_rooting_use
        return (false, false)
    end

    # don't use default and always require the arg
    return (true, false)
end
