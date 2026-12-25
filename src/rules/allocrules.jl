@inline LLT_ALIGN(x::Int, sz::Int) = (((x) + (sz) - 1) & ~((sz) - 1))
function array_shadow_handler(
        B::LLVM.API.LLVMBuilderRef,
        OrigCI::LLVM.API.LLVMValueRef,
        numArgs::Csize_t,
        Args::Ptr{LLVM.API.LLVMValueRef},
        gutils::API.EnzymeGradientUtilsRef,
    )::LLVM.API.LLVMValueRef
    enzyme_ctx = enzyme_context()
    inst = LLVM.Instruction(OrigCI)
    mod = inst.parent.parent.parent
    ctx = LLVM.Value(OrigCI).context
    gutils = GradientUtils(gutils)

    legal, typ, byref = abs_typeof(inst, enzyme_ctx)
    if !legal
        throw(
            AssertionError(
                "Could not statically ahead-of-time determine allocation element type of " *
                    string(inst),
            ),
        )
    end


    b = LLVM.IRBuilder(B)
    orig = LLVM.Value(OrigCI)::LLVM.CallInst

    nm = (orig.called_operand::LLVM.Function).name

    if iszeroinit(typ)
        # If already zero init we should not need to perform the initial memset.
        # However as I have yet to actually see such a type exist in the wild, I want to see
        # what triggers it.
        throw(
            AssertionError(
                lazy"THERE IS A TYPE WHICH IS ZERO INIT ($typ)",
            ),
        )
        # Only the regular, checked version does the zero.
        if nm == "jl_alloc_genericmemory" || nm == "ijl_alloc_genericmemory"
            return C_NULL
        end
    end

    typ = eltype(typ)

    memory = nm == "jl_alloc_genericmemory" || nm == "ijl_alloc_genericmemory" || nm == "jl_alloc_genericmemory_unchecked" || nm == "ijl_alloc_genericmemory_unchecked" || nm == "julia.gc_alloc_memory"

    vals = LLVM.Value[]
    valTys = API.CValueType[]
    for i in 1:numArgs
        push!(vals, LLVM.Value(unsafe_load(Args, i)))
        push!(valTys, API.VT_Primal)
    end

    if nm == "julia.gc_alloc_memory"
        # julia.gc_alloc_memory(task, nbytes, type, length, zeroinit) (julia#63672) sets
        # the length itself, and zeroes the data when asked to. Ask for a zeroed shadow,
        # so that it needs neither a length store nor a memset.
        vals[5] = LLVM.ConstantInt(LLVM.Int1Type(), 1)
        anti = call_samefunc_with_inverted_bundles!(b, gutils, orig, vals, valTys, false) #=lookup=#
        return Base.unsafe_convert(LLVM.API.LLVMValueRef, anti)
    end

    anti = call_samefunc_with_inverted_bundles!(b, gutils, orig, vals, valTys, false) #=lookup=#

    isunboxed, elsz, al = Base.uniontype_layout(typ)

    isunion = typ isa Union

    if !isunboxed
        elsz = sizeof(Ptr{Cvoid})
        al = elsz
    else
        elsz = LLT_ALIGN(elsz, al)
    end


    arlen = nothing

    if nm == "jl_alloc_genericmemory_unchecked" || nm == "ijl_alloc_genericmemory_unchecked"
        # The unchecked allocator leaves the length for codegen to store, and
        # the GC reads it to account the malloc'd buffer. Store it before the
        # next safepoint rather than where the primal's store is mirrored.
        # The store is volatile since LLVM would otherwise remove it as dead,
        # not knowing that a GC at an intervening call reads it.
        stride = elsz + (isunboxed && isunion)
        nbytes_arg = vals[2]
        nel = if stride == 0
            LLVM.ConstantInt(nbytes_arg.value_type, 0, false)
        else
            LLVM.udiv!(b, nbytes_arg, LLVM.ConstantInt(nbytes_arg.value_type, stride, false))
        end
        ST = get_memory_struct()
        lenptr = inbounds_gep!(
            b,
            ST,
            struct_ptr!(b, anti, ST),
            LLVM.Value[LLVM.ConstantInt(Int32(0)), LLVM.ConstantInt(Int32(0))],
        )
        st = LLVM.store!(b, nel, lenptr)
        LLVM.API.LLVMSetVolatile(st, true)
    end

    nbytes = if memory
        get_memory_nbytes(b, anti, enzyme_ctx)
    else
        arlen = get_array_len(b, anti)
        tot = LLVM.mul!(b, arlen, LLVM.ConstantInt(arlen.value_type, elsz, false))

        if elsz == 1 && !isunion
            # extra byte for all julia allocated byte arrays
            tot = LLVM.add!(b, tot, LLVM.ConstantInt(tot.value_type, 1, false))
        end
        if isunion
            # an extra byte for each isbits union array element, stored after a->maxsize
            tot = LLVM.add!(b, tot, arlen)
        end
        tot
    end


    i8 = LLVM.IntType(8)
    toset = if memory
        get_memory_data(b, anti)
    else
        get_array_data(b, anti)
    end

    mcall = LLVM.memset!(b, toset, LLVM.ConstantInt(i8, 0, false), nbytes, al)

    ref::LLVM.API.LLVMValueRef = Base.unsafe_convert(LLVM.API.LLVMValueRef, anti)
    return ref
end

function register_alloc_handler!(variants, alloc_handler, free_handler)
    for variant in variants
        API.EnzymeRegisterAllocationHandler(variant, alloc_handler, free_handler)
    end
    return
end

@inline function register_alloc_rules()
    return register_alloc_handler!(
        (
            "jl_alloc_array_1d", "ijl_alloc_array_1d",
            "jl_alloc_array_2d", "ijl_alloc_array_2d",
            "jl_alloc_array_3d", "ijl_alloc_array_3d",
            "jl_new_array", "ijl_new_array",
            "jl_alloc_genericmemory", "ijl_alloc_genericmemory",
            "jl_alloc_genericmemory_unchecked", "ijl_alloc_genericmemory_unchecked",
            "julia.gc_alloc_memory",
        ),
        Enzyme.@callback_cfunction(
            array_shadow_handler,
            LLVM.API.LLVMValueRef,
            (
                LLVM.API.LLVMBuilderRef,
                LLVM.API.LLVMValueRef,
                Csize_t,
                Ptr{LLVM.API.LLVMValueRef},
                API.EnzymeGradientUtilsRef,
            )
        ),
        C_NULL
    )
end
