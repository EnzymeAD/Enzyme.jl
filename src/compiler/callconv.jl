# Calling natively compiled Julia code from a differentiated module.
#
# Julia lets a caller compile a MethodInstance with its native interpreter and
# JIT and read back the entry points of the compiled code (on 1.12 through the
# compiler API, earlier through `jl_compile_method_internal`). The functions
# here derive the signature Julia's codegen gives that entry point
# (`get_specsig_function`), declare it in an LLVM
# module bound to its address, and decide, per inlining annotation, whether
# a function reaches the module that way or is emitted into it by
# `nested_codegen!`. The custom rule handlers are the first users
# (`invoke_codegen!`), and nested differentiation gets the emitted bodies it
# needs from `materialize_native_invokes!`.

"""
    copy_abi_attrs!(call::LLVM.CallInst, fn::LLVM.Function)

Copy the `zeroext`, `signext` and `swiftself` parameter attributes of `fn` to
the call site `call`. `restore_lookups` replaces the callee with a constant
address, after which only the call site's attributes describe the convention
the callee expects: the extension of a small integer argument, and the
register `pgcstack` goes in. A target without the swift calling convention
takes `pgcstack` as a plain parameter, which carries no attribute to copy.
"""
function copy_abi_attrs!(call::LLVM.CallInst, fn::LLVM.Function)
    zeroext = :zeroext
    signext = :signext
    for i in 1:length(fn.parameters)
        for attr in collect(fn.parameter_attributes[i])
            if attr isa EnumAttribute && (attr.kind == zeroext || attr.kind == signext || attr.kind == swiftself_kind)
                push!(call.argument_attributes[i], attr)
            end
        end
    end
    return nothing
end

@static if VERSION >= v"1.12-"
    function read_jit_gcstack_arg()::Bool
        off = fieldoffset(Base.CodegenParams, Base.fieldindex(Base.CodegenParams, :gcstack_arg))
        return unsafe_load(Ptr{Cint}(cglobal(:jl_default_cgparams) + off)) != 0
    end
    const jit_gcstack_arg_once = Base.OncePerProcess{Bool}(read_jit_gcstack_arg)
else
    # Before 1.12 `jl_default_cgparams` is not exported. The JIT of 1.10
    # and 1.11 always passes `pgcstack` as an argument.
    jit_gcstack_arg_once() = true
end

"""
    jit_gcstack_arg() -> Bool

Say if Julia's JIT passes `pgcstack` as an argument to compiled code. The
JIT compiles with `jl_default_cgparams`, so read its `gcstack_arg` field.
The `Base.CodegenParams` mirror gives the field offset. The value is a
process constant, so read it once and cache it.
"""
jit_gcstack_arg()::Bool = jit_gcstack_arg_once()

"""
    jit_uses_swiftcc() -> Bool

Say if Julia's codegen uses the swift calling convention on this target.
LLVM does not support the convention on RISC-V, so Julia turns it off there
(`jl_codegen_output_t::use_swiftcc`). With the convention on, and
[`jit_gcstack_arg`](@ref) set, the `pgcstack` parameter gets the
`swiftself` attribute; without it, `pgcstack` keeps its place in the
signature but carries no attribute and the function keeps the C calling
convention.
"""
jit_uses_swiftcc()::Bool = !startswith(string(Sys.ARCH), "riscv")

"""
    module_targets_host(mod) -> Bool

Say if `mod` targets the machine this process runs on. Compare the
architecture component of the module's target triple with the host triple
(`Sys.MACHINE`) and with `Sys.ARCH`. The two spellings can differ: Darwin
writes `arm64` where `Sys.ARCH` says `aarch64`.
"""
function module_targets_host(mod::LLVM.Module)::Bool
    arch = first(split(mod.triple, '-'))
    return arch == first(split(Sys.MACHINE, '-')) || arch == string(Sys.ARCH)
end

"""
    specsig(mi, RT; gcstack_arg = jit_gcstack_arg()) -> (retty, params, param_attrs)

Derive the signature Julia's codegen (`get_specsig_function`) gives the
specialized entry of the function `mi` with return type `RT`. The parameter
order is `[sret][return roots][pgcstack] args...`.

The return:

- A return that deserves an `sret` becomes a leading pointer parameter with
  the `sret` attribute. On 1.12+ the buffer holds the layout with the
  tracked pointers stripped, and the tracked pointers go through the
  return-roots parameter.
- A small `Union` return gets its byte buffer as the leading pointer
  parameter, and the function returns `{boxed-or-null, selector}`. Since
  Julia 1.14 (julia#55045) members may hold GC pointers, which go through a
  return-roots parameter after the buffer.
- A boxed return is a tracked pointer.
- Every other return keeps the value's LLVM type.

The arguments:

- Ghost arguments and constant types are omitted (`isconstType`:
  `TypeEgal{T}` on Julia 1.14+, `Type{T}` before).
- Boxed arguments are tracked pointers.
- Aggregates go by reference in the derived address space. On 1.12+ a
  pointer to their inline roots follows.
- Scalars go by value.

With `gcstack_arg` set, `pgcstack` follows the return parameters, with the
`swiftself` attribute where [`jit_uses_swiftcc`](@ref) holds. It always
carries the `gcstack` string attribute, as Julia 1.13 writes, so that
[`gcstack_arg_index`](@ref) finds it on a target without the convention
too. Pass `false` to model a function compiled without `pgcstack`, as
`nested_codegen!` emits.

`classify_arguments`, `get_return_info` and `enzyme_custom_setup_args`
follow the same rules, so the derived signature matches the arguments
the rule handlers in `customrules.jl` pass.
"""
function specsig(mi::Core.MethodInstance, @nospecialize(RT::Type); gcstack_arg::Bool = jit_gcstack_arg())
    T_void = LLVM.VoidType()
    T_int8 = LLVM.Int8Type()
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_pgcstack = LLVM.PointerType(LLVM.PointerType(LLVM.PointerType(T_jlvalue)))

    params = LLVMType[]
    param_attrs = Vector{LLVM.Attribute}[]

    rt, sret, returnRoots = get_return_info(RT)
    if sret !== nothing
        if is_sret_union(RT)
            push!(params, LLVM.PointerType(LLVM.ArrayType(T_int8, union_alloca_type(RT))))
            push!(param_attrs, LLVM.Attribute[StringAttribute("enzymejl_sret_union_bytes", string(union_alloca_type(RT)))])
            if returnRoots !== nothing
                # julia#55045: the roots of a member with GC pointers follow the buffer.
                push!(params, LLVM.PointerType(convert(LLVMType, eltype(returnRoots))))
                push!(param_attrs, LLVM.Attribute[EnumAttribute(:noalias), nocapture_attr(), EnumAttribute(:noundef)])
            end
            retty = LLVM.StructType(LLVMType[T_prjlvalue, T_int8])
        else
            # As in Julia's codegen, the sret attribute carries the full type,
            # and `recombine_value_ptr!` reads it from there. With return
            # roots, the buffer holds the layout with the tracked pointers
            # stripped.
            sret_lty = convert(LLVMType, eltype(sret))
            push!(params, LLVM.PointerType(sret_lty))
            push!(param_attrs, LLVM.Attribute[TypeAttribute(:sret, sret_lty), EnumAttribute(:noalias), nocapture_attr(), EnumAttribute(:noundef)])
            if returnRoots !== nothing
                push!(params, LLVM.PointerType(convert(LLVMType, eltype(returnRoots))))
                push!(param_attrs, LLVM.Attribute[EnumAttribute(:noalias), nocapture_attr(), EnumAttribute(:noundef)])
            end
            retty = T_void
        end
    elseif rt === Nothing
        retty = T_void
    elseif RT isa Union && rt === UInt8
        # A `Union` whose members are all ghosts returns only the selector
        # byte (the `Ghosts` return convention of `get_specsig_function`).
        retty = T_int8
    elseif rt === Any || GPUCompiler.deserves_retbox(RT)
        retty = T_prjlvalue
    else
        retty = convert(LLVMType, rt)
    end

    if gcstack_arg
        push!(params, T_pgcstack)
        attrs = LLVM.Attribute[StringAttribute("gcstack"), EnumAttribute(:nonnull)]
        if jit_uses_swiftcc()
            pushfirst!(attrs, EnumAttribute(:swiftself))
        end
        push!(param_attrs, attrs)
    end

    for T in (mi.specTypes::DataType).parameters
        kind = arg_kind(T)
        if kind === :ghost
            continue
        elseif kind === :boxed
            push!(params, T_prjlvalue)
            attrs = LLVM.Attribute[]
            if T isa DataType && !Base.isabstracttype(T) && !ismutabletype(T)
                push!(attrs, EnumAttribute(:readonly))
            end
            push!(param_attrs, attrs)
        elseif kind === :byref
            push!(params, LLVM.PointerType(convert(LLVMType, T), Derived))
            push!(param_attrs, LLVM.Attribute[EnumAttribute(:noalias), nocapture_attr(), EnumAttribute(:readonly)])
            if inline_roots_type(T) != 0
                push!(params, LLVM.PointerType(T_int8))
                push!(param_attrs, LLVM.Attribute[EnumAttribute(:noalias), nocapture_attr(), EnumAttribute(:readonly)])
            end
        else
            lty = convert(LLVMType, T)
            push!(params, lty)
            attrs = LLVM.Attribute[]
            if Base.isprimitivetype(T) && lty isa LLVM.IntegerType
                # Julia's codegen extends small integers to the register
                # width at the call site, and the callee relies on it.
                push!(attrs, EnumAttribute(T <: Signed ? "signext" : "zeroext"))
            end
            push!(param_attrs, attrs)
        end
    end

    return retty, params, param_attrs
end

"""
    deserves_argbox(T) -> Bool

Say if Julia's codegen passes a value of type `T` boxed, as a tracked
`jl_value_t*`, rather than unboxed on the stack (`deserves_argbox` in
`codegen.cpp`). Only a concrete immutable type that is a singleton, or
that Julia can allocate inline (`jl_datatype_isinlinealloc`), goes
unboxed. A struct with uninitialized fields, or one whose field layout
the GC cannot describe inline, is boxed even though `jl_type_to_llvm`
gives it an LLVM struct type.
"""
function deserves_argbox(@nospecialize(T::Type))::Bool
    T isa DataType || return true
    (Base.isconcretetype(T) && !ismutabletype(T)) || return true
    Base.issingletontype(T) && return false
    return !Base.allocatedinline(T)
end

"""
    arg_kind(T) -> Symbol

Classify an argument of type `T` as `get_specsig_function` does:
`:ghost` (omitted), `:boxed` (a tracked pointer), `:byref` (an aggregate
passed through a derived pointer, plus an inline-roots pointer when it
holds tracked pointers), or `:byval` (a scalar in a register).
"""
function arg_kind(@nospecialize(T::Type))::Symbol
    if Core.Compiler.isconstType(T)
        return :ghost
    elseif deserves_argbox(T)
        return :boxed
    elseif isghostty(T)
        return :ghost
    end
    lty = convert(LLVMType, T)
    if lty isa LLVM.StructType || lty isa LLVM.ArrayType
        return :byref
    else
        return :byval
    end
end


# Create the function `customrules.jl` calls a rule through. Shape it like
# the codegen'd rule function it replaces: the specsig, the calling
# convention, and the `enzymejl_mi` / `enzymejl_rt` attributes the rule
# handlers read. Also add the per-parameter attributes `prepare_llvm` gives
# every compiled function (`enzymejl_parmtype*`, `enzymejl_rooted_typ`,
# `enzymejl_returnRoots`). `fix_decayaddr!` recognizes root-carrying
# arguments by those markers.
function specsig_function!(mod::LLVM.Module, mi::Core.MethodInstance, @nospecialize(RT::Type), name::String, world::UInt)::LLVM.Function
    retty, params, param_attrs = specsig(mi, RT)
    fn = LLVM.Function(mod, name, LLVM.FunctionType(retty, params))
    # Julia's codegen uses the swift calling convention only when the
    # `pgcstack` parameter exists and the target supports it
    # (`get_specsig_function`).
    if jit_gcstack_arg() && jit_uses_swiftcc()
        fn.callconv = LLVM.CallConv.Swift
    end
    fattrs = fn.function_attributes
    push!(fattrs, StringAttribute("enzymejl_mi", string(convert(UInt, pointer_from_objref(mi)))))
    push!(fattrs, StringAttribute("enzymejl_rt", string(convert(UInt, unsafe_to_pointer(RT)))))
    if RT === Union{}
        push!(fattrs, EnumAttribute(:noreturn))
    end
    for (i, attrs) in enumerate(param_attrs)
        for attr in attrs
            push!(fn.parameter_attributes[i], attr)
        end
    end

    # Classify the arguments to place the per-parameter attributes.
    # `classify_arguments` also asserts that the derived signature matches
    # `mi.specTypes` as it walks them. The signature has a `pgcstack`
    # parameter only when the JIT passes one, so tell `classify_arguments`
    # the same.
    _, sret, returnRoots = get_return_info(RT)
    jlargs = classify_arguments(mi.specTypes, fn.function_type, sret !== nothing, returnRoots !== nothing, jit_gcstack_arg(), UInt64[], mi, world)
    for arg in jlargs
        if arg.cc === GPUCompiler.GHOST || arg.cc === RemovedParam
            continue
        end
        pattrs = fn.parameter_attributes[arg.codegen.i]
        push!(pattrs, StringAttribute("enzymejl_parmtype", string(convert(UInt, unsafe_to_pointer(arg.typ)))))
        if EmitTypeNames[]
            push!(pattrs, StringAttribute("enzymejl_parmtype_str", _safe_string(world, arg.typ)))
        end
        push!(pattrs, StringAttribute("enzymejl_parmtype_ref", string(UInt(arg.cc))))
        if arg.rooted_typ !== nothing
            push!(pattrs, StringAttribute("enzymejl_rooted_typ", string(convert(UInt, unsafe_to_pointer(arg.rooted_typ)))))
        end
    end
    if returnRoots !== nothing
        push!(fn.parameter_attributes[2], StringAttribute("enzymejl_returnRoots", string(return_roots_count(returnRoots))))
    end
    return fn
end

"""
    check_specsig(llvmf, mi, RT)

Throw an `AssertionError` when the signature of the emitted function `llvmf`
differs from the one [`specsig`](@ref) derives for `mi` and `RT`. The
comparison covers the return type, the parameter types, and the `sret` and
`swiftself` attributes. The other derived attributes only aid optimization
and are skipped.

`nested_codegen!` compiles without `gcstack_arg`, so the derivation takes
the presence of `pgcstack` from [`has_gcstack_arg`](@ref).
"""
function check_specsig(llvmf::LLVM.Function, mi::Core.MethodInstance, @nospecialize(RT::Type))
    retty, params, param_attrs = specsig(mi, RT; gcstack_arg = has_gcstack_arg(llvmf))
    ft = llvmf.function_type
    ok = ft.return_type == retty && ft.parameters == params
    if ok
        for (i, attrs) in enumerate(param_attrs)
            actual = collect(llvmf.parameter_attributes[i])
            for attr in attrs
                val = sret_attr_type(attr)
                if val !== nothing
                    ok &= any(actual) do a
                        av = sret_attr_type(a)
                        av !== nothing && av == val
                    end
                elseif is_swiftself_attr(attr)
                    ok &= any(is_swiftself_attr, actual)
                end
            end
        end
    end
    if !ok
        fn_name = llvmf.name
        ft_str = string(ft)
        retty_str = string(retty)
        params_str = string.(params)
        throw(
            AssertionError(
                lazy"Enzyme: the emitted function does not match the derived signature\nmi = $mi\nspecTypes = $(mi.specTypes)\nRT = $RT\nfunction = $fn_name\nemitted = $ft_str\nderived retty = $retty_str\nderived params = $params_str\n",
            ),
        )
    end
    return nothing
end

"""
    declare_native!(mod, mi, RT, specptr, name, world)

Declare the natively compiled function `mi`, with return type `RT`, in `mod`,
with the signature [`specsig`](@ref) derives. Store the entry point
`specptr` in the `enzymejl_needs_restoration` attribute. `restore_lookups`
turns that attribute into the address once the calling module is final.
"""
function declare_native!(mod::LLVM.Module, mi::Core.MethodInstance, @nospecialize(RT::Type), specptr::Ptr{Cvoid}, name::String, world::UInt)::LLVM.Function
    fn = specsig_function!(mod, mi, RT, name, world)
    push!(fn.function_attributes, StringAttribute("enzymejl_needs_restoration", string(convert(UInt, specptr))))
    # `restore_lookups` leaves the declaration symbolic until the module
    # is compiled, and `materialize_native_invokes!` finds it by this marker.
    push!(fn.function_attributes, StringAttribute("enzymejl_native_invoke"))
    return fn
end

"""
    check_emitted_specsig(mod::LLVM.Module, llvmf::LLVM.Function, mi::MethodInstance, RT::Type)

Compare the signature of `llvmf`, which Julia's codegen just emitted into
`mod` for the MethodInstance `mi` with return type `RT`, against the one
[`specsig`](@ref) derives, and throw an `AssertionError` on a difference
(see [`check_specsig`](@ref)). Only [`invoke_codegen!`](@ref) relies on
the derivation, but `prepare_llvm` checks every function Julia emits, so
the derivation meets every signature shape the differentiated code
contains and a mismatch is reported where it arises rather than as
corruption at the first native call.
"""
function check_emitted_specsig(mod::LLVM.Module, llvmf::LLVM.Function, mi::Core.MethodInstance, @nospecialize(RT::Type))
    module_targets_host(mod) || return nothing
    mi.specTypes isa DataType || return nothing
    check_specsig(llvmf, mi, RT)
    return nothing
end

"""
    native_invoke_available(mod::LLVM.Module) -> Bool

Say if functions called from `mod` may be bound to natively compiled code (see
[`invoke_codegen!`](@ref)). That binds a process address, so not during
precompilation, and only for modules that target the host.
"""
function native_invoke_available(mod::LLVM.Module)::Bool
    return !generating_output() && module_targets_host(mod)
end

function _codeinst_impl(mi::Core.MethodInstance, world::UInt)::Union{Nothing, Core.CodeInstance}
    @static if VERSION >= v"1.12-"
        CC = Core.Compiler
        # Run `NativeInterpreter` in Julia's frozen compiler world (`jl_typeinf_world`)
        # rather than the current session world, where custom `AbstractInterpreter`
        # methods (GPUCompiler, Enzyme, REPL) invalidate the sysimage `typeinf_ext`
        # specializations.
        tw = UInt(unsafe_load(cglobal(:jl_typeinf_world, Csize_t)))
        if tw == 0
            tw = ccall(:jl_get_tls_world_age, UInt, ())
        end
        interp = Enzyme._call_in_world(tw, CC.NativeInterpreter, world)::CC.NativeInterpreter
        ci = Enzyme._call_in_world(tw, CC.typeinf_ext, interp, mi, CC.SOURCE_MODE_ABI)
        ci = Enzyme._call_in_world(tw, CC.add_codeinsts_to_jit!, interp, ci, CC.SOURCE_MODE_ABI)
        return ci isa Core.CodeInstance ? ci : nothing
    else
        # The runtime's own compilation entry: infer with the native
        # interpreter, hand the result to the JIT, and return the
        # `CodeInstance` with its entry points set. When codegen fails it
        # falls back to the unspecialized code, which `native_codeinst`
        # rejects for lacking a specialized entry point.
        ci = ccall(:jl_compile_method_internal, Any, (Any, UInt), mi, world)
        return ci isa Core.CodeInstance ? ci : nothing
    end
end

"""
    codeinst(mi::MethodInstance, world::UInt) -> Union{Nothing, CodeInstance}

Infer and compile the function `mi` at `world` with Julia's native
interpreter and JIT, and return its `CodeInstance`. Return `nothing` when
inference fails. The result is cached like the one of an ordinary call,
so the function is compiled at most once per process. See
[`invoke_codegen!`](@ref) for why the native interpreter, and not
`EnzymeInterpreter`, infers the functions that are called natively.

The function is compiled for `mi` itself, without Julia's specialization
heuristics. Since julia#61997 `typeinf_ext_toplevel` first normalizes `mi`
to its compilable form, which widens a `::Type` or `@nospecialize`
argument (a rule's `TypeEgal{RT}` argument becomes a boxed `Type`). The
declaration [`declare_native!`](@ref) makes is derived from
`mi.specTypes`, so compile that signature.
"""
function codeinst(mi::Core.MethodInstance, world::UInt)::Union{Nothing, Core.CodeInstance}
    return Enzyme._invoke_current_world(
        _codeinst_impl,
        mi,
        world,
    )::Union{Nothing, Core.CodeInstance}
end

"""
    codeinst_mi(ci::CodeInstance) -> MethodInstance

The MethodInstance `ci` was compiled for.
"""
@static if VERSION >= v"1.12-"
    codeinst_mi(ci::Core.CodeInstance)::Core.MethodInstance = Core.Compiler.get_ci_mi(ci)
else
    codeinst_mi(ci::Core.CodeInstance)::Core.MethodInstance = ci.def
end

"""
    call_convention(mi::MethodInstance, ci::CodeInstance) -> Symbol

Decide from the inlining annotation how the function `mi` reaches the
calling module. `:inline` means: emit its IR into the calling module and
always-inline it. `:call` means: call its natively compiled entry point.
An `@inline` method gets `:inline`, and a `@noinline` method gets `:call`.
An unannotated method gets `:inline` exactly when Julia would inline it, as
recorded on its native `CodeInstance` `ci` (see [`codeinst`](@ref)):
the native compiler keeps the source of a method only when the method is
inlineable. A method with a constant result gets `:inline` whatever its
annotation, because Julia compiles no code for it.
"""
function call_convention(mi::Core.MethodInstance, ci::Core.CodeInstance)::Symbol
    CC = Core.Compiler
    # A constant result has no code to call: Julia serves it through the
    # constant-return trampoline, whatever the annotation says.
    CC.use_const_api(ci) && return :inline
    method = mi.def
    if method isa Method
        CC.is_declared_noinline(method) && return :call
        CC.is_declared_inline(method) && return :inline
    end
    # Before 1.12 the field is left undefined when the JIT dropped the
    # source, which it does for code it would not inline.
    isdefined(ci, :inferred) || return :call
    inferred = @atomic :monotonic ci.inferred
    inferred isa CC.MaybeCompressed && CC.is_inlineable(inferred) && return :inline
    return :call
end

"""
    native_codeinst(mod, mi, world) -> Union{Nothing, Tuple{CodeInstance, Ptr{Cvoid}}}

Return the native `CodeInstance` of the function `mi` and its specialized
entry point when [`invoke_codegen!`](@ref) binds the function, called from
`mod`, to that code. Return `nothing` when it emits the function with
`nested_codegen!` instead: where native calls are unavailable (see
[`native_invoke_available`](@ref)), and for the `:inline` convention.

Throw a `CallingConventionMismatchError` when Julia compiled the function for
a MethodInstance other than `mi`, or without a specialized entry point
(the boxed `jl_fptr_args` ABI, which Julia picks when every argument is
boxed and so is the return). The declaration is derived from
`mi.specTypes`, so the first would bind it to code with another
signature. Every rule takes an annotation, an immutable struct passed
unboxed, so Julia always gives a rule a specialized entry point. Neither
case is known to occur; an error reports the broken assumption instead
of hiding it.
"""
function native_codeinst(mod::LLVM.Module, mi::Core.MethodInstance, world::UInt)::Union{Nothing, Tuple{Core.CodeInstance, Ptr{Cvoid}}}
    (mi.specTypes isa DataType && native_invoke_available(mod)) || return nothing
    ci = codeinst(mi, world)
    ci === nothing && return nothing
    # `codeinst` compiles `mi` itself, not its normalized form, whose
    # signature would differ from `mi.specTypes`, which the declaration
    # is derived from.
    if codeinst_mi(ci) !== mi
        throw(CallingConventionMismatchError{String}("Enzyme: Julia compiled the custom rule $(mi) for the MethodInstance $(codeinst_mi(ci)). This is not expected to happen, please report it.", mi, world))
    end
    call_convention(mi, ci) === :call || return nothing
    specptr, _ = Interpreter.codeinst_entry(ci)
    if specptr == C_NULL
        # Before 1.12 the JIT does not prefer specialized signatures, and
        # gives a rule whose arguments are all boxed or ghosts only the
        # boxed `jl_fptr_args` entry. Emit such a rule instead.
        @static if VERSION < v"1.12-"
            return nothing
        end
        throw(CallingConventionMismatchError{String}("Enzyme: Julia compiled the custom rule $(mi) without a specialized entry point. This is not expected to happen, please report it.", mi, world))
    end
    return (ci, specptr)
end

"""
    native_return_type(mod::LLVM.Module, mi::MethodInstance, world::UInt) -> Union{Nothing, Type}

Return the return type of the function `mi` as its natively compiled code
has it, when [`invoke_codegen!`](@ref) binds the function, called from
`mod`, to that code. Return `nothing` when it emits the function with
`nested_codegen!` instead. The rule handlers derive the tape type and check the returned
derivatives against this type, so it must come from the inference that
produced the code they call.
"""
function native_return_type(mod::LLVM.Module, mi::Core.MethodInstance, world::UInt)::Union{Nothing, Type}
    native = native_codeinst(mod, mi, world)
    native === nothing && return nothing
    return native[1].rettype
end

"""
    invoke_codegen!(mode, mod, funcspec, alwaysinline = false)

Make the rule `funcspec` callable from `mod`.

Rules with the `:inline` convention (see [`call_convention`](@ref))
are emitted into `mod` by `nested_codegen!` and marked always-inline. Like
all code emitted into `mod`, they are inferred by `EnzymeInterpreter`.

Rules with the `:call` convention are not emitted at all. Julia's native
interpreter infers the rule, exactly as an ordinary call of it would, and
Julia's JIT compiles the resulting `CodeInstance` and its callees (see
[`codeinst`](@ref)). `declare_native!` declares the specialized
entry point in `mod`, and `restore_lookups` binds the entry's address. Such
a rule is compiled once for the whole process, shares its `CodeInstance`s
and native code with ordinary callers, and is called directly through its
specsig, without boxing or dispatch. Callers build its arguments as for an
emitted rule. A rule that Julia compiled without a specialized entry
point, or for another MethodInstance, is an error (see
[`native_codeinst`](@ref)).

The two interpreters must not mix. Code inferred by the native interpreter
has Julia's semantics: no call in it is marked for a rule,
`within_autodiff()` is `false`, and no Enzyme intrinsic (such as
`ignore_derivatives`) is left for the Enzyme pipeline to lower. Such code
is legal to *call*, because a rule body is primal code that Enzyme never
differentiates. It is not legal to emit into `mod`, where `check_ir`, the
rule handlers and the Enzyme pipeline expect `EnzymeInterpreter` output
and its `enzymejl_*` attributes. Hence a natively called rule reaches
`mod` only as a declaration bound to an address: it has no body that LLVM
could inline. Conversely, code inferred by `EnzymeInterpreter` must not be
handed to Julia's JIT: `within_autodiff()` is `true` there, so a rule body
that calls `ignore_derivatives` emits a call to
`__enzyme_ignore_derivatives`, which only the Enzyme pipeline resolves.

Nested differentiation is the exception to "never differentiates". When a
derivative is differentiated again, its rule calls must be
differentiated through, so they need a body. [`materialize_native_invokes!`](@ref)
gives the declarations one before the outer differentiation runs.

Every rule is emitted by `nested_codegen!` where the call ABI does not exist
(see [`native_invoke_available`](@ref)).
"""
function invoke_codegen!(
        mode::API.CDerivativeMode,
        mod::LLVM.Module,
        funcspec::Core.MethodInstance,
        alwaysinline::Bool = false,
    )::LLVM.Function
    if !(funcspec.specTypes isa DataType) || !native_invoke_available(mod)
        return nested_codegen!(mode, mod, funcspec, alwaysinline)
    end

    enzyme_ctx = enzyme_context()
    world = enzyme_ctx.world
    if haskey(enzyme_ctx.nested_cache, funcspec)
        fname = enzyme_ctx.nested_cache[funcspec]
        if haskey(mod.functions, fname)
            return mod.functions[fname]
        end
    end

    native = native_codeinst(mod, funcspec, world)
    if native === nothing
        llvmf = nested_codegen!(mode, mod, funcspec, true)
        # Emitted rules do not use the derived signature. Check it against
        # them anyway, so `specsig` stays correct for every rule shape.
        # `EnzymeInterpreter` inferred the emitted rule, so take the return
        # type from the emitted function.
        check_specsig(llvmf, funcspec, enzyme_custom_extract_mi(llvmf)[2])
        return llvmf
    end
    ci, specptr = native

    def = funcspec.def::Method
    name = "ejl_enzyme_" * GPUCompiler.safe_name(string(def.name))::String * "_" * string(convert(UInt, pointer_from_objref(funcspec)))
    fn = declare_native!(mod, funcspec, ci.rettype, specptr, name, world)

    # The native code stays valid as long as its CodeInstance does.
    push!(enzyme_ctx.edges, funcspec)
    @static if VERSION >= v"1.12-"
        push!(enzyme_ctx.edges, ci)
    end
    enzyme_ctx.nested_cache[funcspec] = name
    return fn
end

"""
    stub_primal_function!(llvmfn, mi, RT, stub_ci, enzyme_ctx)

Turn a stubbed custom-ruled primal function `llvmfn` (emitted from a
1-instruction `ReturnNode()` stub `CodeInfo` to obtain Julia's exact
specialized signature without inferring or emitting its call graph) into a
declaration tagged with `enzymejl_primal_stub`.

Active calls are replaced by the custom rule during differentiation and the
unused declaration is erased in [`lower_primal_stubs!`](@ref). Surviving
inactive calls are rewritten directly at their call sites to call the natively
compiled entry point via [`declare_native!`](@ref).
"""
function stub_primal_function!(
        llvmfn::LLVM.Function,
        mi::Core.MethodInstance,
        @nospecialize(RT::Type),
        stub_ci::Core.CodeInstance,
        enzyme_ctx::EnzymeContext,
    )
    for bb in collect(LLVM.blocks(llvmfn))
        LLVM.erase!(bb)
    end
    LLVM.API.LLVMGlobalEraseMetadata(llvmfn, LLVM.MD_dbg)
    llvmfn.linkage = LLVM.Linkage.External
    push!(llvmfn.function_attributes, StringAttribute("enzymejl_primal_stub"))

    # Julia's sret and return-roots slots are pure outputs (never read by the
    # callee). Mark them `writeonly` so Enzyme's activity analysis sees that
    # passing caller stack slots to an inactive stubbed call does not read
    # active data, matching what LLVM's FunctionAttrs infers from a real body.
    _, sret, returnRoots = get_return_info(RT)
    if sret !== nothing
        push!(llvmfn.parameter_attributes[1], EnumAttribute(:writeonly))
        if returnRoots !== nothing
            push!(llvmfn.parameter_attributes[2], EnumAttribute(:writeonly))
        end
    end

    push!(enzyme_ctx.edges, mi)
    @static if VERSION >= v"1.12-"
        push!(enzyme_ctx.edges, stub_ci)
    end
    return nothing
end

function is_rootable_alloca(@nospecialize(val::LLVM.Value), caller::LLVM.Function)::Bool
    base, offset = get_base_and_offset(val; offsetAllowed = true, inttoptr = false, addrcast = false)
    (base isa LLVM.AllocaInst && offset == 0) || return false
    return base.parent == first(caller.blocks) && base.operands[1] isa LLVM.ConstantInt
end

"""
    lower_primal_stubs!(mod, world, enzyme_ctx, keep1, keep2)

Resolve all `enzymejl_primal_stub` declarations remaining in `mod` after
differentiation (and before `post_optimize!` / `fixup_callconv!`).

Declarations whose calls were all replaced by custom rules are erased outright.
Any surviving inactive `CallInst` is rewritten in place to call the function's
natively compiled entry point via [`declare_native!`](@ref) (which carries
`enzymejl_native_invoke`, allowing outer nested differentiation to materialize
the real primal body via [`materialize_native_invokes!`](@ref)).
"""
function lower_primal_stubs!(
        mod::LLVM.Module,
        world::UInt,
        enzyme_ctx::EnzymeContext,
        keep1::Union{Nothing, LLVM.Function} = nothing,
        keep2::Union{Nothing, LLVM.Function} = nothing,
    )
    for llvmfn in collect(mod.functions)
        haskey(llvmfn.function_attributes, "enzymejl_primal_stub") || continue
        delete!(llvmfn.function_attributes, "enzymejl_primal_stub")

        uses = collect(llvmfn.uses)
        if isempty(uses)
            if llvmfn != keep1 && llvmfn != keep2
                eraseInst(mod, llvmfn)
            end
            continue
        end

        mi, RT = enzyme_custom_extract_mi(llvmfn)
        native_ci = codeinst(mi, world)
        native_ci === nothing && error("Enzyme: missing native CodeInstance for custom-rule stub $mi")
        specptr, _ = Interpreter.codeinst_entry(native_ci)
        specptr == C_NULL && error("Enzyme: missing specialized entry point for custom-rule stub $mi")

        def = mi.def::Method
        native_name = "ejl_primal_stub_" * GPUCompiler.safe_name(string(def.name))::String * "_" * string(convert(UInt, pointer_from_objref(mi)))
        native_fn = get(mod.functions, native_name, nothing)
        if native_fn === nothing
            native_fn = declare_native!(mod, mi, RT, specptr, native_name, world)
        end

        @static if VERSION >= v"1.12-"
            push!(enzyme_ctx.edges, native_ci)
        end

        _, sret, returnRoots = get_return_info(RT)
        sret_lty = (sret !== nothing && !is_sret_union(RT)) ? sret_ty(native_fn, 1, nothing, false) : nothing
        sret_tracked = sret_lty !== nothing ? CountTrackedPointers(sret_lty) : nothing
        need_sret_alloca = sret_tracked !== nothing && sret_tracked.count > 0
        sret_copy_jlvalues = sret_tracked !== nothing && (VERSION < v"1.12-" || sret_tracked.all)

        nroots = returnRoots !== nothing ? return_roots_count(returnRoots) : 0
        roots_lty = returnRoots !== nothing ? convert(LLVMType, eltype(returnRoots)) : nothing

        nparams = collect(native_fn.parameters)
        gc_idx = has_gcstack_arg(native_fn) ? gcstack_arg_index(native_fn) : 0
        is_void = llvmfn.function_type.return_type isa LLVM.VoidType

        LLVM.@dispose B = IRBuilder() begin
            for u in uses
                ci = u.user
                if !(ci isa LLVM.CallInst && ci.called_operand == llvmfn)
                    error("Enzyme: unexpected non-call use of custom-rule stub $mi: $(string(ci))")
                end
                caller = ci.parent.parent
                position!(B, LLVM.before(ci))
                cargs = collect(ci.arguments)
                args = LLVM.Value[]
                pidx = 1
                for i in 1:length(nparams)
                    if i == gc_idx
                        push!(args, emit_pgcstack(B))
                    else
                        push!(args, cargs[pidx])
                        pidx += 1
                    end
                end

                # `enzyme-fixup-julia` skips declarations, so if reverse-mode
                # caching promoted a stub's `sret` or `returnRoots` slot off the
                # stack (e.g. to `malloc` when Julia 1.12+ split-roots leaves
                # tracked fields untouched in `sret`), stage through a static
                # entry-block `alloca` so `LateLowerGCFrame` / `MarkReturnRootsPass`
                # always sees a rootable stack slot.
                orig_sret = nothing
                if need_sret_alloca && !is_rootable_alloca(args[1], caller)
                    orig_sret = args[1]
                    args[1] = LLVM.@dispose EB = IRBuilder() begin
                        position!(EB, LLVM.at_begin(first(caller.blocks)))
                        alloca!(EB, sret_lty, "stub_sret")
                    end
                end

                orig_roots = nothing
                if roots_lty !== nothing && !is_rootable_alloca(args[2], caller)
                    orig_roots = args[2]
                    T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
                    tmp_roots = LLVM.@dispose EB = IRBuilder() begin
                        position!(EB, LLVM.at_begin(first(caller.blocks)))
                        alloca!(EB, roots_lty, "stub_roots")
                    end
                    for k in 0:(nroots - 1)
                        gep = inbounds_gep!(B, roots_lty, tmp_roots, to_llvm(Cuint[k]))
                        store!(B, LLVM.null(T_prjlvalue), gep)
                    end
                    args[2] = tmp_roots
                end

                bundles = collect(ci.operand_bundles)
                res = if isempty(bundles)
                    call!(B, native_fn.function_type, native_fn, args)
                else
                    call!(B, native_fn.function_type, native_fn, args, bundles, "")
                end
                res.callconv = native_fn.callconv
                copy_abi_attrs!(res, native_fn)
                if ci.debug_location !== nothing
                    res.debug_location = ci.debug_location
                end
                pidx = 1
                for i in 1:length(nparams)
                    for attr in collect(native_fn.parameter_attributes[i])
                        if is_sret_attr(attr) ||
                                is_string_attr(attr, "enzymejl_sret_union_bytes") ||
                                is_string_attr(attr, "enzymejl_returnRoots")
                            push!(res.argument_attributes[i], attr)
                        end
                    end
                    if i != gc_idx
                        for attr in collect(ci.argument_attributes[pidx])
                            if is_string_attr(attr, "julia.return_roots")
                                push!(res.argument_attributes[i], attr)
                            end
                        end
                        pidx += 1
                    end
                end
                if orig_sret !== nothing
                    copy_struct_into!(B, sret_lty, orig_sret, args[1], sret_copy_jlvalues)
                end
                if orig_roots !== nothing
                    copy_struct_into!(B, roots_lty, orig_roots, args[2], true)
                end
                if !is_void
                    replace_uses!(ci, res)
                end
                erase!(ci)
            end
        end

        if isempty(llvmfn.uses) && llvmfn != keep1 && llvmfn != keep2
            eraseInst(mod, llvmfn)
        end
    end
    return nothing
end

"""
    materialize_native_invokes!(mode, mod)

Give every natively called function that `mod` declares a body, so that
the differentiation of `mod` can differentiate through it.

A derivative that is differentiated again reaches the outer primal module
either linked in as a deferred job, or embedded through `enzyme_call`.
Either way it calls its rules through the declarations
[`declare_native!`](@ref) made, which `restore_lookups` leaves
symbolic until the module is compiled (see `_thunk`). Such a declaration
is an opaque call to the outer differentiation. This emits the rule with
`nested_codegen!`, as an `:inline` rule, and defines the declaration as an
always-inline wrapper that forwards to it. The wrapper drops the
`pgcstack` parameter when the emitted rule takes none.
"""
function materialize_native_invokes!(mode::API.CDerivativeMode, mod::LLVM.Module)
    enzyme_ctx = enzyme_context()
    world = enzyme_ctx.world
    for fn in collect(mod.functions)
        isdeclaration(fn) || continue
        haskey(fn.function_attributes, "enzymejl_native_invoke") || continue
        mi, RT = enzyme_custom_extract_mi(fn)
        llvmf = nested_codegen!(mode, mod, mi, true)
        check_specsig(llvmf, mi, enzyme_custom_extract_mi(llvmf)[2])
        # `nested_codegen!` defers linking the emitted module until after
        # the differentiation. The body is needed before it.
        fname = llvmf.name
        for otherMod in enzyme_ctx.modules_to_link
            link_split_existing!(mod, otherMod)
        end
        empty!(enzyme_ctx.modules_to_link)
        llvmf = mod.functions[fname]

        # Drop the `pgcstack` parameter when the emitted rule has none.
        fparams = collect(fn.parameters)
        drop = has_gcstack_arg(llvmf) ? 0 : gcstack_arg_index(fn)
        args = LLVM.Value[p for (i, p) in enumerate(fparams) if i != drop]
        lft = llvmf.function_type
        fretty = fn.function_type.return_type
        if length(args) != length(lft.parameters) || any(a.value_type != t for (a, t) in zip(args, lft.parameters)) || fretty != lft.return_type
            msg = sprint() do io
                println(io, "Enzyme: the emitted function does not match the natively called function it replaces")
                println(io, "mi = ", mi)
                println(io, "native = ", string(fn.function_type))
                println(io, "emitted = ", string(lft))
            end
            throw(CallingConventionMismatchError{String}(msg, mi, world))
        end

        entry = BasicBlock(fn, "entry")
        B = IRBuilder()
        position!(B, LLVM.at_end(entry))
        res = call!(B, lft, llvmf, args)
        res.callconv = llvmf.callconv
        if fretty isa LLVM.VoidType
            ret!(B)
        else
            ret!(B, res)
        end
        dispose(B)

        fattrs = fn.function_attributes
        delete!(fattrs, "enzymejl_needs_restoration")
        delete!(fattrs, "enzymejl_native_invoke")
        delete!(fattrs, "enzymejl_mi")
        delete!(fattrs, "enzymejl_rt")
        push!(fattrs, EnumAttribute(:alwaysinline))
        fn.linkage = LLVM.Linkage.Internal
    end
    return nothing
end
