"""
    unsafe_to_pointer

!!! warning
    Assumes that `val` is globally rooted and pointer to it can be leaked. Prefer `pointer_from_objref`.
    Only use inside Enzyme.jl should be for Types.
"""
function unsafe_to_pointer end
export unsafe_to_pointer

@static if HAS_LLVM_10
    # the IR of `unsafe_to_pointer`, for `generate_llvmcall`
    function unsafe_to_pointer_ir(builder, obj)
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_derived = LLVM.PointerType(T_jlvalue, 11)
        T_ptr = LLVM.PointerType(T_jlvalue)
        ft = LLVM.FunctionType(T_ptr, [T_derived])
        mod = LLVM.Interop.current_module(builder)
        pointer_from_objref = LLVM.Function(mod, "julia.pointer_from_objref", ft)
        push!(pointer_from_objref.return_attributes, LLVM.EnumAttribute(:nonnull))

        f = LLVM.Interop.current_function(builder)
        f.memory_effects = LLVM.MemoryEffects(:none)

        c = LLVM.addrspacecast!(builder, obj, T_derived)
        r = LLVM.call!(builder, ft, pointer_from_objref, [c])
        # before Julia 1.12, `Ptr` is passed as an integer
        T_ret = f.function_type.return_type
        return T_ret isa LLVM.IntegerType ? LLVM.ptrtoint!(builder, r, T_ret) : r
    end

    # `val` is passed boxed (`Tuple{Any}`), so that the pointer is taken at run time
    @eval @inline unsafe_to_pointer(@nospecialize(val::Type)) =
        $(LLVM.Interop.generate_llvmcall(unsafe_to_pointer_ir, Ptr{Cvoid}, Tuple{Any}, :val))
elseif VERSION >= v"1.12-"
    @inline function unsafe_to_pointer(@nospecialize(val::Type))
        return Core.Intrinsics.llvmcall(
            (
                """
                declare nonnull ptr @julia.pointer_from_objref(ptr addrspace(11))

                define ptr @f(ptr addrspace(10) %obj) readnone alwaysinline {
                    %c = addrspacecast ptr addrspace(10) %obj to ptr addrspace(11)
                    %r = call ptr @julia.pointer_from_objref(ptr addrspace(11) %c)
                    ret ptr %r
                }
                """, "f",
            ), Ptr{Cvoid}, Tuple{Any}, val,
        )
    end
else
    let ity = "i$(8 * sizeof(Int))"
        ir = """
        declare nonnull {}* @julia.pointer_from_objref({} addrspace(11)*)

        define $ity @f({} addrspace(10)* %obj) readnone alwaysinline {
            %c = addrspacecast {} addrspace(10)* %obj to {} addrspace(11)*
            %r = call {}* @julia.pointer_from_objref({} addrspace(11)* %c)
            %e = ptrtoint {}* %r to $ity
            ret $ity %e
        }
        """
        @eval @inline unsafe_to_pointer(@nospecialize(val::Type)) =
            Base.llvmcall(($ir, "f"), Ptr{Cvoid}, Tuple{Any}, val)
    end
end


@inline is_concrete_tuple(x::Type{T2}) where {T2} =
    (T2 <: Tuple) && !(T2 === Tuple) && !(T2 isa UnionAll)
export is_concrete_tuple

const Tracked = 10
const Derived = 11
export Tracked, Derived

const captured_constants = Base.IdSet{Any}()

function unsafe_nothing_to_llvm(mod::LLVM.Module)
    globs = mod.globals
    k = "jl_nothing"
    if Base.haskey(globs, "ejl_" * k)
        return globs["ejl_" * k]
    end
    T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
    gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * k, Tracked)

    gv.metadata["enzyme_ta_norecur"] = LLVM.MDNode(LLVM.Metadata[])
    gv.metadata["enzyme_inactive"] = LLVM.MDNode(LLVM.Metadata[])
    return gv
end

function unsafe_to_ptr(@nospecialize(val))
    if !Base.ismutable(val)
        val = Core.Box(val) # FIXME many objects could be leaked here
        @assert Base.ismutable(val)
        push!(captured_constants, val) # Globally root
        ptr = unsafe_load(Base.reinterpret(Ptr{Ptr{Cvoid}}, Base.pointer_from_objref(val)))
    else
        @assert Base.ismutable(val)
        push!(captured_constants, val) # Globally root
        ptr = Base.pointer_from_objref(val)
    end
    return ptr
end
export unsafe_to_ptr

# Return a key `inserted$<n>` that is not in the table of `ctx` and not in `reserved`.
# The key says nothing about the value. The table that goes with a module gives the key its
# meaning. Two compilations can use the same key for different values.
function fresh_inserted_key(ctx::EnzymeContext, reserved::Union{Dict{String, Any}, Nothing} = nothing)::String
    n = length(ctx.inserted_values)
    while true
        n += 1
        k = "inserted\$" * string(n)
        haskey(ctx.inserted_values, k) && continue
        reserved !== nothing && haskey(reserved, k) && continue
        return k
    end
    return
end

# Record `val` in the table of the compilation `ctx` and return its key, `inserted$<n>`.
# The global `ejl_<key>` then stands for `val`. The table leaves the compilation with the module
# (`julia_value_table`), and whoever links the module resolves the name: `_thunk` as it hands the
# module to the JIT, the compilation a host derivative is linked into, or the job a device
# derivative is handed to. The key does not contain the address of the object.
#
# One object must have one name in all modules that are linked together, and one name must
# stand for one object. LLVM can fold a comparison of the addresses of two different globals to
# `false`, so a second name makes `===` on the object give a wrong result. In one context,
# `inserted_names` finds the key that an object already has. When a module from a different
# context is linked in, `merge_inserted_values!` renames its globals.
#
# The name of a `Core.Binding` resolves to the address of the value of the binding
# (`Compiler.unbind`). Thus a binding and its value are one object here, and get one key.
function insert_julia_value!(ctx::EnzymeContext, @nospecialize(val))::String
    k = get(ctx.inserted_names, Compiler.unbind(val), nothing)
    if k !== nothing
        record_inserted_value!(ctx, k, val)
        return k
    end
    k = fresh_inserted_key(ctx)
    record_inserted_value!(ctx, k, val)
    return k
end

# Put `val` in the table of `ctx` with the key `k`. If the table has the binding of a value and
# the value itself for one key, it keeps the value. Code that asked for the value does not
# expect a binding.
function record_inserted_value!(ctx::EnzymeContext, k::String, @nospecialize(val))
    inserted = ctx.inserted_values
    if !haskey(inserted, k) || (inserted[k] isa Core.Binding && !(val isa Core.Binding))
        inserted[k] = val
    end
    ctx.inserted_names[Compiler.unbind(val)] = k
    return nothing
end

# Create (or fetch) the `ejl_<k>` global that stands for the Julia object `val` in the module
# `B` is positioned in. Top-level and `@nospecialize`d on purpose: as a closure inside
# `unsafe_to_llvm` this captured `val`, so the closure type embedded `typeof(val)` and a fresh
# specialization (~20 ms of compile) was needed for every distinct global object ever emitted.
function setup_global(
        B::LLVM.IRBuilder,
        T_jlvalue::LLVM.StructType,
        world::Union{UInt, Nothing},
        k::Union{String, Nothing},
        force_inactive::Bool,
        @nospecialize(val),
        enzyme_ctx::Union{EnzymeContext, Nothing},
    )::LLVM.Value
    mod = B.insert_block.parent.parent
    globs = mod.globals

    if k === nothing
        # The value goes in the table of the compilation the module belongs to.
        enzyme_ctx === nothing && throw(AssertionError("Inserting the Julia value $val needs the context of the compilation"))
        k = insert_julia_value!(enzyme_ctx, val)
    end

    if Base.haskey(globs, "ejl_" * k)
        return globs["ejl_" * k]
    end

    gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * k, Tracked)

    gv.metadata["enzyme_ta_norecur"] = LLVM.MDNode(LLVM.Metadata[])
    empty_memory = Enzyme.Compiler.is_memory_instance(val)
    if empty_memory
        # The empty Memory singleton: no in-bounds access writes its data, so Enzyme may treat
        # writes through a Memory that is either it or freshly allocated as local writes.
        gv.metadata["enzymejl_empty_memory"] = LLVM.MDNode(LLVM.Metadata[])
    end
    inactive = force_inactive || empty_memory
    if !inactive && val isa Core.SimpleVector && length(val) == 0
        inactive = true
    end
    if !inactive && world isa UInt
        legal, jTy, byref = Compiler.abs_typeof(gv, enzyme_ctx, true)
        if legal
            state = Enzyme.Compiler.active_reg(jTy, world)
            inactive = state == Enzyme.Compiler.AnyState || state == Enzyme.Compiler.ActiveState
        end
    end
    if inactive
        gv.metadata["enzyme_inactive"] = LLVM.MDNode(LLVM.Metadata[])
    end
    return gv
end

# This mimics literal_pointer_val / literal_pointer_val_slot
# If `insert_name_if_not_exists` is not `nothing`, `val` goes in the table of the compilation
# `enzyme_ctx` under a name, and the code then refers to that name (see `insert_julia_value!`).
# A well-known value (`JuliaGlobalNameMap`, `JuliaEnzymeNameMap`) always keeps its well-known
# name, so that it has only one name.
function unsafe_to_llvm(B::LLVM.IRBuilder, @nospecialize(val); insert_name_if_not_exists::Union{String, Nothing} = nothing, enzyme_ctx::Union{EnzymeContext, Nothing} = nothing)::LLVM.Value
    T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    T_prjlvalue_UT = LLVM.PointerType(T_jlvalue)

    world = enzyme_world_if_active()

    # Since the legacy behavior was to force inactive for global constants, we retain that here (for now)
    force_inactive = insert_name_if_not_exists !== nothing

    # A name resolves to the address of the value of a binding (see `insert_julia_value!`).
    # Without a name, the code gets the address of `val` itself.
    named = force_inactive ? Compiler.unbind(val) : val

    for (k, v) in Compiler.JuliaGlobalNameMap
        if v === named
            return setup_global(B, T_jlvalue, world, k, force_inactive, named, enzyme_ctx)
        end
    end

    for (k, v) in Compiler.JuliaEnzymeNameMap
        if v === named
            return setup_global(B, T_jlvalue, world, k, force_inactive, named, enzyme_ctx)
        end
    end

    if insert_name_if_not_exists !== nothing
        return setup_global(B, T_jlvalue, world, nothing, force_inactive, val, enzyme_ctx)
    end

    # XXX: This prevents code from being runtime relocatable
    #      We likely should emit global variables and use something
    #      like `absolute_symbol_materialization` and write out cache-files
    #      that have relocation tables.
    ptr = unsafe_to_ptr(val)

    fill_val = LLVM.ConstantInt(convert(UInt, ptr))
    fill_val = LLVM.const_inttoptr(fill_val, T_prjlvalue_UT)
    return LLVM.const_addrspacecast(fill_val, T_prjlvalue)
end
export unsafe_to_llvm, unsafe_nothing_to_llvm

function makeInstanceOf(B::LLVM.IRBuilder, @nospecialize(T::Type))
    if !Core.Compiler.isconstType(T)
        throw(AssertionError("Tried to make instance of non constant type $T"))
    end
    @assert T <: Type
    return unsafe_to_llvm(B, T.parameters[1])
end

export makeInstanceOf

function hasfieldcount(@nospecialize(dt))::Bool
    try
        fieldcount(dt)
    catch
        return false
    end
    return true
end

import Base: allocatedinline

using Core: MethodInstance
using GPUCompiler: tls_world_age, MethodError, methodinstance
using Core.Compiler: CodeInfo, SSAValue, ReturnNode
using Base: _methods_by_ftype

# Julia compiler integration

@inline function has_method(@nospecialize(sig::Type), world::UInt, mt::Union{Nothing, Core.MethodTable})
    return ccall(:jl_gf_invoke_lookup, Any, (Any, Any, UInt), sig, mt, world) !== nothing
end

@inline function has_method(@nospecialize(sig::Type), world::UInt, mt::Core.Compiler.InternalMethodTable)
    return has_method(sig, mt.world, nothing)
end

@inline function has_method(@nospecialize(sig::Type), world::UInt, mt::Core.Compiler.OverlayMethodTable)
    return has_method(sig, mt.world, mt.mt) || has_method(sig, mt.world, nothing)
end

@inline function lookup_world(
        @nospecialize(sig::Type),
        world::UInt,
        mt::Union{Nothing, Core.MethodTable},
        min_world::Ref{UInt},
        max_world::Ref{UInt},
    )
    res = ccall(
        :jl_gf_invoke_lookup_worlds,
        Any,
        (Any, Any, Csize_t, Ref{Csize_t}, Ref{Csize_t}),
        sig,
        mt,
        world,
        min_world,
        max_world,
    )
    return res
end

@inline function lookup_world(
        @nospecialize(sig::Type),
        world::UInt,
        mt::Core.Compiler.InternalMethodTable,
        min_world::Ref{UInt},
        max_world::Ref{UInt},
    )
    res = lookup_world(sig, mt.world, nothing, min_world, max_world)
    return res
end

@inline function lookup_world(
        @nospecialize(sig::Type),
        world::UInt,
        mt::Core.Compiler.CachedMethodTable,
        min_world::Ref{UInt},
        max_world::Ref{UInt},
    )
    res = lookup_world(sig, world, mt.table, min_world, max_world)
    return res
end

@inline function lookup_world(
        @nospecialize(sig::Type),
        world::UInt,
        mt::Core.Compiler.OverlayMethodTable,
        min_world::Ref{UInt},
        max_world::Ref{UInt},
    )
    res = lookup_world(sig, mt.world, mt.mt, min_world, max_world)
    if res !== nothing
        return res
    else
        return lookup_world(sig, mt.world, nothing, min_world, max_world)
    end
end


"""
    create_fresh_codeinfo(fn, source, world)

Create a fresh `Core.CodeInfo` for a generated function `fn` with source location `source` and world age `world`.
Callers are responsible for setting `ci.edges`
"""
function create_fresh_codeinfo(fn, source, world, slotnames, code)
    ci = ccall(:jl_new_code_info_uninit, Ref{Core.CodeInfo}, ())

    @static if isdefined(Core, :DebugInfo)
        # TODO: Add proper debug info
        ci.debuginfo = Core.DebugInfo(:none)
    else
        ci.codelocs = Int32[]
        ci.linetable = [
            Core.Compiler.LineInfoNode(@__MODULE__, fn, source.file, Int32(source.line), Int32(0))
        ]
    end

    ci.min_world = world
    ci.max_world = typemax(UInt)

    ci.slotnames = Symbol[sym for sym in slotnames]
    ci.slotflags = UInt8[0x00 for i in 1:length(slotnames)]
    if VERSION >= v"1.12-"
        ci.nargs = length(slotnames)
        ci.isva = false
    end

    ci.code = code
    ci.ssaflags = UInt8[0x00 for i in 1:length(code)]   # Julia's native compilation pipeline (and its verifier) expects `ssaflags` to be the same length as `code`
    @static if isdefined(Core, :DebugInfo)
    else
        for _ in 1:length(code)
            push!(ci.codelocs, 1)   # all instructions map to the first line
        end
    end

    ci.ssavaluetypes = length(code)

    return ci
end

function add_edge!(edges::Vector{Any}, @nospecialize(invoke_sig::Type))
    mt = ccall(:jl_method_table_for, Any, (Any,), invoke_sig)
    if VERSION < v"1.12-"
        push!(edges, mt)
        push!(edges, invoke_sig)
    else
        push!(edges, invoke_sig)
        push!(edges, mt)
    end
    return edges
end

function add_edge!(edges::Vector{Any}, mi::Core.MethodInstance)
    push!(edges, mi)
    return edges
end

"""
    add_method_set_edge!(edges, sig, world, min_world, max_world)

Add the edge for code that depends on the set of methods that match `sig` in `world`: a
method defined later that matches `sig` invalidates the code.

An edge only catches methods defined after the code is cached. When `world` is not the
newest one, the set may already have changed in a later world, so `min_world` and
`max_world` are narrowed to the worlds the set holds in; the caller bounds the code it
returns with them (see [`bound_worlds!`](@ref)).

Since Julia 1.12 the edge also lists the methods, which is what Julia verifies against the
loaded methods when a package image loads (it does not verify an edge on a bare signature).
"""
function add_method_set_edge!(edges::Vector{Any}, @nospecialize(sig::Type), world::UInt, min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt})
    lo = Ref{UInt}(typemin(UInt))
    hi = Ref{UInt}(typemax(UInt))
    matches = Base._methods_by_ftype(sig, nothing, -1, world, false, lo, hi, Ptr{Int32}(C_NULL))
    min_world[] = max(min_world[], lo[])
    max_world[] = min(max_world[], hi[])
    add_edge!(edges, sig)
    @static if VERSION >= v"1.12-"
        if matches isa Vector
            push!(edges, length(matches))
            push!(edges, sig)
            for match in matches
                push!(edges, (match::Core.MethodMatch).method)
            end
        end
    end
    return edges
end

"""
    bound_worlds!(ci, min_world, max_world)

Narrow the worlds the generated code `ci` is valid in to `min_world:max_world`, the worlds
the lookups it was built from hold in (see [`add_method_set_edge!`](@ref)).
"""
function bound_worlds!(ci::Core.CodeInfo, min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt})
    ci.min_world = max(ci.min_world, min_world[])
    ci.max_world = min(ci.max_world, max_world[])
    return ci
end

"""
    lower_generated_body(mod, stub, world, source, ex)

Lower the expression `ex` a generator built into the `Core.CodeInfo` the generator
returns, so that the generator can set the `CodeInfo`'s edges. The `stub` names the slots
(`Core.GeneratedFunctionStub(identity, slotnames, Core.svec())`); `ex` must not refer to
static parameters, the generator interpolates their values instead.

Since Julia 1.12 the stub lowers the expression itself. Before, the runtime lowered the
expression after the generator returned, which is too late to set edges.
"""
function lower_generated_body(mod::Module, stub::Core.GeneratedFunctionStub, world::UInt, source::Union{Method, LineNumberNode}, @nospecialize(ex))
    @static if VERSION >= v"1.12-"
        return stub(world, source, ex)::Core.CodeInfo
    else
        lam = stub(world, source, ex)
        return ccall(:jl_expand_and_resolve, Any, (Any, Any, Any), lam, mod, Core.svec())::Core.CodeInfo
    end
end

@inline function my_methodinstance(@nospecialize(method_table::Union{Core.Compiler.MethodTableView, Nothing}), @nospecialize(ft::Type), @nospecialize(tt::Type), world::UInt, min_world::Union{Nothing, Base.RefValue{UInt}} = nothing, max_world::Union{Nothing, Base.RefValue{UInt}} = nothing)::Union{Core.MethodInstance, Nothing}

    if min_world === nothing
        min_world = Ref{UInt}(typemin(UInt))
    end
    if max_world === nothing
        max_world = Ref{UInt}(typemax(UInt))
    end

    sig = Tuple{ft, tt.parameters...}

    lookup_result = lookup_world(
        sig, world, method_table, min_world, max_world
    )
    if lookup_result === nothing
        return nothing
    end

    match = lookup_result::Core.MethodMatch

    mi = ccall(
        :jl_specializations_get_linfo, Ref{MethodInstance},
        (Any, Any, Any), match.method, match.spec_types, match.sparams
    )
    return mi::Core.MethodInstance
end

@inline function my_methodinstance(@nospecialize(interp::Core.Compiler.AbstractInterpreter), @nospecialize(ft::Type), @nospecialize(tt::Type), min_world::Union{Nothing, Base.RefValue{UInt}} = nothing, max_world::Union{Nothing, Base.RefValue{UInt}} = nothing)::Union{Core.MethodInstance, Nothing}
    return my_methodinstance(Core.Compiler.method_table(interp), ft, tt, interp.world, min_world, max_world)
end

@inline function my_methodinstance(@nospecialize(mode::Union{Missing, EnzymeCore.ForwardMode, EnzymeCore.ReverseMode}), @nospecialize(ft::Type), @nospecialize(tt::Type), world::UInt, min_world::Union{Nothing, Base.RefValue{UInt}} = nothing, max_world::Union{Nothing, Base.RefValue{UInt}} = nothing)::Union{Core.MethodInstance, Nothing}
    interp = if mode === missing # TODO: PrimalMode
        Core.Compiler.NativeInterpreter(world)
    else
        @assert mode == Forward || mode == Reverse
        Compiler.primal_interp_world(mode, world)
    end
    return my_methodinstance(interp, ft, tt, min_world, max_world)
end

function prevmethodinstance end

function methodinstance_generator(world::UInt, source, self, @nospecialize(mode::Type), @nospecialize(ft::Type), @nospecialize(tt::Type))
    @nospecialize
    @assert Core.Compiler.isType(ft) && Core.Compiler.isType(tt)
    ft = ft.parameters[1]
    tt = tt.parameters[1]

    slotnames = Core.svec(Symbol("#self#"), :mode, :ft, :tt)
    stub = Core.GeneratedFunctionStub(identity, slotnames, Core.svec())

    # look up the method match
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))
    mi = my_methodinstance(mode.instance, ft, tt, world, min_world, max_world)

    mi === nothing && return stub(world, source, :(throw(MethodError(ft, tt, $world))))

    code = Any[Core.Compiler.ReturnNode(mi)]

    ci = create_fresh_codeinfo(prevmethodinstance, source, world, slotnames, code)
    ci.min_world = min_world[]
    ci.max_world = max_world[]
    ci.edges = Any[mi]

    # TODO: Missing edge handling
    return ci
end

@eval function prevmethodinstance(mode, ft, tt)::Core.MethodInstance
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, methodinstance_generator))
end

# XXX: version of Base.method_instance that uses a function type
@inline function my_methodinstance(@nospecialize(mode::Union{Nothing, EnzymeCore.ForwardMode, EnzymeCore.ReverseMode}), @nospecialize(ft::Type), @nospecialize(tt::Type))::Core.MethodInstance
    sig = GPUCompiler.signature_type_by_tt(ft, tt)
    return prevmethodinstance(mode, ft, tt)::Core.MethodInstance
end

export my_methodinstance

@static if VERSION < v"1.11-"

    # JL_EXTENSION typedef struct {
    #     JL_DATA_TYPE
    #     void *data;
    # #ifdef STORE_ARRAY_LEN (just true new newer versions)
    # 	size_t length;
    # #endif
    #     jl_array_flags_t flags;
    #     uint16_t elsize;  // element size including alignment (dim 1 memory stride)
    #     uint32_t offset;  // for 1-d only. does not need to get big.
    #     size_t nrows;
    #     union {
    #         // 1d
    #         size_t maxsize;
    #         // Nd
    #         size_t ncols;
    #     };
    #     // other dim sizes go here for ndims > 2
    #
    #     // followed by alignment padding and inline data, or owner pointer
    # } jl_array_t;
    @inline function typed_fieldtype(@nospecialize(T::Type), i::Int)::Type
        if T <: Array
            eT = eltype(T)
            PT = Ptr{eT}
            return (PT, Csize_t, UInt16, UInt16, UInt32, Csize_t, Csize_t)[i]
        else
            fieldtype(T, i)
        end
    end

    @inline function typed_fieldcount(@nospecialize(T::Type))::Int
        if T <: Array
            return 7
        else
            fieldcount(T)
        end
    end

    @inline function typed_fieldoffset(@nospecialize(T::Type), i::Int)::Int
        if T <: Array
            tys = (Ptr, Csize_t, UInt16, UInt16, UInt32, Csize_t, Csize_t)
            sum = 0
            idx = 1
            while idx < i
                sum += sizeof(tys[idx])
                idx += 1
            end
            return sum
        else
            fieldoffset(T, i)
        end
    end

else

    function is_memory_ref_field2_an_offset(@nospecialize(T::Type{<:GenericMemoryRef}))
        ET = eltype(T)

        # 0 = inlinealloc
        # 1 = isboxed
        # 2 = isbitsunion
        return (Base.datatype_arrayelem(T.types[2]) == 2) || Compiler.datatype_layoutsize(T.types[2]) == 0
    end

    @inline function typed_fieldtype(@nospecialize(T::Type), i::Int)::Type
        if T <: GenericMemoryRef && i == 1 || T <: GenericMemory && i == 2
            if T <: GenericMemoryRef && i == 1 && T isa DataType && is_memory_ref_field2_an_offset(T)
                Int
            else
                eT = eltype(T)
                Ptr{eT}
            end
        else
            fieldtype(T, i)
        end
    end

    @inline function typed_fieldcount(@nospecialize(T::Type))::Int
        fieldcount(T)
    end

    @inline function typed_fieldoffset(@nospecialize(T::Type), i::Int)::Int
        fieldoffset(T, i)
    end

end

export typed_fieldtype
export typed_fieldcount
export typed_fieldoffset

# Format cold diagnostic strings in an explicit `world` (or the caller's TLS world when
# `world === nothing`) so cold error/debug paths neither record static backedges on
# `Base.show(::IO, ::Type)` / `Base.show_backtrace` nor escape the compilation world.
# Uses `Core._call_in_world_total` inside `@generated` pure contexts where
# `Base.invoke_in_world` does not switch worlds.
@inline function _call_in_world(world::UInt, f, args...)
    return if ccall(:jl_is_in_pure_context, Bool, ())
        Core._call_in_world_total(world, f, args...)
    else
        Base.invoke_in_world(world, f, args...)
    end
end
@inline _resolve_world(world::UInt)::UInt = world
@inline _resolve_world(::Nothing)::UInt = ccall(:jl_get_tls_world_age, UInt, ())
@noinline _safe_string(world::Union{UInt, Nothing}, @nospecialize(x))::String =
    _call_in_world(_resolve_world(world), string, x)::String
@noinline _safe_show_backtrace(world::Union{UInt, Nothing}, @nospecialize(bt))::String =
    _call_in_world(_resolve_world(world), sprint, Base.Fix2(Base.show_backtrace, bt))::String

# returns the inner type of an sret/enzyme_sret/enzyme_sret_v
function sret_ty(fn::LLVM.Function, idx::Int, btval::Union{Nothing, LLVM.Instruction} = nothing, throw_error = true)::Union{Nothing, LLVM.LLVMType}

    vt = fn.parameters[idx].value_type

    sretkind = :sret


    enzymejl_parmtype_ref = nothing
    enzymejl_parmtype = nothing

    for attr in collect(fn.parameter_attributes[idx])
        ekind = attr.kind

        if ekind == sretkind
            res = attr.value
            if !LLVM.isopaque(vt)
                @assert vt.element_type == res
            end
            return res::LLVM.LLVMType
        end

        if ekind == "enzymejl_sret_union_bytes"
            nbytes = parse(Int, attr.value)
            i8 = LLVM.IntType(8)

            res = LLVM.ArrayType(i8, nbytes)
            if !LLVM.isopaque(vt)
                @assert vt.element_type == res
            end
            return res::LLVM.LLVMType
        end

        if ekind == "enzymejl_returnRoots"
            nroots = parse(Int, attr.value)

            T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
            T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

            res = LLVM.ArrayType(T_prjlvalue, nroots)
            if !LLVM.isopaque(vt)
                @assert vt.element_type == res
            end
            return res::LLVM.LLVMType
        end

        if ekind == "enzyme_sret"
            ety = parse(UInt, attr.value)
            ety = Base.reinterpret(LLVM.API.LLVMTypeRef, ety)
            ety = LLVM.LLVMType(ety)
            if !LLVM.isopaque(vt)
                @assert ety == vt.element_type "Mismatched sret type $(string(fn))\nidx=$idx\nety ($(string(ety))) != eltype(vt) (vt = $(string(vt)))"
            end

            return ety::LLVM.LLVMType
        end

        if ekind == "enzymejl_parmtype_ref"
            enzymejl_parmtype_ref = GPUCompiler.ArgumentCC(parse(UInt, attr.value))
            continue
        end

        if ekind == "enzymejl_parmtype"
            ptr = reinterpret(Ptr{Cvoid}, parse(UInt, attr.value))
            enzymejl_parmtype = Base.unsafe_pointer_to_objref(ptr)::Type
        end
    end

    if enzymejl_parmtype_ref == GPUCompiler.BITS_REF && enzymejl_parmtype !== nothing
        res = convert(LLVM.LLVMType, enzymejl_parmtype)
        if !LLVM.isopaque(vt)
            @assert vt.element_type == res
        end
        return res::LLVM.LLVMType
    end


    if !throw_error
        return nothing
    end

    mi, _ = Compiler.enzyme_custom_extract_mi(
        fn,
        false,
    ) #=error=#
    world = enzyme_world_if_active()

    msg = "Function requesting sret type was not an sret\n\nidx=$idx\nenzymejl_parmtype=$(_safe_string(world, enzymejl_parmtype)) enzymejl_parmtype_ref=$enzymejl_parmtype_ref\n"
    ir = string(fn)
    bt = nothing
    if btval !== nothing
        bt = GPUCompiler.backtrace(btval)
    end
    if mi !== nothing && world !== nothing
        throw(Compiler.EnzymeInternalError{Core.MethodInstance, UInt}(msg, ir, bt, mi, world))
    else
        throw(Compiler.EnzymeInternalError{Nothing, Nothing}(msg, ir, bt, nothing, nothing))
    end
end

export sret_ty

function get_rooted_typ(fn::LLVM.Function, idx::Int)::LLVM.LLVMType
    for attr in collect(fn.parameter_attributes[idx])
        ekind = attr.kind

        if ekind == "enzymejl_rooted_typ"
            ptr = reinterpret(Ptr{Cvoid}, parse(UInt, attr.value))
            return Base.unsafe_pointer_to_objref(ptr)
        end
    end

    throw(AssertionError("Function requesting rooted type was not an sret\nidx=$idx\nfn=$(string(fn))"))
end

export get_rooted_typ

function remove_nothing_from_union_type(@nospecialize(T::Type))::Type
    if T isa Union
        if T.a === Nothing
            return remove_nothing_from_union_type(T.b)
        elseif T.b === Nothing
            return remove_nothing_from_union_type(T.a)
        else
            return Union{remove_nothing_from_union_type(T.a), remove_nothing_from_union_type(T.b)}
        end
    else
        return T
    end
end

export remove_nothing_from_union_type
