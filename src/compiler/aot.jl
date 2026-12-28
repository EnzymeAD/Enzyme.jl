# `InlineABI` thunks that go into an image: a package image, or the output of `juliac`.
#
# The code of such a thunk must hold nothing that only the process compiling it has. Julia
# relocates the Julia values that the `Base.llvmcall` of the thunk is given, with its module
# (see `LLVMCALL_GLOBAL_SLOTS`) or as arguments, and resolves a `cglobal` where the code runs:
# `prepare_aot_inline_values!` makes the code of the thunk load every address from a slot,
# `enzyme_call` has Julia bind the slots of the values (`bound_aot_values!`) and fills the
# other slots from arguments (`bind_aot_slots!`), and `check_aot_inline_module` refuses a
# module with an address left.

# The slots of an `InlineABI` module compiled for an image (see `prepare_aot_inline_values!`).
# A slot is a word-sized global that the code loads an address from, as it does from the slots
# of Julia's code generator:
#
# - `@enzyme_aot_val_<k>` holds the address of the `k`-th Julia value of the module;
# - `@enzyme_aot_sym$<symbol>$<library>` holds the address of a symbol of a C library, or of
#   one that the process finds by itself if `<library>` is empty.
struct AOTValueSlots
    mod::LLVM.Module
    values::Vector{Any}
    index::IdDict{Any, Int}
    T_slot::LLVM.LLVMType
end

AOTValueSlots(mod::LLVM.Module) =
    AOTValueSlots(mod, Any[], IdDict{Any, Int}(), LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[])))

const AOT_VALUE_SLOT_PREFIX = "enzyme_aot_val_"

aot_value_slot_name(k::Int) = AOT_VALUE_SLOT_PREFIX * string(k)

const AOT_SYMBOL_SLOT_PREFIX = "enzyme_aot_sym\$"

# The slot of `val`, numbering `val` if it has none yet.
function aot_value_slot!(slots::AOTValueSlots, @nospecialize(val))::LLVM.GlobalVariable
    idx = get(slots.index, val, 0)
    if idx == 0
        push!(slots.values, val)
        idx = length(slots.values)
        slots.index[val] = idx
    end
    return get_or_declare_slot!(slots.mod, aot_value_slot_name(idx), slots.T_slot)
end

function aot_symbol_slot!(slots::AOTValueSlots, symbol::AbstractString, library::AbstractString)::LLVM.GlobalVariable
    return get_or_declare_slot!(slots.mod, AOT_SYMBOL_SLOT_PREFIX * symbol * "\$" * library, slots.T_slot)
end

# The symbol and the library of each symbol slot of `mod`, with the name of the slot.
function aot_symbol_slots(mod::LLVM.Module)::Vector{Tuple{String, Symbol, String}}
    syms = Tuple{String, Symbol, String}[]
    for g in mod.globals
        name = g.name
        startswith(name, AOT_SYMBOL_SLOT_PREFIX) || continue
        _, symbol, library = split(name, '$'; limit = 3)
        push!(syms, (name, Symbol(symbol), String(library)))
    end
    return syms
end

# Make `gv`, a word-sized slot the code loads the address of `val` through, the slot of `val`.
function redirect_slot_to_aot_value!(slots::AOTValueSlots, gv::LLVM.GlobalVariable, @nospecialize(val))
    if !isempty(gv.uses)
        slot = aot_value_slot!(slots, val)
        rep = gv.value_type == slot.value_type ? slot : LLVM.const_pointercast(slot, gv.value_type)
        replace_uses!(gv, rep)
    end
    LLVM.erase!(gv)
    return nothing
end

# Whether `Base.llvmcall` takes the Julia values its module refers to: given
# `(mod, entry, globals)`, Julia binds each `@llvmcall_jl_global_<i>` that the module declares
# to a read-only slot holding `globals[i + 1]`, which it roots and relocates itself.
# Julia 1.13.6 has this; 1.14 does not yet.
const LLVMCALL_GLOBAL_SLOTS = v"1.13.6" <= VERSION < v"1.14-"

# The values of the `InlineABI` modules that this process compiled for an image, and that
# Julia binds to their code, by the text of the module (see `mark_aot_value_slots!`). The
# table is what keeps the values alive until `enzyme_call` hands them to Julia.
const aot_module_values = Dict{Symbol, Vector{Any}}()
const aot_module_values_lock = ReentrantLock()

"""
    mark_aot_value_slots!(mod, vals)

Write the address of each of the values `vals` of the `InlineABI` module `mod` (see
[`prepare_aot_inline_values!`](@ref)) into its slot.

Where Julia binds the values of a module to its code (`LLVMCALL_GLOBAL_SLOTS`), a thunk is
no more than the text of its module, and `enzyme_call` finds the values by that text
(`aot_module_values`). The addresses make the text say which values it means: as long as the
table holds them, two modules of this process with different values differ in their text.
`enzyme_call` takes the addresses out again ([`bound_aot_values!`](@ref)), so none reaches the
image.
"""
function mark_aot_value_slots!(mod::LLVM.Module, vals::Vector{Any})
    for (k, val) in enumerate(vals)
        haskey(mod.globals, aot_value_slot_name(k)) || continue
        gv = mod.globals[aot_value_slot_name(k)]
        addr = LLVM.ConstantInt(UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), val)))
        gv.initializer = LLVM.const_inttoptr(addr, gv.global_value_type)
        gv.linkage = LLVM.API.LLVMPrivateLinkage
        gv.constant = true
    end
    return nothing
end

"""
    bound_aot_values!(mod, text, name) -> Union{Nothing, Tuple}

Have Julia bind the values of the `InlineABI` module `mod` to its code: turn each slot that
holds the address of its value (see [`mark_aot_value_slots!`](@ref)) into the declaration
that `Base.llvmcall` binds to the value, `@llvmcall_jl_global_<k - 1>` for the `k`-th one, and
return the values for it. `nothing` if no slot holds an address. `text` is the text of the
module as its thunk has it, and `name` the function of it that is called.

Only the process that compiled the module has its values, and the addresses mean nothing to
another one. That one runs the code that this process generated for a call of the thunk,
which the image carries, and has nothing to generate that code from: this throws there, and
Julia's compiler, which only tried to specialize the call further, keeps to the code of the
image.
"""
function bound_aot_values!(mod::LLVM.Module, text::Symbol, name::Symbol)::Union{Nothing, Tuple}
    vals = nothing
    for gv in collect(mod.globals)
        slot = gv.name
        (startswith(slot, AOT_VALUE_SLOT_PREFIX) && !LLVM.isdeclaration(gv)) || continue
        if vals === nothing
            vals = @lock aot_module_values_lock get(aot_module_values, text, nothing)
            vals === nothing && error(
                lazy"Enzyme: the derivative $name was compiled into an image by a process that did not compile this call of it. Only that process knows the Julia values the code refers to: call the derivative while the image is generated, or compile it where it is called."
            )
        end
        k = parse(Int, slot[(ncodeunits(AOT_VALUE_SLOT_PREFIX) + 1):end])
        gv.linkage = LLVM.API.LLVMExternalLinkage
        gv.initializer = nothing
        gv.name = "llvmcall_jl_global_" * string(k - 1)
    end
    return vals === nothing ? nothing : Tuple(vals)
end

# Whether the constant `addr` can be an address of this process: neither a small integer nor
# one of the highest, which code casts to pointers as markers.
is_process_address(addr::UInt)::Bool =
    0x1000 <= addr <= (Sys.WORD_SIZE == 64 ? UInt(typemax(Int)) : typemax(UInt) - 0x0fff)

# The address that the constant `c` writes into the code, if it does: `inttoptr (i64 <address>
# to ptr)`. With `tracked`, only as a Julia value: `addrspacecast (ptr inttoptr (i64 <address>
# to ptr) to ptr addrspace(10))`, which is what `unsafe_to_llvm` emits for a value without a
# name.
function baked_address(@nospecialize(c::LLVM.Value), tracked::Bool)::Union{Nothing, UInt}
    isa(c, LLVM.ConstantExpr) || return nothing
    if tracked
        c.opcode == LLVM.API.LLVMAddrSpaceCast || return nothing
        ty = c.value_type
        isa(ty, LLVM.PointerType) && LLVM.addrspace(ty) == Tracked || return nothing
        c = c.operands[1]
        isa(c, LLVM.ConstantExpr) || return nothing
    end
    c.opcode == LLVM.API.LLVMIntToPtr || return nothing
    addr = c.operands[1]
    isa(addr, LLVM.ConstantInt) || return nothing
    addr = convert(UInt, addr)
    return is_process_address(addr) ? addr : nothing
end

# The first constant in `c`, a constant that an instruction or a global uses, that writes an
# address into the code (see `baked_address`).
function find_baked_address(@nospecialize(c::LLVM.Value), tracked::Bool)::Union{Nothing, LLVM.Value}
    (isa(c, LLVM.ConstantExpr) || isa(c, LLVM.ConstantAggregate)) || return nothing
    baked_address(c, tracked) === nothing || return c
    for op in c.operands
        found = find_baked_address(op, tracked)
        found === nothing || return found
    end
    return nothing
end

# Add the constants in `c`, an operand of `inst`, that write an address into the code (see
# `baked_address`) to `found`, each with the instructions that use it.
function collect_baked_addresses!(found::Vector{Pair{LLVM.Value, Vector{LLVM.Instruction}}}, index::Dict{LLVM.Value, Int}, inst::LLVM.Instruction, @nospecialize(c::LLVM.Value), tracked::Bool)
    (isa(c, LLVM.ConstantExpr) || isa(c, LLVM.ConstantAggregate)) || return nothing
    if baked_address(c, tracked) === nothing
        for op in c.operands
            collect_baked_addresses!(found, index, inst, op, tracked)
        end
        return nothing
    end
    k = get!(index, c, length(found) + 1)
    k > length(found) && push!(found, c => LLVM.Instruction[])
    users = found[k].second
    (isempty(users) || users[end] != inst) && push!(users, inst)
    return nothing
end

# The constants that write an address into the code of `mod` (see `baked_address`), each with
# the instructions that use it, in the order of the code.
function baked_addresses(mod::LLVM.Module, tracked::Bool)::Vector{Pair{LLVM.Value, Vector{LLVM.Instruction}}}
    found = Pair{LLVM.Value, Vector{LLVM.Instruction}}[]
    index = Dict{LLVM.Value, Int}()
    for f in mod.functions, bb in f.blocks, inst in bb.instructions, op in inst.operands
        collect_baked_addresses!(found, index, inst, op, tracked)
    end
    return found
end

# Replace the Julia values that the code of `slots.mod` refers to by address with loads of their
# slots. The values are alive: the compilation that wrote the addresses rooted them.
function relocate_baked_values!(slots::AOTValueSlots)
    for (c, users) in baked_addresses(slots.mod, true)
        val = unsafe_pointer_to_objref(Ptr{Cvoid}(something(baked_address(c, true))))
        load_slot_in_users!(users, c, aot_value_slot!(slots, val))
    end
    return nothing
end

# The address that `cglobal` gives the symbol `name` where the code runs, in this process:
# `cglobal((name, library))`, or `cglobal(name)` if `library` is empty, which looks for the
# symbol in the process and in the libraries of Julia. `C_NULL` if it finds none.
function c_symbol_address(name::AbstractString, library::AbstractString)::Ptr{Cvoid}
    target = isempty(library) ? Symbol(name) : (Symbol(name), String(library))
    return try
        ccall(:jl_cglobal, Any, (Any, Any), target, Cvoid)::Ptr{Cvoid}
    catch
        C_NULL
    end
end

# Find the nearest exported symbol at or before `ptr` in a PE image mapped at `base`.
# Used on Windows, where there is no `dladdr` and `jl_lookup_code_address` requires debug info
# and does not cover data globals.
function pe_export_symbol(base::Ptr{Cvoid}, ptr::Ptr{Cvoid})::Union{Nothing, Tuple{String, Int}}
    base_addr = UInt(base)
    target_addr = UInt(ptr)
    (base_addr != 0 && target_addr >= base_addr) || return nothing
    rva = target_addr - base_addr
    rva <= typemax(UInt32) || return nothing

    # IMAGE_DOS_HEADER: e_magic ("MZ") at 0x00, e_lfanew at 0x3c.
    unsafe_load(Ptr{UInt16}(base)) == 0x5a4d || return nothing
    lfanew = UInt(unsafe_load(Ptr{UInt32}(base + 0x3c)))
    # IMAGE_NT_HEADERS: Signature ("PE\0\0") at +0, SizeOfOptionalHeader at +20, OptionalHeader at +24.
    unsafe_load(Ptr{UInt32}(base + lfanew)) == 0x00004550 || return nothing
    opt_size = UInt(unsafe_load(Ptr{UInt16}(base + lfanew + 20)))
    opt = base + lfanew + 24
    opt_size >= 60 || return nothing
    magic = unsafe_load(Ptr{UInt16}(opt))
    dir_off = if magic == 0x010b # PE32
        UInt(96)
    elseif magic == 0x020b # PE32+
        UInt(112)
    else
        return nothing
    end
    opt_size >= dir_off + 8 || return nothing
    size_of_image = UInt(unsafe_load(Ptr{UInt32}(opt + 56)))
    rva < size_of_image || return nothing
    num_dirs = unsafe_load(Ptr{UInt32}(opt + dir_off - 4))
    num_dirs >= 1 || return nothing
    export_rva = UInt(unsafe_load(Ptr{UInt32}(opt + dir_off)))
    export_size = UInt(unsafe_load(Ptr{UInt32}(opt + dir_off + 4)))
    (export_rva != 0 && export_size >= 40 && export_rva + export_size <= size_of_image) || return nothing

    # IMAGE_EXPORT_DIRECTORY: NumberOfFunctions (+20), NumberOfNames (+24),
    # AddressOfFunctions (+28), AddressOfNames (+32), AddressOfNameOrdinals (+36).
    exp = base + export_rva
    num_funcs = UInt(unsafe_load(Ptr{UInt32}(exp + 20)))
    num_names = UInt(unsafe_load(Ptr{UInt32}(exp + 24)))
    funcs_rva = UInt(unsafe_load(Ptr{UInt32}(exp + 28)))
    names_rva = UInt(unsafe_load(Ptr{UInt32}(exp + 32)))
    ords_rva = UInt(unsafe_load(Ptr{UInt32}(exp + 36)))
    (funcs_rva != 0 && names_rva != 0 && ords_rva != 0) || return nothing
    (
        funcs_rva + 4 * num_funcs <= size_of_image &&
            names_rva + 4 * num_names <= size_of_image &&
            ords_rva + 2 * num_names <= size_of_image
    ) || return nothing
    funcs = Ptr{UInt32}(base + funcs_rva)
    names = Ptr{UInt32}(base + names_rva)
    ords = Ptr{UInt16}(base + ords_rva)

    best_off = typemax(UInt)
    best_name_rva = UInt(0)
    for i in 1:Int(num_names)
        ord = UInt(unsafe_load(ords, i))
        ord < num_funcs || continue
        func_rva = UInt(unsafe_load(funcs, Int(ord) + 1))
        func_rva == 0 && continue
        # Forwarded exports point to a "DLL.Symbol" string inside the export directory.
        export_rva <= func_rva < export_rva + export_size && continue
        func_rva <= rva || continue
        off = rva - func_rva
        if off < best_off
            name_rva = UInt(unsafe_load(names, i))
            (name_rva != 0 && name_rva < size_of_image) || continue
            best_off = off
            best_name_rva = name_rva
            off == 0 && break
        end
    end
    best_name_rva == 0 && return nothing
    name = unsafe_string(Ptr{UInt8}(base + best_name_rva))
    isempty(name) && return nothing
    return (name, Int(best_off))
end

# The library that holds the address `ptr`, the nearest symbol of it before `ptr`, and the
# distance of `ptr` from that symbol. `nothing` if no library holds `ptr`.
function library_symbol(ptr::Ptr{Cvoid})::Union{Nothing, Tuple{String, String, Int}}
    @static if Sys.iswindows()
        # GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT
        handle = Ref{Ptr{Cvoid}}(C_NULL)
        ccall(
            (:GetModuleHandleExW, "kernel32"),
            stdcall,
            Cint,
            (UInt32, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}),
            UInt32(0x06),
            ptr,
            handle,
        ) != 0 || return nothing
        found = pe_export_symbol(handle[], ptr)
        found === nothing && return nothing
        name, offset = found
        return (Libdl.dlpath(handle[]), name, offset)
    else
        info = Ref(DlInfo(C_NULL, C_NULL, C_NULL, C_NULL))
        ccall(:dladdr, Cint, (Ptr{Cvoid}, Ref{DlInfo}), ptr, info) != 0 || return nothing
        (info[].fname == C_NULL || info[].sname == C_NULL) && return nothing
        return (unsafe_string(info[].fname), unsafe_string(info[].sname), Int(ptr - info[].saddr))
    end
end

# The symbol of a C library that the address `ptr` of this process belongs to, as `cglobal`
# takes it where the code runs: `(symbol, library, offset)`, with an empty library for a
# symbol that the process finds by itself. `nothing` if no symbol gives `ptr` again.
function c_symbol(ptr::Ptr{Cvoid})::Union{Nothing, Tuple{String, String, Int}}
    found = library_symbol(ptr)
    found === nothing && return nothing
    file, name, offset = found
    # The name of the library also holds where the libraries are in another place than here,
    # which its path does not.
    for library in ("", basename(file), file)
        c_symbol_address(name, library) + offset == ptr && return (name, library, offset)
    end
    return nothing
end

# A `ccall` into a library is a call of the declaration `ejlstr$<symbol>$<library>`, or of
# `ejlptr$<symbol>$<address of the name of the library>`, which `JIT.prepare!` resolves to the
# address the symbol has in this process. Call through the slot of the symbol instead.
function relocate_library_symbols!(slots::AOTValueSlots)
    for f in collect(slots.mod.functions)
        name = f.name
        by_name = startswith(name, "ejlstr\$")
        (by_name || startswith(name, "ejlptr\$")) || continue
        _, symbol, library = split(name, '$'; limit = 3)
        if !by_name
            # Julia names the process and its own libraries by the addresses 1 to 3, and leaves
            # the choice between them to the lookup with 0, as `cglobal` does without a library.
            addr = parse(UInt, library)
            library = addr <= 3 ? "" : unsafe_string(Ptr{Cchar}(addr))
        end
        if isempty(f.uses)
            LLVM.erase!(f)
        else
            replace_global_with_slot!(f, aot_symbol_slot!(slots, symbol, library))
        end
    end
    return nothing
end

# Julia's code generator refers to a global of its runtime (`jl_nothing`, `jl_small_typeof`)
# by its name. An image cannot be linked against the global of another library on every
# platform, as Julia itself never does: refer to it through the slot of the symbol.
function relocate_c_globals!(slots::AOTValueSlots)
    for g in collect(slots.mod.globals)
        LLVM.isdeclaration(g) && !g.threadlocal || continue
        name = g.name
        (startswith(name, "enzyme_aot_") || startswith(name, "ejl_")) && continue
        c_symbol_address(name, "") == C_NULL && continue
        if isempty(g.uses)
            LLVM.erase!(g)
        else
            replace_global_with_slot!(g, aot_symbol_slot!(slots, name, ""))
        end
    end
    return nothing
end

# On Windows (Julia 1.12+), `libjulia.dll.a` exports the public `jl_*` trampoline symbols only
# as `__imp_jl_*` entries (without direct-call thunks), so `lld --disable-auto-import` fails
# to link direct calls to `jl_throw`, `jl_errorf`, etc. Rewrite declarations of `jl_*` runtime
# functions to their `ijl_*` entry points in `libjulia-internal`, matching Julia's codegen.
function internalize_julia_functions!(mod::LLVM.Module)
    hnd = unsafe_load(cglobal(:jl_libjulia_internal_handle, Ptr{Cvoid}))
    for f in collect(mod.functions)
        LLVM.isdeclaration(f) || continue
        name = f.name
        startswith(name, "jl_") || continue
        iname = "i" * name
        Libdl.dlsym(hnd, iname; throw_error = false) === nothing && continue
        if isempty(f.uses)
            LLVM.erase!(f)
        elseif haskey(mod.functions, iname)
            target = mod.functions[iname]
            rep = f.value_type == target.value_type ? target : LLVM.const_pointercast(target, f.value_type)
            replace_uses!(f, rep)
            LLVM.erase!(f)
        else
            f.name = iname
        end
    end
    return nothing
end

# Julia's code generator writes the address of a C function or global that it resolved into
# the code, and `restore_lookups` the address of each function that it knows by name. Refer to
# each through the slot of its symbol instead. An address that is no symbol stays, which
# `check_aot_inline_module` reports.
function relocate_c_addresses!(slots::AOTValueSlots)
    for (c, users) in baked_addresses(slots.mod, false)
        found = c_symbol(Ptr{Cvoid}(something(baked_address(c, false))))
        found === nothing && continue
        symbol, library, offset = found
        load_slot_in_users!(users, c, aot_symbol_slot!(slots, symbol, library), offset)
    end
    return nothing
end

"""
    prepare_aot_inline_values!(mod, meta) -> Vector{Any}

Remove everything from an `InlineABI` module compiled for an image that holds only in the
process that compiled it, and return the Julia values the module refers to, in the order of
their slots.

- Julia values: the slots of Julia's code generator, `ejl_*` globals, and values written in by
  address (`unsafe_to_llvm` without a name) become loads from numbered slots
  `@enzyme_aot_val_1` .. `@enzyme_aot_val_N`. `enzyme_call` gives the values to
  `Base.llvmcall`, so Julia's AOT compiler serializes and relocates them into the image.
- C symbols: `ejlstr\$`/`ejlptr\$` declarations, globals of Julia's runtime, and addresses of
  C functions and globals written into the code become loads from slots
  `@enzyme_aot_sym\$<symbol>\$<library>`, which `enzyme_call` fills with `cglobal`.

Julia binds the slots of the values that the `llvmcall` is given with its module
([`bound_aot_values!`](@ref)), [`bind_aot_slots!`](@ref) connects the other slots to the
arguments of the `llvmcall`, and [`check_aot_inline_module`](@ref) checks that nothing of the
process is left.
"""
function prepare_aot_inline_values!(mod::LLVM.Module, meta)::Vector{Any}
    slots = AOTValueSlots(mod)

    @static if HAS_GPUCOMPILER_2
        for rec in (meta.relocations::GPUCompiler.Relocations).records
            gv = get(mod.globals, rec.name, nothing)
            gv === nothing && continue
            if rec.kind === GPUCompiler.SlotSite && rec.target isa GPUCompiler.JuliaValueRef
                redirect_slot_to_aot_value!(slots, gv, rec.target.value)
            elseif !isempty(gv.uses)
                error(lazy"Enzyme internal error: cannot relocate $(rec.name), a $(rec.kind) of a $(typeof(rec.target))")
            end
        end
    end

    # `ejl_<key>` globals: well-known Julia globals, Enzyme runtime helpers, and inserted values.
    inserted = (meta.value_table::JuliaValueTable).inserted
    for g in collect(mod.globals)
        name = g.name
        startswith(name, "ejl_") || continue
        found = ejl_value(name[(ncodeunits("ejl_") + 1):end], inserted)
        found === nothing && continue
        if isempty(g.uses)
            LLVM.erase!(g)
        else
            replace_global_with_slot!(g, aot_value_slot!(slots, something(found)))
        end
    end

    relocate_baked_values!(slots)
    relocate_library_symbols!(slots)
    relocate_c_globals!(slots)
    internalize_julia_functions!(mod)
    relocate_c_addresses!(slots)

    return slots.values
end

"""
    check_aot_inline_module(mod)

Throw if the `InlineABI` module `mod`, compiled for an image (see
[`prepare_aot_inline_values!`](@ref)), still refers to something that only the process
compiling it has: an address, or a name that only the JIT of Enzyme resolves. The code would
otherwise crash where it runs.
"""
function check_aot_inline_module(mod::LLVM.Module)
    for g in mod.globals
        if LLVM.isdeclaration(g)
            isempty(g.uses) && continue
            (startswith(g.name, "ejl_") || haskey(g.metadata, "julia.constgv")) &&
                error(lazy"Enzyme: cannot compile this derivative into an image: its code refers to a Julia value that Enzyme has no record of, $(g.name)")
        elseif g.initializer !== nothing
            c = find_baked_address(g.initializer, false)
            c === nothing || aot_address_error(c, string(g))
        end
    end
    left = baked_addresses(mod, false)
    isempty(left) || aot_address_error(left[1].first, string(left[1].second[1]))
    return nothing
end

function aot_address_error(c::LLVM.Value, user::String)
    addr = something(baked_address(c, false))
    found = library_symbol(Ptr{Cvoid}(addr))
    what = found === nothing ? "" : " ($(found[2]) + $(found[3]) in $(found[1]))"
    error("Enzyme: cannot compile this derivative into an image: its code refers to the address 0x$(string(addr; base = 16))$what, which only the process compiling it has:\n$user")
end

# Let the function or call `obj` read global memory, in addition to what it accesses already.
function add_global_read_effect!(obj::Union{LLVM.Function, LLVM.CallBase})
    old = LLVM.MemoryEffects(obj.memory_effects)
    (old[:other] == :read || old[:other] == :readwrite) && return nothing
    eff = if LLVM.version() >= v"16"
        old | LLVM.MemoryEffects(; other = :read)
    elseif old.access == :none
        LLVM.MemoryEffects(:read)
    else
        LLVM.MemoryEffects(:readwrite)
    end
    obj.memory_effects = eff
    return nothing
end

"""
    bind_aot_slots!(mod, llvm_f, names, args)

Connect the slots `names` that [`prepare_aot_inline_values!`](@ref) left in `mod` to `args`,
the trailing arguments `Base.llvmcall` passes into `llvm_f`: a Julia value for a value slot,
the address of the symbol for a symbol slot.

The code of the thunk is inlined into `llvm_f` by now. A slot that only `llvm_f` loads from
becomes its argument. A slot that the functions `llvm_f` calls use too (they are not all
inlined) becomes a global of the module, which `llvm_f` stores its argument to when it is
entered. Every call stores the same address, so the stores and loads are atomic only to make
the race of two threads a defined one.
"""
function bind_aot_slots!(mod::LLVM.Module, llvm_f::LLVM.Function, names::Vector{String}, args::Vector{LLVM.Value})
    isempty(args) && return nothing
    T_derived = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Derived)
    word_align = sizeof(Ptr{Cvoid})
    # Before 1.13 the GC lowering finds the pgcstack of `llvm_f` by a `julia.get_pgcstack` call
    # that is the first instruction (see `use_gcstack_arg!`).
    entry_inst = first(llvm_f.entry.instructions)
    after_pgcstack =
        entry_inst isa LLVM.CallInst &&
        entry_inst.called_operand isa LLVM.Function &&
        (entry_inst.called_operand::LLVM.Function).name == "julia.get_pgcstack"
    # The functions other than `llvm_f` that read a slot.
    readers = Set{LLVM.Function}()
    @dispose B = IRBuilder() begin
        position!(B, after_pgcstack ? LLVM.after(entry_inst) : LLVM.before(entry_inst))
        for (name, arg) in zip(names, args)
            gv = get(mod.globals, name, nothing)
            gv === nothing && continue
            uses = collect(gv.uses)
            if isempty(uses)
                LLVM.erase!(gv)
                continue
            end
            slot_ty = gv.global_value_type
            arg_ty = arg.value_type
            addr = if isa(arg_ty, LLVM.IntegerType)
                # Before 1.12, a `Ptr{Cvoid}` is an integer in Julia's IR.
                inttoptr!(B, arg, slot_ty)
            elseif LLVM.addrspace(arg_ty) == Tracked
                # The thunk keeps the value alive, as it would a value the code held by address.
                emit_pointerfromobjref!(B, addrspacecast!(B, arg, T_derived))
            else
                arg
            end
            addr = pointercast!(B, addr, slot_ty)

            only_loads = true
            for u in uses
                user = u.user
                if !(user isa LLVM.LoadInst && user.parent.parent == llvm_f)
                    only_loads = false
                    break
                end
            end
            if only_loads
                for u in uses
                    ld = u.user::LLVM.LoadInst
                    replace_uses!(ld, pointercast!(B, addr, ld.value_type))
                    LLVM.erase!(ld)
                end
                LLVM.erase!(gv)
                continue
            end

            gv.constant = false
            gv.linkage = LLVM.Linkage.Internal
            gv.initializer = LLVM.null(slot_ty)
            gv.alignment = word_align
            st = store!(B, addr, gv)
            st.alignment = word_align
            st.ordering = LLVM.API.LLVMAtomicOrderingUnordered
            # The slot is no longer a constant: neither are the loads from it, through a cast
            # of its address or not.
            work = LLVM.Value[gv]
            seen = Set{LLVM.Value}()
            while !isempty(work)
                v = pop!(work)
                for u in v.uses
                    user = u.user
                    user in seen && continue
                    push!(seen, user)
                    if user isa LLVM.ConstantExpr || user isa LLVM.ConstantAggregate
                        push!(work, user)
                        continue
                    end
                    user isa LLVM.Instruction || continue
                    if user isa LLVM.LoadInst
                        delete!(user.metadata, "tbaa")
                        delete!(user.metadata, "invariant.load")
                        user.alignment = word_align
                        user.ordering = LLVM.API.LLVMAtomicOrderingUnordered
                    elseif user isa LLVM.PHIInst || user isa LLVM.SelectInst || user isa LLVM.BitCastInst
                        # The code chooses between slots and loads through the choice.
                        push!(work, user)
                    end
                    fn = user.parent.parent
                    fn == llvm_f || push!(readers, fn)
                end
            end
        end
    end
    # A function that reads a slot reads global memory, and so does every function that calls
    # it: without that in their memory effects, LLVM removes the store in `llvm_f` as dead.
    work = collect(readers)
    while !isempty(work)
        fn = pop!(work)
        add_global_read_effect!(fn)
        for u in fn.uses
            user = u.user
            user isa LLVM.Instruction || continue
            if user isa LLVM.CallBase && LLVM.called_operand(user) == fn
                add_global_read_effect!(user)
            end
            caller = user.parent.parent
            if caller != llvm_f && !(caller in readers)
                push!(readers, caller)
                push!(work, caller)
            end
        end
    end
    return nothing
end
