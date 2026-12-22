# Compatibility layer allowing Enzyme.jl (written against LLVM.jl 10's API) to run on
# LLVM.jl 9.x without type piracy or modifying call sites throughout the codebase.
#
# Loaded only when `!Enzyme.HAS_LLVM_10`. On LLVM.jl 10+, this file is never included and
# `include_llvm` falls straight through to `Base.include`.

module LLVMCompat

import LLVM

# ============================================================================
# Scoped enum modules (e.g. LLVM.Linkage.Internal === LLVM.API.LLVMInternalLinkage)
# ============================================================================

const _ENUM_SCOPES = (
    (:Linkage, :LLVMLinkage, "LLVM", "Linkage", ()),
    (:Visibility, :LLVMVisibility, "LLVM", "Visibility", ()),
    (:DLLStorageClass, :LLVMDLLStorageClass, "LLVM", "StorageClass", (:DLLImport => :Import, :DLLExport => :Export)),
    (:UnnamedAddr, :LLVMUnnamedAddr, "LLVM", "UnnamedAddr", ()),
    (:ThreadLocalMode, :LLVMThreadLocalMode, "LLVM", "TLSModel", ()),
    (:CallConv, :LLVMCallConv, "LLVM", "CallConv", ()),
    (:IntPredicate, :LLVMIntPredicate, "LLVMInt", "", ()),
    (:RealPredicate, :LLVMRealPredicate, "LLVMReal", "", (:PredicateFalse => :False, :PredicateTrue => :True)),
    (:Opcode, :LLVMOpcode, "LLVM", "", ()),
    (:TypeKind, :LLVMTypeKind, "LLVM", "TypeKind", ()),
    (:ValueKind, :LLVMValueKind, "LLVM", "ValueKind", ()),
    (:AtomicOrdering, :LLVMAtomicOrdering, "LLVMAtomicOrdering", "", ()),
    (:AtomicRMWBinOp, :LLVMAtomicRMWBinOp, "LLVMAtomicRMWBinOp", "", ()),
    (:TailCallKind, :LLVMTailCallKind, "LLVMTailCallKind", "", ()),
    (:ModuleFlagBehavior, :LLVMModuleFlagBehavior, "LLVMModuleFlagBehavior", "", ()),
    (:CodeGenOptLevel, :LLVMCodeGenOptLevel, "LLVMCodeGenLevel", "", ()),
    (:CodeGenFileType, :LLVMCodeGenFileType, "LLVM", "File", ()),
    (:RelocMode, :LLVMRelocMode, "LLVMReloc", "", ()),
    (:CodeModel, :LLVMCodeModel, "LLVMCodeModel", "", ()),
    (:ByteOrdering, :LLVMByteOrdering, "LLVM", "Endian", ()),
)

for (scope, typename, prefix, suffix, renames) in _ENUM_SCOPES
    isdefined(LLVM.API, typename) || continue
    T = getfield(LLVM.API, typename)
    rename_map = Dict{Symbol, Symbol}(renames)
    body = Expr(:block, :(const T = $T))
    seen = Set{Symbol}()
    for raw in names(LLVM.API; all = true)
        isdefined(LLVM.API, raw) && isconst(LLVM.API, raw) || continue
        val = getfield(LLVM.API, raw)
        typeof(val) === T || continue
        str = String(raw)
        startswith(str, prefix) || continue
        str = chopprefix(str, prefix)
        str = chopsuffix(str, suffix)
        sym = get(rename_map, Symbol(str), Symbol(str))
        (Base.isidentifier(sym) && !(sym in seen)) || continue
        push!(seen, sym)
        push!(body.args, :(const $sym = $val))
    end
    Core.eval(@__MODULE__, Expr(:module, false, scope, body))
end

# ============================================================================
# Attribute kind ID <-> Symbol table
# ============================================================================

# Standard LLVM attribute names (LLVM 15–22). Populated lazily on first use and refreshed in
# `__init__()` so precompile workloads and runtime sessions both see exact C API kind IDs.
const _KNOWN_ATTR_NAMES = (
    :align, :alignstack, :allockind, :allocsize, :alwaysinline, :argmemonly, :builtin,
    :byref, :byval, :captures, :cold, :convergent, :dead_on_return, :dead_on_unwind,
    :dereferenceable, :dereferenceable_or_null, :disable_sanitizer_instrumentation,
    :elementtype, :fn_ret_thunk_extern, :hot, :immarg, :inaccessiblemem_or_argmemonly,
    :inaccessiblememonly, :inalloca, :initializes, :inlinehint, :inreg, :jumptable,
    :memory, :minsize, :mustprogress, :naked, :nest, :noalias, :nobuiltin, :nocallback,
    :nocapture, :nocf_check, :noduplicate, :nofpclass, :nofree, :noimplicitfloat, :noinline,
    :nomerge, :nonlazybind, :nonnull, :noprofile, :norecurse, :noredzone, :noreturn,
    :nosanitize_bounds, :nosanitize_coverage, :nosync, :noundef, :nounwind, :null_pointer_is_valid,
    :optforfuzzing, :optnone, :optsize, :preallocated, :presplitcoroutine, :range, :readnone,
    :readonly, :returned, :returns_twice, :safestack, :sanitize_address, :sanitize_hwaddress,
    :sanitize_memory, :sanitize_memtag, :sanitize_numerical_stability, :sanitize_realtime,
    :sanitize_realtime_blocking, :sanitize_thread, :shadowcallstack, :signext, :skipprofile,
    :speculatable, :speculative_load_hardening, :sret, :ssp, :sspreq, :sspstrong, :strictfp,
    :swiftasync, :swifterror, :swiftself, :uwtable, :vscale_range, :willreturn, :writable,
    :writeonly, :zeroext,
)

const _ATTR_ID_TO_SYM = Dict{UInt32, Symbol}()
const _ATTR_SYM_TO_ID = Dict{Symbol, UInt32}()

function _populate_attr_kinds!()
    empty!(_ATTR_ID_TO_SYM)
    empty!(_ATTR_SYM_TO_ID)
    for sym in _KNOWN_ATTR_NAMES
        s = String(sym)
        id = UInt32(LLVM.API.LLVMGetEnumAttributeKindForName(s, ncodeunits(s)))
        if id != 0
            _ATTR_ID_TO_SYM[id] = sym
            _ATTR_SYM_TO_ID[sym] = id
        end
    end
    return nothing
end

@inline function _ensure_attr_kinds!()
    isempty(_ATTR_SYM_TO_ID) && _populate_attr_kinds!()
    return nothing
end

function __init__()
    _populate_attr_kinds!()
    return nothing
end

function _attr_kind_id(name::Symbol)::UInt32
    _ensure_attr_kinds!()
    id = get(_ATTR_SYM_TO_ID, name, UInt32(0))
    if id == 0
        s = String(name)
        id = UInt32(LLVM.API.LLVMGetEnumAttributeKindForName(s, ncodeunits(s)))
        if id != 0
            _ATTR_SYM_TO_ID[name] = id
            _ATTR_ID_TO_SYM[id] = name
        end
    end
    return id
end

function _attr_kind_id(name::AbstractString)::UInt32
    s = String(name)
    return UInt32(LLVM.API.LLVMGetEnumAttributeKindForName(s, ncodeunits(s)))
end

function _attr_kind_sym(id::Integer)::Symbol
    _ensure_attr_kinds!()
    return get(_ATTR_ID_TO_SYM, UInt32(id), Symbol())
end

_kind(attr::LLVM.StringAttribute) = LLVM.kind(attr)
_kind(attr::LLVM.Attribute) = _attr_kind_sym(LLVM.API.LLVMGetEnumAttributeKind(attr))

enum_attribute(kind::Symbol, val::Integer = 0) = LLVM.EnumAttribute(String(kind), val)
enum_attribute(kind::AbstractString, val::Integer = 0) = LLVM.EnumAttribute(String(kind), val)
type_attribute(kind::Symbol, ty::LLVM.LLVMType) = LLVM.TypeAttribute(String(kind), ty)
type_attribute(kind::AbstractString, ty::LLVM.LLVMType) = LLVM.TypeAttribute(String(kind), ty)
string_attribute(kind::AbstractString, val::AbstractString = "") =
    LLVM.StringAttribute(String(kind), String(val))

# ============================================================================
# Attribute set views (Function and CallBase)
# ============================================================================

abstract type _AttrSetView end

struct FnAttrSetView <: _AttrSetView
    f::LLVM.Function
    idx::LLVM.API.LLVMAttributeIndex
end

struct CallAttrSetView <: _AttrSetView
    inst::LLVM.CallBase
    idx::LLVM.API.LLVMAttributeIndex
end

Base.eltype(::Type{<:_AttrSetView}) = LLVM.Attribute

Base.length(v::FnAttrSetView) = Int(LLVM.API.LLVMGetAttributeCountAtIndex(v.f, v.idx))
Base.length(v::CallAttrSetView) = Int(LLVM.API.LLVMGetCallSiteAttributeCount(v.inst, v.idx))
Base.isempty(v::_AttrSetView) = length(v) == 0

function Base.collect(v::FnAttrSetView)
    n = length(v)
    refs = Vector{LLVM.API.LLVMAttributeRef}(undef, n)
    n > 0 && LLVM.API.LLVMGetAttributesAtIndex(v.f, v.idx, refs)
    return LLVM.Attribute[LLVM.Attribute(r) for r in refs]
end

function Base.collect(v::CallAttrSetView)
    n = length(v)
    refs = Vector{LLVM.API.LLVMAttributeRef}(undef, n)
    n > 0 && LLVM.API.LLVMGetCallSiteAttributes(v.inst, v.idx, refs)
    return LLVM.Attribute[LLVM.Attribute(r) for r in refs]
end

function Base.iterate(v::_AttrSetView)
    items = collect(v)
    return isempty(items) ? nothing : (items[1], (items, 2))
end
function Base.iterate(::_AttrSetView, (items, i))
    return i > length(items) ? nothing : (items[i], (items, i + 1))
end

Base.push!(v::FnAttrSetView, attr::LLVM.Attribute) =
    (LLVM.API.LLVMAddAttributeAtIndex(v.f, v.idx, attr); v)
Base.push!(v::CallAttrSetView, attr::LLVM.Attribute) =
    (LLVM.API.LLVMAddCallSiteAttribute(v.inst, v.idx, attr); v)

function Base.append!(v::_AttrSetView, attrs)
    for a in attrs
        push!(v, a)
    end
    return v
end

function _attr_ref(v::FnAttrSetView, id::UInt32)
    id == 0 && return LLVM.API.LLVMAttributeRef(C_NULL)
    return LLVM.API.LLVMGetEnumAttributeAtIndex(v.f, v.idx, id)
end
function _attr_ref(v::CallAttrSetView, id::UInt32)
    id == 0 && return LLVM.API.LLVMAttributeRef(C_NULL)
    return LLVM.API.LLVMGetCallSiteEnumAttribute(v.inst, v.idx, id)
end
_attr_ref(v::_AttrSetView, k::Symbol) = _attr_ref(v, _attr_kind_id(k))
function _attr_ref(v::FnAttrSetView, k::AbstractString)
    s = String(k)
    return LLVM.API.LLVMGetStringAttributeAtIndex(v.f, v.idx, s, ncodeunits(s))
end
function _attr_ref(v::CallAttrSetView, k::AbstractString)
    s = String(k)
    return LLVM.API.LLVMGetCallSiteStringAttribute(v.inst, v.idx, s, ncodeunits(s))
end

Base.haskey(v::_AttrSetView, k::Union{Symbol, AbstractString}) = _attr_ref(v, k) != C_NULL

function Base.get(v::_AttrSetView, k::Union{Symbol, AbstractString}, default)
    ref = _attr_ref(v, k)
    return ref == C_NULL ? default : LLVM.Attribute(ref)
end

function Base.getindex(v::_AttrSetView, k::Union{Symbol, AbstractString})
    ref = _attr_ref(v, k)
    ref == C_NULL && throw(KeyError(k))
    return LLVM.Attribute(ref)
end

function Base.in(attr::LLVM.Attribute, v::_AttrSetView)
    ref = attr isa LLVM.StringAttribute ? _attr_ref(v, LLVM.kind(attr)) :
        _attr_ref(v, UInt32(LLVM.API.LLVMGetEnumAttributeKind(attr)))
    return ref == attr.ref
end

function _remove_attr!(v::FnAttrSetView, id::UInt32)
    id == 0 || LLVM.API.LLVMRemoveEnumAttributeAtIndex(v.f, v.idx, id)
    return v
end
function _remove_attr!(v::CallAttrSetView, id::UInt32)
    id == 0 || LLVM.API.LLVMRemoveCallSiteEnumAttribute(v.inst, v.idx, id)
    return v
end
function _remove_attr!(v::FnAttrSetView, k::AbstractString)
    s = String(k)
    LLVM.API.LLVMRemoveStringAttributeAtIndex(v.f, v.idx, s, ncodeunits(s))
    return v
end
function _remove_attr!(v::CallAttrSetView, k::AbstractString)
    s = String(k)
    LLVM.API.LLVMRemoveCallSiteStringAttribute(v.inst, v.idx, s, ncodeunits(s))
    return v
end

Base.delete!(v::_AttrSetView, k::Symbol) = _remove_attr!(v, _attr_kind_id(k))
Base.delete!(v::_AttrSetView, k::AbstractString) = _remove_attr!(v, k)
Base.delete!(v::_AttrSetView, attr::LLVM.StringAttribute) = _remove_attr!(v, LLVM.kind(attr))
Base.delete!(v::_AttrSetView, attr::LLVM.Attribute) =
    _remove_attr!(v, UInt32(LLVM.API.LLVMGetEnumAttributeKind(attr)))

struct ParamAttrListView <: AbstractVector{FnAttrSetView}
    f::LLVM.Function
end
Base.size(v::ParamAttrListView) = (Int(LLVM.API.LLVMCountParams(v.f)),)
Base.IndexStyle(::Type{ParamAttrListView}) = IndexLinear()
function Base.getindex(v::ParamAttrListView, i::Int)
    @boundscheck 1 <= i <= length(v) || throw(BoundsError(v, i))
    return FnAttrSetView(v.f, LLVM.API.LLVMAttributeIndex(i))
end

struct ArgAttrListView <: AbstractVector{CallAttrSetView}
    inst::LLVM.CallBase
end
Base.size(v::ArgAttrListView) = (Int(LLVM.API.LLVMGetNumArgOperands(v.inst)),)
Base.IndexStyle(::Type{ArgAttrListView}) = IndexLinear()
function Base.getindex(v::ArgAttrListView, i::Int)
    @boundscheck 1 <= i <= length(v) || throw(BoundsError(v, i))
    return CallAttrSetView(v.inst, LLVM.API.LLVMAttributeIndex(i))
end

const _FN_ATTR_IDX = reinterpret(LLVM.API.LLVMAttributeIndex, LLVM.API.LLVMAttributeFunctionIndex)
const _RET_ATTR_IDX = reinterpret(LLVM.API.LLVMAttributeIndex, LLVM.API.LLVMAttributeReturnIndex)

_function_attributes(f::LLVM.Function) = FnAttrSetView(f, _FN_ATTR_IDX)
_function_attributes(c::LLVM.CallBase) = CallAttrSetView(c, _FN_ATTR_IDX)
_return_attributes(f::LLVM.Function) = FnAttrSetView(f, _RET_ATTR_IDX)
_return_attributes(c::LLVM.CallBase) = CallAttrSetView(c, _RET_ATTR_IDX)
_parameter_attributes(f::LLVM.Function) = ParamAttrListView(f)
_parameter_attributes(f::LLVM.Function, i::Integer) = ParamAttrListView(f)[Int(i)]
_argument_attributes(c::LLVM.CallBase) = ArgAttrListView(c)
_argument_attributes(c::LLVM.CallBase, i::Integer) = ArgAttrListView(c)[Int(i)]

# ============================================================================
# MemoryEffects (matches LLVM.jl 10 across LLVM 15–22)
# ============================================================================

struct MemoryEffects
    data::UInt32
    MemoryEffects(data::UInt32) = new(data)
end

MemoryEffects(effects::MemoryEffects) = effects

function _memory_locations()
    if LLVM.version() >= v"22"
        return (:argmem, :inaccessiblemem, :errnomem, :other, :target_mem0, :target_mem1)
    elseif LLVM.version() >= v"21"
        return (:argmem, :inaccessiblemem, :errnomem, :other)
    else
        return (:argmem, :inaccessiblemem, :other)
    end
end

const _MEMORY_ACCESS_KINDS = (:none, :read, :write, :readwrite)

function _memory_location_pos(loc::Symbol)
    pos = findfirst(==(loc), _memory_locations())
    pos === nothing && throw(ArgumentError("Unknown memory location $(repr(loc))"))
    return 2 * (pos - 1)
end

function _memory_access_value(kind::Symbol)
    val = findfirst(==(kind), _MEMORY_ACCESS_KINDS)
    val === nothing && throw(ArgumentError("Unknown memory access kind $(repr(kind))"))
    return UInt32(val - 1)
end

function MemoryEffects(default::Symbol = :none; kwargs...)
    _memory_access_value(default)
    for loc in keys(kwargs)
        _memory_location_pos(loc)
    end
    data = UInt32(0)
    for loc in _memory_locations()
        data |= _memory_access_value(get(kwargs, loc, default)) << _memory_location_pos(loc)
    end
    return MemoryEffects(data)
end

Base.getindex(e::MemoryEffects, loc::Symbol) =
    _MEMORY_ACCESS_KINDS[((e.data >> _memory_location_pos(loc)) & 0x03) + 1]

function access(e::MemoryEffects)
    val = UInt32(0)
    for loc in _memory_locations()
        val |= (e.data >> _memory_location_pos(loc)) & 0x03
    end
    return _MEMORY_ACCESS_KINDS[val + 1]
end

Base.getproperty(e::MemoryEffects, s::Symbol) = s === :access ? access(e) : getfield(e, s)
Base.:|(a::MemoryEffects, b::MemoryEffects) = MemoryEffects(a.data | b.data)
Base.:&(a::MemoryEffects, b::MemoryEffects) = MemoryEffects(a.data & b.data)
Base.:(==)(a::MemoryEffects, b::MemoryEffects) = a.data == b.data

function MemoryEffects(attr::LLVM.EnumAttribute)
    LLVM.version() >= v"16" || throw(ArgumentError("The memory attribute requires LLVM 16+"))
    _kind(attr) === :memory || throw(ArgumentError("Expected a memory attribute, got $attr"))
    return MemoryEffects(UInt32(LLVM.value(attr)))
end

enum_attribute(effects::MemoryEffects) = enum_attribute(:memory, effects.data)

function _legacy_memory_effects()
    return (
        :readnone => MemoryEffects(:none),
        :readonly => MemoryEffects(:read),
        :writeonly => MemoryEffects(:write),
        :argmemonly => MemoryEffects(argmem = :readwrite),
        :inaccessiblememonly => MemoryEffects(inaccessiblemem = :readwrite),
        :inaccessiblemem_or_argmemonly => MemoryEffects(argmem = :readwrite, inaccessiblemem = :readwrite),
    )
end

function _legacy_memory_effects_of(attrs::_AttrSetView)
    effects = MemoryEffects(:readwrite)
    for (k, restriction) in _legacy_memory_effects()
        haskey(attrs, k) && (effects &= restriction)
    end
    return effects
end

function _legacy_memory_attributes(effects::MemoryEffects)
    accessed = filter(loc -> effects[loc] != :none, _memory_locations())
    isempty(accessed) && return LLVM.EnumAttribute[enum_attribute(:readnone)]
    k = effects[first(accessed)]
    unrepresentable() = throw(ArgumentError("$effects cannot be represented before LLVM 16"))
    all(loc -> effects[loc] == k, accessed) || unrepresentable()
    attrs = LLVM.EnumAttribute[]
    k == :read && push!(attrs, enum_attribute(:readonly))
    k == :write && push!(attrs, enum_attribute(:writeonly))
    if :other in accessed
        length(accessed) == length(_memory_locations()) || unrepresentable()
    elseif accessed == (:argmem,)
        push!(attrs, enum_attribute(:argmemonly))
    elseif accessed == (:inaccessiblemem,)
        push!(attrs, enum_attribute(:inaccessiblememonly))
    else
        push!(attrs, enum_attribute(:inaccessiblemem_or_argmemonly))
    end
    return attrs
end

function MemoryEffects(attrs::_AttrSetView)
    LLVM.version() >= v"16" || return _legacy_memory_effects_of(attrs)
    ref = _attr_ref(attrs, :memory)
    ref == C_NULL && return MemoryEffects(:readwrite)
    return MemoryEffects(LLVM.EnumAttribute(ref))
end

function memory_effects!(attrs::_AttrSetView, effects::MemoryEffects)
    if LLVM.version() >= v"16"
        push!(attrs, enum_attribute(effects))
    else
        new = _legacy_memory_attributes(effects)
        for (k, _) in _legacy_memory_effects()
            delete!(attrs, k)
        end
        append!(attrs, new)
    end
    return effects
end

# ============================================================================
# Insertion points (LLVM.before, LLVM.after, LLVM.at_begin, LLVM.at_end, move!)
# ============================================================================

struct InsertionPoint
    kind::Symbol
    target::Union{LLVM.Instruction, LLVM.BasicBlock}
end

before(inst::LLVM.Instruction) = InsertionPoint(:before, inst)
after(inst::LLVM.Instruction) = InsertionPoint(:after, inst)
at_begin(bb::LLVM.BasicBlock) = InsertionPoint(:at_begin, bb)
at_end(bb::LLVM.BasicBlock) = InsertionPoint(:at_end, bb)

# Dispatching on our own `InsertionPoint` type is not type piracy.
function LLVM.position!(B::LLVM.IRBuilder, ip::InsertionPoint)
    if ip.kind === :before
        LLVM.position!(B, ip.target::LLVM.Instruction)
    elseif ip.kind === :at_end
        LLVM.position!(B, ip.target::LLVM.BasicBlock)
    elseif ip.kind === :at_begin
        bb = ip.target::LLVM.BasicBlock
        if isempty(LLVM.instructions(bb))
            LLVM.position!(B, bb)
        else
            LLVM.position!(B, first(LLVM.instructions(bb)))
        end
    else # :after
        inst = ip.target::LLVM.Instruction
        nxt = LLVM.nextinst(inst)
        if nxt === nothing
            LLVM.position!(B, LLVM.parent(inst))
        else
            LLVM.position!(B, nxt)
        end
    end
    return B
end

function move!(inst::LLVM.Instruction, ip::InsertionPoint)
    LLVM.remove!(inst)
    LLVM.@dispose b = LLVM.IRBuilder() begin
        LLVM.position!(b, ip)
        insert!(b, inst)
    end
    return inst
end

# ============================================================================
# Collection views & IR helpers missing or changed in LLVM.jl 9
# ============================================================================

struct ModuleFunctionsView
    mod::LLVM.Module
end

Base.eltype(::Type{ModuleFunctionsView}) = LLVM.Function
Base.IteratorSize(::Type{ModuleFunctionsView}) = Base.SizeUnknown()
Base.isempty(v::ModuleFunctionsView) = LLVM.API.LLVMGetLastFunction(v.mod) == C_NULL
Base.haskey(v::ModuleFunctionsView, name::AbstractString) = haskey(LLVM.functions(v.mod), String(name))
Base.getindex(v::ModuleFunctionsView, name::AbstractString) = LLVM.functions(v.mod)[String(name)]
Base.get(v::ModuleFunctionsView, name::AbstractString, default) = haskey(v, name) ? v[name] : default
function Base.get!(f::Base.Callable, v::ModuleFunctionsView, name::AbstractString)
    s = String(name)
    haskey(v, s) && return v[s]
    if LLVM.API.LLVMGetNamedGlobal(v.mod, s) != C_NULL ||
            LLVM.API.LLVMGetNamedGlobalAlias(v.mod, s, ncodeunits(s)) != C_NULL
        throw(ArgumentError("Name \"$s\" is already in use by another global in the module"))
    end
    fn = f()
    if !(fn isa LLVM.Function) || LLVM.name(fn) != s || LLVM.parent(fn) != v.mod
        fn isa LLVM.Function && LLVM.parent(fn) == v.mod && LLVM.erase!(fn)
        throw(ArgumentError("get! must create a function called \"$s\" in the module"))
    end
    return fn
end
function Base.first(v::ModuleFunctionsView)
    ref = LLVM.API.LLVMGetFirstFunction(v.mod)
    ref == C_NULL && throw(BoundsError(v))
    return LLVM.Function(ref)
end
function Base.last(v::ModuleFunctionsView)
    ref = LLVM.API.LLVMGetLastFunction(v.mod)
    ref == C_NULL && throw(BoundsError(v))
    return LLVM.Function(ref)
end
function Base.iterate(v::ModuleFunctionsView, state = LLVM.API.LLVMGetFirstFunction(v.mod))
    return state == C_NULL ? nothing : (LLVM.Function(state), LLVM.API.LLVMGetNextFunction(state))
end

struct ModuleGlobalsView
    mod::LLVM.Module
end

Base.eltype(::Type{ModuleGlobalsView}) = LLVM.GlobalVariable
Base.IteratorSize(::Type{ModuleGlobalsView}) = Base.SizeUnknown()
Base.isempty(v::ModuleGlobalsView) = LLVM.API.LLVMGetLastGlobal(v.mod) == C_NULL
Base.haskey(v::ModuleGlobalsView, name::AbstractString) = haskey(LLVM.globals(v.mod), String(name))
Base.getindex(v::ModuleGlobalsView, name::AbstractString) = LLVM.globals(v.mod)[String(name)]
Base.get(v::ModuleGlobalsView, name::AbstractString, default) = haskey(v, name) ? v[name] : default
function Base.first(v::ModuleGlobalsView)
    ref = LLVM.API.LLVMGetFirstGlobal(v.mod)
    ref == C_NULL && throw(BoundsError(v))
    return LLVM.GlobalVariable(ref)
end
function Base.last(v::ModuleGlobalsView)
    ref = LLVM.API.LLVMGetLastGlobal(v.mod)
    ref == C_NULL && throw(BoundsError(v))
    return LLVM.GlobalVariable(ref)
end
function Base.iterate(v::ModuleGlobalsView, state = LLVM.API.LLVMGetFirstGlobal(v.mod))
    return state == C_NULL ? nothing : (LLVM.GlobalVariable(state), LLVM.API.LLVMGetNextGlobal(state))
end

# Instruction metadata dict with full `iterate` support (LLVM 9's InstructionMetadataDict
# does not implement `iterate`).
struct InstructionMetadataView <: AbstractDict{LLVM.MDKind, LLVM.Metadata}
    inst::LLVM.Instruction
end

_mdkind(k::LLVM.MDKind) = k
_mdkind(k::AbstractString) = LLVM.MDKind(String(k))

Base.isempty(v::InstructionMetadataView) = !Bool(LLVM.API.LLVMHasMetadata(v.inst))
Base.haskey(v::InstructionMetadataView, key) = LLVM.API.LLVMGetMetadata(v.inst, _mdkind(key)) != C_NULL
function Base.getindex(v::InstructionMetadataView, key)
    k = _mdkind(key)
    ref = LLVM.API.LLVMGetMetadata(v.inst, k)
    ref == C_NULL && throw(KeyError(k))
    return LLVM.Metadata(LLVM.MetadataAsValue(ref))
end
function Base.get(v::InstructionMetadataView, key, default)
    ref = LLVM.API.LLVMGetMetadata(v.inst, _mdkind(key))
    return ref == C_NULL ? default : LLVM.Metadata(LLVM.MetadataAsValue(ref))
end
Base.setindex!(v::InstructionMetadataView, node::LLVM.Metadata, key) =
    (LLVM.API.LLVMSetMetadata(v.inst, _mdkind(key), LLVM.Value(node)); node)
Base.delete!(v::InstructionMetadataView, key) =
    (LLVM.API.LLVMSetMetadata(v.inst, _mdkind(key), C_NULL); v)

function Base.iterate(v::InstructionMetadataView)
    entries = Pair{LLVM.MDKind, LLVM.Metadata}[]
    haskey(v, LLVM.MD_dbg) && push!(entries, LLVM.MD_dbg => v[LLVM.MD_dbg])
    num_entries = Ref{Csize_t}(0)
    ptr = LLVM.API.LLVMInstructionGetAllMetadataOtherThanDebugLoc(v.inst, num_entries)
    for i in 1:num_entries[]
        k = LLVM.MDKind(LLVM.API.LLVMValueMetadataEntriesGetKind(ptr, i - 1))
        k == LLVM.MD_dbg && continue
        entry = LLVM.API.LLVMValueMetadataEntriesGetMetadata(ptr, i - 1)
        push!(entries, k => LLVM.Metadata(entry))
    end
    LLVM.API.LLVMDisposeValueMetadataEntries(ptr)
    return isempty(entries) ? nothing : (entries[1], (entries, 2))
end
function Base.iterate(::InstructionMetadataView, (entries, i))
    return i > length(entries) ? nothing : (entries[i], (entries, i + 1))
end

_metadata(inst::LLVM.Instruction) = InstructionMetadataView(inst)
_metadata(x) = LLVM.metadata(x)

struct UsersView
    val::LLVM.Value
end
Base.eltype(::Type{UsersView}) = LLVM.User
Base.IteratorSize(::Type{UsersView}) = Base.SizeUnknown()
function Base.iterate(v::UsersView)
    res = iterate(LLVM.uses(v.val))
    return res === nothing ? nothing : (LLVM.user(res[1]), res[2])
end
function Base.iterate(v::UsersView, state)
    res = iterate(LLVM.uses(v.val), state)
    return res === nothing ? nothing : (LLVM.user(res[1]), res[2])
end

struct SwitchCasesView
    sw::LLVM.SwitchInst
end
function Base.push!(v::SwitchCasesView, (val, dest)::Tuple{LLVM.ConstantInt, LLVM.BasicBlock})
    LLVM.API.LLVMAddCase(v.sw, val, dest)
    return v
end

struct AggregateIndexSet <: AbstractVector{Int}
    inst::Union{LLVM.ExtractValueInst, LLVM.InsertValueInst}
end
Base.size(v::AggregateIndexSet) = (Int(LLVM.API.LLVMGetNumIndices(v.inst)),)
Base.IndexStyle(::Type{AggregateIndexSet}) = IndexLinear()
function Base.getindex(v::AggregateIndexSet, i::Int)
    @boundscheck 1 <= i <= length(v) || throw(BoundsError(v, i))
    return Int(unsafe_load(LLVM.API.LLVMGetIndices(v.inst), i))
end

const _AnyConstantAggregate = Union{
    LLVM.ConstantAggregate, LLVM.ConstantDataSequential, LLVM.ConstantAggregateZero,
}

struct ConstantAggregateElementSet <: AbstractVector{LLVM.Constant}
    c::_AnyConstantAggregate
end
function Base.size(v::ConstantAggregateElementSet)
    typ = LLVM.value_type(v.c)
    n = typ isa LLVM.StructType ? length(LLVM.elements(typ)) : length(typ)
    return (Int(n),)
end
Base.IndexStyle(::Type{ConstantAggregateElementSet}) = IndexLinear()
function Base.getindex(v::ConstantAggregateElementSet, i::Int)
    @boundscheck 1 <= i <= length(v) || throw(BoundsError(v, i))
    return LLVM.Value(LLVM.API.LLVMGetAggregateElement(v.c, i - 1))::LLVM.Constant
end

struct StructTypeElementsView <: AbstractVector{LLVM.LLVMType}
    typ::LLVM.StructType
end
Base.size(v::StructTypeElementsView) = (Int(LLVM.API.LLVMCountStructElementTypes(v.typ)),)
Base.IndexStyle(::Type{StructTypeElementsView}) = IndexLinear()
function Base.getindex(v::StructTypeElementsView, i::Int)
    @boundscheck 1 <= i <= length(v) || throw(BoundsError(v, i))
    return LLVM.LLVMType(LLVM.API.LLVMStructGetTypeAtIndex(v.typ, i - 1))
end

_elements(t::LLVM.StructType) = StructTypeElementsView(t)
_elements(c::_AnyConstantAggregate) = ConstantAggregateElementSet(c)

# Placeholder for LLVM.jl 10's GlobalAlias (LLVM 9 does not register LLVMGlobalAliasValueKind).
struct GlobalAlias <: LLVM.GlobalValue
    ref::LLVM.API.LLVMValueRef
end

# LLVM.jl 10 made the floating-point type constructors into the types themselves; in LLVM 9
# the structs are `LLVM.LLVMHalf`, `LLVM.LLVMFloat`, etc.
const HalfType = LLVM.LLVMHalf
const BFloatType = LLVM.LLVMBFloat
const FloatType = LLVM.LLVMFloat
const DoubleType = LLVM.LLVMDouble
const FP128Type = LLVM.LLVMFP128
const X86FP80Type = LLVM.LLVMX86FP80
_HalfType() = LLVM.HalfType()
_BFloatType() = LLVM.BFloatType()
_FloatType() = LLVM.FloatType()
_DoubleType() = LLVM.DoubleType()
_FP128Type() = LLVM.FP128Type()
_X86FP80Type() = LLVM.X86FP80Type()

_isopaque(t::LLVM.PointerType) = LLVM.is_opaque(t)
_isopaque(t::LLVM.StructType) = LLVM.isopaque(t)
isatomic(inst::LLVM.Instruction) = LLVM.is_atomic(inst)

# DataLayout queries returning `Int` (and 1-based struct indices) to match LLVM.jl 10.
_pointersize(dl::LLVM.DataLayout, addrspace::Integer = 0) = Int(LLVM.pointersize(dl, addrspace))
_storage_size(dl::LLVM.DataLayout, typ::LLVM.LLVMType) = Int(LLVM.storage_size(dl, typ))
_abi_size(dl::LLVM.DataLayout, typ::LLVM.LLVMType) = Int(LLVM.abi_size(dl, typ))
_abi_alignment(dl::LLVM.DataLayout, typ::LLVM.LLVMType) = Int(LLVM.abi_alignment(dl, typ))
_frame_alignment(dl::LLVM.DataLayout, typ::LLVM.LLVMType) = Int(LLVM.frame_alignment(dl, typ))
_preferred_alignment(dl::LLVM.DataLayout, x::Union{LLVM.LLVMType, LLVM.GlobalVariable}) =
    Int(LLVM.preferred_alignment(dl, x))
_element_at(dl::LLVM.DataLayout, typ::LLVM.StructType, offset::Integer) =
    Int(LLVM.element_at(dl, typ, offset)) + 1
function _offsetof(dl::LLVM.DataLayout, typ::LLVM.StructType, i::Integer)
    1 <= i <= length(LLVM.elements(typ)) || throw(BoundsError(LLVM.elements(typ), i))
    return Int(LLVM.API.LLVMOffsetOfElement(dl, typ, i - 1))
end

function called_operand!(inst::LLVM.CallBase, callee::LLVM.Value)
    LLVM.API.LLVMSetOperand(inst, LLVM.API.LLVMGetNumOperands(inst) - 1, callee)
    return callee
end

@inline function called_function(@nospecialize(inst::LLVM.CallBase))
    ref = LLVM.API.LLVMGetCalledValue(inst)
    (
        LLVM.API.LLVMIsAFunction(ref) != C_NULL &&
            LLVM.API.LLVMGetFunctionType(ref) == LLVM.API.LLVMGetCalledFunctionType(inst)
    ) || return nothing
    return LLVM.Function(ref)
end

allocated_type(inst::LLVM.AllocaInst) = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(inst))
source_element_type(gep::Union{LLVM.GetElementPtrInst, LLVM.ConstantExpr}) =
    LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))
inbounds(gep::Union{LLVM.GetElementPtrInst, LLVM.ConstantExpr}) = Bool(LLVM.API.LLVMIsInBounds(gep))
volatile(inst::LLVM.Instruction) = Bool(LLVM.API.LLVMGetVolatile(inst))

function _extract_value!(B::LLVM.IRBuilder, agg::LLVM.Value, idx::Integer, name::AbstractString = "")
    return LLVM.extract_value!(B, agg, idx, String(name))
end
function _extract_value!(B::LLVM.IRBuilder, agg::LLVM.Value, idxs::AbstractVector{<:Integer}, name::AbstractString = "")
    isempty(idxs) && return agg
    val = agg
    n = length(idxs)
    for (k, idx) in enumerate(idxs)
        val = LLVM.extract_value!(B, val, idx, k == n ? String(name) : "")
    end
    return val
end

function _insert_value!(B::LLVM.IRBuilder, agg::LLVM.Value, val::LLVM.Value, idx::Integer, name::AbstractString = "")
    return LLVM.insert_value!(B, agg, val, idx, String(name))
end
function _insert_value!(B::LLVM.IRBuilder, agg::LLVM.Value, val::LLVM.Value, idxs::AbstractVector{<:Integer}, name::AbstractString = "")
    isempty(idxs) && return val
    length(idxs) == 1 && return LLVM.insert_value!(B, agg, val, idxs[1], String(name))
    sub = LLVM.extract_value!(B, agg, idxs[1])
    sub2 = _insert_value!(B, sub, val, @view(idxs[2:end]))
    return LLVM.insert_value!(B, agg, sub2, idxs[1], String(name))
end

function take_name!(val::LLVM.Value, from::LLVM.Value)
    n = LLVM.name(from)
    LLVM.name!(from, "")
    LLVM.name!(val, n)
    return val
end

function comes_before(a::LLVM.Instruction, b::LLVM.Instruction)::Bool
    bb = LLVM.API.LLVMGetInstructionParent(a)
    bb == LLVM.API.LLVMGetInstructionParent(b) ||
        throw(ArgumentError("Instructions are not part of the same basic block"))
    a == b && return false
    cur = LLVM.nextinst(a)
    while cur !== nothing
        cur == b && return true
        cur = LLVM.nextinst(cur)
    end
    return false
end

function verification_error(mod::LLVM.Module)
    out_error = Ref{Cstring}()
    status = Bool(LLVM.API.LLVMVerifyModule(mod, LLVM.API.LLVMReturnStatusAction, out_error))
    msg = out_error[] == C_NULL ? "" : begin
            s = unsafe_string(out_error[])
            LLVM.API.LLVMDisposeMessage(out_error[])
            s
        end
    return status ? msg : nothing
end

function verification_error(f::LLVM.Function)
    status = Bool(LLVM.API.LLVMVerifyFunction(f, LLVM.API.LLVMReturnStatusAction))
    status || return nothing
    mod_ref = LLVM.API.LLVMGetGlobalParent(f)
    if mod_ref != C_NULL
        msg = verification_error(LLVM.Module(mod_ref))
        msg !== nothing && return msg
    end
    return "Function verification failed for $(LLVM.name(f))"
end

function constant_offset(gep::Union{LLVM.GetElementPtrInst, LLVM.ConstantExpr}, dl::LLVM.DataLayout)
    ty = source_element_type(gep)
    ops = LLVM.operands(gep)
    n = length(ops)
    n < 2 && return BigInt(0)
    idx0 = ops[2]
    idx0 isa LLVM.ConstantInt || return nothing
    off = BigInt(convert(Int64, idx0)) * BigInt(LLVM.abi_size(dl, ty))
    for i in 3:n
        idx = ops[i]
        idx isa LLVM.ConstantInt || return nothing
        k = convert(Int64, idx)
        if ty isa LLVM.StructType
            off += BigInt(LLVM.API.LLVMOffsetOfElement(dl, ty, k))
            ty = LLVM.elements(ty)[k + 1]
        elseif ty isa LLVM.ArrayType || ty isa LLVM.VectorType
            ty = eltype(ty)
            off += BigInt(k) * BigInt(LLVM.abi_size(dl, ty))
        else
            return nothing
        end
    end
    return off
end

function constant_offset(::Type{T}, gep::Union{LLVM.GetElementPtrInst, LLVM.ConstantExpr}, dl::LLVM.DataLayout) where {T <: Integer}
    off = constant_offset(gep, dl)
    return off === nothing ? nothing : convert(T, off)
end

function lifetime_start!(B::LLVM.IRBuilder, ptr::LLVM.Value)
    ptrtyp = LLVM.value_type(ptr)
    bb = LLVM.position(B)
    mod = LLVM.parent(LLVM.parent(bb))
    fn = LLVM.Function(mod, LLVM.Intrinsic("llvm.lifetime.start"), LLVM.LLVMType[ptrtyp])
    ft = LLVM.function_type(fn)
    args = if length(LLVM.parameters(ft)) == 2
        sz = if ptr isa LLVM.AllocaInst
            at = allocated_type(ptr)
            cnt = LLVM.operands(ptr)[1]
            if cnt isa LLVM.ConstantInt && LLVM.width(LLVM.value_type(cnt)) <= 64 && LLVM.issized(at)
                Int64(convert(UInt64, cnt) * LLVM.abi_size(LLVM.datalayout(mod), at))
            else
                Int64(-1)
            end
        else
            Int64(-1)
        end
        LLVM.Value[LLVM.ConstantInt(sz), ptr]
    else
        LLVM.Value[ptr]
    end
    return LLVM.call!(B, ft, fn, args)
end

exactudiv!(B::LLVM.IRBuilder, lhs::LLVM.Value, rhs::LLVM.Value, name::AbstractString = "") =
    LLVM.Value(LLVM.API.LLVMBuildExactUDiv(B, lhs, rhs, String(name)))
freeze!(B::LLVM.IRBuilder, val::LLVM.Value, name::AbstractString = "") =
    LLVM.Value(LLVM.API.LLVMBuildFreeze(B, val, String(name)))

isstring(val::LLVM.Value) = val isa LLVM.ConstantDataArray && Bool(LLVM.API.LLVMIsConstantString(val))
function constant_string(str::LLVM.ConstantDataArray)
    len = Ref{Csize_t}(0)
    data = LLVM.API.LLVMGetAsString(str, len)
    return unsafe_string(convert(Ptr{UInt8}, data), len[])
end

function consume!(tsm::LLVM.ThreadSafeModule)
    ref = tsm.ref
    if isdefined(LLVM, :mark_dispose)
        LLVM.mark_dispose(tsm)
    end
    return ref
end

# ============================================================================
# PassBuilder / NewPM compat
# ============================================================================

const PassManager = LLVM.AbstractPassManager
const PassBuilder = LLVM.NewPMPassBuilder
const ModulePassManager = LLVM.NewPMModulePassManager
const FunctionPassManager = LLVM.NewPMFunctionPassManager
const LoopPassManager = LLVM.NewPMLoopPassManager
const AAManager = LLVM.NewPMAAManager
const ModulePass = LLVM.NewPMModulePass
FunctionPass(name, cb; required::Bool = false) = LLVM.NewPMFunctionPass(name, cb)

register_callbacks!(pb::LLVM.NewPMPassBuilder, cb) =
    LLVM.API.LLVMPassBuilderExtensionsPushRegistrationCallbacks(pb.exts, cb)

function _run!(pass::LLVM.NewPMCustomPass, target::LLVM.Module, tm = nothing)
    LLVM.@dispose pb = LLVM.NewPMPassBuilder() begin
        LLVM.register!(pb, pass)
        if pass.type === :function
            LLVM.add!(pb, LLVM.NewPMFunctionPassManager()) do fpm
                LLVM.add!(fpm, pass)
            end
        else
            LLVM.add!(pb, pass)
        end
        LLVM.run!(pb, target, tm)
    end
    return nothing
end
_run!(args...; kwargs...) = LLVM.run!(args...; kwargs...)

# ============================================================================
# ORC v2 compat
# ============================================================================

function _JITTargetMachine(;
        triple::AbstractString = LLVM.triple(),
        cpu::AbstractString = "",
        features::AbstractString = "",
        opt_level = LLVM.API.LLVMCodeGenLevelDefault,
    )
    return LLVM.JITTargetMachine(String(triple), String(cpu), String(features); optlevel = opt_level)
end

function DynamicLibrarySearchGenerator(lljit::LLVM.JuliaOJIT)
    return LLVM.CreateDynamicLibrarySearchGeneratorForProcess(LLVM.get_prefix(lljit))
end

function SymbolFlags(;
        callable::Bool = false,
        exported::Bool = false,
        weak::Bool = false,
        common::Bool = false,
        materialization_side_effects_only::Bool = false,
    )
    generic = UInt8(0)
    callable && (generic |= UInt8(LLVM.API.LLVMJITSymbolGenericFlagsCallable))
    exported && (generic |= UInt8(LLVM.API.LLVMJITSymbolGenericFlagsExported))
    weak && (generic |= UInt8(LLVM.API.LLVMJITSymbolGenericFlagsWeak))
    common && (generic |= UInt8(LLVM.API.LLVMJITSymbolGenericFlagsCommon))
    materialization_side_effects_only &&
        (generic |= UInt8(LLVM.API.LLVMJITSymbolGenericFlagsMaterializationSideEffectsOnly))
    return LLVM.API.LLVMJITSymbolFlags(generic, UInt8(0))
end

function _symbol_map_pair(sym::LLVM.LLVMSymbol, ptr::Ptr{Cvoid})
    addr = LLVM.API.LLVMOrcJITTargetAddress(reinterpret(UInt, ptr))
    flags = SymbolFlags(; exported = true)
    eval_sym = LLVM.API.LLVMJITEvaluatedSymbol(addr, flags)
    PairT = LLVM.version() >= v"15" ? LLVM.API.LLVMOrcCSymbolMapPair : LLVM.API.LLVMJITCSymbolMapPair
    return PairT(sym, eval_sym)
end

_absolute_symbols(pair::Pair{LLVM.LLVMSymbol, Ptr{Cvoid}}) =
    LLVM.absolute_symbols([_symbol_map_pair(pair.first, pair.second)])
function _absolute_symbols(pairs::AbstractVector{Pair{LLVM.LLVMSymbol, Ptr{Cvoid}}})
    PairT = LLVM.version() >= v"15" ? LLVM.API.LLVMOrcCSymbolMapPair : LLVM.API.LLVMJITCSymbolMapPair
    arr = PairT[_symbol_map_pair(p.first, p.second) for p in pairs]
    return LLVM.absolute_symbols(arr)
end
_absolute_symbols(x) = LLVM.absolute_symbols(x)

function lazy_reexports(
        lctm::LLVM.LazyCallThroughManager,
        ism::LLVM.IndirectStubsManager,
        jd::LLVM.JITDylib,
        pairs::AbstractVector{<:Pair{LLVM.LLVMSymbol, <:Tuple{LLVM.LLVMSymbol, LLVM.API.LLVMJITSymbolFlags}}},
    )
    aliases = LLVM.API.LLVMOrcCSymbolAliasMapPair[
        LLVM.API.LLVMOrcCSymbolAliasMapPair(
            entry,
            LLVM.API.LLVMOrcCSymbolAliasMapEntry(target, flags),
        ) for (entry, (target, flags)) in pairs
    ]
    return LLVM.reexports(lctm, ism, jd, aliases)
end

function _CustomMaterializationUnit(
        name,
        symbols::AbstractVector{<:Pair{LLVM.LLVMSymbol, LLVM.API.LLVMJITSymbolFlags}},
        materialize,
        discard,
    )
    pairs = LLVM.API.LLVMOrcCSymbolFlagsMapPair[
        LLVM.API.LLVMOrcCSymbolFlagsMapPair(sym, flags) for (sym, flags) in symbols
    ]
    return LLVM.CustomMaterializationUnit(name, pairs, materialize, discard)
end
_CustomMaterializationUnit(args...) = LLVM.CustomMaterializationUnit(args...)

define!(jd::LLVM.JITDylib, mu) = LLVM.define(jd, mu)
emit!(il, mr, tsm) = LLVM.emit(il, mr, tsm)

function add_to_link_order!(jd::LLVM.JITDylib, other::LLVM.JITDylib)
    error("add_to_link_order! requires LLVM.jl >= 10.5.2 (Julia 1.14+)")
end

# ============================================================================
# Vocabularies (strictly disjoint from LLVM 9's exports to avoid ambiguities)
# ============================================================================

module IR
    import ..LLVMCompat:
        MemoryEffects, GlobalAlias, isatomic, isstring, comes_before, take_name!,
        verification_error, constant_offset, called_function
    export MemoryEffects, GlobalAlias, isatomic, isstring, comes_before, take_name!,
        verification_error, constant_offset, called_function
end

module Build
    import ..LLVMCompat: move!, lifetime_start!, exactudiv!, freeze!
    export move!, lifetime_start!, exactudiv!, freeze!
end

module Passes
    import ..LLVMCompat: PassBuilder, LoopPassManager, AAManager, register_callbacks!
    export PassBuilder, LoopPassManager, AAManager, register_callbacks!
end

module ORC
    import LLVM: LLVMSymbol, LocalLazyCallThroughManager, LocalIndirectStubsManager
    import ..LLVMCompat:
        DynamicLibrarySearchGenerator, SymbolFlags, lazy_reexports, define!, emit!,
        add_to_link_order!
    export LLVMSymbol, LocalLazyCallThroughManager, LocalIndirectStubsManager,
        DynamicLibrarySearchGenerator, SymbolFlags, lazy_reexports, define!, emit!,
        add_to_link_order!
end

# ============================================================================
# Property shims (zero type piracy: dispatched via our own `_getprop`/`_setprop!`)
# ============================================================================

@inline _getprop(x, ::Val{S}) where {S} = Base.getproperty(x, S)
@inline _setprop!(x, ::Val{S}, v) where {S} = Base.setproperty!(x, S, v)

# --- getters ---
@inline _getprop(x::LLVM.User, ::Val{:operands}) = LLVM.operands(x)
@inline _getprop(x::LLVM.MDNode, ::Val{:operands}) = LLVM.operands(x)
@inline _getprop(x::LLVM.NamedMDNode, ::Val{:operands}) = LLVM.operands(x)

@inline _getprop(x::LLVM.Value, ::Val{:value_type}) = LLVM.value_type(x)

@inline _getprop(x::LLVM.Function, ::Val{:parameters}) = LLVM.parameters(x)
@inline _getprop(x::LLVM.FunctionType, ::Val{:parameters}) = LLVM.parameters(x)

@inline function _getprop(x::LLVM.Instruction, ::Val{:parent})
    ref = LLVM.API.LLVMGetInstructionParent(x)
    return ref == C_NULL ? nothing : LLVM.BasicBlock(ref)
end
@inline function _getprop(x::LLVM.BasicBlock, ::Val{:parent})
    ref = LLVM.API.LLVMGetBasicBlockParent(x)
    return ref == C_NULL ? nothing : LLVM.Function(ref)
end
@inline function _getprop(x::LLVM.GlobalValue, ::Val{:parent})
    ref = LLVM.API.LLVMGetGlobalParent(x)
    return ref == C_NULL ? nothing : LLVM.Module(ref)
end
@inline function _getprop(x::LLVM.Argument, ::Val{:parent})
    ref = LLVM.API.LLVMGetParamParent(x)
    return ref == C_NULL ? nothing : LLVM.Function(ref)
end

@inline _getprop(x::LLVM.Value, ::Val{:name}) = LLVM.name(x)
@inline _getprop(x::LLVM.Module, ::Val{:name}) = LLVM.name(x)
@inline _getprop(x::LLVM.StructType, ::Val{:name}) = LLVM.name(x)
@inline _getprop(x::LLVM.NamedMDNode, ::Val{:name}) = LLVM.name(x)
@inline _getprop(x::LLVM.Intrinsic, ::Val{:name}) = LLVM.name(x)
@inline _getprop(x::LLVM.DIScope, ::Val{:name}) = LLVM.name(x)
@inline _getprop(x::LLVM.DIType, ::Val{:name}) = LLVM.name(x)
@inline _getprop(x::LLVM.Target, ::Val{:name}) = LLVM.name(x)

@inline _getprop(x::LLVM.Function, ::Val{:function_attributes}) = _function_attributes(x)
@inline _getprop(x::LLVM.CallBase, ::Val{:function_attributes}) = _function_attributes(x)
@inline _getprop(x::LLVM.Function, ::Val{:return_attributes}) = _return_attributes(x)
@inline _getprop(x::LLVM.CallBase, ::Val{:return_attributes}) = _return_attributes(x)
@inline _getprop(x::LLVM.Function, ::Val{:parameter_attributes}) = _parameter_attributes(x)
@inline _getprop(x::LLVM.CallBase, ::Val{:argument_attributes}) = _argument_attributes(x)

@inline _getprop(x::LLVM.Module, ::Val{:functions}) = ModuleFunctionsView(x)
@inline _getprop(x::LLVM.Module, ::Val{:globals}) = ModuleGlobalsView(x)

@inline _getprop(x::LLVM.Attribute, ::Val{:kind}) = _kind(x)
@inline _getprop(x::LLVM.EnumAttribute, ::Val{:value}) = LLVM.value(x)
@inline _getprop(x::LLVM.StringAttribute, ::Val{:value}) = LLVM.value(x)
@inline _getprop(x::LLVM.TypeAttribute, ::Val{:value}) = LLVM.value(x)
@inline _getprop(x::LLVM.Use, ::Val{:value}) = LLVM.value(x)

@inline _getprop(x::LLVM.CallBase, ::Val{:called_operand}) = LLVM.called_operand(x)
@inline _getprop(x::LLVM.CallBase, ::Val{:called_function}) = called_function(x)
@inline _getprop(x::LLVM.CallBase, ::Val{:called_type}) = LLVM.called_type(x)
@inline _getprop(x::LLVM.CallBase, ::Val{:arguments}) = LLVM.arguments(x)
@inline _getprop(x::LLVM.CallBase, ::Val{:operand_bundles}) = LLVM.operand_bundles(x)

@inline _getprop(x::LLVM.IntegerType, ::Val{:width}) = LLVM.width(x)
@inline _getprop(x::LLVM.PointerType, ::Val{:addrspace}) = LLVM.addrspace(x)
@inline _getprop(x::LLVM.PointerType, ::Val{:element_type}) = eltype(x)
@inline _getprop(x::LLVM.ArrayType, ::Val{:element_type}) = eltype(x)
@inline _getprop(x::LLVM.VectorType, ::Val{:element_type}) = eltype(x)
@inline _getprop(x::LLVM.ArrayType, ::Val{:length}) = length(x)
@inline _getprop(x::LLVM.VectorType, ::Val{:length}) = length(x)

@inline _getprop(x::LLVM.Instruction, ::Val{:metadata}) = InstructionMetadataView(x)
@inline _getprop(x::LLVM.GlobalObject, ::Val{:metadata}) = LLVM.metadata(x)
@inline _getprop(x::LLVM.Module, ::Val{:metadata}) = LLVM.metadata(x)

@inline _getprop(x::LLVM.Function, ::Val{:blocks}) = LLVM.blocks(x)
@inline _getprop(x::LLVM.BasicBlock, ::Val{:instructions}) = LLVM.instructions(x)
@inline _getprop(x::LLVM.Function, ::Val{:entry}) = LLVM.entry(x)
@inline _getprop(x::LLVM.BasicBlock, ::Val{:terminator}) = LLVM.terminator(x)
@inline _getprop(x::LLVM.BasicBlock, ::Val{:successors}) = LLVM.successors(x)
@inline _getprop(x::LLVM.Instruction, ::Val{:successors}) = LLVM.successors(x)
@inline _getprop(x::LLVM.BasicBlock, ::Val{:predecessors}) = LLVM.predecessors(x)

@inline _getprop(x::LLVM.Function, ::Val{:callconv}) = LLVM.callconv(x)
@inline _getprop(x::LLVM.CallBase, ::Val{:callconv}) = LLVM.callconv(x)
@inline _getprop(x::LLVM.GlobalValue, ::Val{:linkage}) = LLVM.linkage(x)
@inline _getprop(x::LLVM.GlobalValue, ::Val{:global_value_type}) = LLVM.global_value_type(x)
@inline _getprop(x::LLVM.Function, ::Val{:function_type}) = LLVM.function_type(x)
@inline _getprop(x::LLVM.FunctionType, ::Val{:return_type}) = LLVM.return_type(x)
@inline _getprop(x::LLVM.Function, ::Val{:intrinsic}) = LLVM.isintrinsic(x) ? LLVM.Intrinsic(x) : nothing
@inline _getprop(x::LLVM.Function, ::Val{:gc}) = LLVM.gc(x)
@inline _getprop(x::LLVM.Function, ::Val{:subprogram}) = LLVM.subprogram(x)

@inline _getprop(x::LLVM.Value, ::Val{:uses}) = LLVM.uses(x)
@inline _getprop(x::LLVM.Value, ::Val{:users}) = UsersView(x)
@inline _getprop(x::LLVM.Use, ::Val{:user}) = LLVM.user(x)

@inline function _getprop(x::LLVM.IRBuilder, ::Val{:insert_block})
    ref = LLVM.API.LLVMGetInsertBlock(x)
    return ref == C_NULL ? nothing : LLVM.BasicBlock(ref)
end
@inline _getprop(x::LLVM.IRBuilder, ::Val{:debug_location}) = LLVM.debuglocation(x)
@inline _getprop(x::LLVM.Instruction, ::Val{:debug_location}) = LLVM.debuglocation(x)

@inline _getprop(x::LLVM.Function, ::Val{:memory_effects}) = MemoryEffects(_function_attributes(x))
@inline _getprop(x::LLVM.CallBase, ::Val{:memory_effects}) = MemoryEffects(_function_attributes(x))
@inline _getprop(x::MemoryEffects, ::Val{:access}) = access(x)

@inline _getprop(x::LLVM.StructType, ::Val{:elements}) = StructTypeElementsView(x)
@inline _getprop(x::_AnyConstantAggregate, ::Val{:elements}) = ConstantAggregateElementSet(x)
@inline _getprop(x::LLVM.PHIInst, ::Val{:incoming}) = LLVM.incoming(x)
@inline _getprop(x::LLVM.SwitchInst, ::Val{:cases}) = SwitchCasesView(x)

@inline _getprop(x::LLVM.Instruction, ::Val{:opcode}) = LLVM.opcode(x)
@inline _getprop(x::LLVM.ConstantExpr, ::Val{:opcode}) = LLVM.opcode(x)

@inline _getprop(x::LLVM.Module, ::Val{:context}) = LLVM.context(x)
@inline _getprop(x::LLVM.LLVMType, ::Val{:context}) = LLVM.context(x)
@inline _getprop(x::LLVM.Value, ::Val{:context}) = LLVM.context(x)
@inline _getprop(x::LLVM.IRBuilder, ::Val{:context}) = LLVM.context(x)
@inline _getprop(x::LLVM.Context, ::Val{:types}) = LLVM.types(x)

@inline _getprop(x::LLVM.GlobalVariable, ::Val{:initializer}) = LLVM.initializer(x)
@inline _getprop(x::LLVM.GlobalVariable, ::Val{:constant}) = LLVM.isconstant(x)
@inline _getprop(x::GlobalAlias, ::Val{:aliasee}) =
    LLVM.Value(ccall((:LLVMAliasGetAliasee, LLVM.API.libllvm), LLVM.API.LLVMValueRef, (LLVM.API.LLVMValueRef,), x))

@inline _getprop(x::LLVM.Module, ::Val{:datalayout}) = LLVM.datalayout(x)
@inline _getprop(x::LLVM.Module, ::Val{:triple}) = LLVM.triple(x)
@inline _getprop(x::LLVM.Module, ::Val{:flags}) = LLVM.flags(x)
@inline _getprop(x::LLVM.TargetMachine, ::Val{:target}) = LLVM.target(x)
@inline _getprop(x::LLVM.TargetMachine, ::Val{:triple}) = LLVM.triple(x)
@inline _getprop(x::LLVM.LLJIT, ::Val{:triple}) = LLVM.triple(x)
@inline _getprop(x::LLVM.JuliaOJIT, ::Val{:triple}) = LLVM.triple(x)
@inline _getprop(x::LLVM.LLJIT, ::Val{:execution_session}) = LLVM.ExecutionSession(x)
@inline _getprop(x::LLVM.JuliaOJIT, ::Val{:execution_session}) = LLVM.ExecutionSession(x)
@inline _getprop(x::LLVM.JuliaOJIT, ::Val{:external_dylib}) = LLVM.JITDylib(x)
@inline _getprop(x::LLVM.JuliaOJIT, ::Val{:ir_compile_layer}) = LLVM.IRCompileLayer(x)

@inline _getprop(x::LLVM.GetElementPtrInst, ::Val{:indices}) = @view LLVM.operands(x)[2:end]
@inline _getprop(x::LLVM.ConstantExpr, ::Val{:indices}) = @view LLVM.operands(x)[2:end]
@inline _getprop(x::Union{LLVM.ExtractValueInst, LLVM.InsertValueInst}, ::Val{:indices}) = AggregateIndexSet(x)
@inline _getprop(x::LLVM.GetElementPtrInst, ::Val{:source_element_type}) = source_element_type(x)
@inline _getprop(x::LLVM.ConstantExpr, ::Val{:source_element_type}) = source_element_type(x)
@inline _getprop(x::LLVM.GetElementPtrInst, ::Val{:inbounds}) = inbounds(x)
@inline _getprop(x::LLVM.ConstantExpr, ::Val{:inbounds}) = inbounds(x)
@inline _getprop(x::LLVM.AllocaInst, ::Val{:allocated_type}) = allocated_type(x)

@inline _getprop(x::LLVM.Instruction, ::Val{:alignment}) = Int(LLVM.alignment(x))
@inline _getprop(x::LLVM.GlobalVariable, ::Val{:alignment}) = Int(LLVM.alignment(x))
@inline _getprop(x::LLVM.Function, ::Val{:alignment}) = Int(LLVM.API.LLVMGetAlignment(x))
@inline _getprop(x::LLVM.Instruction, ::Val{:volatile}) = volatile(x)
@inline _getprop(x::LLVM.Instruction, ::Val{:ordering}) = LLVM.ordering(x)
@inline _getprop(x::LLVM.Instruction, ::Val{:syncscope}) = LLVM.syncscope(x)
@inline _getprop(x::Union{LLVM.ICmpInst, LLVM.FCmpInst}, ::Val{:predicate}) = LLVM.predicate(x)

@inline _getprop(x::LLVM.Instruction, ::Val{:next}) = LLVM.nextinst(x)
@inline _getprop(x::LLVM.BasicBlock, ::Val{:next}) = LLVM.nextblock(x)
@inline _getprop(x::LLVM.Function, ::Val{:next}) = LLVM.nextfun(x)
@inline _getprop(x::LLVM.GlobalVariable, ::Val{:next}) = LLVM.nextglobal(x)
@inline function _getprop(x::LLVM.Argument, ::Val{:next})
    ref = LLVM.API.LLVMGetNextParam(x)
    return ref == C_NULL ? nothing : LLVM.Argument(ref)
end

@inline _getprop(x::LLVM.Instruction, ::Val{:prev}) = LLVM.previnst(x)
@inline _getprop(x::LLVM.BasicBlock, ::Val{:prev}) = LLVM.prevblock(x)
@inline _getprop(x::LLVM.Function, ::Val{:prev}) = LLVM.prevfun(x)
@inline _getprop(x::LLVM.GlobalVariable, ::Val{:prev}) = LLVM.prevglobal(x)
@inline function _getprop(x::LLVM.Argument, ::Val{:prev})
    ref = LLVM.API.LLVMGetPreviousParam(x)
    return ref == C_NULL ? nothing : LLVM.Argument(ref)
end

@inline _getprop(x::LLVM.OperandBundle, ::Val{:tag}) = LLVM.tag(x)
@inline _getprop(x::LLVM.DINode, ::Val{:tag}) = LLVM.tag(x)
@inline _getprop(x::LLVM.OperandBundle, ::Val{:inputs}) = LLVM.inputs(x)
@inline _getprop(x::LLVM.DILocation, ::Val{:scope}) = LLVM.scope(x)
@inline _getprop(x::LLVM.DIVariable, ::Val{:scope}) = LLVM.scope(x)
@inline _getprop(x::LLVM.DIScope, ::Val{:file}) = LLVM.file(x)
@inline _getprop(x::LLVM.DIVariable, ::Val{:file}) = LLVM.file(x)
@inline _getprop(x::LLVM.DILocation, ::Val{:line}) = LLVM.line(x)
@inline _getprop(x::LLVM.DISubProgram, ::Val{:line}) = LLVM.line(x)
@inline _getprop(x::LLVM.DIType, ::Val{:line}) = LLVM.line(x)
@inline _getprop(x::LLVM.DIVariable, ::Val{:line}) = LLVM.line(x)
@inline _getprop(x::LLVM.DIType, ::Val{:flags}) = LLVM.flags(x)
@inline _getprop(x::LLVM.DIFile, ::Val{:source}) = LLVM.source(x)

# --- setters ---
@inline _setprop!(x::LLVM.Value, ::Val{:name}, v) = (LLVM.name!(x, String(v)); v)
@inline _setprop!(x::LLVM.Module, ::Val{:name}, v) = (LLVM.name!(x, String(v)); v)
@inline _setprop!(x::LLVM.GlobalValue, ::Val{:linkage}, v) = (LLVM.linkage!(x, v); v)
@inline _setprop!(x::LLVM.Function, ::Val{:callconv}, v) = (LLVM.callconv!(x, Cuint(v)); v)
@inline _setprop!(x::LLVM.CallBase, ::Val{:callconv}, v) = (LLVM.callconv!(x, Cuint(v)); v)
@inline _setprop!(x::LLVM.CallBase, ::Val{:called_operand}, v) = called_operand!(x, v)
@inline _setprop!(x::LLVM.Function, ::Val{:memory_effects}, v) = memory_effects!(_function_attributes(x), v)
@inline _setprop!(x::LLVM.CallBase, ::Val{:memory_effects}, v) = memory_effects!(_function_attributes(x), v)
@inline _setprop!(x::LLVM.GlobalVariable, ::Val{:initializer}, v) = (LLVM.initializer!(x, v); v)
@inline _setprop!(x::LLVM.GlobalVariable, ::Val{:constant}, v) = (LLVM.constant!(x, v); v)
@inline _setprop!(x::LLVM.Module, ::Val{:datalayout}, v) = (LLVM.datalayout!(x, v); v)
@inline _setprop!(x::LLVM.Module, ::Val{:triple}, v) = (LLVM.triple!(x, String(v)); v)
@inline _setprop!(x::LLVM.Instruction, ::Val{:alignment}, v) = (LLVM.alignment!(x, v); v)
@inline _setprop!(x::LLVM.GlobalVariable, ::Val{:alignment}, v) = (LLVM.alignment!(x, v); v)
@inline _setprop!(x::LLVM.Function, ::Val{:alignment}, v) = (LLVM.API.LLVMSetAlignment(x, v); v)
@inline function _setprop!(x::Union{LLVM.IRBuilder, LLVM.Instruction}, ::Val{:debug_location}, v)
    v === nothing ? LLVM.debuglocation!(x) : LLVM.debuglocation!(x, v)
    return v
end
@inline _setprop!(x::LLVM.Function, ::Val{:subprogram}, v) = (LLVM.subprogram!(x, v); v)
@inline _setprop!(x::LLVM.Instruction, ::Val{:ordering}, v) = (LLVM.ordering!(x, v); v)
@inline _setprop!(x::LLVM.Instruction, ::Val{:syncscope}, v) = (LLVM.syncscope!(x, v); v)
@inline _setprop!(x::LLVM.GetElementPtrInst, ::Val{:inbounds}, v) = (LLVM.API.LLVMSetIsInBounds(x, v); v)
@inline _setprop!(x::LLVM.Instruction, ::Val{:volatile}, v) = (LLVM.API.LLVMSetVolatile(x, v); v)
@inline _setprop!(x::LLVM.Function, ::Val{:gc}, v) = (LLVM.gc!(x, String(v)); v)
@inline _setprop!(x::LLVM.GlobalValue, ::Val{:visibility}, v) = (LLVM.visibility!(x, v); v)

# ============================================================================
# AST rewriter for `include(LLVMCompat.rewrite, path)` (used only on LLVM.jl 9)
# ============================================================================

const _GETPROPS = Set{Symbol}(
    (
        :access, :addrspace, :aliasee, :alignment, :allocated_type, :argument_attributes,
        :arguments, :blocks, :callconv, :called_function, :called_operand, :called_type,
        :cases, :constant, :context, :datalayout, :debug_location, :element_type, :elements,
        :entry, :execution_session, :external_dylib, :file, :flags, :function_attributes,
        :function_type, :functions, :gc, :global_value_type, :globals, :inbounds, :incoming,
        :indices, :initializer, :inputs, :insert_block, :instructions, :intrinsic,
        :ir_compile_layer, :kind, :length, :line, :linkage, :memory_effects, :metadata, :name,
        :next, :opcode, :operand_bundles, :operands, :ordering, :parameter_attributes,
        :parameters, :parent, :predecessors, :predicate, :prev, :return_attributes,
        :return_type, :scope, :source, :source_element_type, :subprogram, :successors,
        :syncscope, :tag, :target, :terminator, :triple, :types, :user, :users, :uses,
        :value, :value_type, :volatile, :width,
    )
)

const _SETPROPS = Set{Symbol}(
    (
        :alignment, :callconv, :called_operand, :constant, :datalayout, :debug_location, :gc,
        :inbounds, :initializer, :linkage, :memory_effects, :name, :ordering, :subprogram,
        :syncscope, :triple, :visibility, :volatile,
    )
)

# Qualified `LLVM.<sym>` references mapped to `GlobalRef(LLVMCompat, target)`.
const _QUALIFIED_LLVM_SYMS = Dict{Symbol, Symbol}(
    # Scoped enum modules
    :Linkage => :Linkage,
    :Visibility => :Visibility,
    :DLLStorageClass => :DLLStorageClass,
    :UnnamedAddr => :UnnamedAddr,
    :ThreadLocalMode => :ThreadLocalMode,
    :CallConv => :CallConv,
    :IntPredicate => :IntPredicate,
    :RealPredicate => :RealPredicate,
    :Opcode => :Opcode,
    :TypeKind => :TypeKind,
    :ValueKind => :ValueKind,
    :AtomicOrdering => :AtomicOrdering,
    :AtomicRMWBinOp => :AtomicRMWBinOp,
    :TailCallKind => :TailCallKind,
    :ModuleFlagBehavior => :ModuleFlagBehavior,
    :CodeGenOptLevel => :CodeGenOptLevel,
    :CodeGenFileType => :CodeGenFileType,
    :RelocMode => :RelocMode,
    :CodeModel => :CodeModel,
    :ByteOrdering => :ByteOrdering,
    # Types & pass aliases
    :MemoryEffects => :MemoryEffects,
    :GlobalAlias => :GlobalAlias,
    :HalfType => :HalfType,
    :BFloatType => :BFloatType,
    :FloatType => :FloatType,
    :DoubleType => :DoubleType,
    :FP128Type => :FP128Type,
    :X86FP80Type => :X86FP80Type,
    :PassManager => :PassManager,
    :PassBuilder => :PassBuilder,
    :ModulePassManager => :ModulePassManager,
    :FunctionPassManager => :FunctionPassManager,
    :LoopPassManager => :LoopPassManager,
    :AAManager => :AAManager,
    :ModulePass => :ModulePass,
    :FunctionPass => :FunctionPass,
    # Insertion points & IR/Pass/ORC functions
    :before => :before,
    :after => :after,
    :at_begin => :at_begin,
    :at_end => :at_end,
    :move! => :move!,
    :pointersize => :_pointersize,
    :storage_size => :_storage_size,
    :abi_size => :_abi_size,
    :abi_alignment => :_abi_alignment,
    :frame_alignment => :_frame_alignment,
    :preferred_alignment => :_preferred_alignment,
    :element_at => :_element_at,
    :offsetof => :_offsetof,
    :constant_offset => :constant_offset,
    :lifetime_start! => :lifetime_start!,
    :exactudiv! => :exactudiv!,
    :freeze! => :freeze!,
    :comes_before => :comes_before,
    :take_name! => :take_name!,
    :verification_error => :verification_error,
    :isopaque => :_isopaque,
    :isatomic => :isatomic,
    :isstring => :isstring,
    :extract_value! => :_extract_value!,
    :insert_value! => :_insert_value!,
    :kind => :_kind,
    :consume! => :consume!,
    :register_callbacks! => :register_callbacks!,
    :run! => :_run!,
    :JITTargetMachine => :_JITTargetMachine,
    :DynamicLibrarySearchGenerator => :DynamicLibrarySearchGenerator,
    :SymbolFlags => :SymbolFlags,
    :absolute_symbols => :_absolute_symbols,
    :lazy_reexports => :lazy_reexports,
    :CustomMaterializationUnit => :_CustomMaterializationUnit,
    :define! => :define!,
    :emit! => :emit!,
    :add_to_link_order! => :add_to_link_order!,
    :parameter_attributes => :_parameter_attributes,
    :argument_attributes => :_argument_attributes,
    :function_attributes => :_function_attributes,
    :return_attributes => :_return_attributes,
    :elements => :_elements,
    :metadata => :_metadata,
)

# Unqualified call heads rewritten to `GlobalRef(LLVMCompat, target)` so type names
# (`EnumAttribute`, `TypeAttribute`, `StringAttribute`) keep referring to `LLVM`'s types.
const _CALL_REWRITES = Dict{Symbol, Symbol}(
    :EnumAttribute => :enum_attribute,
    :TypeAttribute => :type_attribute,
    :StringAttribute => :string_attribute,
    :extract_value! => :_extract_value!,
    :insert_value! => :_insert_value!,
    :isopaque => :_isopaque,
    :pointersize => :_pointersize,
    :storage_size => :_storage_size,
    :abi_size => :_abi_size,
    :abi_alignment => :_abi_alignment,
    :frame_alignment => :_frame_alignment,
    :preferred_alignment => :_preferred_alignment,
    :element_at => :_element_at,
    :offsetof => :_offsetof,
    :absolute_symbols => :_absolute_symbols,
    :CustomMaterializationUnit => :_CustomMaterializationUnit,
    :run! => :_run!,
    :ModulePassManager => :ModulePassManager,
    :FunctionPassManager => :FunctionPassManager,
    :ModulePass => :ModulePass,
    :FunctionPass => :FunctionPass,
)

# Qualified `LLVM.<sym>(...)` call-only rewrites where `<sym>` is a type in non-call position.
const _QUALIFIED_CALL_REWRITES = Dict{Symbol, Symbol}(
    :HalfType => :_HalfType,
    :BFloatType => :_BFloatType,
    :FloatType => :_FloatType,
    :DoubleType => :_DoubleType,
    :FP128Type => :_FP128Type,
    :X86FP80Type => :_X86FP80Type,
)

const _SKIP_MODULE_LHS = Set{Symbol}(
    (
        :Base, :Core, :GPUCompiler, :API, :Enzyme, :EnzymeCore, :EnzymeRules, :Libdl, :Compiler, :LLVM,
    )
)

const _UPDATE_ASSIGN_HEADS = Set{Symbol}(
    (
        :+=, :-=, :*=, :/=, :÷=, :%=, :^=, :&=, :|=, :⊻=, :>>>=, :>>=, :<<=,
    )
)

function _is_func_lhs(@nospecialize(lhs))::Bool
    lhs isa Expr || return false
    lhs.head === :call && return true
    if (lhs.head === :where || lhs.head === :(::)) && !isempty(lhs.args)
        return _is_func_lhs(lhs.args[1])
    end
    return false
end

function _rewrite_func_sig(@nospecialize(sig))
    sig isa Expr || return sig
    if sig.head === :call
        # Preserve the function name (`sig.args[1]`), rewrite argument defaults & types.
        new_args = Vector{Any}(undef, length(sig.args))
        new_args[1] = sig.args[1]
        for i in 2:length(sig.args)
            new_args[i] = rewrite(sig.args[i])
        end
        return Expr(:call, new_args...)
    elseif sig.head === :where || sig.head === :(::)
        new_args = Vector{Any}(undef, length(sig.args))
        new_args[1] = _rewrite_func_sig(sig.args[1])
        for i in 2:length(sig.args)
            new_args[i] = rewrite(sig.args[i])
        end
        return Expr(sig.head, new_args...)
    end
    return rewrite(sig)
end

function _rewrite_quote(@nospecialize(ex), depth::Int)
    ex isa Expr || return ex
    if ex.head === :$
        return depth == 1 ? Expr(:$, rewrite(ex.args[1])) : Expr(:$, _rewrite_quote(ex.args[1], depth - 1))
    elseif ex.head === :quote
        return Expr(:quote, Any[_rewrite_quote(a, depth + 1) for a in ex.args]...)
    end
    return Expr(ex.head, Any[_rewrite_quote(a, depth) for a in ex.args]...)
end

function _llvm_dot_sym(@nospecialize(ex))
    if Meta.isexpr(ex, :., 2) && ex.args[1] === :LLVM && ex.args[2] isa QuoteNode
        v = ex.args[2].value
        v isa Symbol && return v
    end
    return nothing
end

function rewrite(@nospecialize(ex))
    ex isa Expr || return ex
    h = ex.head

    if h === :using || h === :import || h === :export || h === :public
        return ex
    elseif h === :quote
        return _rewrite_quote(ex, 1)
    elseif h === :module
        return Expr(:module, ex.args[1], ex.args[2], rewrite(ex.args[3]))
    elseif h === :function || h === :macro
        if length(ex.args) == 2
            return Expr(h, _rewrite_func_sig(ex.args[1]), rewrite(ex.args[2]))
        end
        return ex
    elseif h === :macrocall
        new_args = Vector{Any}(undef, length(ex.args))
        new_args[1] = ex.args[1]
        new_args[2] = ex.args[2]
        is_ccall = ex.args[1] === Symbol("@ccall") ||
            (ex.args[1] isa GlobalRef && ex.args[1].name === Symbol("@ccall"))
        for i in 3:length(ex.args)
            a = ex.args[i]
            if is_ccall && i == 3 && Meta.isexpr(a, :(::), 2) && Meta.isexpr(a.args[1], :call)
                # Preserve C symbol expression `lib.sym` in `@ccall lib.sym(args...)::Ret`.
                c = a.args[1]
                c_args = Vector{Any}(undef, length(c.args))
                c_args[1] = c.args[1]
                for j in 2:length(c.args)
                    c_args[j] = rewrite(c.args[j])
                end
                new_args[i] = Expr(:(::), Expr(:call, c_args...), rewrite(a.args[2]))
            else
                new_args[i] = rewrite(a)
            end
        end
        return Expr(:macrocall, new_args...)
    elseif h === :(=) && length(ex.args) == 2
        lhs, rhs = ex.args[1], ex.args[2]
        if _is_func_lhs(lhs)
            return Expr(:(=), _rewrite_func_sig(lhs), rewrite(rhs))
        elseif Meta.isexpr(lhs, :., 2) && lhs.args[2] isa QuoteNode
            prop = lhs.args[2].value
            if prop isa Symbol && prop in _SETPROPS
                return Expr(:call, GlobalRef(@__MODULE__, :_setprop!), rewrite(lhs.args[1]), Val(prop), rewrite(rhs))
            end
            # Preserve non-LLVM property assignments (rewriting `lhs` with `_getprop`
            # would turn `obj.prop = rhs` into a short-form function definition).
            return Expr(:(=), Expr(:., rewrite(lhs.args[1]), lhs.args[2]), rewrite(rhs))
        end
        return Expr(:(=), rewrite(lhs), rewrite(rhs))
    elseif h in _UPDATE_ASSIGN_HEADS && length(ex.args) == 2
        lhs, rhs = ex.args[1], ex.args[2]
        if Meta.isexpr(lhs, :., 2) && lhs.args[2] isa QuoteNode
            return Expr(h, Expr(:., rewrite(lhs.args[1]), lhs.args[2]), rewrite(rhs))
        end
        return Expr(h, rewrite(lhs), rewrite(rhs))
    elseif h === :call && !isempty(ex.args)
        callee = ex.args[1]
        if callee === :include && length(ex.args) == 2
            return Expr(:call, :include, GlobalRef(@__MODULE__, :rewrite), rewrite(ex.args[2]))
        end
        target = nothing
        if callee isa Symbol
            target = get(_CALL_REWRITES, callee, nothing)
        else
            sym = _llvm_dot_sym(callee)
            if sym !== nothing
                target = get(
                    _QUALIFIED_CALL_REWRITES, sym,
                    get(_CALL_REWRITES, sym, get(_QUALIFIED_LLVM_SYMS, sym, nothing)),
                )
            end
        end
        new_args = Vector{Any}(undef, length(ex.args))
        # No LLVM 10 property is callable, so keep non-LLVM `Mod.func(...)` dot-callees
        # intact to preserve `GlobalRef` resolution and constant propagation.
        new_args[1] = if target !== nothing
            GlobalRef(@__MODULE__, target)
        elseif Meta.isexpr(callee, :., 2) && callee.args[2] isa QuoteNode
            Expr(:., rewrite(callee.args[1]), callee.args[2])
        else
            rewrite(callee)
        end
        for i in 2:length(ex.args)
            new_args[i] = rewrite(ex.args[i])
        end
        return Expr(:call, new_args...)
    elseif h === :. && length(ex.args) == 2
        lhs, rhs = ex.args[1], ex.args[2]
        if rhs isa QuoteNode
            prop = rhs.value
            if prop isa Symbol
                if lhs === :LLVM
                    target = get(_QUALIFIED_LLVM_SYMS, prop, nothing)
                    target !== nothing && return GlobalRef(@__MODULE__, target)
                    return ex
                elseif prop in _GETPROPS && !(lhs isa Symbol && lhs in _SKIP_MODULE_LHS)
                    return Expr(:call, GlobalRef(@__MODULE__, :_getprop), rewrite(lhs), Val(prop))
                end
            end
            return Expr(:., rewrite(lhs), rhs)
        elseif Meta.isexpr(rhs, :tuple) && Meta.isexpr(lhs, :., 2) && lhs.args[2] isa QuoteNode && lhs.args[1] !== :LLVM
            # Preserve broadcast dot-callees like `Mod.func.(args...)`.
            return Expr(:., Expr(:., rewrite(lhs.args[1]), lhs.args[2]), rewrite(rhs))
        end
        return Expr(:., rewrite(lhs), rewrite(rhs))
    end

    return Expr(h, Any[rewrite(a) for a in ex.args]...)
end

include_compat(mod::Module, path::AbstractString) = Base.include(rewrite, mod, path)

end # module LLVMCompat
