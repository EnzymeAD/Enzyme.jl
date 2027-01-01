"""
    EmitTypeNames[] = true

Also write the printed Julia type next to each type Enzyme records in the IR (the
`enzymejl_parmtype_str` attribute, and the `enzymejl_source_type_<T>` and
`enzymejl_allocart_name` metadata). They help reading IR dumps.
"""
const EmitTypeNames = Ref(false)

@enum(
    AllocFnKindEnum,
    AFKE_Unknown = 0,
    AFKE_Alloc = 1,
    AFKE_Realloc = 2,
    AFKE_Free = 4,
    AFKE_Uninitialized = 8,
    AFKE_Zeroed = 16,
    AFKE_Aligned = 32,
)

struct AllocFnKind
    data::UInt32
    AllocFnKind() = new(0)
    AllocFnKind(x::UInt32) = new(x)
    AllocFnKind(x::AllocFnKindEnum) = new(UInt32(x))
end

function Base.:|(lhs::AllocFnKind, rhs::AllocFnKind)
    return AllocFnKind(UInt32(lhs.data) | UInt32(rhs.data))
end

# Memory effects, as encoded in the `memory` attribute on LLVM 16+, are handled with
# LLVM.jl's `MemoryEffects`, which knows the memory locations of each LLVM version.
set_readonly(effects::LLVM.MemoryEffects) = effects & LLVM.MemoryEffects(:read)

is_readonly(effects::LLVM.MemoryEffects) = effects.access in (:none, :read)
is_readnone(effects::LLVM.MemoryEffects) = effects.access == :none
is_writeonly(effects::LLVM.MemoryEffects) = effects.access in (:none, :write)

Base.@assume_effects :removable :foldable :nothrow is_noreturn(f::LLVM.Function)::Bool =
    haskey(f.function_attributes, :noreturn)

Base.@assume_effects :removable :foldable :nothrow is_nounwind(f::LLVM.Function)::Bool =
    haskey(f.function_attributes, :nounwind)

"""
    clear_nounwind!(f::LLVM.Function)

Remove `nounwind` from `f`, from every call of `f`, and from each calling
function in turn, so that a throw inserted into `f` may unwind through its
callers.

Enzyme's preprocessing marks every call it differentiates `willreturn`, and
inlining a `nounwind` function marks the calls it inlines `nounwind`. A
`noreturn` throw that is also `nounwind` and `willreturn` can neither return,
unwind nor run forever, so LLVM treats it as unreachable and deletes it,
together with every path that leads to it.
"""
function clear_nounwind!(f::LLVM.Function)
    todo = LLVM.Function[f]
    done = Set{LLVM.Function}()
    while !isempty(todo)
        cur = pop!(todo)
        if cur in done
            continue
        end
        push!(done, cur)
        delete!(cur.function_attributes, :nounwind)
        for u in cur.uses
            call = u.user
            if !isa(call, LLVM.CallBase) || call.called_operand != cur
                continue
            end
            delete!(call.function_attributes, :nounwind)
            push!(todo, call.parent.parent)
        end
    end
    return nothing
end

"""
    is_readonly(attr::LLVM.Attribute)::Bool

Whether `attr` on its own establishes that the function or argument position it
is attached to is only read from. That is `readonly` / `readnone`, and on LLVM
16+ a `memory` effect whose modref is read-only.
"""
Base.@assume_effects :removable :foldable :nothrow function is_readonly(attr::LLVM.Attribute)::Bool
    if attr.kind == :readonly
        return true
    end
    if attr.kind == :readnone
        return true
    end
    if attr.kind == :memory
        if is_readonly(LLVM.MemoryEffects(attr))
            return true
        end
    end
    return false
end

Base.@assume_effects :removable :foldable :nothrow function is_readonly(f::LLVM.Function)::Bool
    intr = f.intrinsic
    if intr == LLVM.Intrinsic("llvm.lifetime.start")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.lifetime.end")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.assume")
        return true
    end
    if f.name == "llvm.julia.gc_preserve_begin" ||
            f.name == "llvm.julia.gc_preserve_end"
        return true
    end
    for attr in collect(f.function_attributes)
        if is_readonly(attr)
            return true
        end
    end
    return false
end

Base.@assume_effects :removable :foldable :nothrow function is_readnone(f::LLVM.Function)::Bool
    intr = f.intrinsic
    if intr == LLVM.Intrinsic("llvm.lifetime.start")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.lifetime.end")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.assume")
        return true
    end
    if f.name == "llvm.julia.gc_preserve_begin" ||
            f.name == "llvm.julia.gc_preserve_end"
        return true
    end
    return is_readnone(LLVM.MemoryEffects(f.memory_effects))
end

Base.@assume_effects :removable :foldable :nothrow function is_writeonly(f::LLVM.Function)::Bool
    intr = f.intrinsic
    if intr == LLVM.Intrinsic("llvm.lifetime.start")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.lifetime.end")
        return true
    end
    if intr == LLVM.Intrinsic("llvm.assume")
        return true
    end
    if f.name == "llvm.julia.gc_preserve_begin" ||
            f.name == "llvm.julia.gc_preserve_end"
        return true
    end
    return is_writeonly(LLVM.MemoryEffects(f.memory_effects))
end

function set_readonly!(fn::LLVM.Function)
    # without a `memory` attribute (or on LLVM 15, one of the attributes it replaced),
    # a function may access any memory
    old = LLVM.MemoryEffects(fn.memory_effects)
    eff = set_readonly(old)
    fn.memory_effects = eff
    return old != eff
end

# declares a function for `get_function!`
struct FunctionDeclaration <: Function
    mod::LLVM.Module
    name::String
    FT::LLVM.FunctionType
    attrs::Vector{LLVM.Attribute}
    memory_effects::Union{Nothing, LLVM.MemoryEffects}
end

function (decl::FunctionDeclaration)()
    F = LLVM.Function(decl.mod, decl.name, decl.FT)
    append!(F.function_attributes, decl.attrs)
    if decl.memory_effects !== nothing
        F.memory_effects = decl.memory_effects
    end
    return F
end

function get_function!(
        mod::LLVM.Module,
        name::String,
        FT::LLVM.FunctionType,
        attrs::Vector{LLVM.Attribute} = LLVM.Attribute[];
        memory_effects::Union{Nothing, LLVM.MemoryEffects} = nothing,
    )
    # `get!` throws if another kind of global value already uses the name, where creating
    # the function would give it a different name
    F = get!(FunctionDeclaration(mod, name, FT, attrs, memory_effects), mod.functions, name)
    PT = LLVM.PointerType(FT)
    if F.value_type != PT
        F = LLVM.const_pointercast(F, PT)
    end
    return F, FT
end

function get_function!(@nospecialize(builderF), mod::LLVM.Module, name::String, attrs::Vector{LLVM.Attribute} = LLVM.Attribute[]; memory_effects::Union{Nothing, LLVM.MemoryEffects} = nothing)
    return get_function!(mod, name, builderF(), attrs; memory_effects)
end

T_ppjlvalue() = LLVM.PointerType(LLVM.PointerType(LLVM.StructType(LLVMType[])))

function declare_pgcstack!(mod::LLVM.Module)
    return get_function!(
        mod,
        "julia.get_pgcstack",
        LLVM.FunctionType(LLVM.PointerType(T_ppjlvalue())),
        LLVM.Attribute[StringAttribute("enzyme_inactive"), StringAttribute("enzyme_no_escaping_allocation")]
    )
end

function emit_pgcstack(B::LLVM.IRBuilder, name::String = "")
    current_bb = B.insert_block
    fn = current_bb.parent
    mod = fn.parent
    func, fty = declare_pgcstack!(mod)
    return call!(B, fty, func, LLVM.Value[], name)
end

function get_pgcstack(func::LLVM.Function)
    entry_bb = first(func.blocks)
    mod = func.parent
    pgcstack_func, _ = declare_pgcstack!(mod)

    # A @cfunction wrapper fetches its pgcstack with julia.get_pgcstack_or_new,
    # which adopts the calling thread when it is not a Julia thread yet. It has
    # to stay the first getter of the entry block: FinalLowerGC roots the GC
    # frame in whichever getter comes first, and a plain getter placed ahead of
    # the adopting one dereferences a NULL pgcstack on a foreign thread.
    if haskey(mod.functions, "julia.get_pgcstack_or_new")
        or_new = mod.functions["julia.get_pgcstack_or_new"]
        for I in entry_bb.instructions
            if I isa LLVM.CallInst && I.called_operand == or_new
                return I
            end
        end
    end

    for I in entry_bb.instructions
        if I isa LLVM.CallInst && I.called_operand == pgcstack_func
            return I
        end
    end
    return nothing
end

function reinsert_gcmarker!(func::LLVM.Function, @nospecialize(PB::Union{Nothing, LLVM.IRBuilder}) = nothing)
    for i in 1:length(func.parameters)
        for attr in collect(func.parameter_attributes[i])
            if attr isa LLVM.EnumAttribute
                if attr.kind == swiftself_kind
                    return func.parameters[i]
                end
            end
        end
    end

    pgs = get_pgcstack(func)
    return if pgs isa Nothing
        entry_bb = first(func.blocks)
        if PB !== nothing &&
                (PB.insert_block.name == "allocsForInversion" || PB.insert_block == entry_bb)
            # emit it with the caller's builder, which we don't own
            emit_pgcstack(PB, "newly_emitted_pgc_stack")
        else
            @dispose B = IRBuilder() begin
                position!(B, LLVM.at_begin(entry_bb))
                emit_pgcstack(B, "newly_emitted_pgc_stack")
            end
        end
    else
        entry_bb = first(func.blocks)
        fst = first(entry_bb.instructions)
        if fst != pgs
            API.moveBefore(pgs, fst, PB isa Nothing ? C_NULL : PB.ref)
        end
        pgs
    end
end

# `offsetof(jl_task_t, gcstack)`, which is fixed for a build of Julia. Declaring it foldable
# lets inference turn the load into a constant.
Base.@assume_effects :foldable :nothrow task_gcstack_offset() = Int(unsafe_load(cglobal(:jl_task_gcstack_offset, Cint)))

"""
    current_pgcstack() -> Ptr{Cvoid}

Give the pgcstack of the running task, for an llvmcall that takes it as an argument (see
[`use_gcstack_arg!`](@ref)).

Julia computes `current_task()` from the pgcstack of the function that this is inlined into
(on 1.13 that is the `"gcstack"` argument of the function). So the function gets no
`julia.get_pgcstack` call from this. An llvmcall of `julia.get_pgcstack` would not do: Julia
inlines it where it is called, which is the problem that [`use_gcstack_arg!`](@ref) avoids.
"""
@inline current_pgcstack() = pointer_from_objref(current_task()) + task_gcstack_offset()

@static if isdefined(Base, :generating_output)
    import Base: generating_output
else
    # Julia 1.10 has no `Base.generating_output`.
    generating_output()::Bool = @ccall(jl_generating_output()::Cint) != 0
end

# Whether Julia's GC lowering (`getPGCstack` in `llvm-pass-helpers.cpp`) takes the pgcstack
# of a function from an argument with the `"gcstack"` attribute. Before 1.13 it only looks
# for a `julia.get_pgcstack` call in the entry block.
const gc_lowering_finds_gcstack_arg = VERSION >= v"1.13-"

"""
    use_gcstack_arg!(f::LLVM.Function, arg::LLVM.Argument)

Make the llvmcall `f` use its argument `arg` as the pgcstack of the code it inlines. The
caller gives this argument with [`current_pgcstack`](@ref), as a `Ptr{Cvoid}`.

Julia inlines an llvmcall into its caller, together with the `alwaysinline` functions that
the llvmcall calls. A `julia.get_pgcstack` call in that code thus goes into the middle of
the caller. On 1.13 the caller takes its pgcstack as its own `"gcstack"` argument. But the
GC lowering prefers a `julia.get_pgcstack` call in the entry block to that argument, and
pushes the GC frame of the caller only after the call. Then no safepoint before the call
has the roots of the caller.

Thus inline the `alwaysinline` functions into `f` here, and replace every
`julia.get_pgcstack` call in `f` with `arg`, as `LowerPTLS` does for a function that takes
its pgcstack as an argument.

`f` is not only inlined. The compiler of an image (a package image, or the output of
`juliac`) partitions the functions of a module to compile them in parallel, and gives `f`,
which is a function of its own until then, a partition of its own, where it is compiled as
a function: there the GC lowering must find the pgcstack of `f` by itself, or it leaves the
intrinsics of `f`, `julia.safepoint` among them, unlowered, and the image does not link.
From 1.13 the lowering finds an argument with the `"gcstack"` attribute, which `arg` gets.
Before, it only finds a `julia.get_pgcstack` call in the entry block: when compiling an
image on those versions, keep one there, and make the inlined code use it instead of `arg`.
That is the arrangement the paragraph above avoids, and it is fine on those versions: their
callers get their pgcstack from a call of their own in their entry block, which the lowering
finds first.
"""
function use_gcstack_arg!(f::LLVM.Function, arg::LLVM.Argument)
    mod = f.parent
    run!(AlwaysInlinerPass(), mod)
    if gc_lowering_finds_gcstack_arg
        for (i, p) in enumerate(f.parameters)
            if p == arg
                push!(f.parameter_attributes[i], StringAttribute("gcstack"))
                break
            end
        end
    end
    if !haskey(mod.functions, "julia.get_pgcstack")
        return
    end
    getter = mod.functions["julia.get_pgcstack"]
    calls = LLVM.CallInst[]
    for use in getter.uses
        call = use.user
        if call isa LLVM.CallInst && call.parent.parent == f
            push!(calls, call)
        end
    end
    if isempty(calls)
        return
    end
    T_pgcstack = getter.function_type.return_type
    pgcstack = @dispose B = IRBuilder() begin
        position!(B, LLVM.at_begin(f.entry))
        if !gc_lowering_finds_gcstack_arg && generating_output()
            call!(B, getter.function_type, getter, LLVM.Value[], "pgcstack")
        elseif arg.value_type isa LLVM.IntegerType
            # Before 1.12, a `Ptr{Cvoid}` is an integer in Julia's IR.
            inttoptr!(B, arg, T_pgcstack)
        else
            bitcast!(B, arg, T_pgcstack)
        end
    end
    for call in calls
        replace_uses!(call, pgcstack)
        erase!(call)
    end
    return
end

const swiftself_kind = :swiftself

Base.@assume_effects :removable :foldable :nothrow function has_swiftself(fn::LLVM.Function)::Bool
    for i in 1:length(fn.parameters)
        for attr in collect(fn.parameter_attributes[i])
            if attr isa LLVM.EnumAttribute
                if attr.kind == swiftself_kind
                    return true
                end
            end
        end
    end
    return false
end

"""
    sret_operand_index(call::LLVM.CallBase) -> Union{Int, Nothing}

The index of the operand of `call` that has the `sret` attribute. Return `nothing` if no
operand has this attribute.
"""
function sret_operand_index(call::LLVM.CallBase)::Union{Int, Nothing}
    sretkind = LLVM.kind(LLVM.TypeAttribute("sret", LLVM.Int8Type()))
    for i in 1:length(LLVM.arguments(call))
        for attr in collect(call.argument_attributes[i])
            if attr isa LLVM.TypeAttribute && attr.kind == sretkind
                return i
            end
        end
    end
    return nothing
end

"""
    gcstack_arg_index(fn::LLVM.Function) -> Int

Give the index of the `pgcstack` parameter of `fn`, or `0` when `fn` has none.

Julia's codegen marks that parameter `swiftself` where the target supports the
swift calling convention, and turns the convention off where it does not
(`jl_codegen_output_t::use_swiftcc`, false on RISC-V). Julia 1.13 also gives
the parameter a `gcstack` string attribute, which `specsig` writes on every
version. Hence recognize either mark.
"""
Base.@assume_effects :removable :foldable :nothrow function gcstack_arg_index(fn::LLVM.Function)::Int
    for i in 1:length(fn.parameters)
        for attr in collect(fn.parameter_attributes[i])
            if attr isa LLVM.EnumAttribute
                if attr.kind == swiftself_kind
                    return i
                end
            elseif attr isa LLVM.StringAttribute
                if attr.kind == "gcstack"
                    return i
                end
            end
        end
    end
    return 0
end

"""
    has_gcstack_arg(fn::LLVM.Function) -> Bool

Say if `fn` takes `pgcstack` as a parameter (see [`gcstack_arg_index`](@ref)).
"""
Base.@assume_effects :removable :foldable :nothrow has_gcstack_arg(fn::LLVM.Function)::Bool = gcstack_arg_index(fn) != 0

"""
    copy_metadata!(dst, src)

Attach every metadata node of the instruction `src`, except its debug location,
to `dst`.
"""
function copy_metadata!(dst::LLVM.Instruction, src::LLVM.Instruction)
    for (kind, md) in src.metadata
        kind == LLVM.MD_dbg && continue
        dst.metadata[kind] = md
    end
    return nothing
end

eraseInst(bb::LLVM.BasicBlock, @nospecialize(inst::LLVM.Instruction)) = erase!(inst)
eraseInst(bb::LLVM.Module, inst::LLVM.Function) = erase!(inst)
eraseInst(bb::LLVM.Module, inst::LLVM.GlobalVariable) = erase!(inst)

function unique_gcmarker!(func::LLVM.Function)
    entry_bb = first(func.blocks)
    pgcstack_func, _ = declare_pgcstack!(func.parent)

    found = LLVM.CallInst[]
    for I in entry_bb.instructions
        if I isa LLVM.CallInst && I.called_operand == pgcstack_func
            push!(found, I)
        end
    end
    if length(found) > 1
        for i in 2:length(found)
            LLVM.replace_uses!(found[i], found[1])
            eraseInst(entry_bb, found[i])
        end
    end
    return nothing
end

@inline AnonymousStruct(::Type{U}) where {U <: Tuple} =
    NamedTuple{Enzyme.ntuple_val(Symbol, Val(length(U.parameters::Core.SimpleVector))), U}

# recursively compute the eltype type indexed by idx[0], idx[1], ...
Base.@assume_effects :removable :foldable :nothrow function recursive_eltype(@nospecialize(val::LLVM.Value), idxs::Vector{Cuint})::LLVM.LLVMType
    ty = val.value_type::LLVM.LLVMType
    for i in idxs
        if isa(ty, LLVM.ArrayType)
            ty = ty.element_type::LLVM.LLVMType
        else
            @assert isa(ty, LLVM.StructType)
            ty = ty.elements[i + 1]::LLVM.LLVMType
        end
    end
    return ty
end

# Fix calling convention within julia that Tuple{Float,Float} ->[2 x float] rather than {float, float}
# and that Bool -> i8, not i1
function calling_conv_fixup(
        builder::LLVM.IRBuilder,
        @nospecialize(val::LLVM.Value),
        @nospecialize(tape::LLVM.LLVMType),
        @nospecialize(prev::LLVM.Value) = LLVM.UndefValue(tape),
        lidxs::Vector{Cuint} = Cuint[],
        ridxs::Vector{Cuint} = Cuint[],
        emesg = nothing,
    )::LLVM.Value
    ctype = recursive_eltype(val, lidxs)
    if ctype == tape
        if length(lidxs) != 0
            val = extract_value!(builder, val, lidxs)
        end
        if length(ridxs) == 0
            return val
        else
            return insert_value!(builder, prev, val, ridxs)
        end
    end

    if isa(tape, LLVM.StructType)
        if isa(ctype, LLVM.ArrayType)
            @assert ctype.length == length(tape.elements)
            for (i, ty) in enumerate(tape.elements)
                ln = copy(lidxs)
                push!(ln, i - 1)
                rn = copy(ridxs)
                push!(rn, i - 1)
                prev = calling_conv_fixup(builder, val, ty, prev, ln, rn, emesg)
            end
            return prev
        end
        if isa(ctype, LLVM.StructType)
            @assert length(ctype.elements) == length(tape.elements)
            for (i, ty) in enumerate(tape.elements)
                ln = copy(lidxs)
                push!(ln, i - 1)
                rn = copy(ridxs)
                push!(rn, i - 1)
                prev = calling_conv_fixup(builder, val, ty, prev, ln, rn, emesg)
            end
            return prev
        end
    elseif isa(tape, LLVM.ArrayType)
        if isa(ctype, LLVM.ArrayType)
            @assert ctype.length == tape.length
            for i in 1:tape.length
                ln = copy(lidxs)
                push!(ln, i - 1)
                rn = copy(ridxs)
                push!(rn, i - 1)
                prev = calling_conv_fixup(builder, val, tape.element_type, prev, ln, rn, emesg)
            end
            return prev
        end
        if isa(ctype, LLVM.StructType)
            @assert length(ctype.elements) == tape.length
            for i in 1:tape.length
                ln = copy(lidxs)
                push!(ln, i - 1)
                rn = copy(ridxs)
                push!(rn, i - 1)
                prev = calling_conv_fixup(builder, val, tape.element_type, prev, ln, rn, emesg)
            end
            return prev
        end
    end

    if isa(tape, LLVM.IntegerType) &&
            tape.width == 1 &&
            ctype.width != tape.width
        if length(lidxs) != 0
            val = extract_value!(builder, val, lidxs)
        end
        val = trunc!(builder, val, tape)
        return if length(ridxs) != 0
            insert_value!(builder, prev, val, ridxs)
        else
            val
        end
    end
    if isa(tape, LLVM.PointerType) &&
            isa(ctype, LLVM.PointerType) &&
            tape.addrspace == ctype.addrspace
        if length(lidxs) != 0
            val = extract_value!(builder, val, lidxs)
        end
        val = pointercast!(builder, val, tape)
        return if length(ridxs) != 0
            insert_value!(builder, prev, val, ridxs)
        else
            val
        end
    end
    if isa(ctype, LLVM.ArrayType) && ctype.length == 1 && ctype.element_type == tape
        lhs_n = copy(lidxs)
        push!(lhs_n, 0)
        return calling_conv_fixup(builder, val, tape, prev, lhs_n, ridxs, emesg)
    end


    msg2 = sprint() do io
        println(io, "Enzyme Internal Error: Illegal calling convention fixup")
        if emesg !== nothing
            emesg(io)
        end
        println(io, "ctype = ", ctype)
        println(io, "tape = ", tape)
        println(io, "val = ", string(val))
        println(io, "prev = ", string(prev))
        println(io, "lidxs = ", lidxs)
        println(io, "ridxs = ", ridxs)
        println(io, "tape_type(tape) = ", tape_type(tape))
        println(
            io,
            "convert(LLVMType, tape_type(tape)) = ",
            convert(LLVM.LLVMType, tape_type(tape); allow_boxed = true),
        )
    end
    throw(AssertionError(msg2))
end

"""
    inline_union_elements(T, field) -> Integer

The number of LLVM elements that Julia gives the `field` of `T`, whose type is a union stored inline.
Integers of the union's alignment hold the data, `i8`s hold the rest of it, and one more `i8` selects the type.
A union of types without data has the selector alone.
This follows `_julia_struct_to_llvm` in Julia's `src/cgutils.cpp`.
"""
function inline_union_elements(@nospecialize(T::DataType), field::Integer)::Integer
    slot = Int(field)
    data = Int(Base.DataTypeFieldDesc(T)[slot].size) - 1
    data == 0 && return 1
    _, _, alignment = Base.uniontype_layout(typed_fieldtype(T, slot))
    # Julia caps primitive alignment at MAX_ALIGN. UInt128 has a natural alignment of 16.
    alignment_limit = Base.datatype_alignment(UInt128)
    padding = alignment > alignment_limit ? 1 : 0
    width = min(alignment, alignment_limit)
    return padding + data ÷ width + data % width + 1
end
