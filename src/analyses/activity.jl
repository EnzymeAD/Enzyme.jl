@enum ActivityState begin
    AnyState = 0
    ActiveState = 1
    DupState = 2
    MixedState = 3
end

@inline function Base.:|(a1::ActivityState, a2::ActivityState)
    return ActivityState(Int(a1) | Int(a2))
end

@inline element(::Val{T}) where {T} = T

@inline ptreltype(::Type{Ptr{T}}) where {T} = T
@inline ptreltype(::Type{Core.SimpleVector}) = Any
@inline ptreltype(::Type{Core.LLVMPtr{T, N}}) where {T, N} = T
@inline ptreltype(::Type{Core.LLVMPtr{T} where {N}}) where {T} = T
@inline ptreltype(::Type{Base.RefValue{T}}) where {T} = T
@inline ptreltype(::Type{Complex{T}}) where {T} = T
@inline ptreltype(::Type{Tuple{Vararg{T}}}) where {T} = T
@inline ptreltype(::Type{IdDict{K, V}}) where {K, V} = V
@inline ptreltype(::Type{IdDict{K, V} where {K}}) where {V} = V
@static if Base.USE_GPL_LIBS
    @inline ptreltype(::Type{SparseArrays.CHOLMOD.Dense{T}}) where {T} = T
end
@static if VERSION < v"1.11-"
else
    @inline ptreltype(::Type{Memory{T}}) where {T} = T
end

@inline is_arrayorvararg_ty(::Type) = false
@inline is_arrayorvararg_ty(::Type{Tuple{Vararg{T2}}}) where {T2} = true
@inline is_arrayorvararg_ty(::Type{Core.SimpleVector}) = true
@inline is_arrayorvararg_ty(::Type{Ptr{T}}) where {T} = true
@inline is_arrayorvararg_ty(::Type{Core.LLVMPtr{T, N}}) where {T, N} = true
@inline is_arrayorvararg_ty(::Type{Core.LLVMPtr{T, N} where {N}}) where {T} = true
@inline is_arrayorvararg_ty(::Type{Base.RefValue{T}}) where {T} = true
@inline is_arrayorvararg_ty(::Type{IdDict{K, V}}) where {K, V} = true
@inline is_arrayorvararg_ty(::Type{IdDict{K, V} where {K}}) where {V} = true
@static if Base.USE_GPL_LIBS
    @inline is_arrayorvararg_ty(::Type{SparseArrays.CHOLMOD.Dense{T}}) where {T} = true
end
@static if VERSION < v"1.11-"
else
    @inline is_arrayorvararg_ty(::Type{Memory{T}}) where {T} = true
end

@inline function record_dep!(deps::Base.IdSet{Any}, @nospecialize(sig::Type))
    push!(deps, sig)
    return nothing
end

"""
    @record_dep deps f(args...)

Call `f(args...)` and record the signature of the call in `deps`, so that code built from
the result gets an edge for the call (`add_activity_edges!`). For the calls to the hooks
packages add methods to (`is_mutable_array`, `inactive_type`, `eltype`), whose answer the
result depends on.

The call goes through `Base.inferencebarrier(f)` so that inference of the caller
(`active_reg_inner`) does not inline or attach a method-table edge to the hook (e.g. when a
hook like `is_mutable_array` initially has a single method) while still dispatching in the
current compilation world and leaving `add_hook_edge!` free to constant-fold concrete calls.
"""
macro record_dep(deps, call)
    Meta.isexpr(call, :call) || error("@record_dep expects a call, got $call")
    f = gensym(:f)
    args = Symbol[]
    bindings = Expr[:($f = $(esc(call.args[1])))]
    sigparts = Any[:(Core.Typeof($f))]
    for arg in call.args[2:end]
        a = gensym(:arg)
        push!(args, a)
        push!(bindings, :($a = $(esc(arg))))
        push!(sigparts, :(Core.Typeof($a)))
    end
    return quote
        $(bindings...)
        record_dep!($(esc(deps)), Tuple{$(sigparts...)})
        Base.inferencebarrier($f)($(args...))
    end
end

Base.@nospecializeinfer function active_reg_recur(
        @nospecialize(ST::Type),
        seen::Base.IdSet{Type},
        deps::Base.IdSet{Any},
        justActive::Bool,
        UnionSret::Bool,
        AbstractIsMixed::Bool,
    )::ActivityState
    if ST isa Union
        return (
            active_reg_recur(
                ST.a,
                seen,
                deps,
                justActive,
                UnionSret,
                AbstractIsMixed,
            )::ActivityState
                |
                active_reg_recur(
                ST.b,
                seen,
                deps,
                justActive,
                UnionSret,
                AbstractIsMixed,
            )::ActivityState
        )
    end
    return active_reg_inner(
        ST,
        seen,
        deps,
        justActive,
        UnionSret,
        AbstractIsMixed,
    )::ActivityState
end

@inline is_vararg_tup(x) = false
@inline is_vararg_tup(::Type{Tuple{Vararg{T2}}}) where {T2} = true

"""
    is_mutable_array(T::Type)::Bool

Return `true` if `T` refers to mutable memory of elements of type `eltype(T)`, as an `Array`
does. The activity of `T` then comes from `eltype(T)`. A package can add methods for its
array or pointer types, for example in a package extension. Enzyme calls this function in
the world of the compilation.

A method should be one inference can fold to a constant for a given type (as this one):
the code built from the answer then depends on that call alone, and on what it calls, and
not on every method of the function (see `add_hook_edge!`).
"""
@inline function is_mutable_array(T::Type)
    if T <: Array
        return true
    end
    while T isa UnionAll
        T = T.body
    end
    if T isa DataType
        name = T.name
        if nameof(name.module) === :Reactant && (name.name === :ConcretePJRTArray || name.name === :ConcreteIFRTArray || name.name === :TracedRArray)
            return true
        end
    end
    return false
end

Base.@nospecializeinfer @inline function is_wrapped_number(@nospecialize(T::Type))
    while T isa UnionAll
        T = T.body
    end
    if T isa DataType && hasproperty(T, :name) && hasproperty(T.name, :module)
        mod = T.name.module
        if nameof(mod) === :Reactant && T.name.name in (
                :ConcretePJRTNumber, :ConcreteIFRTNumber, :TracedRNumber,
                :TracedRInteger, :TracedRFloat, :TracedRComplex,
                :ConcretePJRTInteger, :ConcretePJRTFloat, :ConcretePJRTComplex,
                :ConcreteIFRTInteger, :ConcreteIFRTFloat, :ConcreteIFRTComplex,
            )
            return true
        end
    end
    return false
end

Base.@nospecializeinfer @inline function unwrapped_number_type(@nospecialize(T::Type))
    while T isa UnionAll
        T = T.body
    end
    return T.parameters[1]
end

"""
    has_free_eltype(T) -> Bool

Say if `T` is an `Array` type whose element type is, or contains, a type variable of `T`, as
in `Vector{T} where T<:Integer`. `eltype` answers `Any` for these, except for a variable with
a lower bound, such as `Vector{T} where Int32<:T<:Union{Int32, Int64}`: before Julia 1.14 it
throws an `UndefVarError` for that one.
"""
Base.@nospecializeinfer function has_free_eltype(@nospecialize(T::Type))::Bool
    (T isa UnionAll && T <: Array) || return false
    body = Base.unwrap_unionall(T)
    return body isa DataType && Base.has_free_typevars(body.parameters[1])
end

# The activity of `T`.
#
# World age: this runs in the world of the compilation, which `active_reg` enters with
# `Core._call_in_world_total` before calling it. So plain dispatch here, including the calls
# to the hooks packages add methods to (`is_mutable_array`, `inactive_type`, `eltype`), sees
# the methods of that world, and not of the (older) world a generator runs in. Do not call
# this directly from a generator; call `active_reg` or `activity_result`.
#
# `deps` collects the signatures of the hook calls the result depends on (and of `eltype`
# of the mutable array types), so that code that bakes the result in gets an edge for each
# of them (see `add_activity_edges!`).
Base.@nospecializeinfer @inline function active_reg_inner(
        @nospecialize(T::Type),
        seen::Base.IdSet{Type},
        deps::Base.IdSet{Any},
        justActive::Bool,
        UnionSret::Bool,
        AbstractIsMixed::Bool,
    )::ActivityState
    if T === Any
        if AbstractIsMixed
            return MixedState
        else
            return DupState
        end
    end

    if T === Union{}
        return AnyState
    end

    if T isa DataType && T <: Complex
        return active_reg_inner(
            ptreltype(T),
            seen,
            deps,
            justActive,
            UnionSret,
            AbstractIsMixed,
        )::ActivityState
    end

    # Wrapped numbers are mutable references to their underlying value; they
    # may subtype AbstractFloat (or Integer) and must be classified before the
    # raw float/integer fast paths.
    if is_wrapped_number(T)
        if justActive
            return AnyState
        end

        if active_reg_inner(
                unwrapped_number_type(T),
                seen,
                deps,
                justActive,
                UnionSret,
                AbstractIsMixed,
            )::ActivityState === AnyState
            return AnyState
        else
            if AbstractIsMixed
                return MixedState
            else
                return DupState
            end
        end
    end

    if T <: BigFloat
        return DupState
    end

    if T <: AbstractFloat
        return ActiveState
    end

    if (@record_dep deps is_mutable_array(T))::Bool
        if justActive
            return AnyState
        end

        if active_reg_inner(
                has_free_eltype(T) ? Any : (@record_dep deps eltype(T))::Type,
                seen,
                deps,
                justActive,
                UnionSret,
                AbstractIsMixed,
            )::ActivityState === AnyState
            return AnyState
        else
            if AbstractIsMixed
                return MixedState
            else
                return DupState
            end
        end
    end

    if T <: Ptr ||
            T <: Core.LLVMPtr ||
            T <: Base.RefValue || is_arrayorvararg_ty(T)
        if justActive && !AbstractIsMixed
            return AnyState
        end

        if is_arrayorvararg_ty(T) &&
                active_reg_inner(
                ptreltype(T),
                seen,
                deps,
                justActive,
                UnionSret,
                AbstractIsMixed,
            )::ActivityState === AnyState
            return AnyState
        else
            if AbstractIsMixed && is_vararg_tup(T)
                return MixedState
            else
                return DupState
            end
        end
    end

    if T <: Integer || T <: Enum
        return AnyState
    end

    if isghostty(T) || Core.Compiler.isconstType(T) || T <: Type
        return AnyState
    end

    if (@record_dep deps EnzymeCore.EnzymeRules.inactive_type(T))::Bool
        return AnyState
    end

    @static if isdefined(Base, :ScopedValues) && isdefined(Base.ScopedValues, :LazyScopedValue)
        if !(T isa Union) && T <: Base.ScopedValues.LazyScopedValue
            if justActive
                return AnyState
            end
            if T in seen
                return DupState
            end
            seen2 = copy(seen)
            push!(seen2, T)
            pT = Base.unwrap_unionall(T).parameters[1]
            if pT isa TypeVar
                pT = pT.ub
            end
            if active_reg_inner(
                    pT,
                    seen2,
                    deps,
                    justActive,
                    UnionSret,
                    AbstractIsMixed,
                )::ActivityState === AnyState
                return AnyState
            else
                return DupState
            end
        end
    end

    # unknown number of fields
    if T isa UnionAll
        aT = Base.argument_datatype(T)
        if aT === nothing
            if AbstractIsMixed
                return MixedState
            else
                return DupState
            end
        end
        if Base.datatype_fieldcount(aT) === nothing
            if AbstractIsMixed
                return MixedState
            else
                return DupState
            end
        end
    end

    if T isa Union
        # if sret union, the data is stored in a stack memory location and is therefore
        # not unique'd preventing the boxing of the union in the default case
        if UnionSret && is_sret_union(T)
            return active_reg_recur(
                T,
                seen,
                deps,
                justActive,
                UnionSret,
                AbstractIsMixed,
            )::ActivityState
        else
            if justActive
                return AnyState
            end
            if active_reg_inner(T.a, seen, deps, justActive, UnionSret, false)::ActivityState !==
                    AnyState
                if AbstractIsMixed
                    return MixedState
                else
                    return DupState
                end
            end
            if active_reg_inner(T.b, seen, deps, justActive, UnionSret, false)::ActivityState !==
                    AnyState
                if AbstractIsMixed
                    return MixedState
                else
                    return DupState
                end
            end
        end
        return AnyState
    end

    # if abstract it must be by reference
    if Base.isabstracttype(T) || T == Tuple
        if AbstractIsMixed
            return MixedState
        else
            return DupState
        end
    end

    if ismutabletype(T)
        # if just looking for active of not
        # we know for a fact this isn't active
        if justActive
            return AnyState
        end
    end

    @assert !Base.isabstracttype(T)
    if !(Base.isconcretetype(T) || T <: Tuple || T isa UnionAll)
        throw(AssertionError(lazy"Type $T is not concrete type or concrete tuple"))
    end

    nT = if T <: Tuple && !(T isa UnionAll)
        params = T.parameters::Core.SimpleVector
        Tuple{
            (
                ntuple(length(params)) do i
                    Base.@_inline_meta
                    sT = params[i]
                    if sT isa TypeVar
                        Any
                    elseif sT isa Core.TypeofVararg
                        Any
                    else
                        sT
                    end
                end
            )...
        }
    else
        T
    end

    if nT in seen
        return MixedState
    end

    reftype = ismutabletype(nT) || (nT isa UnionAll && !AbstractIsMixed)

    if justActive && reftype
        return AnyState
    end

    seen2 = copy(seen)
    push!(seen2, nT)

    ty = AnyState

    for f in 1:typed_fieldcount(nT)
        subT = typed_fieldtype(nT, f)

        if justActive && ismutabletype(subT)
            # AnyState
            continue
        end

        sub = active_reg_inner(
            subT,
            seen2,
            deps,
            justActive,
            UnionSret,
            AbstractIsMixed,
        )::ActivityState

        if sub === AnyState
            continue
        end

        if sub === DupState && justActive
            continue
        end

        if reftype
            sub = DupState
        end

        ty |= sub
    end

    return ty
end

"""
    ActivityResult

The `ActivityState` of a type, with what it takes to tell where else the answer holds:
`deps`, the signatures of the hook calls it depends on, and `min_world:max_world`, the
worlds it is known to hold in.
"""
struct ActivityResult
    state::ActivityState
    deps::Vector{Any}
    min_world::UInt
    max_world::UInt
end

# The newest result for each type and set of flags. An entry answers the worlds of its
# range and is replaced by a result for a newer one. Nothing invalidates an entry, so its
# range ends at the newest world it was known to hold in when it was made: later worlds
# ask again.
# The worlds are those of this session; `clear_caches!` empties the table.
# The table compares types by identity, like the rule caches: `hash(::Type)` gives every
# `Union` the same hash, so a `Dict` keyed on the type degrades into linear scans calling
# `jl_types_equal`. An equal type that is not identical only misses, and is analysed again.
const ActivityCache = IdDict{Tuple{Type, UInt8}, ActivityResult}()
const ActivityCacheLock = ReentrantLock()

@inline activity_flags(justActive::Bool, UnionSret::Bool, AbstractIsMixed::Bool) =
    UInt8(justActive) | (UInt8(UnionSret) << 1) | (UInt8(AbstractIsMixed) << 2)

"""
    activity_result(T, world, flags)

The [`ActivityResult`](@ref) of `T` in `world`, for the `flags` of `activity_flags`: from
`ActivityCache`, or from the analysis when the table has no entry that holds in `world`.

The analysis runs in `world` through `Core._call_in_world_total`, which also changes the
world inside a generator (where `Base.invoke_in_world` does not), so the methods packages
add to the hooks are seen whichever world the caller runs in.

Code that bakes the state in has to take the edges of the result's `deps`, see
[`add_activity_edges!`](@ref).
"""
Base.@nospecializeinfer function activity_result(@nospecialize(T::Type), world::UInt, flags::UInt8)::ActivityResult
    key = (T, flags)
    cached = @lock ActivityCacheLock get(ActivityCache, key, nothing)
    if cached !== nothing && cached.min_world <= world <= cached.max_world
        return cached
    end
    # The lookups below hold at least up to the newest world there is now; read it before
    # them. A generator is not told the newest world (it gets `typemax`): there, the result
    # is known to hold up to `world` only.
    newest = Base.get_world_counter()
    if newest == typemax(UInt)
        newest = world
    end
    deps = Base.IdSet{Any}()
    state = Core._call_in_world_total(
        world, active_reg_inner, T, Base.IdSet{Type}(), deps,
        flags & 0x01 != 0x00, flags & 0x02 != 0x00, flags & 0x04 != 0x00
    )::ActivityState
    depsv = collect(Any, deps)
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))
    add_activity_edges!(Any[], depsv, world, min_world, max_world)
    result = ActivityResult(state, depsv, min_world[], min(max_world[], newest))
    @lock ActivityCacheLock begin
        current = get(ActivityCache, key, nothing)
        if current === nothing || current.max_world <= result.max_world
            ActivityCache[key] = result
        end
    end
    return result
end

# The native `CodeInstance` of `mi` that holds in `world` and returns a constant, if
# inference made one.
function constant_code_instance(mi::Core.MethodInstance, world::UInt)
    isdefined(mi, :cache) || return nothing
    ci = mi.cache
    while true
        # `owner` exists since Julia 1.11; before, every instance is the native one.
        if (!hasfield(Core.CodeInstance, :owner) || ci.owner === nothing) &&
                ci.min_world <= world <= ci.max_world && isdefined(ci, :rettype_const)
            return ci
        end
        isdefined(ci, :next) || return nothing
        ci = ci.next
    end
    return
end

"""
    add_hook_edge!(edges, sig, world, min_world, max_world)

Add the edge for the hook call of signature `sig` (`Tuple{typeof(hook), Type{T}}`) that
an activity result in `world` depends on, and narrow `min_world` and `max_world` to the
worlds the answer holds in.

The call is inferred in `world`. When inference folds it to a constant, the answer holds
as long as the inferred code does, and Julia tracks that: its `CodeInstance` is invalidated
when a method takes over the call, or a call the method makes (a hook method that forwards
to the hook of a type parameter, say). The edge is then the method instance of the call,
and other methods of the hook leave the code alone. Julia also verifies such an edge
against the loaded methods when a package image loads.

When inference cannot fold the call, nothing tracks what the answer depends on, and the
edge is to every method of the hook (`add_method_set_edge!`).
"""
function add_hook_edge!(edges::Vector{Any}, @nospecialize(sig::Type), world::UInt, min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt})
    lo = Ref{UInt}(typemin(UInt))
    hi = Ref{UInt}(typemax(UInt))
    match = lookup_world(sig, world, nothing, lo, hi)
    if match !== nothing
        match = match::Core.MethodMatch
        mi = ccall(
            :jl_specializations_get_linfo, Ref{Core.MethodInstance},
            (Any, Any, Any), match.method, match.spec_types, match.sparams
        )
        ci = constant_code_instance(mi, world)
        if ci === nothing
            Core.Compiler.return_type(sig, world)
            ci = constant_code_instance(mi, world)
        end
        if ci !== nothing
            min_world[] = max(min_world[], lo[], ci.min_world)
            max_world[] = min(max_world[], hi[], ci.max_world)
            @static if VERSION >= v"1.12-"
                push!(edges, ci)
                return edges
            else
                return add_edge!(edges, mi)
            end
        end
        # The call did not fold: replacing or deleting the matched method has to be seen too.
        add_edge!(edges, mi)
    end
    hook = (sig::DataType).parameters[1]
    return add_method_set_edge!(edges, Tuple{hook, Type}, world, min_world, max_world)
end

"""
    add_activity_edges!(edges, deps, world, min_world, max_world)

Add the edges that keep code built from activity results current: one for each hook call
in `deps` (the `deps` of the [`ActivityResult`](@ref)s used), resolved in `world`, see
[`add_hook_edge!`](@ref).

An edge only catches methods defined after the code is cached. `min_world` and `max_world`
are narrowed to the worlds the answers hold in; the caller bounds the code it returns
with them ([`bound_worlds!`](@ref)).
"""
function add_activity_edges!(edges::Vector{Any}, deps, world::UInt, min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt})
    for sig in deps
        add_hook_edge!(edges, sig::Type, world, min_world, max_world)
    end
    return edges
end

function active_reg_nothrow end

function active_reg_nothrow_generator(world::UInt, source::Union{Method, LineNumberNode}, T, self, _)
    @nospecialize
    result = activity_result(T, world, 0x00)
    code = Any[Core.Compiler.ReturnNode(result.state)]
    ci = create_fresh_codeinfo(active_reg_nothrow, source, world, Core.svec(Symbol("#self#"), :T), code)
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))
    ci.edges = add_activity_edges!(Any[], result.deps, world, min_world, max_world)
    bound_worlds!(ci, min_world, max_world)
    return ci
end

# The activity of `T`, as the generated code of a `:foldable` function: the state as a
# constant, with the edges of the result, valid in the worlds the result holds in.
#
# Julia keeps the `CodeInstance` of each specialization with its world range: open when it
# is made, and closed by the invalidation of one of its edges. A call in a world the
# instance covers returns the constant; a call in a world it does not runs the generator
# again, in that world. The instances precompile, and are verified against the loaded
# methods when the image loads.
@eval Base.@assume_effects :removable :foldable :nothrow @inline function active_reg_nothrow(::Type{T})::ActivityState where {T}
    # `@assume_effects` and `@inline` add their tags to the first `:meta` of the body. If that
    # is the `generated_only` meta, Julia 1.14.0-beta2 does not see it and uses the empty
    # fallback body (fixed by JuliaLang/julia#65531). This empty `:meta` takes the tags.
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, active_reg_nothrow_generator))
end

"""
    active_reg(T, world; justActive=false, UnionSret=false, AbstractIsMixed=false)

The `ActivityState` of `T` in `world`, usually the world of the compilation, from
[`activity_result`](@ref).

Inside a compilation, what the result depends on is noted in the compilation's context,
and the code built from the compilation gets its edges (`flatten_activity_deps`). A caller that
bakes the state into code outside of one has to call `activity_result` and add the edges
itself.
"""
Base.@nospecializeinfer @inline function active_reg(@nospecialize(ST::Type), world::UInt; justActive = false, UnionSret = false, AbstractIsMixed = false)::ActivityState
    result = activity_result(ST, world, activity_flags(justActive::Bool, UnionSret::Bool, AbstractIsMixed::Bool))
    if isassigned(ENZYME_CONTEXT)
        # The `deps` vector of a result stands for the result: one insertion per query.
        push!(ENZYME_CONTEXT[].activity_deps, result.deps)
    end
    return result.state
end

"""
    flatten_activity_deps(results)

The hook calls the activity results a compilation used depend on, from the `deps` vectors
its context collected (`EnzymeContext.activity_deps`), for [`add_activity_edges!`](@ref).
"""
function flatten_activity_deps(results::Base.IdSet{Any})
    deps = Base.IdSet{Any}()
    for depsv in results
        union!(deps, depsv::Vector{Any})
    end
    return collect(Any, deps)
end

Base.@assume_effects :removable :foldable :nothrow @inline function guaranteed_const(@nospecialize(T::Type))::Bool
    rt = active_reg_nothrow(T)
    res = rt == AnyState
    return res
end

Base.@assume_effects :removable :foldable :nothrow @inline function guaranteed_const_nongen(@nospecialize(T::Type), world::UInt)::Bool
    rt = active_reg(T, world)
    res = rt == AnyState
    return res
end

# check if a value is guaranteed to be not contain active[register] data
# (aka not either mixed or active)
Base.@assume_effects :removable :foldable :nothrow @inline function guaranteed_nonactive(@nospecialize(T::Type))::Bool
    rt = active_reg_nothrow(T)
    return rt == Enzyme.Compiler.AnyState || rt == Enzyme.Compiler.DupState
end

# check if a value is guaranteed to be not contain active[register] data
# (aka not either mixed or active)
@inline function guaranteed_nonactive(@nospecialize(T::Type), world::UInt; AbstractIsMixed = false)::Bool
    rt = active_reg(T, world; justActive = true, AbstractIsMixed)
    return rt == Enzyme.Compiler.AnyState || rt == Enzyme.Compiler.DupState
end

"""
    Enzyme.guess_activity(::Type{T}, mode::Enzyme.Mode)

Try to guess the most appropriate [`Annotation`](@ref) for arguments of type `T` passed to [`autodiff`](@ref) with a given `mode`.
"""
Base.@assume_effects :removable :foldable :nothrow @inline Enzyme.guess_activity(::Type{T}, mode::Enzyme.Mode) where {T} =
    guess_activity(T, convert(API.CDerivativeMode, mode))

Base.@assume_effects :removable :foldable :nothrow @inline function Enzyme.guess_activity(::Type{T}, Mode::API.CDerivativeMode) where {T}
    ActReg = active_reg_nothrow(T)
    if ActReg == AnyState
        return Const{T}
    end
    if Mode == API.DEM_ForwardMode
        return Duplicated{T}
    else
        if ActReg == ActiveState
            return Active{T}
        elseif ActReg == MixedState
            return MixedDuplicated{T}
        else
            return Duplicated{T}
        end
    end
end
