using Enzyme, Test

struct Ints{A, B}
    v::B
    q::Int
end

mutable struct MInts{A, B}
    v::B
    q::Int
end

@testset "Activity Tests" begin
    @static if VERSION < v"1.11-"
    else
        @test Enzyme.Compiler.active_reg(Memory{Float64}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    end
    @test Enzyme.Compiler.active_reg(Type{Array}, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Core.TypeofVararg, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(TypeVar, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Core.SimpleVector, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Ints{<:Any, Integer}, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Ints{<:Any, Float64}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Ints{Integer, <:Any}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Ints{Integer, <:Integer}, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Ints{Integer, <:AbstractFloat}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Ints{Integer, Float64}, Base.get_world_counter()) == Enzyme.Compiler.ActiveState
    @test Enzyme.Compiler.active_reg(MInts{Integer, Float64}, Base.get_world_counter()) == Enzyme.Compiler.DupState

    @test Enzyme.Compiler.active_reg(Tuple{Float32, Float32, Int}, Base.get_world_counter()) == Enzyme.Compiler.ActiveState
    @test Enzyme.Compiler.active_reg(Tuple{NamedTuple{(), Tuple{}}, NamedTuple{(), Tuple{}}}, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Base.RefValue{Float32}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Ptr, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Base.RefValue{Float32}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Colon, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Symbol, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(String, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Tuple{Any, Int64}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Tuple{S, Int64} where {S}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    # `eltype` of the first throws before Julia 1.14.
    for T in (Vector{T} where {Int32 <: T <: Union{Int32, Int64}}, Vector{<:Integer}, Vector{Vector{T}} where {T}, Vector)
        @test Enzyme.Compiler.active_reg(T, Base.get_world_counter()) == Enzyme.Compiler.DupState
        @test Enzyme.Compiler.active_reg(Union{Nothing, T}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    end
    @test Enzyme.Compiler.active_reg(Array{Int}, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Array{Float64}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Union{Float64, Nothing}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Union{Float64, Nothing}, Base.get_world_counter(), UnionSret = true) == Enzyme.Compiler.ActiveState
    @test Enzyme.Compiler.active_reg(Union{ComplexF64, ComplexF32}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Tuple, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Tuple, Base.get_world_counter(); AbstractIsMixed = true) == Enzyme.Compiler.MixedState
    @test Enzyme.Compiler.active_reg(Tuple{A, A} where {A}, Base.get_world_counter(), AbstractIsMixed = true) == Enzyme.Compiler.MixedState

    @test Enzyme.Compiler.active_reg(Tuple, Base.get_world_counter(), AbstractIsMixed = true, justActive = true) == Enzyme.Compiler.MixedState
end

# Reactant number and array wrappers are recognized by module/type name in
# `is_wrapped_number`/`is_mutable_array`; mock the names so classification is
# testable without a Reactant dependency.
module Reactant
    mutable struct TracedRNumber{T} <: Number
        v::T
    end
    mutable struct TracedRInteger{T} <: Integer
        v::T
    end
    mutable struct TracedRFloat{T} <: AbstractFloat
        v::T
    end
    mutable struct TracedRComplex{T} <: Number
        v::T
    end
    mutable struct ConcretePJRTFloat{T, D} <: AbstractFloat
        v::T
    end
    mutable struct ConcreteIFRTInteger{T} <: Integer
        v::T
    end
    mutable struct TracedRArray{T, N} <: AbstractArray{T, N} end
end

module NotReactant
    mutable struct TracedRFloat{T} <: AbstractFloat
        v::T
    end
end

@testset "Wrapped number activity" begin
    @test Enzyme.Compiler.is_wrapped_number(Reactant.TracedRFloat{Float64})
    @test Enzyme.Compiler.is_wrapped_number(Reactant.ConcretePJRTFloat{Float64, 1})
    @test !Enzyme.Compiler.is_wrapped_number(NotReactant.TracedRFloat{Float64})
    @test !Enzyme.Compiler.is_wrapped_number(Float64)

    # wrapped numbers subtyping AbstractFloat/Integer must classify as mutable
    # wrappers of their unwrapped type, not hit the raw float/integer fast paths
    @test Enzyme.Compiler.active_reg(Reactant.TracedRFloat{Float64}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Reactant.TracedRFloat{Float64}, Base.get_world_counter(), justActive = true) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Reactant.TracedRInteger{Int}, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Reactant.TracedRComplex{ComplexF64}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Reactant.TracedRNumber{Float64}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Reactant.ConcretePJRTFloat{Float64, 1}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Reactant.ConcreteIFRTInteger{Int}, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(Tuple{Reactant.TracedRFloat{Float64}, Float64}, Base.get_world_counter()) == Enzyme.Compiler.MixedState

    # same-named types outside the Reactant module use the plain rules
    @test Enzyme.Compiler.active_reg(NotReactant.TracedRFloat{Float64}, Base.get_world_counter()) == Enzyme.Compiler.ActiveState

    @test Enzyme.Compiler.is_mutable_array(Reactant.TracedRArray{Float64, 1})
    @test Enzyme.Compiler.active_reg(Reactant.TracedRArray{Float64, 1}, Base.get_world_counter()) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(Reactant.TracedRArray{Int, 1}, Base.get_world_counter()) == Enzyme.Compiler.AnyState
end

# A pointer type from a package, with a method for `is_mutable_array` (for example, in a
# package extension), as CUDA's `CuPtr` when Enzyme is loaded before CUDA. These methods,
# and the package's `eltype`, are newer than the generator of `active_reg_nothrow`
# (EnzymeAD/Enzyme.jl#3806).
primitive type ExtDevPtr{T} 64 end
Base.eltype(::Type{<:ExtDevPtr{T}}) where {T} = T
Enzyme.Compiler.is_mutable_array(::Type{<:ExtDevPtr}) = true

# The device memory of an array: an immutable holder of a pointer to nothing.
struct ExtDevMem
    ptr::ExtDevPtr{Nothing}
    len::Int
end
mutable struct ExtDevArr
    mem::ExtDevMem
end

@testset "is_mutable_array methods from a newer world" begin
    # The generated functions see the package's `eltype`, not the `Any` fallback.
    @test Enzyme.Compiler.guaranteed_const(ExtDevMem)
    @test Enzyme.Compiler.active_reg_nothrow(ExtDevPtr{Nothing}) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg_nothrow(ExtDevPtr{Float64}) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.active_reg(ExtDevPtr{Nothing}, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(ExtDevMem, Base.get_world_counter()) == Enzyme.Compiler.AnyState

    # So the pointer is left alone when the holder is zeroed in place.
    ptr = reinterpret(ExtDevPtr{Nothing}, UInt64(0x1234))
    arr = ExtDevArr(ExtDevMem(ptr, 4))
    Enzyme.make_zero!(arr)
    @test arr.mem.ptr === ptr
    Enzyme.remake_zero!(arr)
    @test arr.mem.ptr === ptr

    # And `gradient` takes the holder as constant, in the world it is compiled in.
    @test Enzyme.gradient(Reverse, (x, m) -> x * m.len, 2.0, ExtDevMem(ptr, 3)) == (3.0, nothing)
end

# A method for `eltype` defined after the activity of the type was compiled in. The
# generated code has an edge to the `eltype` dispatch it was built from.
primitive type LateEltypePtr 64 end
Enzyme.Compiler.is_mutable_array(::Type{LateEltypePtr}) = true

late_eltype_activity() = Enzyme.Compiler.active_reg_nothrow(LateEltypePtr)
late_eltype_const() = Enzyme.Compiler.guaranteed_const(LateEltypePtr)

@testset "eltype methods invalidate the compiled activity" begin
    # Without an `eltype` method, the elements are `Any`.
    @test late_eltype_activity() == Enzyme.Compiler.DupState
    @test !late_eltype_const()
    @test Enzyme.Compiler.active_reg(LateEltypePtr, Base.get_world_counter()) == Enzyme.Compiler.DupState

    @eval Base.eltype(::Type{LateEltypePtr}) = Nothing
    @test late_eltype_activity() == Enzyme.Compiler.AnyState
    @test late_eltype_const()
    # The cached entry does not cover the newer world, so it is recomputed.
    @test Enzyme.Compiler.active_reg(LateEltypePtr, Base.get_world_counter()) == Enzyme.Compiler.AnyState
end

# The results are cached in `ActivityCache`, each with the worlds it is known to hold in:
# up to the newest world there was when it was made. Worlds in the range are answered from
# the table; a newer world asks again.
struct CachedAcrossWorlds
    x::Float64
end
cache_worlds_filler_1() = nothing

function code_instances(mi::Core.MethodInstance)
    cis = Core.CodeInstance[]
    isdefined(mi, :cache) || return cis
    ci = mi.cache
    while ci !== nothing
        # `owner` exists since Julia 1.11; before, every instance is the native one.
        (!hasfield(Core.CodeInstance, :owner) || ci.owner === nothing) && push!(cis, ci)
        ci = isdefined(ci, :next) ? ci.next : nothing
    end
    return cis
end

# Whether `P`, a parameter of the signature of a specialization, is the type of the type `T`:
# `Type{T}`, or `Core.TypeEgal{T}` since Julia 1.14.
is_type_arg(@nospecialize(P), @nospecialize(T)) = P isa Type && T isa P && P <: Type{T}

# The instances of the thunks that differentiate `f`.
function thunk_instances(f)
    cis = Core.CodeInstance[]
    for m in methods(Enzyme.Compiler.thunk), mi in Base.specializations(m)
        is_type_arg(Base.unwrap_unionall(mi.specTypes).parameters[3], Const{typeof(f)}) || continue
        append!(cis, code_instances(mi))
    end
    return cis
end

# The instances of the generated `active_reg_nothrow(T)`.
function activity_instances(T::Type)
    C = Enzyme.Compiler
    for mi in Base.specializations(only(methods(C.active_reg_nothrow)))
        # A test that ran earlier on the same worker may leave a non-concrete instance.
        mi.specTypes isa DataType || continue
        is_type_arg(mi.specTypes.parameters[2], T) && return code_instances(mi)
    end
    return Core.CodeInstance[]
end

@testset "activity results are cached by world range" begin
    C = Enzyme.Compiler
    w1 = Base.get_world_counter()
    r1 = C.activity_result(CachedAcrossWorlds, w1, 0x00)
    @test r1.state == C.ActiveState
    @test r1.min_world <= w1 <= r1.max_world
    @test C.ActivityCache[(CachedAcrossWorlds, 0x00)] === r1
    @test C.activity_result(CachedAcrossWorlds, w1, 0x00) === r1

    # A newer world is not covered: it asks again, and its result replaces the entry.
    @eval cache_worlds_filler_2() = nothing
    w2 = Base.get_world_counter()
    @test w2 > r1.max_world
    r2 = C.activity_result(CachedAcrossWorlds, w2, 0x00)
    @test r2.state == C.ActiveState
    @test r2.min_world <= w1 && r2.max_world == w2
    @test C.ActivityCache[(CachedAcrossWorlds, 0x00)] === r2
    @test C.activity_result(CachedAcrossWorlds, w1, 0x00) === r2

    # A hook method for the type bounds the result from below; the older worlds keep
    # their answer, and do not take the newer one's place in the table.
    @eval Enzyme.EnzymeRules.inactive_type(::Type{CachedAcrossWorlds}) = true
    w3 = Base.get_world_counter()
    r3 = C.activity_result(CachedAcrossWorlds, w3, 0x00)
    @test r3.state == C.AnyState
    @test r3.min_world == w3
    r4 = C.activity_result(CachedAcrossWorlds, w2, 0x00)
    @test r4.state == C.ActiveState
    @test r4.max_world == w2
    @test C.ActivityCache[(CachedAcrossWorlds, 0x00)] === r3

    # `clear_caches!` empties the table.
    C.clear_caches!()
    @test isempty(C.ActivityCache)
    @test C.active_reg(CachedAcrossWorlds, w3) == C.AnyState
    @test C.active_reg(CachedAcrossWorlds, w2) == C.ActiveState
end

# A hook method for an unrelated type does not touch code built from a result: the edges
# are to the hook calls for the types the analysis visited, not to the hooks as a whole.
struct UnrelatedToTheCache
    x::Float64
end
struct NotInAnyActivityResult end
unrelated_activity() = Enzyme.Compiler.active_reg_nothrow(UnrelatedToTheCache)

@testset "activity edges are precise" begin
    C = Enzyme.Compiler
    @test unrelated_activity() == C.ActiveState
    ci = only(activity_instances(UnrelatedToTheCache))
    @eval Enzyme.EnzymeRules.inactive_type(::Type{NotInAnyActivityResult}) = true
    @test ci.max_world == typemax(UInt)
    @eval Enzyme.Compiler.is_mutable_array(::Type{NotInAnyActivityResult}) = true
    @test ci.max_world == typemax(UInt)
    @test unrelated_activity() == C.ActiveState
    @test only(activity_instances(UnrelatedToTheCache)) === ci
end

# A hook method may forward to the hook of another type. The answer then also depends on
# the call it forwards to, which the edge covers through the inferred code of the call.
struct ForwardingInner end
struct ForwardingWrapper{A}
    x::Float64
end
Enzyme.Compiler.is_mutable_array(::Type{<:ForwardingWrapper{A}}) where {A} = Enzyme.Compiler.is_mutable_array(A)
Base.eltype(::Type{<:ForwardingWrapper}) = Nothing
forwarding_activity() = Enzyme.Compiler.active_reg_nothrow(ForwardingWrapper{ForwardingInner})
forwarding_f(x, w) = x * w.x
forwarding_gradient() = Enzyme.gradient(Reverse, forwarding_f, 2.0, ForwardingWrapper{ForwardingInner}(3.0))

primitive type ForwardingEltypeInner 64 end
primitive type ForwardingEltypePtr{A} 64 end
Enzyme.Compiler.is_mutable_array(::Type{<:ForwardingEltypePtr}) = true
Base.eltype(::Type{<:ForwardingEltypePtr{A}}) where {A} = eltype(A)
forwarding_eltype_activity() = Enzyme.Compiler.active_reg_nothrow(ForwardingEltypePtr{ForwardingEltypeInner})

@testset "hook methods that forward to another type" begin
    C = Enzyme.Compiler
    T = ForwardingWrapper{ForwardingInner}
    @test forwarding_activity() == C.ActiveState
    @test C.active_reg(T, Base.get_world_counter()) == C.ActiveState
    @test forwarding_gradient() == (3.0, T(2.0))
    cis = activity_instances(T)

    @eval Enzyme.Compiler.is_mutable_array(::Type{ForwardingInner}) = true
    @test all(ci -> ci.max_world < Base.get_world_counter(), cis)
    @test forwarding_activity() == C.AnyState
    @test C.active_reg(T, Base.get_world_counter()) == C.AnyState
    @test forwarding_gradient() == (3.0, nothing)

    # The same for `eltype`: the elements are `Any` until the inner type gets a method.
    P = ForwardingEltypePtr{ForwardingEltypeInner}
    @test forwarding_eltype_activity() == C.DupState
    @test C.active_reg(P, Base.get_world_counter()) == C.DupState
    @eval Base.eltype(::Type{ForwardingEltypeInner}) = Nothing
    @test forwarding_eltype_activity() == C.AnyState
    @test C.active_reg(P, Base.get_world_counter()) == C.AnyState
end

# A hook method inference cannot fold to a constant: nothing tracks what its answer
# depends on, so code built from it depends on every method of the hook.
struct OpaqueHook
    x::Float64
end
struct UnrelatedToOpaqueHook end
const opaque_hook_answer = Ref{Any}(false)
Enzyme.EnzymeRules.inactive_type(::Type{OpaqueHook}) = opaque_hook_answer[]::Bool
opaque_hook_activity() = Enzyme.Compiler.active_reg_nothrow(OpaqueHook)

@testset "hook methods inference cannot fold" begin
    C = Enzyme.Compiler
    @test opaque_hook_activity() == C.ActiveState
    ci = only(activity_instances(OpaqueHook))
    @eval Enzyme.EnzymeRules.inactive_type(::Type{UnrelatedToOpaqueHook}) = true
    @test ci.max_world < Base.get_world_counter()
    @test opaque_hook_activity() == C.ActiveState
end

# Replacing or deleting that method is no new method of the hook, so the edge on the set
# of methods does not see it: the code also depends on the method the call matched. Nothing
# else is defined between the two calls, so only that edge can carry the change.
struct OpaqueHookReplaced
    x::Float64
end
struct OpaqueHookDeleted
    x::Float64
end
const opaque_hook_replaced_answer = Ref{Any}(false)
const opaque_hook_deleted_answer = Ref{Any}(true)
Enzyme.EnzymeRules.inactive_type(::Type{OpaqueHookReplaced}) = opaque_hook_replaced_answer[]::Bool
Enzyme.EnzymeRules.inactive_type(::Type{OpaqueHookDeleted}) = opaque_hook_deleted_answer[]::Bool
opaque_hook_replaced_activity() = Enzyme.Compiler.active_reg_nothrow(OpaqueHookReplaced)
opaque_hook_deleted_activity() = Enzyme.Compiler.active_reg_nothrow(OpaqueHookDeleted)
opaque_hook_f(x, s) = x * s.x
opaque_hook_replaced_gradient() = Enzyme.gradient(Reverse, opaque_hook_f, 2.0, OpaqueHookReplaced(3.0))[2]
opaque_hook_deleted_gradient() = Enzyme.gradient(Reverse, opaque_hook_f, 2.0, OpaqueHookDeleted(3.0))[2]
opaque_hook_deleted_methods() = methods(Enzyme.EnzymeRules.inactive_type, Tuple{Type{OpaqueHookDeleted}})

@testset "replacing or deleting a hook method inference cannot fold" begin
    C = Enzyme.Compiler
    @test opaque_hook_replaced_activity() == C.ActiveState
    @test opaque_hook_replaced_gradient() == OpaqueHookReplaced(2.0)
    @eval Enzyme.EnzymeRules.inactive_type(::Type{OpaqueHookReplaced}) = !(opaque_hook_replaced_answer[]::Bool)
    @test Base.invokelatest(opaque_hook_replaced_activity) == C.AnyState
    @test Base.invokelatest(opaque_hook_replaced_gradient) === nothing

    @test opaque_hook_deleted_activity() == C.AnyState
    @test opaque_hook_deleted_gradient() === nothing
    Base.delete_method(only(opaque_hook_deleted_methods()))
    @test Base.invokelatest(opaque_hook_deleted_activity) == C.ActiveState
    @test Base.invokelatest(opaque_hook_deleted_gradient) == OpaqueHookDeleted(2.0)
end

mutable struct InactiveScopedBox
    val::Int
end
Enzyme.EnzymeRules.inactive_type(::Type{InactiveScopedBox}) = true

@static if isdefined(Base, :ScopedValues)
    @testset "ScopedValues activity" begin
        w = Base.get_world_counter()
        @test Enzyme.Compiler.active_reg(Base.ScopedValues.ScopedValue{Int}, w) == Enzyme.Compiler.AnyState
        @test Enzyme.Compiler.active_reg(Base.ScopedValues.ScopedValue{Union{Nothing, Int}}, w) == Enzyme.Compiler.AnyState
        @test Enzyme.Compiler.active_reg(Base.ScopedValues.ScopedValue{Union{Nothing, InactiveScopedBox}}, w) == Enzyme.Compiler.AnyState
        @test Enzyme.Compiler.active_reg(Base.ScopedValues.ScopedValue{<:Integer}, w) == Enzyme.Compiler.AnyState
        @test Enzyme.Compiler.active_reg(Base.ScopedValues.ScopedValue{Float64}, w) == Enzyme.Compiler.DupState
        @test Enzyme.Compiler.active_reg(Base.ScopedValues.ScopedValue{Float64}, w; justActive = true) == Enzyme.Compiler.AnyState
        @test Enzyme.Compiler.active_reg(Base.ScopedValues.ScopedValue{Any}, w) == Enzyme.Compiler.DupState
        @test Enzyme.Compiler.active_reg(Base.ScopedValues.ScopedValue, w) == Enzyme.Compiler.DupState

        @static if isdefined(Base.ScopedValues, :LazyScopedValue)
            @test Enzyme.Compiler.active_reg(Base.ScopedValues.LazyScopedValue{Int}, w) == Enzyme.Compiler.AnyState
            @test Enzyme.Compiler.active_reg(Base.ScopedValues.LazyScopedValue{Union{Nothing, Int}}, w) == Enzyme.Compiler.AnyState
            @test Enzyme.Compiler.active_reg(Base.ScopedValues.LazyScopedValue{Union{Nothing, InactiveScopedBox}}, w) == Enzyme.Compiler.AnyState
            @test Enzyme.Compiler.active_reg(Base.ScopedValues.LazyScopedValue{<:Integer}, w) == Enzyme.Compiler.AnyState
            @test Enzyme.Compiler.active_reg(Base.ScopedValues.LazyScopedValue{Float64}, w) == Enzyme.Compiler.DupState
            @test Enzyme.Compiler.active_reg(Base.ScopedValues.LazyScopedValue{Float64}, w; justActive = true) == Enzyme.Compiler.AnyState
            @test Enzyme.Compiler.active_reg(Base.ScopedValues.LazyScopedValue{Float64}, w; AbstractIsMixed = true) == Enzyme.Compiler.DupState
            @test Enzyme.Compiler.active_reg(Base.ScopedValues.LazyScopedValue{Union{Nothing, Float64}}, w) == Enzyme.Compiler.DupState
            @test Enzyme.Compiler.active_reg(Base.ScopedValues.LazyScopedValue{Any}, w) == Enzyme.Compiler.DupState
            @test Enzyme.Compiler.active_reg(Base.ScopedValues.LazyScopedValue, w) == Enzyme.Compiler.DupState
            @test Enzyme.Compiler.active_reg(Union{Base.ScopedValues.LazyScopedValue{Int}, Base.ScopedValues.LazyScopedValue{UInt}}, w) == Enzyme.Compiler.AnyState
            @test Enzyme.Compiler.active_reg(Union{Base.ScopedValues.LazyScopedValue{Int}, Base.ScopedValues.LazyScopedValue{Float64}}, w) == Enzyme.Compiler.DupState
            @test Enzyme.Compiler.guaranteed_const_nongen(Base.ScopedValues.LazyScopedValue{Int}, w)
            @test Enzyme.Compiler.guaranteed_const_nongen(Base.ScopedValues.LazyScopedValue{Union{Nothing, InactiveScopedBox}}, w)
            @test !Enzyme.Compiler.guaranteed_const_nongen(Base.ScopedValues.LazyScopedValue{Float64}, w)
        end
    end
end

@testset "Generated-only functions with @assume_effects" begin
    # The methods must use their generator, not the empty fallback body (JuliaLang/julia#65531).
    for (f, tt) in (
            (Enzyme.Compiler.active_reg_nothrow, Tuple{Type{Float64}}),
            (Enzyme.Compiler.Interpreter.rule_backedge_holder, Tuple{typeof(sin)}),
            (Enzyme.Compiler.primal_return_type, Tuple{typeof(Reverse), Type{typeof(sin)}, Type{Tuple{Float64}}}),
        )
        @test Base.hasgenerator(first(methods(f)))
        @test Base.return_types(f, tt) != [Union{}]
    end
    @test Enzyme.Compiler.active_reg_nothrow(Float64) == Enzyme.Compiler.ActiveState
    @test Enzyme.Compiler.guaranteed_const(Int)
end

# An edge only catches the methods defined after the result is cached. A result first asked
# for in an older world, when a hook method for the type already exists in a newer one, is
# valid up to that method only.
struct OldWorldFirst
    x::Float64
end
struct OldWorldFirstGradient
    x::Float64
end
old_world_first_nothrow() = Enzyme.Compiler.active_reg_nothrow(OldWorldFirst)
old_world_first_const() = Enzyme.Compiler.guaranteed_const(OldWorldFirst)
old_world_first_f(x, s) = x * s.x
old_world_first_gradient() = Enzyme.gradient(Reverse, old_world_first_f, 2.0, OldWorldFirstGradient(3.0))

# The same for a thunk, through `eltype` of what it differentiates.
mutable struct OldWorldFirstBox
    x::Float64
end
Enzyme.Compiler.is_mutable_array(::Type{OldWorldFirstBox}) = true
Base.eltype(::Type{OldWorldFirstBox}) = Float64
old_world_first_box_f(b::OldWorldFirstBox) = b.x * b.x
function old_world_first_autodiff()
    b = OldWorldFirstBox(3.0)
    db = OldWorldFirstBox(0.0)
    Enzyme.autodiff(Reverse, old_world_first_box_f, Active, Duplicated(b, db))
    return db.x
end

@testset "activity first asked for in an older world" begin
    C = Enzyme.Compiler
    w1 = Base.get_world_counter()
    @eval Enzyme.EnzymeRules.inactive_type(::Type{OldWorldFirst}) = true
    @eval Enzyme.EnzymeRules.inactive_type(::Type{OldWorldFirstGradient}) = true
    @eval Base.eltype(::Type{OldWorldFirstBox}) = Nothing
    w2 = Base.get_world_counter()

    r1 = C.activity_result(OldWorldFirst, w1, 0x00)
    @test r1.state == C.ActiveState
    @test r1.max_world < w2
    @test C.active_reg(OldWorldFirst, w2) == C.AnyState
    @test C.active_reg(OldWorldFirst, w1) == C.ActiveState

    @test Base.invoke_in_world(w1, old_world_first_nothrow) == C.ActiveState
    @test Base.invoke_in_world(w1, old_world_first_const) == false
    @test old_world_first_nothrow() == C.AnyState
    @test old_world_first_const()

    @test Base.invoke_in_world(w1, old_world_first_gradient) == (3.0, OldWorldFirstGradient(2.0))
    @test old_world_first_gradient() == (3.0, nothing)

    # The thunk compiled in the older world is not the one of the newer world.
    @test Base.invoke_in_world(w1, old_world_first_autodiff) == 6.0
    cis = thunk_instances(old_world_first_box_f)
    @test !isempty(cis)
    @test all(ci -> ci.max_world < w2, cis)
    @test old_world_first_autodiff() == 0.0
end

# A compiled thunk is only as current as the activity results its compilation used,
# including those that depend on `eltype` of a mutable array type.
mutable struct ThunkEltypeBox
    x::Float64
end
Enzyme.Compiler.is_mutable_array(::Type{ThunkEltypeBox}) = true
Base.eltype(::Type{ThunkEltypeBox}) = Float64
thunk_eltype_f(b::ThunkEltypeBox) = b.x * b.x
function thunk_eltype_grad()
    b = ThunkEltypeBox(3.0)
    db = ThunkEltypeBox(0.0)
    Enzyme.autodiff(Reverse, thunk_eltype_f, Active, Duplicated(b, db))
    return db.x
end

@testset "thunks depend on the activity results of their compilation" begin
    C = Enzyme.Compiler
    @test thunk_eltype_grad() == 6.0
    cis = thunk_instances(thunk_eltype_f)
    @test !isempty(cis)
    @test all(ci -> ci.max_world == typemax(UInt), cis)
    # The thunks built from the result are invalidated along with it.
    @eval Base.eltype(::Type{ThunkEltypeBox}) = Nothing
    @test all(ci -> ci.max_world < Base.get_world_counter(), cis)
    @test C.active_reg(ThunkEltypeBox, Base.get_world_counter()) == C.AnyState
end

# `autodiff_deferred` makes its job when the call is first compiled; the job compiles in
# the world of the compilation it is linked into, which takes the dependencies of the
# activity results it used.
mutable struct DeferredEltypeBox
    x::Float64
end
Enzyme.Compiler.is_mutable_array(::Type{DeferredEltypeBox}) = true
Base.eltype(::Type{DeferredEltypeBox}) = Float64
deferred_eltype_f(b::DeferredEltypeBox) = b.x * b.x
function deferred_eltype_inner(b, db)
    Enzyme.autodiff_deferred(Reverse, Const(deferred_eltype_f), Active, Duplicated(b, db))
    return db.x
end
deferred_eltype_outer(x) = deferred_eltype_inner(DeferredEltypeBox(x), DeferredEltypeBox(0.0))
deferred_eltype_grad() = Enzyme.autodiff(Forward, deferred_eltype_outer, Duplicated(3.0, 1.0))[1]

@testset "deferred compilations depend on the activity results they use" begin
    @test deferred_eltype_grad() == 2.0
    # The box is constant now, so its shadow is left alone.
    @eval Base.eltype(::Type{DeferredEltypeBox}) = Nothing
    @test deferred_eltype_grad() == 0.0
end
