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
    # The generated function sees the package's `eltype`, not the `Any` fallback.
    @test Enzyme.Compiler.active_reg_nothrow(ExtDevPtr{Nothing}) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg_nothrow(ExtDevPtr{Float64}) == Enzyme.Compiler.DupState
    @test Enzyme.Compiler.guaranteed_const(ExtDevMem)
    @test Enzyme.Compiler.active_reg(ExtDevPtr{Nothing}, Base.get_world_counter()) == Enzyme.Compiler.AnyState
    @test Enzyme.Compiler.active_reg(ExtDevMem, Base.get_world_counter()) == Enzyme.Compiler.AnyState

    # So the pointer is left alone when the holder is zeroed in place.
    ptr = reinterpret(ExtDevPtr{Nothing}, UInt64(0x1234))
    arr = ExtDevArr(ExtDevMem(ptr, 4))
    Enzyme.make_zero!(arr)
    @test arr.mem.ptr === ptr
    Enzyme.remake_zero!(arr)
    @test arr.mem.ptr === ptr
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
