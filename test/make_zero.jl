module MakeZeroTests

using Enzyme
using StaticArrays
using Test

# Universal getters/setters for built-in and custom containers/wrappers
getx(w::Base.RefValue) = w[]
getx(w::Core.Box) = w.contents
getx(w) = first(w)
gety(w) = last(w)

setx!(w::Base.RefValue, x) = (w[] = x)
setx!(w::Core.Box, x) = (w.contents = x)
setx!(w, x) = (w[begin] = x)
sety!(w, y) = (w[end] = y)

# non-isbits MArray doesn't support setindex!, so requires a little hack
function setx!(w::MArray{S, T}, x) where {S, T}
    if isbitstype(T)
        w[begin] = x
    else
        w.data = (x, Base.tail(w.data)...)
    end
    return x
end

function sety!(w::MArray{S, T}, y) where {S, T}
    if isbitstype(T)
        w[end] = y
    else
        w.data = (Base.front(w.data)..., y)
    end
    return y
end

struct Empty end

mutable struct MutableEmpty end

Base.:(==)(::MutableEmpty, ::MutableEmpty) = true

struct Wrapper{T}
    x::T
end

Base.:(==)(a::Wrapper, b::Wrapper) = (a === b) || (a.x == b.x)
getx(a::Wrapper) = a.x

mutable struct MutableWrapper{T}
    x::T
end

Base.:(==)(a::MutableWrapper, b::MutableWrapper) = (a === b) || (a.x == b.x)

getx(a::MutableWrapper) = a.x
setx!(a::MutableWrapper, x) = (a.x = x)

struct DualWrapper{Tx, Ty}
    x::Tx
    y::Ty
end

DualWrapper{T}(x::T, y) where {T} = DualWrapper{T, typeof(y)}(x, y)

function Base.:(==)(a::DualWrapper, b::DualWrapper)
    return (a === b) || ((a.x == b.x) && (a.y == b.y))
end

getx(a::DualWrapper) = a.x
gety(a::DualWrapper) = a.y

mutable struct MutableDualWrapper{Tx, Ty}
    x::Tx
    y::Ty
end

MutableDualWrapper{T}(x::T, y) where {T} = MutableDualWrapper{T, typeof(y)}(x, y)

function Base.:(==)(a::MutableDualWrapper, b::MutableDualWrapper)
    return (a === b) || ((a.x == b.x) && (a.y == b.y))
end

getx(a::MutableDualWrapper) = a.x
gety(a::MutableDualWrapper) = a.y

setx!(a::MutableDualWrapper, x) = (a.x = x)
sety!(a::MutableDualWrapper, y) = (a.y = y)

struct Incomplete{T}
    s::String
    x::Float64
    w::T
    z  # not initialized
    Incomplete(s, x, w) = new{typeof(w)}(s, x, w)
end

function Base.:(==)(a::Incomplete, b::Incomplete)
    (a === b) && return true
    ((a.s == b.s) && (a.x == b.x) && (a.w == b.w)) || return false
    if isdefined(a, :z) && isdefined(b, :z)
        (a.z == b.z) || return false
    elseif isdefined(a, :z) || isdefined(b, :z)
        return false
    end
    return true
end

mutable struct MutableIncomplete{T}
    s::String
    const x::Float64
    y::Float64
    z  # not initialized
    w::T
    function MutableIncomplete(s, x, y, w)
        ret = new{typeof(w)}(s, x, y)
        ret.w = w
        return ret
    end
end

function Base.:(==)(a::MutableIncomplete, b::MutableIncomplete)
    (a === b) && return true
    if (a.s != b.s) || (a.x != b.x) || (a.y != b.y) || (a.w != b.w)
        return false
    end
    if isdefined(a, :z) && isdefined(b, :z)
        (a.z == b.z) || return false
    elseif isdefined(a, :z) || isdefined(b, :z)
        return false
    end
    return true
end

mutable struct CustomVector{T} <: AbstractVector{T}
    data::Vector{T}
end

Base.:(==)(a::CustomVector, b::CustomVector) = (a === b) || (a.data == b.data)

function Enzyme.EnzymeCore.make_zero(
        ::Type{CV}, seen::IdDict, prev::CV, ::Val{copy_if_inactive}
    ) where {CV <: CustomVector{<:AbstractFloat}, copy_if_inactive}
    @info "make_zero(::CustomVector)"
    if haskey(seen, prev)
        return seen[prev]
    end
    new = CustomVector(zero(prev.data))::CV
    seen[prev] = new
    return new
end

function Enzyme.EnzymeCore.make_zero!(prev::CustomVector{<:AbstractFloat}, seen)::Nothing
    @info "make_zero!(::CustomVector)"
    if !isnothing(seen)
        if prev in seen
            return nothing
        end
        push!(seen, prev)
    end
    fill!(prev.data, false)
    return nothing
end

function Enzyme.EnzymeCore.make_zero!(prev::CustomVector{<:AbstractFloat})
    return Enzyme.EnzymeCore.make_zero!(prev, nothing)
end

function Enzyme.EnzymeCore.remake_zero!(prev::CustomVector{<:AbstractFloat}, seen)::Nothing
    @info "make_zero!(::CustomVector)"
    if !isnothing(seen)
        if prev in seen
            return nothing
        end
        push!(seen, prev)
    end
    fill!(prev.data, false)
    return nothing
end

function Enzyme.EnzymeCore.remake_zero!(prev::CustomVector{<:AbstractFloat})
    return Enzyme.EnzymeCore.remake_zero!(prev, nothing)
end

struct WithIO{F}  # issue 2091
    v::Vector{Float64}
    callback::F
    function WithIO(v, io)
        callback() = println(io, "hello")
        return new{typeof(callback)}(v, callback)
    end
end

macro test_noerr(expr)
    return quote
        @test_nowarn try
            # catch errors to get failed test instead of "exception outside of a @test"
            $(esc(expr))
        catch e
            showerror(stderr, e)
        end
    end
end

const scalartypes = [Float32, ComplexF32, Float64, ComplexF64]

const inactivetup = ("a", Empty(), MutableEmpty())
const inactivearr = [inactivetup]

const wrappers = [
    (name = "Tuple{X}", f = tuple, N = 1, mutable = false, typed = true),
    (name = "@NamedTuple{x::X}", f = (NamedTuple{(:x,)} ∘ tuple), N = 1, mutable = false, typed = true),
    (name = "struct{X}", f = Wrapper, N = 1, mutable = false, typed = true),

    (name = "@NamedTuple{x}", f = (@NamedTuple{x} ∘ tuple), N = 1, mutable = false, typed = false),
    (name = "struct{Any}", f = Wrapper{Any}, N = 1, mutable = false, typed = false),

    (name = "Array{X}", f = (x -> [x]), N = 1, mutable = true, typed = true),
    (name = "Base.RefValue{X}", f = Ref, N = 1, mutable = true, typed = true),
    (name = "mutable struct{X}", f = MutableWrapper, N = 1, mutable = true, typed = true),

    (name = "Array{Any}", f = (x -> Any[x]), N = 1, mutable = true, typed = false),
    (name = "Base.RefValue{Any}", f = Ref{Any}, N = 1, mutable = true, typed = false),
    (name = "Core.Box", f = Core.Box, N = 1, mutable = true, typed = false),
    (name = "mutable struct{Any}", f = MutableWrapper{Any}, N = 1, mutable = true, typed = false),

    (name = "Tuple{X,Y}", f = tuple, N = 2, mutable = false, typed = true),
    (name = "@NamedTuple{x::X,y::Y}", f = (NamedTuple{(:x, :y)} ∘ tuple), N = 2, mutable = false, typed = true),
    (name = "struct{X,Y}", f = DualWrapper, N = 2, mutable = false, typed = true),

    (name = "@NamedTuple{x,y::Y}", f = ((x, y) -> @NamedTuple{x, y::typeof(y)}((x, y))), N = 2, mutable = false, typed = :partial),
    (name = "struct{Any,Y}", f = DualWrapper{Any}, N = 2, mutable = false, typed = :partial),

    (name = "@NamedTuple{x,y}", f = @NamedTuple{x, y} ∘ tuple, N = 2, mutable = false, typed = false),
    (name = "struct{Any}", f = DualWrapper{Any, Any}, N = 2, mutable = false, typed = false),

    (name = "mutable struct{X,Y}", f = MutableDualWrapper, N = 2, mutable = true, typed = true),

    (name = "Array{promote_type(X,Y)}", f = ((x, y) -> [x, y]), N = 2, mutable = true, typed = :promoted),
    (name = "mutable struct{Any,Y}", f = MutableDualWrapper{Any}, N = 2, mutable = true, typed = :partial),

    (name = "Array{Any}", f = ((x, y) -> Any[x, y]), N = 2, mutable = true, typed = false),
    (name = "mutable struct{Any,Any}", f = MutableDualWrapper{Any, Any}, N = 2, mutable = true, typed = false),

    # StaticArrays extension
    (name = "SVector{1,X}", f = SVector{1} ∘ tuple, N = 1, mutable = false, typed = true),
    (name = "SVector{1,Any}", f = SVector{1, Any} ∘ tuple, N = 1, mutable = false, typed = false),
    (name = "MVector{1,X}", f = MVector{1} ∘ tuple, N = 1, mutable = true, typed = true),
    (name = "MVector{1,Any}", f = MVector{1, Any} ∘ tuple, N = 1, mutable = true, typed = false),
    (name = "SVector{2,promote_type(X,Y)}", f = SVector{2} ∘ tuple, N = 2, mutable = false, typed = :promoted),
    (name = "SVector{2,Any}", f = SVector{2, Any} ∘ tuple, N = 2, mutable = false, typed = false),
    (name = "MVector{2,promote_type(X,Y)}", f = MVector{2} ∘ tuple, N = 2, mutable = true, typed = :promoted),
    (name = "MVector{2,Any}", f = MVector{2, Any} ∘ tuple, N = 2, mutable = true, typed = false),
]

@static if VERSION < v"1.11-"
else
    _memory(x::Vector) = Memory{eltype(x)}(x)
    push!(
        wrappers,
        (name = "Memory{X}", f = (x -> _memory([x])), N = 1, mutable = true, typed = true),
        (name = "Memory{Any}", f = (x -> _memory(Any[x])), N = 1, mutable = true, typed = false),
        (name = "Memory{promote_type(X,Y)}", f = ((x, y) -> _memory([x, y])), N = 2, mutable = true, typed = :promoted),
        (name = "Memory{Any}", f = ((x, y) -> _memory(Any[x, y])), N = 2, mutable = true, typed = false),
    )
end

function test_make_zero()
    @testset "scalars" begin
        @testset "$T" for T in scalartypes
            x = oneunit(T)
            x_makez = make_zero(x)
            @test typeof(x_makez) === T  # correct type
            @test x_makez == zero(T)     # correct value
            @test x == oneunit(T)        # no mutation of original (relevant for BigFloat)
        end
    end
    @testset "nested types" begin
        @testset "$T in $(wrapper.name)" for
            T in scalartypes, wrapper in filter(w -> (w.N == 1), wrappers)
            x = oneunit(T)
            w = wrapper.f(x)
            w_makez = make_zero(w)
            @test typeof(w_makez) === typeof(w)  # correct type
            @test typeof(getx(w_makez)) === T    # correct type
            @test getx(w_makez) == zero(T)       # correct value
            @test getx(w) === x                  # no mutation of original
            @test x == oneunit(T)                # no mutation of original (relevant for BigFloat)
            @testset "doubly included in $(dualwrapper.name)" for
                dualwrapper in filter(w -> (w.N == 2), wrappers)
                w_inner = wrapper.f(x)
                d_outer = dualwrapper.f(w_inner, w_inner)
                d_outer_makez = make_zero(d_outer)
                @test typeof(d_outer_makez) === typeof(d_outer)        # correct type
                @test typeof(getx(d_outer_makez)) === typeof(w_inner)  # correct type
                @test typeof(getx(getx(d_outer_makez))) === T          # correct type
                @test getx(d_outer_makez) === gety(d_outer_makez)      # correct topology
                @test getx(getx(d_outer_makez)) == zero(T)             # correct value
                @test getx(d_outer) === gety(d_outer)                  # no mutation of original
                @test getx(d_outer) === w_inner                        # no mutation of original
                @test getx(w_inner) === x                              # no mutation of original
                @test x == oneunit(T)                                  # no mutation of original (relevant for BigFloat)
                d_inner = dualwrapper.f(x, x)
                w_outer = wrapper.f(d_inner)
                w_outer_makez = make_zero(w_outer)
                @test typeof(w_outer_makez) === typeof(w_outer)               # correct type
                @test typeof(getx(w_outer_makez)) === typeof(d_inner)         # correct type
                @test typeof(getx(getx(w_outer_makez))) === T                 # correct type
                @test getx(getx(w_outer_makez)) == gety(getx(w_outer_makez))  # correct topology
                @test getx(getx(w_outer_makez)) == zero(T)                    # correct value
                @test getx(w_outer) === d_inner                               # no mutation of original
                @test getx(d_inner) === gety(d_inner)                         # no mutation of original
                @test getx(d_inner) === x                                     # no mutation of original
                @test x == oneunit(T)                                         # no mutation of original (relevant for BigFloat)
                if wrapper.mutable && !dualwrapper.mutable
                    # some code paths can only be hit with three layers of wrapping:
                    # mutable(immutable(mutable(scalar)))
                    @testset "all wrapped in $(outerwrapper.name)" for
                        outerwrapper in filter(w -> ((w.N == 1) && w.mutable), wrappers)
                        w_inner = wrapper.f(x)
                        d_middle = dualwrapper.f(w_inner, w_inner)
                        w_outer = outerwrapper.f(d_middle)
                        w_outer_makez = make_zero(w_outer)
                        @test typeof(w_outer_makez) === typeof(w_outer)                 # correct type
                        @test typeof(getx(w_outer_makez)) === typeof(d_middle)          # correct type
                        @test typeof(getx(getx(w_outer_makez))) === typeof(w_inner)     # correct type
                        @test typeof(getx(getx(getx(w_outer_makez)))) === T             # correct type
                        @test getx(getx(w_outer_makez)) === gety(getx(w_outer_makez))   # correct topology
                        @test getx(getx(getx(w_outer_makez))) == zero(T)                # correct value
                        @test getx(w_outer) === d_middle                                # no mutation of original
                        @test getx(d_middle) === gety(d_middle)                         # no mutation of original
                        @test getx(d_middle) === w_inner                                # no mutation of original
                        @test getx(w_inner) === x                                       # no mutation of original
                        @test x == oneunit(T)                                           # no mutation of original (relevant for BigFloat)
                    end
                end
            end
        end
    end
    @testset "inactive" begin
        @testset "in $(wrapper.name)" for wrapper in wrappers
            if wrapper.N == 1
                w = wrapper.f(inactivearr)
                w_makez = make_zero(w)
                if wrapper.typed == true
                    @test w_makez === w               # preserved wrapper identity if guaranteed const
                end
                @test typeof(w_makez) === typeof(w)   # correct type
                @test getx(w_makez) === inactivearr   # preserved identity
                @test inactivearr[1] === inactivetup  # preserved value
                @test getx(w) === inactivearr         # no mutation of original
            else  # wrapper.N == 2
                @testset "multiple references" begin
                    w = wrapper.f(inactivearr, inactivearr)
                    w_makez = make_zero(w)
                    if wrapper.typed == true
                        @test w_makez === w                # preserved wrapper identity if guaranteed const
                    end
                    @test typeof(w_makez) === typeof(w)    # correct type
                    @test getx(w_makez) === gety(w_makez)  # preserved topology
                    @test getx(w_makez) === inactivearr    # preserved identity
                    @test inactivearr[1] === inactivetup   # preserved value
                    @test getx(w) === gety(w)              # no mutation of original
                    @test getx(w) === inactivearr          # no mutation of original
                end
                @testset "alongside active" begin
                    a = [1.0]
                    w = wrapper.f(a, inactivearr)
                    w_makez = make_zero(w)
                    @test typeof(w_makez) === typeof(w)        # correct type
                    @test typeof(getx(w_makez)) === typeof(a)  # correct type
                    @test getx(w_makez) == [0.0]               # correct value
                    @test gety(w_makez) === inactivearr        # preserved inactive identity
                    @test inactivearr[1] === inactivetup       # preserved inactive value
                    @test getx(w) === a                        # no mutation of original
                    @test a[1] === 1.0                         # no mutation of original
                    @test gety(w) === inactivearr              # no mutation of original
                    if wrapper.typed == :partial
                        # above: untyped active   / typed inactive
                        # below: untyped inactive / typed active
                        w = wrapper.f(inactivearr, a)
                        w_makez = make_zero(w)
                        @test typeof(w_makez) === typeof(w)        # correct type
                        @test getx(w_makez) === inactivearr        # preserved inactive identity
                        @test inactivearr[1] === inactivetup       # preserved inactive value
                        @test typeof(gety(w_makez)) === typeof(a)  # correct type
                        @test gety(w_makez) == [0.0]               # correct value
                        @test getx(w) === inactivearr              # no mutation of original
                        @test gety(w) === a                        # no mutation of original
                        @test a[1] === 1.0                         # no mutation of original
                    end
                end
            end
        end
        @testset "copy_if_inactive $value" for (value, args) in [
                ("unspecified", ()),
                ("= false", (Val(false),)),
                ("= true", (Val(true),)),
            ]
            a = [1.0]
            w = Any[a, inactivearr, inactivearr]
            w_makez = make_zero(w, args...)
            @test typeof(w_makez) === typeof(w)                  # correct type
            @test typeof(w_makez[1]) === typeof(a)               # correct type
            @test w_makez[1] == [0.0]                            # correct value
            @test w_makez[2] === w_makez[3]                      # correct topology (topology should propagate even when copy_if_inactive = Val(true))
            @test w[1] === a                                     # no mutation of original
            @test a[1] === 1.0                                   # no mutation of original
            @test w[2] === w[3]                                  # no mutation of original
            @test w[2] === inactivearr                           # no mutation of original
            @test inactivearr[1] === inactivetup                 # no mutation of original
            if args == (Val(true),)
                @test typeof(w_makez[2]) === typeof(inactivearr)  # correct type
                @test w_makez[2] == inactivearr                   # correct value
                @test w_makez[2][1] !== inactivetup               # correct identity
            else
                @test w_makez[2] === inactivearr                  # correct value/type/identity
            end
        end
    end
    @testset "heterogeneous containers" begin
        scalars, scalarsz = oneunit.(scalartypes), zero.(scalartypes)
        wraps, wrapsz = Wrapper.(scalars), Wrapper.(scalarsz)
        mwraps, mwrapsz = MutableWrapper.(scalars), MutableWrapper.(scalarsz)
        items = (inactivetup..., scalars..., wraps..., mwraps...)
        itemsz = (inactivetup..., scalarsz..., wrapsz..., mwrapsz...)
        labels = Symbol.("i" .* string.(1:length(items)))
        @testset "$name" for (name, c, cz) in [
                ("Tuple", Tuple(items), Tuple(itemsz)),
                ("NamedTuple", NamedTuple(labels .=> items), NamedTuple(labels .=> itemsz)),
                ("Array", collect(items), collect(itemsz)),
            ]
            c_makez = make_zero(c)
            @test typeof(c_makez) === typeof(c)                                     # correct type
            @test all(typeof(czj) === typeof(cj) for (czj, cj) in zip(c_makez, c))  # correct type
            @test c_makez == cz                                                     # correct value
            @test all(czj === inj for (czj, inj) in zip(c_makez, inactivetup))      # preserved inactive identities
            @test all(cj === itj for (cj, itj) in zip(c, items))                    # no mutation of original
            @test all(m.x == oneunit(m.x) for m in mwraps)                          # no mutation of original
        end
    end
    @testset "circular references" begin
        @testset "$(wrapper.name)" for wrapper in (
                filter(w -> (w.mutable && (w.typed in (:partial, false))), wrappers)
            )
            a = [1.0]
            if wrapper.N == 1
                w = wrapper.f(nothing)
                setx!(w, (w, a))
            else
                w = wrapper.f(nothing, a)
                setx!(w, w)
            end
            w_makez = @test_noerr make_zero(w)
            if wrapper.N == 1
                xz, yz = getx(w_makez)
                x, y = getx(w)
            else
                xz, yz = getx(w_makez), gety(w_makez)
                x, y = getx(w), gety(w)
            end
            @test typeof(w_makez) === typeof(w)  # correct type
            @test typeof(xz) === typeof(w)       # correct type
            @test typeof(yz) === typeof(a)       # correct type
            @test xz === w_makez                 # correct self-reference
            @test yz == [0.0]                    # correct value
            @test x === w                        # no mutation of original
            @test y === a                        # no mutation of original
            @test a[1] === 1.0                   # no mutation of original
        end
    end
    @testset "bring your own IdDict" begin
        a = [1.0]
        seen = IdDict()
        a_makez = make_zero(typeof(a), seen, a)
        @test typeof(a_makez) === typeof(a)  # correct type
        @test a_makez == [0.0]               # correct value
        @test a[1] === 1.0                   # no mutation of original
        @test haskey(seen, a)                # original added to IdDict
        @test seen[a] === a_makez            # original points to zeroed value
    end
    @testset "custom leaf type" begin
        a = [1.0]
        v = CustomVector(a)
        # include optional arg Val(false) to avoid calling the custom method directly;
        # it should still be invoked
        v_makez = @test_logs (:info, "make_zero(::CustomVector)") make_zero(v, Val(false))
        @test typeof(v_makez) === typeof(v)       # correct type
        @test typeof(v_makez.data) === typeof(a)  # correct type
        @test v_makez == CustomVector([0.0])      # correct value
        @test v.data === a                        # no mutation of original
        @test a[1] === 1.0                        # no mutation of original
    end
    @testset "undefined fields/unassigned elements" begin
        @testset "array w inactive/active/mutable/unassigned" begin
            a = [1.0]
            values = ("a", 1.0, a)
            arr = Vector{Any}(undef, 4)
            arr[1:3] .= values
            arr_makez = make_zero(arr)
            @views begin
                @test typeof(arr_makez) === typeof(arr)                  # correct type
                @test all(typeof.(arr_makez[1:3]) .=== typeof.(values))  # correct type
                @test arr_makez[1:3] == ["a", 0.0, [0.0]]                # correct value
                @test !isassigned(arr_makez, 4)                          # propagated undefined
                @test all(arr[1:3] .=== values)                          # no mutation of original
                @test !isassigned(arr, 4)                                # no mutation of original
                @test a[1] === 1.0                                       # no mutation of original
            end
        end
        @testset "struct w inactive/active/mutable/undefined" begin
            a = [1.0]
            incomplete = Incomplete("a", 1.0, a)
            incomplete_makez = make_zero(incomplete)
            @test typeof(incomplete_makez) === typeof(incomplete)  # correct type
            @test typeof(incomplete_makez.w) === typeof(a)         # correct type
            @test incomplete_makez == Incomplete("a", 0.0, [0.0])  # correct value, propagated undefined
            @test a[1] === 1.0                                     # no mutation of original
        end
        @testset "mutable struct w inactive/const active/active/mutable/undefined" begin
            a = [1.0]
            incomplete = MutableIncomplete("a", #=const=# 1.0, 1.0, a)
            incomplete_makez = make_zero(incomplete)
            @test typeof(incomplete_makez) === typeof(incomplete)              # correct type
            @test typeof(incomplete_makez.w) === typeof(a)                     # correct type
            @test incomplete_makez == MutableIncomplete("a", 0.0, 0.0, [0.0])  # correct value, propagated undefined
            @test incomplete == MutableIncomplete("a", 1.0, 1.0, a)            # no mutation of original
            @test incomplete.w === a                                           # no mutation of original
            @test a[1] === 1.0                                                 # no mutation of original
        end
    end
    @testset "containing IO" begin  # issue #2091
        f = WithIO([1.0, 2.0], stdout)
        df = @test_noerr make_zero(f)
        @test df.v == [0.0, 0.0]
        @test df.callback === f.callback
    end
    @testset "Dict and inactive mutable aliasing" begin
        d = Dict{Any, Any}()
        sizehint!(d, 16)
        d_makez = make_zero(d)
        @test d.slots !== d_makez.slots
        d[1] = 2.0
        @test isempty(d_makez)

        k = [1.0] # mutable key to verify original key is preserved
        d2 = Dict{Any, Any}(k => [3.0, 4.0])
        d2_makez = make_zero(d2)
        @test d2.slots !== d2_makez.slots
        @test d2_makez[k] == [0.0, 0.0]
        @test d2_makez[k] !== d2[k]
        @test first(keys(d2_makez)) === k
    end
    return nothing
end

function test_make_zero!(make_zero! = Enzyme.make_zero!)
    @testset "nested types" begin
        @testset "$T in $(wrapper.name)" for
            T in scalartypes, wrapper in filter(w -> (w.N == 1), wrappers)
            x = oneunit(T)
            if wrapper.mutable
                w = wrapper.f(x)
                make_zero!(w)
                @test typeof(getx(w)) === T  # preserved type
                @test getx(w) == zero(T)     # correct value
                @test x == oneunit(T)        # no mutation of scalar (relevant for BigFloat)
            end
            @testset "doubly included in $(dualwrapper.name)" for dualwrapper in (
                    filter(w -> ((w.N == 2) && (w.mutable || wrapper.mutable)), wrappers)
                )
                w_inner = wrapper.f(x)
                d_outer = dualwrapper.f(w_inner, w_inner)
                make_zero!(d_outer)
                @test typeof(getx(d_outer)) === typeof(w_inner)  # preserved type
                @test typeof(getx(getx(d_outer))) === T          # preserved type
                @test getx(getx(d_outer)) == zero(T)             # correct value
                @test getx(d_outer) === gety(d_outer)            # preserved topology
                @test x == oneunit(T)                            # no mutation of scalar (relevant for BigFloat)
                if wrapper.mutable
                    @test getx(d_outer) === w_inner              # preserved identity
                end
                d_inner = dualwrapper.f(x, x)
                w_outer = wrapper.f(d_inner)
                make_zero!(w_outer)
                @test typeof(getx(w_outer)) === typeof(d_inner)    # preserved type
                @test typeof(getx(getx(w_outer))) === T            # preserved type
                @test getx(getx(w_outer)) == zero(T)               # correct value
                @test getx(getx(w_outer)) === gety(getx(w_outer))  # preserved topology
                @test x == oneunit(T)                              # no mutation of scalar (relevant for BigFloat)
                if dualwrapper.mutable
                    @test getx(w_outer) === d_inner                # preserved identity
                end
                if wrapper.mutable && !dualwrapper.mutable
                    # some code paths can only be hit with three layers of wrapping:
                    # mutable(immutable(mutable(scalar)))
                    @assert !dualwrapper.mutable  # sanity check
                    @testset "all wrapped in $(outerwrapper.name)" for
                        outerwrapper in filter(w -> ((w.N == 1) && w.mutable), wrappers)
                        w_inner = wrapper.f(x)
                        d_middle = dualwrapper.f(w_inner, w_inner)
                        w_outer = outerwrapper.f(d_middle)
                        make_zero!(w_outer)
                        @test typeof(getx(w_outer)) === typeof(d_middle)       # preserved type
                        @test typeof(getx(getx(w_outer))) === typeof(w_inner)  # preserved type
                        @test typeof(getx(getx(getx(w_outer)))) === T          # preserved type
                        @test getx(getx(getx(w_outer))) == zero(T)             # correct value
                        @test getx(getx(w_outer)) === gety(getx(w_outer))      # preserved topology
                        @test getx(getx(w_outer)) === w_inner                  # preserved identity
                        @test x == oneunit(T)                                  # no mutation of scalar (relevant for BigFloat)
                    end
                end
            end
        end
    end
    @testset "inactive" begin
        @testset "in $(wrapper.name)" for
            wrapper in filter(w -> (w.mutable || (w.typed == true)), wrappers)
            if wrapper.N == 1
                w = wrapper.f(inactivearr)
                make_zero!(w)
                @test getx(w) === inactivearr         # preserved identity
                @test inactivearr[1] === inactivetup  # preserved value
            else  # wrapper.N == 2
                @testset "multiple references" begin
                    w = wrapper.f(inactivearr, inactivearr)
                    make_zero!(w)
                    @test getx(w) === gety(w)             # preserved topology
                    @test getx(w) === inactivearr         # preserved identity
                    @test inactivearr[1] === inactivetup  # preserved value
                end
                @testset "alongside active" begin
                    a = [1.0]
                    w = wrapper.f(a, inactivearr)
                    make_zero!(w)
                    @test getx(w) === a                   # preserved identity
                    @test a[1] === 0.0                    # correct value
                    @test gety(w) === inactivearr         # preserved inactive identity
                    @test inactivearr[1] === inactivetup  # preserved inactive value
                end
            end
        end
    end
    @testset "heterogeneous containers" begin
        mwraps = MutableWrapper.(oneunit.(scalartypes))
        mwrapsz = MutableWrapper.(zero.(scalartypes))
        items = (inactivetup..., mwraps...)
        itemsz = (inactivetup..., mwrapsz...)
        labels = Symbol.("i" .* string.(1:length(items)))
        @testset "$name" for (name, c, cz) in [
                ("Tuple", Tuple(items), Tuple(itemsz)),
                ("NamedTuple", NamedTuple(labels .=> items), NamedTuple(labels .=> itemsz)),
                ("Array", collect(items), collect(itemsz)),
            ]
            make_zero!(c)
            @test all(cj === itj for (cj, itj) in zip(c, items))  # preserved identities
            @test c == cz                                         # correct value
        end
    end
    @testset "circular references" begin
        @testset "$(wrapper.name)" for wrapper in (
                filter(w -> (w.mutable && (w.typed in (:partial, false))), wrappers)
            )
            a = [1.0]
            if wrapper.N == 1
                w = wrapper.f(nothing)
                setx!(w, (w, a))
            else
                w = wrapper.f(nothing, a)
                setx!(w, w)
            end
            @test_noerr make_zero!(w)
            if wrapper.N == 1
                x, y = getx(w)
            else
                x, y = getx(w), gety(w)
            end
            @test x === w       # preserved self-referential identity
            @test y === a       # preserved identity
            @test a[1] === 0.0  # correct value
        end
    end
    @testset "bring your own IdSet" begin
        a = [1.0]
        seen = Base.IdSet()
        make_zero!(a, seen)
        @test a[1] === 0.0  # correct value
        @test (a in seen)   # object added to IdSet
    end
    @testset "custom leaf type" begin
        a = [1.0]
        v = CustomVector(a)
        # bringing own IdSet to avoid calling the custom method directly;
        # it should still be invoked
        @test_logs (:info, "make_zero!(::CustomVector)") make_zero!(v, Base.IdSet())
        @test v.data === a           # preserved identity
        @test a[1] === 0.0           # correct value
    end
    @testset "undefined fields/unassigned elements" begin
        @testset "array w inactive/active/mutable/unassigned" begin
            a = [1.0]
            values = ("a", 1.0, a)
            arr = Vector{Any}(undef, 4)
            arr[1:3] .= values
            make_zero!(arr)
            @views begin
                @test all(typeof.(arr[1:3]) .=== typeof.(values))  # preserved types
                @test arr[1:3] == ["a", 0.0, [0.0]]                # correct value
                @test arr[3] === a                                 # preserved identity
                @test !isassigned(arr, 4)                          # preserved unassigned
            end
        end
        @testset "struct w inactive/active/mutable/undefined" begin
            a = [1.0]
            incompletearr = [Incomplete("a", 1.0, a)]
            make_zero!(incompletearr)
            @test incompletearr == [Incomplete("a", 0.0, [0.0])]  # correct value, preserved undefined
            @test incompletearr[1].w === a                        # preserved identity
        end
        @testset "mutable struct w inactive/const active/active/mutable/undefined" begin
            a = [1.0]
            incomplete = MutableIncomplete("a", #=const=# 1.0, 1.0, a)
            make_zero!(incomplete)
            @test incomplete == MutableIncomplete("a", 0.0, 0.0, [0.0])  # correct value, preserved undefined
            @test incomplete.w === a                                     # preserved identity
        end
        @testset "Array{Tuple{struct w undefined}} (issue #1935)" begin
            # old implementation triggered #1935
            # new implementation would work regardless due to limited use of justActive
            a = [1.0]
            incomplete = Incomplete("a", 1.0, a)
            incompletetuparr = [(incomplete,)]
            make_zero!(incompletetuparr)
            @test typeof(incompletetuparr[1]) === typeof((incomplete,))  # preserved type
            @test incompletetuparr == [(Incomplete("a", 0.0, [0.0]),)]   # correct value
            @test incompletetuparr[1][1].w === a                         # preserved identity
        end
    end
    if make_zero! == Enzyme.make_zero!
        @testset "active/mixed type error" begin
            @test_throws ArgumentError make_zero!((1.0,))
            @test_throws ArgumentError make_zero!((1.0, [1.0]))
            @test_throws ArgumentError make_zero!((Incomplete("a", 1.0, 1.0im),))  # issue #1935
        end
    end
    @testset "containing IO" begin  # issue #2091
        f = WithIO([1.0, 2.0], stdout)
        fwrapped = [f]
        @test_noerr make_zero!(fwrapped)
        @test fwrapped[1] === f
        @test fwrapped[1].v == [0.0, 0.0]
    end
    return nothing
end

function test_remake_zero!()
    test_make_zero!(Enzyme.remake_zero!)

    return @testset "Immutable" begin
        x = (0.0, [4.5])
        Enzyme.remake_zero!(x)
        @test x[1] == 0.0
        @test x[2][1] == 0.0

        x = (2.0, [4.5])
        Enzyme.remake_zero!(x)
        @test x[1] == 2.0
        @test x[2][1] == 0.0
    end
end
@testset "make_zero" test_make_zero()
@testset "make_zero!" test_make_zero!()
@testset "remake_zero!" test_remake_zero!()

# Forward-mode differentiability of `jl_field_isdefined_checked`, the bookkeeping
# builtin make_zero emits for the `isdefined(prev, i)` field walk when recursing
# through undef-able / abstract fields. It showed up as `EnzymeNoDerivativeError`
# when nesting forward-over-reverse — see EnzymeAD/Enzyme.jl#3135.
mutable struct MaybeUndefField
    a::Float64
    b::Any
end
function isdefined_field_walk(x)
    m = MaybeUndefField(x, x)
    s = 0.0
    for i in 1:nfields(m)
        if isdefined(m, i)  # runtime index -> jl_field_isdefined_checked
            s += x
        end
    end
    return s
end

@static if VERSION >= v"1.11-"
    struct MemoryRefWrapper{T}
        ref::MemoryRef{T}
        len::Int
    end

    @testset "make_zero of MemoryRef" begin
        v = [1.0, 2.0, 3.0, 4.0]
        for ref in (v.ref, Base.memoryref(v.ref.mem, 3))
            z = make_zero(ref)
            @test z.mem !== ref.mem
            @test all(iszero, z.mem)
            @test Base.memoryrefoffset(z) == Base.memoryrefoffset(ref)
            # the shadow points into the shadow memory, not into the primal data
            @test pointer(z) == pointer(z.mem, Base.memoryrefoffset(ref))
            @test pointer(z) != pointer(ref)
            z[] = 5.0
            @test v == [1.0, 2.0, 3.0, 4.0]
        end

        # inside a struct, with the Memory shared with another field
        w = (MemoryRefWrapper(v.ref, 4), v.ref.mem)
        z = make_zero(w)
        @test z[1].ref.mem === z[2]
        @test pointer(z[1].ref) == pointer(z[2])

        # empty memory (empty `Memory` instances are shared singletons)
        e = Float64[]
        z = make_zero(e.ref)
        @test length(z.mem) == 0
        @test pointer(z) == pointer(z.mem)

        # MemoryRef of a non-isbits element type stores an offset, not a pointer
        a = Any[1.0, [2.0]]
        za = make_zero(Base.memoryref(a.ref.mem, 2))
        @test za.mem !== a.ref.mem
        @test za[] == [0.0]
        @test a[2] == [2.0]
    end
end

# Issue #4244: make_zero of a Core.SimpleVector splatted through reverse mode
svec_hasmethod_pick(f, x) = hasmethod(f, Tuple{Int, Integer}) ? x : 2x
svec_hasmethod_closure(x) = svec_hasmethod_pick(Base.inferencebarrier((i, y) -> x), x)

@testset "make_zero of Core.SimpleVector" begin
    @test make_zero(Core.svec()) === Core.svec()

    z = make_zero(Core.svec(1.0, 2.0))
    @test z isa Core.SimpleVector
    @test length(z) == 2
    @test z == Core.svec(0.0, 0.0)

    a = [1.0, 2.0]
    sv = Core.svec(a, a, 3.0, Int)
    dsv = make_zero(sv)
    @test dsv isa Core.SimpleVector
    @test length(dsv) == 4
    @test dsv[1] == [0.0, 0.0]
    @test dsv[1] === dsv[2]
    @test dsv[1] !== a
    @test dsv[3] === 0.0
    @test dsv[4] === Int
    @test a == [1.0, 2.0]

    ia = [1, 2]
    sv_ia = Core.svec(ia)
    @test make_zero(sv_ia, Val(false))[1] === ia
    dsv_copy = make_zero(sv_ia, Val(true))
    @test dsv_copy[1] !== ia
    @test dsv_copy[1] == ia

    @test Enzyme.autodiff(set_runtime_activity(Reverse), svec_hasmethod_closure, Active, Active(3.0)) == ((1.0,),)
end

@testset "forward inactivity of make_zero shadow-init builtins" begin
    # both fields defined -> s = 2x, derivative 2
    @test Enzyme.autodiff(Forward, isdefined_field_walk, Duplicated(2.0, 1.0)) == (2.0,)
end

mutable struct AllocTestStruct
    x::Float64
    v::Vector{Float64}
    s::String
end

mutable struct MaybeVecStruct
    v::Union{Nothing, Vector{Float64}}
end

mutable struct SelfCyclicNode
    x::Float64
    next::Union{Nothing, SelfCyclicNode}
end

mutable struct MutCycleA
    x::Float64
    b::Any
end

mutable struct MutCycleB
    y::Vector{Float64}
    a::Union{Nothing, MutCycleA}
end

mutable struct ArrCyclicNode
    x::Float64
    children::Vector{ArrCyclicNode}
end

mutable struct InactiveRuleCyclic
    id::Int
    next::Any
end
Enzyme.EnzymeRules.inactive_type(::Type{InactiveRuleCyclic}) = true

struct InactiveMutFields
    a::Vector{Int}
    b::Vector{Int}
    v::Vector{Float64}
end

mutable struct AbstractInactiveField
    n::Integer
    v::Vector{Float64}
end

mutable struct LateInactiveStruct
    x::Float64
end

mutable struct LateInactiveField
    x::Float64
end

mutable struct HolderOfLateInactive
    f::LateInactiveField
    v::Vector{Float64}
end

mutable struct LateActiveCounter
    data::Vector{Float64}
    calls::Int
end
Enzyme.EnzymeRules.inactive_type(::Type{LateActiveCounter}) = true
function Enzyme.EnzymeCore.make_zero!(
        prev::LateActiveCounter,
        seen::Base.IdSet{Any} = Base.IdSet(),
    )::Nothing
    if prev in seen
        return nothing
    end
    push!(seen, prev)
    prev.calls += 1
    fill!(prev.data, 0.0)
    return nothing
end

struct BitsMakeZeroStruct
    x::Float64
    n::Int
    z::ComplexF64
end

mutable struct LateInactiveMakeZero
    x::Float64
end

mutable struct LateInactiveMakeZeroField
    x::Float64
end

struct ImmutHolderLateMakeZero
    f::LateInactiveMakeZeroField
    x::Float64
end

mutable struct MutHolderLateMakeZero
    f::LateInactiveMakeZeroField
    v::Vector{Float64}
end

struct LateInactiveImmutStruct
    x::Float64
end

struct LateInactiveImmutField
    x::Float64
end

struct ImmutWithLateField
    f::LateInactiveImmutField
    y::Float64
end

mutable struct CustomIdSetVector
    data::Vector{Float64}
    calls::Int
end

function Enzyme.EnzymeCore.make_zero!(
        prev::CustomIdSetVector,
        seen::Base.IdSet{Any} = Base.IdSet(),
    )::Nothing
    if prev in seen
        return nothing
    end
    push!(seen, prev)
    prev.calls += 1
    fill!(prev.data, 0.0)
    return nothing
end

struct CustomIdSetRemakeStruct
    scalar::Float64
    data::Vector{Float64}
    calls::Base.RefValue{Int}
end

function Enzyme.EnzymeCore.remake_zero!(
        prev::CustomIdSetRemakeStruct,
        seen::Base.IdSet{Any} = Base.IdSet(),
    )::Nothing
    if prev in seen
        return nothing
    end
    push!(seen, prev)
    prev.calls[] += 1
    fill!(prev.data, 0.0)
    return nothing
end

mutable struct ImmutCycleNode
    x::Float64
    next::Union{Nothing, Wrapper{ImmutCycleNode}}
end

mutable struct LateInactiveCycleNode
    x::Float64
    next::Union{Nothing, LateInactiveCycleNode}
end

mutable struct LateCustomOverrideVec
    data::Vector{Float64}
    calls::Int
end

struct LateCustomRemakeStruct
    scalar::Float64
    data::Vector{Float64}
    calls::Base.RefValue{Int}
end

_allocs_of(f, x) = (f(x); @allocated f(x))
_allocs_of2(f, x, s) = (f(x, s); @allocated f(x, s))
_allocs_of_kw(f, x, dedup) = (f(x; deduplicate = dedup); @allocated f(x; deduplicate = dedup))

@testset "generated make_zero!/remake_zero! zero allocations and edge cases" begin
    @testset "alias-free acyclic 1-arg zero allocations" begin
        m = AllocTestStruct(3.0, [1.0, 2.0], "abc")
        @test _allocs_of(Enzyme.make_zero!, m) == 0
        m.x = 5.0
        m.v .= 6.0
        Enzyme.make_zero!(m)
        @test m.x == 0.0
        @test m.v == [0.0, 0.0]
        @test m.s == "abc"

        @test _allocs_of(Enzyme.remake_zero!, m) == 0
        m.x = 7.0
        m.v .= 8.0
        Enzyme.remake_zero!(m)
        @test m.x == 0.0
        @test m.v == [0.0, 0.0]

        distinct_tup = ([1.0, 2.0], [3.0 4.0; 5.0 6.0], Float32[7.0])
        @test _allocs_of(Enzyme.make_zero!, distinct_tup) == 0
        @test _allocs_of(Enzyme.remake_zero!, distinct_tup) == 0
        distinct_tup[1] .= 1.0
        distinct_tup[2] .= 2.0
        distinct_tup[3] .= 3.0f0
        Enzyme.make_zero!(distinct_tup)
        @test distinct_tup[1] == [0.0, 0.0]
        @test distinct_tup[2] == [0.0 0.0; 0.0 0.0]
        @test distinct_tup[3] == Float32[0.0]

        nt = (w = [1.0 2.0; 3.0 4.0], b = (c = [3.0], d = 42))
        @test _allocs_of(Enzyme.make_zero!, nt) == 0
        @test _allocs_of(Enzyme.remake_zero!, nt) == 0
        nt.w .= 1.5
        nt.b.c .= 2.5
        Enzyme.make_zero!(nt)
        @test nt.w == [0.0 0.0; 0.0 0.0]
        @test nt.b.c == [0.0]
        @test nt.b.d == 42

        mv_vec = MaybeVecStruct([1.0, 2.0])
        mv_none = MaybeVecStruct(nothing)
        @test _allocs_of(Enzyme.make_zero!, mv_vec) == 0
        @test _allocs_of(Enzyme.make_zero!, mv_none) == 0
        mv_vec.v .= 4.0
        Enzyme.make_zero!(mv_vec)
        @test mv_vec.v == [0.0, 0.0]

        d = Dict(1 => 2.0, 3 => 4.0)
        @test _allocs_of(Enzyme.make_zero!, d) == 0
        d[1] = 7.0
        d[3] = 8.0
        Enzyme.make_zero!(d)
        @test d[1] == 0.0 && d[3] == 0.0

        sv = view([1.0, 2.0, 3.0], 1:2)
        @test _allocs_of(Enzyme.make_zero!, sv) == 0

        rv = Ref([1.0, 2.0])
        @test _allocs_of(Enzyme.make_zero!, rv) == 0
        rv[][1] = 5.0
        Enzyme.make_zero!(rv)
        @test rv[] == [0.0, 0.0]

        vt = [(1.0, 2.0), (3.0, 4.0)]
        @test _allocs_of(Enzyme.make_zero!, vt) == 0
        vt[1] = (5.0, 6.0)
        Enzyme.make_zero!(vt)
        @test vt == [(0.0, 0.0), (0.0, 0.0)]

        r_tup = (2.0, [4.5])
        @test _allocs_of(Enzyme.remake_zero!, r_tup) == 0
        r_tup[2][1] = 9.0
        Enzyme.remake_zero!(r_tup)
        @test r_tup[1] == 2.0
        @test r_tup[2] == [0.0]

        r_nt = (a = 2.0, b = [4.5])
        @test _allocs_of(Enzyme.remake_zero!, r_nt) == 0
        r_nt.b[1] = 9.0
        Enzyme.remake_zero!(r_nt)
        @test r_nt.a == 2.0
        @test r_nt.b == [0.0]

        r_bits = (1.0, 2.0)
        @test _allocs_of(Enzyme.remake_zero!, r_bits) == 0

        # Duplicate inactive mutable fields (`Vector{Int}`) are ignored by `_can_alias_mutable`
        imf = InactiveMutFields([1, 2], [3, 4], [5.0, 6.0])
        @test _allocs_of(Enzyme.make_zero!, imf) == 0
        imf.v .= 7.0
        Enzyme.make_zero!(imf)
        @test imf.v == [0.0, 0.0] && imf.a == [1, 2] && imf.b == [3, 4]

        # Abstract inactive field (`Integer`) is skipped at generation time
        aif = AbstractInactiveField(10, [1.0, 2.0])
        @test _allocs_of(Enzyme.make_zero!, aif) == 0
        aif.v .= 3.0
        Enzyme.make_zero!(aif)
        @test aif.n == 10 && aif.v == [0.0, 0.0]
    end

    @testset "aliasing mutable values deduplicated (not zeroed twice)" begin
        c = CustomIdSetVector([1.0, 2.0], 0)
        Enzyme.make_zero!((c, c))
        @test c.calls == 1 && c.data == [0.0, 0.0]

        c.data .= 3.0
        Enzyme.make_zero!([c, c])
        @test c.calls == 2 && c.data == [0.0, 0.0]

        c.data .= 4.0
        Enzyme.make_zero!((MutableWrapper(c), c))
        @test c.calls == 3 && c.data == [0.0, 0.0]

        c.data .= 5.0
        Enzyme.make_zero!((Wrapper(c), Wrapper(c)))
        @test c.calls == 4 && c.data == [0.0, 0.0]

        c.data .= 6.0
        Enzyme.make_zero!(Dict(1 => c, 2 => c))
        @test c.calls == 5 && c.data == [0.0, 0.0]

        c.data .= 7.0
        Enzyme.make_zero!((a = c, b = (d = c, e = 1)))
        @test c.calls == 6 && c.data == [0.0, 0.0]

        v = [1.0, 2.0]
        Enzyme.make_zero!((view(v, 1:1), v))
        @test v == [0.0, 0.0]
        w = Base.get_world_counter()
        @test Enzyme.Compiler._can_alias_mutable(
            Tuple{typeof(view(v, 1:1)), Vector{Float64}}, w, Base.IdSet{Any}()
        )
        @test Enzyme.Compiler._can_alias_mutable(
            Tuple{AllocTestStruct, Vector{Float64}}, w, Base.IdSet{Any}()
        )
        @test !Enzyme.Compiler._can_alias_mutable(
            Tuple{AllocTestStruct, Matrix{Float64}}, w, Base.IdSet{Any}()
        )
        @test !Enzyme.Compiler._can_alias_mutable(
            Tuple{Tuple{String, String}, Tuple{String, String}}, w, Base.IdSet{Any}()
        )
        @test Enzyme.Compiler._can_alias_mutable(Vector{Vector{Float64}}, w, Base.IdSet{Any}())
        @test !Enzyme.Compiler._can_alias_mutable(
            Vector{Tuple{String, Float64}}, w, Base.IdSet{Any}()
        )
        @test !Enzyme.Compiler._can_alias_mutable(InactiveMutFields, w, Base.IdSet{Any}())
    end

    @testset "large tuples" begin
        t80 = ntuple(_ -> [1.0], 80)
        Enzyme.make_zero!(t80)
        @test all(v -> v == [0.0], t80)

        for v in t80
            v[1] = 2.0
        end
        @test _allocs_of2(Enzyme.make_zero!, t80, nothing) == 0
        @test all(v -> v == [0.0], t80)
    end

    @testset "typed cyclic structs" begin
        n1 = SelfCyclicNode(1.0, nothing)
        n2 = SelfCyclicNode(2.0, n1)
        n1.next = n2
        @test_noerr Enzyme.make_zero!(n1)
        @test n1.x == 0.0 && n2.x == 0.0
        @test n1.next === n2 && n2.next === n1

        a = MutCycleA(3.0, nothing)
        b = MutCycleB([4.0, 5.0], a)
        a.b = b
        @test_noerr Enzyme.make_zero!(a)
        @test a.x == 0.0 && b.y == [0.0, 0.0]
        @test a.b === b && b.a === a

        ac = ArrCyclicNode(6.0, ArrCyclicNode[])
        push!(ac.children, ac)
        @test_noerr Enzyme.make_zero!(ac)
        @test ac.x == 0.0 && ac.children[1] === ac

        ic = InactiveRuleCyclic(1, nothing)
        ic.next = ic
        @test _allocs_of(Enzyme.make_zero!, ic) == 0
        @test ic.id == 1 && ic.next === ic
    end

    @testset "custom IdSet-typed make_zero! override" begin
        c = CustomIdSetVector([1.0, 2.0], 0)
        Enzyme.make_zero!(c)
        @test c.calls == 1 && c.data == [0.0, 0.0]

        c.data .= 3.0
        Enzyme.make_zero!((c,))
        @test c.calls == 2 && c.data == [0.0, 0.0]

        c.data .= 4.0
        Enzyme.make_zero!(MutableWrapper(c))
        @test c.calls == 3 && c.data == [0.0, 0.0]

        c.data .= 5.0
        Enzyme.make_zero!(Any[c, c])
        @test c.calls == 4 && c.data == [0.0, 0.0]
    end

    @testset "explicit seen = nothing" begin
        m = AllocTestStruct(3.0, [1.0, 2.0], "abc")
        @test _allocs_of2(Enzyme.make_zero!, m, nothing) == 0
        @test _allocs_of2(Enzyme.remake_zero!, m, nothing) == 0

        t = ([1.0], [2.0])
        @test _allocs_of2(Enzyme.make_zero!, t, nothing) == 0
        @test _allocs_of2(Enzyme.remake_zero!, (1.0, [2.0]), nothing) == 0

        r = Ref([1.0])
        @test _allocs_of2(Enzyme.make_zero!, r, nothing) == 0

        # Nested structs propagate `seen = nothing` without re-allocating an IdSet
        nested_immut = Wrapper((Wrapper([1.0, 2.0]), Wrapper([3.0, 4.0])))
        @test _allocs_of2(Enzyme.make_zero!, nested_immut, nothing) == 0
        @test _allocs_of2(Enzyme.remake_zero!, nested_immut, nothing) == 0

        nested_mixed = Wrapper((1.5, Wrapper([1.0]), Wrapper([2.0])))
        @test _allocs_of2(Enzyme.remake_zero!, nested_mixed, nothing) == 0

        nested_mut = MutableWrapper(([1.0], [2.0]))
        @test _allocs_of2(Enzyme.make_zero!, nested_mut, nothing) == 0
        @test _allocs_of2(Enzyme.remake_zero!, nested_mut, nothing) == 0

        # ... while a value that can contain a reference cycle still gets one
        n1 = SelfCyclicNode(1.0, nothing)
        n2 = SelfCyclicNode(2.0, n1)
        n1.next = n2
        @test_noerr Enzyme.make_zero!(n1, nothing)
        @test n1.x == 0.0 && n2.x == 0.0 && n1.next === n2 && n2.next === n1
        n1.x = 3.0
        n2.x = 4.0
        @test_noerr Enzyme.remake_zero!(n1, nothing)
        @test n1.x == 0.0 && n2.x == 0.0

        any_cyc = Any[[1.0, 2.0]]
        push!(any_cyc, any_cyc)
        @test_noerr Enzyme.make_zero!(any_cyc, nothing)
        @test any_cyc[1] == [0.0, 0.0] && any_cyc[2] === any_cyc
    end

    @testset "deduplicate = Val(false) (cycle-only tracking)" begin
        w = Base.get_world_counter()
        v_tmp = [1.0, 2.0]

        # Acyclic types with repeated concrete mutable fields:
        # `_can_alias_mutable` is true, `_can_cycle_mutable` is false.
        for T in (
                Tuple{Vector{Float64}, Vector{Float64}},
                Wrapper{Tuple{Wrapper{Vector{Float64}}, Wrapper{Vector{Float64}}}},
                Vector{Vector{Float64}},
                Dict{Int, Vector{Float64}},
                Tuple{typeof(view(v_tmp, 1:1)), Vector{Float64}},
                Tuple{AllocTestStruct, Vector{Float64}},
                NTuple{80, Vector{Float64}},
                Tuple{MVector{2, Float64}, MVector{2, Float64}},
            )
            @test Enzyme.Compiler._can_alias_mutable(T, w, Base.IdSet{Any}())
            @test !Enzyme.Compiler._can_cycle_mutable(T, w, Base.IdSet{Any}())
        end
        @static if VERSION >= v"1.11-"
            @test Enzyme.Compiler._can_alias_mutable(Memory{Vector{Float64}}, w, Base.IdSet{Any}())
            @test !Enzyme.Compiler._can_cycle_mutable(Memory{Vector{Float64}}, w, Base.IdSet{Any}())
            @test Enzyme.Compiler._can_cycle_mutable(Memory{Any}, w, Base.IdSet{Any}())
        end

        # Cyclic, non-concrete, and SimpleVector types still require cycle tracking.
        for T in (
                SelfCyclicNode,
                MutCycleA,
                MutCycleB,
                ArrCyclicNode,
                ImmutCycleNode,
                Wrapper{ImmutCycleNode},
                Vector{Any},
                Dict{Int, Any},
                Base.RefValue{Any},
                Core.Box,
                Core.SimpleVector,
            )
            @test Enzyme.Compiler._can_cycle_mutable(T, w, Base.IdSet{Any}())
        end
        @test !Enzyme.Compiler._can_cycle_mutable(InactiveRuleCyclic, w, Base.IdSet{Any}())

        # Only `Val{true}` / `Val{false}` are accepted (not bare `Bool`)
        t_pair = ([1.0, 2.0], [3.0, 4.0])
        @test_throws TypeError Enzyme.make_zero!(t_pair; deduplicate = false)
        @test_throws TypeError Enzyme.remake_zero!(t_pair; deduplicate = false)
        @test_throws TypeError Enzyme.make_zero!([1.0]; deduplicate = false)

        # Zero allocations for statically acyclic containers under `deduplicate = Val(false)`
        for f in (Enzyme.make_zero!, Enzyme.remake_zero!)
            @test _allocs_of_kw(f, t_pair, Val(false)) == 0
        end
        t_pair[1] .= 5.0
        t_pair[2] .= 6.0
        Enzyme.make_zero!(t_pair; deduplicate = Val(false))
        @test t_pair[1] == [0.0, 0.0] && t_pair[2] == [0.0, 0.0]

        deep = Wrapper((Wrapper([1.0, 2.0]), Wrapper([3.0, 4.0])))
        for f in (Enzyme.make_zero!, Enzyme.remake_zero!)
            @test _allocs_of_kw(f, deep, Val(false)) == 0
        end
        # Even with `deduplicate = Val(true)`, immutable wrappers are not heap-boxed into `seen`
        @test _allocs_of(Enzyme.remake_zero!, deep) == _allocs_of(Enzyme.remake_zero!, t_pair)

        mixed = Wrapper((1.5, Wrapper([2.0]), Wrapper([3.0])))
        @test_throws ArgumentError Enzyme.make_zero!(mixed; deduplicate = Val(false))
        @test _allocs_of_kw(Enzyme.remake_zero!, mixed, Val(false)) == 0
        mixed.x[2].x .= 4.0
        mixed.x[3].x .= 5.0
        Enzyme.remake_zero!(mixed; deduplicate = Val(false))
        @test mixed.x[1] == 1.5 && mixed.x[2].x == [0.0] && mixed.x[3].x == [0.0]

        mw_nested = MutableWrapper(Wrapper((2.5, [1.0], [2.0])))
        for f in (Enzyme.make_zero!, Enzyme.remake_zero!)
            @test _allocs_of_kw(f, mw_nested, Val(false)) == 0
        end
        mw_nested.x = Wrapper((2.5, [3.0], [4.0]))
        Enzyme.make_zero!(mw_nested; deduplicate = Val(false))
        @test mw_nested.x.x[1] == 0.0 && mw_nested.x.x[2] == [0.0] && mw_nested.x.x[3] == [0.0]

        vv = [[1.0, 2.0], [3.0, 4.0]]
        @test _allocs_of_kw(Enzyme.make_zero!, vv, Val(false)) == 0
        @test _allocs_of_kw(Enzyme.remake_zero!, vv, Val(false)) == 0
        vv[1] .= 5.0
        vv[2] .= 6.0
        Enzyme.make_zero!(vv; deduplicate = Val(false))
        @test vv == [[0.0, 0.0], [0.0, 0.0]]

        dv = Dict(1 => [1.0, 2.0], 2 => [3.0, 4.0])
        @test _allocs_of_kw(Enzyme.make_zero!, dv, Val(false)) == 0
        @test _allocs_of_kw(Enzyme.remake_zero!, dv, Val(false)) == 0
        dv[1] .= 7.0
        dv[2] .= 8.0
        Enzyme.remake_zero!(dv; deduplicate = Val(false))
        @test dv[1] == [0.0, 0.0] && dv[2] == [0.0, 0.0]

        rv_pair = Ref(([1.0], [2.0]))
        @test _allocs_of_kw(Enzyme.make_zero!, rv_pair, Val(false)) == 0
        @test _allocs_of_kw(Enzyme.remake_zero!, rv_pair, Val(false)) == 0

        v_shared = [1.0, 2.0]
        sv_pair = (view(v_shared, 1:1), v_shared)
        @test _allocs_of_kw(Enzyme.make_zero!, sv_pair, Val(false)) == 0
        v_shared .= 9.0
        Enzyme.make_zero!(sv_pair; deduplicate = Val(false))
        @test v_shared == [0.0, 0.0]

        # Direct 1-arg leaf overloads accept `; deduplicate`
        for leaf in (
                [1.0, 2.0],
                [1.0 + 2.0im],
                Ref(1.0),
                Ref(1.0 + 2.0im),
                MVector(1.0, 2.0),
                (MVector(1.0, 2.0), MVector(3.0, 4.0)),
            )
            @test _allocs_of_kw(Enzyme.make_zero!, leaf, Val(false)) == 0
            @test _allocs_of_kw(Enzyme.remake_zero!, leaf, Val(false)) == 0
        end
        @static if VERSION >= v"1.11-"
            for mem in (Memory{Float64}([1.0, 2.0]), Memory{ComplexF64}([1.0 + 2.0im]))
                @test _allocs_of_kw(Enzyme.make_zero!, mem, Val(false)) == 0
                @test _allocs_of_kw(Enzyme.remake_zero!, mem, Val(false)) == 0
            end
        end

        # Aliased mutable values are re-zeroed when `deduplicate = Val(false)`
        v_alias = [1.0, 2.0]
        alias_wrap = Wrapper((Wrapper(v_alias), Wrapper(v_alias)))
        @test _allocs_of_kw(Enzyme.remake_zero!, alias_wrap, Val(false)) == 0
        v_alias .= 4.0
        Enzyme.remake_zero!(alias_wrap; deduplicate = Val(false))
        @test v_alias == [0.0, 0.0]

        c = CustomIdSetVector([1.0, 2.0], 0)
        Enzyme.make_zero!((c, c); deduplicate = Val(true))
        @test c.calls == 1 && c.data == [0.0, 0.0]
        c.data .= 3.0
        Enzyme.make_zero!((c, c); deduplicate = Val(false))
        @test c.calls == 3 && c.data == [0.0, 0.0]
        c.data .= 5.0
        Enzyme.make_zero!([c, c]; deduplicate = Val(false))
        @test c.calls == 5 && c.data == [0.0, 0.0]
        c.data .= 6.0
        Enzyme.make_zero!(Dict(1 => c, 2 => c); deduplicate = Val(false))
        @test c.calls == 7 && c.data == [0.0, 0.0]
        c.data .= 7.0
        Enzyme.make_zero!(MutableWrapper((c, c)); deduplicate = Val(false))
        @test c.calls == 9 && c.data == [0.0, 0.0]
        c.data .= 8.0
        Enzyme.make_zero!(Wrapper((Wrapper(c), Wrapper(c))); deduplicate = Val(false))
        @test c.calls == 11 && c.data == [0.0, 0.0]
        # The keyword reaches the generic method, which calls the custom 1-arg method
        c.data .= 9.0
        Enzyme.make_zero!(c; deduplicate = Val(false))
        @test c.calls == 12 && c.data == [0.0, 0.0]
        c.data .= 10.0
        Enzyme.make_zero!(c; deduplicate = Val(true))
        @test c.calls == 13 && c.data == [0.0, 0.0]

        rc = CustomIdSetRemakeStruct(1.5, [1.0, 2.0], Ref(0))
        Enzyme.remake_zero!((rc, rc))
        @test rc.calls[] == 1 && rc.data == [0.0, 0.0] && rc.scalar == 1.5
        rc.data .= 2.0
        Enzyme.remake_zero!((rc, rc); deduplicate = Val(true))
        @test rc.calls[] == 2 && rc.data == [0.0, 0.0]
        rc.data .= 3.0
        Enzyme.remake_zero!((rc, rc); deduplicate = Val(false))
        @test rc.calls[] == 4 && rc.data == [0.0, 0.0]

        cv = CustomVector([1.0, 2.0])
        @test_logs (:info, "make_zero!(::CustomVector)") (:info, "make_zero!(::CustomVector)") Enzyme.make_zero!(
            (cv, cv); deduplicate = Val(false)
        )
        @test cv.data == [0.0, 0.0]
        cv.data .= 3.0
        @test_logs (:info, "make_zero!(::CustomVector)") (:info, "make_zero!(::CustomVector)") Enzyme.remake_zero!(
            (cv, cv); deduplicate = Val(false)
        )
        @test cv.data == [0.0, 0.0]

        # Cyclic graphs still terminate cleanly when `deduplicate = Val(false)`
        n1 = SelfCyclicNode(1.0, nothing)
        n2 = SelfCyclicNode(2.0, n1)
        n1.next = n2
        @test_noerr Enzyme.make_zero!(n1; deduplicate = Val(false))
        @test n1.x == 0.0 && n2.x == 0.0 && n1.next === n2 && n2.next === n1
        n1.x = 3.0
        n2.x = 4.0
        @test_noerr Enzyme.remake_zero!(n1; deduplicate = Val(false))
        @test n1.x == 0.0 && n2.x == 0.0

        ca = MutCycleA(3.0, nothing)
        cb = MutCycleB([4.0, 5.0], ca)
        ca.b = cb
        @test_noerr Enzyme.make_zero!(ca; deduplicate = Val(false))
        @test ca.x == 0.0 && cb.y == [0.0, 0.0] && ca.b === cb && cb.a === ca

        ac = ArrCyclicNode(6.0, ArrCyclicNode[])
        push!(ac.children, ac)
        @test_noerr Enzyme.make_zero!(ac; deduplicate = Val(false))
        @test ac.x == 0.0 && ac.children[1] === ac

        icn = ImmutCycleNode(7.0, nothing)
        icn.next = Wrapper(icn)
        @test_noerr Enzyme.make_zero!(icn)
        @test icn.x == 0.0 && icn.next.x === icn
        icn.x = 8.0
        @test_noerr Enzyme.make_zero!(Wrapper(icn); deduplicate = Val(false))
        @test icn.x == 0.0 && icn.next.x === icn

        any_cyc = Any[[1.0, 2.0]]
        push!(any_cyc, any_cyc)
        @test_noerr Enzyme.make_zero!(any_cyc; deduplicate = Val(false))
        @test any_cyc[1] == [0.0, 0.0] && any_cyc[2] === any_cyc

        dict_cyc = Dict{Int, Any}(1 => [3.0])
        dict_cyc[2] = dict_cyc
        @test_noerr Enzyme.make_zero!(dict_cyc; deduplicate = Val(false))
        @test dict_cyc[1] == [0.0] && dict_cyc[2] === dict_cyc

        box_cyc = Core.Box()
        box_cyc.contents = box_cyc
        @test_noerr Enzyme.make_zero!(box_cyc; deduplicate = Val(false))
        @test box_cyc.contents === box_cyc
    end

    @testset "world-age invalidation for deduplicate = Val(false)" begin
        # Activity backedge in `_can_cycle_mutable`
        lic = LateInactiveCycleNode(3.0, nothing)
        lic.next = lic
        Enzyme.make_zero!(lic; deduplicate = Val(false))
        @test lic.x == 0.0

        @eval Enzyme.EnzymeRules.inactive_type(::Type{LateInactiveCycleNode}) = true
        lic.x = 5.0
        Base.invokelatest(Enzyme.make_zero!, lic; deduplicate = Val(false))
        @test lic.x == 5.0
        @test Base.invokelatest(_allocs_of_kw, Enzyme.make_zero!, lic, Val(false)) == 0

        # Method-set backedge of the generic 1-arg methods
        lc = LateCustomOverrideVec([1.0], 0)
        Enzyme.make_zero!(lc; deduplicate = Val(false))
        Enzyme.make_zero!((lc, lc); deduplicate = Val(false))
        @test lc.data == [0.0] && lc.calls == 0

        @eval function Enzyme.EnzymeCore.make_zero!(
                prev::LateCustomOverrideVec,
                seen::Base.IdSet{Any} = Base.IdSet(),
            )::Nothing
            prev in seen && return nothing
            push!(seen, prev)
            prev.calls += 1
            fill!(prev.data, 0.0)
            return nothing
        end

        lc.data .= 2.0
        Base.invokelatest(Enzyme.make_zero!, (lc, lc); deduplicate = Val(false))
        @test lc.data == [0.0] && lc.calls == 2
        lc.data .= 3.0
        Base.invokelatest(Enzyme.make_zero!, (lc, lc); deduplicate = Val(true))
        @test lc.data == [0.0] && lc.calls == 3
        lc.data .= 4.0
        Base.invokelatest(Enzyme.make_zero!, lc; deduplicate = Val(false))
        @test lc.data == [0.0] && lc.calls == 4

        lrc = LateCustomRemakeStruct(1.5, [1.0], Ref(0))
        Enzyme.remake_zero!((lrc, lrc); deduplicate = Val(false))
        @test lrc.data == [0.0] && lrc.calls[] == 0

        @eval function Enzyme.EnzymeCore.remake_zero!(
                prev::LateCustomRemakeStruct,
                seen::Base.IdSet{Any} = Base.IdSet(),
            )::Nothing
            prev in seen && return nothing
            push!(seen, prev)
            prev.calls[] += 1
            fill!(prev.data, 0.0)
            return nothing
        end

        lrc.data .= 2.0
        Base.invokelatest(Enzyme.remake_zero!, (lrc, lrc); deduplicate = Val(false))
        @test lrc.data == [0.0] && lrc.calls[] == 2
        lrc.data .= 3.0
        Base.invokelatest(Enzyme.remake_zero!, (lrc, lrc); deduplicate = Val(true))
        @test lrc.data == [0.0] && lrc.calls[] == 3
    end

    @testset "zero-field and special concrete types" begin
        @test Enzyme.make_zero!("hello") === nothing
        @test Enzyme.remake_zero!("hello") === nothing
        @test Enzyme.make_zero!(:sym) === nothing
        @test Enzyme.make_zero!(Main) === nothing
        @test Enzyme.make_zero!(Float64) === nothing
        @test Enzyme.make_zero!(()) === nothing
        @test Enzyme.remake_zero!(()) === nothing
    end

    @testset "world-age invalidation of activity backedges" begin
        s = LateInactiveStruct(3.0)
        Enzyme.make_zero!(s)
        @test s.x == 0.0

        h = HolderOfLateInactive(LateInactiveField(2.0), [3.0])
        Enzyme.make_zero!(h)
        @test h.f.x == 0.0 && h.v == [0.0]

        lac = LateActiveCounter([4.0], 0)
        t_lac = (lac, lac, [5.0])
        @test _allocs_of(Enzyme.make_zero!, t_lac) == 0
        @test lac.calls == 0 && lac.data == [4.0] && t_lac[3] == [0.0]

        @eval Enzyme.EnzymeRules.inactive_type(::Type{LateInactiveStruct}) = true
        @eval Enzyme.EnzymeRules.inactive_type(::Type{LateInactiveField}) = true
        @eval Enzyme.EnzymeRules.inactive_type(::Type{LateActiveCounter}) = false

        s.x = 5.0
        Base.invokelatest(Enzyme.make_zero!, s)
        @test s.x == 5.0

        h.f.x = 6.0
        h.v[1] = 7.0
        Base.invokelatest(Enzyme.make_zero!, h)
        @test h.f.x == 6.0 && h.v == [0.0]

        t_lac[3][1] = 8.0
        Base.invokelatest(Enzyme.make_zero!, t_lac)
        @test lac.calls == 1 && lac.data == [0.0] && t_lac[3] == [0.0]
    end
end

@testset "generated make_zero zero allocations and edge cases" begin
    @testset "isbits and inactive zero allocations" begin
        s = BitsMakeZeroStruct(3.5, 42, 1.0 + 2.0im)
        @test _allocs_of(Enzyme.make_zero, s) == 0
        @test Enzyme.make_zero(s) === BitsMakeZeroStruct(0.0, 42, 0.0 + 0.0im)

        t = (1.5, 7, 2.0im)
        @test _allocs_of(Enzyme.make_zero, t) == 0
        @test Enzyme.make_zero(t) === (0.0, 7, 0.0im)

        nt = (a = 1.5, b = 7, c = 2.0f0)
        @test _allocs_of(Enzyme.make_zero, nt) == 0
        @test Enzyme.make_zero(nt) === (a = 0.0, b = 7, c = 0.0f0)

        t_type = (Int, 1.5)
        @test _allocs_of(Enzyme.make_zero, t_type) == 0
        @test Enzyme.make_zero(t_type) === (Int, 0.0)

        imf = InactiveMutFields([1, 2], [3, 4], [5.0, 6.0])
        imf_z = Enzyme.make_zero(imf)
        @test imf_z.a === imf.a && imf_z.b === imf.b
        @test imf_z.v == [0.0, 0.0] && imf_z.v !== imf.v

        @test _allocs_of(Enzyme.make_zero, Empty()) == 0
        @test _allocs_of2(Enzyme.make_zero, Empty(), Val(true)) == 0
        @test Enzyme.make_zero("hello") === "hello"
        @test Enzyme.make_zero(Int) === Int
        @test Enzyme.make_zero(()) === ()
    end

    @testset "tuple copy_if_inactive topology" begin
        a = [1.0]
        tup = (a, inactivearr, inactivearr)
        z = Enzyme.make_zero(tup, Val(true))
        @test z[1] == [0.0] && z[1] !== a
        @test z[2] === z[3]
        @test z[2] !== inactivearr
        @test z[2][1] !== inactivetup
    end

    @testset "world-age invalidation of make_zero activity backedges" begin
        s = LateInactiveMakeZero(3.0)
        sz = Enzyme.make_zero(s)
        @test sz !== s && sz.x == 0.0

        f = LateInactiveMakeZeroField(2.0)
        ih = ImmutHolderLateMakeZero(f, 4.0)
        ihz = Enzyme.make_zero(ih)
        @test ihz.f !== f && ihz.f.x == 0.0 && ihz.x == 0.0

        mh = MutHolderLateMakeZero(f, [5.0])
        mhz = Enzyme.make_zero(mh)
        @test mhz.f !== f && mhz.f.x == 0.0 && mhz.v == [0.0]

        @eval Enzyme.EnzymeRules.inactive_type(::Type{LateInactiveMakeZero}) = true
        @eval Enzyme.EnzymeRules.inactive_type(::Type{LateInactiveMakeZeroField}) = true

        @test Base.invokelatest(Enzyme.make_zero, s) === s

        ihz2 = Base.invokelatest(Enzyme.make_zero, ih)
        @test ihz2.f === f && ihz2.x == 0.0

        mhz2 = Base.invokelatest(Enzyme.make_zero, mh)
        @test mhz2 !== mh && mhz2.f === f && mhz2.v == [0.0] && mhz2.v !== mh.v
    end
end

@testset "generated make_zero_immutable! zero allocations and backedges" begin
    @testset "zero allocations through make_zero!" begin
        mw = MutableWrapper(BitsMakeZeroStruct(3.5, 42, 1.0 + 2.0im))
        @test _allocs_of(Enzyme.make_zero!, mw) == 0
        mw.x = BitsMakeZeroStruct(5.0, 99, 2.0 + 3.0im)
        Enzyme.make_zero!(mw)
        @test mw.x === BitsMakeZeroStruct(0.0, 99, 0.0 + 0.0im)

        v = [1.0, 2.0]
        mdw = MutableWrapper(DualWrapper(3.0, v))
        @test _allocs_of(Enzyme.make_zero!, mdw) == 0
        mdw.x = DualWrapper(4.0, v)
        v .= 5.0
        Enzyme.make_zero!(mdw)
        @test mdw.x.x == 0.0 && mdw.x.y === v && v == [0.0, 0.0]

        mnt = MutableWrapper((a = 2.0, b = v, c = "abc"))
        @test _allocs_of(Enzyme.make_zero!, mnt) == 0
        mnt.x = (a = 3.0, b = v, c = "abc")
        v .= 6.0
        Enzyme.make_zero!(mnt)
        @test mnt.x.a == 0.0 && mnt.x.b === v && v == [0.0, 0.0] && mnt.x.c == "abc"

        vs = [BitsMakeZeroStruct(1.0, i, 2.0im) for i in 1:8]
        @test _allocs_of(Enzyme.make_zero!, vs) == 0
        vs[1] = BitsMakeZeroStruct(3.0, 1, 4.0im)
        Enzyme.make_zero!(vs)
        @test all(i -> vs[i] === BitsMakeZeroStruct(0.0, i, 0.0im), 1:8)

        # Incomplete immutable struct with trailing #undef inside mutable wrapper
        inc_v = [1.0, 2.0]
        minc = MutableWrapper(Incomplete("a", 2.0, inc_v))
        minc.x = Incomplete("a", 3.0, inc_v)
        inc_v .= 4.0
        Enzyme.make_zero!(minc)
        @test minc.x == Incomplete("a", 0.0, [0.0, 0.0]) && minc.x.w === inc_v
        @test !isdefined(minc.x, :z)
    end

    @testset "world-age invalidation of make_zero_immutable! activity backedges" begin
        ms = MutableWrapper(LateInactiveImmutStruct(3.0))
        Enzyme.make_zero!(ms)
        @test ms.x.x == 0.0

        mf = MutableWrapper(ImmutWithLateField(LateInactiveImmutField(2.0), 4.0))
        Enzyme.make_zero!(mf)
        @test mf.x.f.x == 0.0 && mf.x.y == 0.0

        @eval Enzyme.EnzymeRules.inactive_type(::Type{LateInactiveImmutStruct}) = true
        @eval Enzyme.EnzymeRules.inactive_type(::Type{LateInactiveImmutField}) = true

        ms.x = LateInactiveImmutStruct(5.0)
        Base.invokelatest(Enzyme.make_zero!, ms)
        @test ms.x.x == 5.0

        mf.x = ImmutWithLateField(LateInactiveImmutField(6.0), 7.0)
        Base.invokelatest(Enzyme.make_zero!, mf)
        @test mf.x.f.x == 6.0 && mf.x.y == 0.0
    end
end

end  # module MakeZeroTests
