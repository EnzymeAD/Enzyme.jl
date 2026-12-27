using Enzyme, Test
using LLVM
import GPUCompiler

struct BufferedMap!{X}
    x_buffer::Vector{X}
end

function (bc::BufferedMap!)()
    return @inbounds bc.x_buffer[1][1]
end

@testset "Absint struct vector of vector" begin
    f = BufferedMap!([[2.7]])
    df = BufferedMap!([[3.1]])

    @test autodiff(Forward, Duplicated(f, df))[1] ≈ 3.1
end

@testset "Absint sum vector of vector" begin
    a = [[2.7]]
    da = [[3.1]]
    @test autodiff(Forward, sum, Duplicated(a, da))[1] ≈ [3.1]
end

struct MyStruct
    a::Float64
    b::Int
    c::Float64
    d::Int
end

function f_absint_memcpy!(dest, src)
    if length(src) > 0
        dest[1] = src[1]
        for i in 2:length(src)
            dest[i] = src[i]
        end
    end
    return nothing
end

@testset "Absint Ptr/GEP memcpy translation" begin
    dest = [MyStruct(0.0, 0, 0.0, 0) for _ in 1:3]
    ddest = [MyStruct(0.0, 0, 0.0, 0) for _ in 1:3]
    src = [MyStruct(1.0, 2, 3.0, 4) for _ in 1:3]
    dsrc = [MyStruct(0.0, 0, 0.0, 0) for _ in 1:3]

    autodiff(Reverse, f_absint_memcpy!, Duplicated(dest, ddest), Duplicated(src, dsrc))
    @test ddest[1].a == 0.0 # Just verifying it runs without EnzymeNoTypeError
end

struct PeriodicTorsion{N, T}
    phases::NTuple{N, T}
    proper::Bool
end
function inject_interaction(inter::PeriodicTorsion{N, T}, params_dic) where {N, T}
    return PeriodicTorsion{N, T}(
        Base.inferencebarrier(ntuple(Returns(params_dic[]), N)),
        inter.proper,
    )
end
function loss(params_dic, inters)
    # Broadcast inject_interaction
    new_inters = inject_interaction.(inters, (params_dic,))
    inter = first(new_inters)
    # Use phases and ks
    return first(inter.phases)
end
@testset "Absint Ptr/GEP of select" begin
    T = Float64
    params_dic = Ref(1.5)

    inters = [
        PeriodicTorsion{2, Float64}(
            (2.7, 3.1),
            true
        ),
    ]
    types = ["type1"]
    grads_enzyme = make_zero(params_dic)

    autodiff(
        set_runtime_activity(Reverse), loss, Active,
        Duplicated(params_dic, grads_enzyme), Const(inters),
    )
    @test grads_enzyme[] ≈ 1.0
end

@testset "Absint load of constantexpr gep HVP" begin
    @inline function mydouble(x)
        y = similar(x)
        for i in eachindex(x, y)
            y[i] = 2 * x[i]
        end
        return y
    end

    @inline function myouterproduct(x, y)
        z = similar(x, length(x), length(y))
        for i in eachindex(x)
            for j in eachindex(y)
                z[i, j] = x[i] * y[j]
            end
        end
        return z
    end

    function arr_to_num(x::AbstractArray)
        a = mydouble(x)
        b = myouterproduct(a, x)
        return b[1]
    end

    function f(x, c)
        c[1] = arr_to_num(x)
        return c[1]
    end

    function g(x, c)
        dx = zero(x)
        dc = zero(c)
        autodiff(Reverse, f, Duplicated(x, dx), Duplicated(c, dc))
        return dx
    end

    function h(x, c, dx_batch)
        dc_batch = map(dx -> zero(c), dx_batch)
        result = autodiff(Forward, g, BatchDuplicated(x, dx_batch), BatchDuplicated(c, dc_batch))
        return result
    end

    x = [3.0, 5.0]
    dx_batch = ([1.0, 0.0], [0.0, 1.0])
    c = [0.0]
    res = h(x, c, dx_batch)
    @test res[1][1] ≈ [4.0, 0.0]
    @test res[1][2] ≈ [0.0, 0.0]
end

struct AbsintNode
    neighbors::Vector{AbsintNode}
end

mutable struct AbsintArchetype
    tables::Vector{UInt32}
    node::AbsintNode
end

struct AbsintTable
    entities::Vector{Int64}
    id::UInt32
end

struct AbsintQuery{S <: Tuple}
    archetypes::Vector{AbsintArchetype}
    tables::Vector{AbsintTable}
    storages::S
end

function absint_iterate(q::AbsintQuery, state::Tuple{Int, Int})
    arch, tab = state
    while arch <= length(q.archetypes)
        @inbounds archetype = q.archetypes[arch]
        if tab == 0
            if isempty(archetype.tables)
                arch += 1
                continue
            end
            tab = 1
        end
        tables = archetype.tables
        while tab <= length(tables)
            @inbounds table = q.tables[Int(tables[tab])]
            @inbounds positions = q.storages[1][table.id]
            return (table.entities, positions), (arch, tab + 1)
        end
        arch += 1
        tab = 0
    end
    return nothing
end

Base.iterate(q::AbsintQuery, state::Tuple{Int, Int}) = absint_iterate(q, state)
Base.iterate(q::AbsintQuery) = Base.iterate(q, (1, 0))

function absint_run_world(args::Vector{Float64})
    @inbounds alpha = args[1]
    archetypes = AbsintArchetype[AbsintArchetype(UInt32[1], AbsintNode(Vector{AbsintNode}(undef, 1)))]
    tables = AbsintTable[AbsintTable(Int64[1], UInt32(1))]
    push!(archetypes, AbsintArchetype(UInt32[2], AbsintNode(Vector{AbsintNode}(undef, 1))))
    push!(tables, AbsintTable(Int64[101], UInt32(2)))
    columns = Vector{Float64}[[alpha], [2 * alpha]]
    q = AbsintQuery(archetypes, tables, (columns,))
    total = zero(alpha)
    for (entities, positions) in q
        @inbounds for pos in positions
            total += pos
        end
    end
    return total
end

# The `node` field makes `AbsintNode` a recursive type, whose typetree is
# necessarily incomplete. Without absint deducing the type of the dynamically
# indexed `q.archetypes[arch]` load, the `UInt32` table index loaded from
# `archetype.tables` is conservatively assumed active, and Enzyme errors out
# trying to differentiate the `shl` computing the byte offset into `q.tables`.
@testset "Absint dynamic index of vector of mutable structs" begin
    @test absint_run_world([1.0]) ≈ 3.0
    # On 1.10 this hits an "undef value upon lcssa" in lookupM, which reproduces
    # without the absint change this test was added alongside. Fixed by
    # https://github.com/EnzymeAD/Enzyme/pull/3114; unskip once that is in a
    # released Enzyme_jll.
    @static if VERSION < v"1.11-"
        @test_skip Enzyme.gradient(set_runtime_activity(Reverse), absint_run_world, [1.0])[1] ≈ [3.0]
    else
        @test Enzyme.gradient(set_runtime_activity(Reverse), absint_run_world, [1.0])[1] ≈ [3.0]
    end
end

struct PaddedMixed
    data::Vector{Float64}
    sp::Tuple{Int, Bool}
end

@inline function absint_copy_zip(A)
    dst = similar(A)
    @inbounds for (i, a) in zip(eachindex(dst), A)
        dst[i] = a
    end
    return dst
end

function absint_padded_copies!(out, v)
    src = [PaddedMixed(v .* i, (i, isodd(i))) for i in 1:3]
    out[1] = absint_copy_zip(src)
    out[2] = absint_copy_zip(src)
    s = 0.0
    for m in out[1]
        s += sum(m.data)
    end
    for m in out[2]
        s += sum(m.data)
    end
    return s
end

@testset "Absint negative offset memcpy into array of padded structs" begin
    v = [1.0, 2.0, 3.0]
    dv = zero(v)
    out = Vector{Vector{PaddedMixed}}(undef, 2)
    dout = Vector{Vector{PaddedMixed}}(undef, 2)
    autodiff(Reverse, absint_padded_copies!, Active, Duplicated(out, dout), Duplicated(v, dv))
    @test dv ≈ [12.0, 12.0, 12.0]
    for k in 1:2
        @test [m.sp for m in dout[k]] == [m.sp for m in out[k]]
    end
end

struct AbsintInlineField
    data::Vector{Float64}
    pad::NTuple{22, Float64}
end

mutable struct AbsintWideModel
    pad::NTuple{70, Float64}
    vel::@NamedTuple{a::AbsintInlineField, b::AbsintInlineField, c::AbsintInlineField, d::AbsintInlineField}
    x::Float64
end

@noinline function absint_consume_wide(vel, n)
    s = 0.0
    for i in 1:n
        s += vel.d.pad[1] * vel.a.data[i] * vel.d.data[i]
    end
    return s
end

@noinline function absint_wide_tendencies(m::AbsintWideModel, callbacks)
    vel = m.vel
    s = absint_consume_wide(vel, length(vel.a.data))
    for cb in callbacks
        cb(m)
    end
    return s
end

absint_wide_loss(m) = absint_wide_tendencies(m, Any[])

absint_wide_field(v, p) = AbsintInlineField(v, ntuple(Returns(p), 22))

@testset "Absint memcpy out of an object past the type analysis offset limit" begin
    # `m.vel` is 736 bytes at offset 560, copied out piecewise: each tracked
    # pointer is loaded on its own and the runs of floats between them are
    # memcpy'd. Both the source offset and the fresh stack slot it lands in lie
    # beyond what type analysis keeps for either object, so the copy must be
    # typed from the Julia layout of the source.
    m = AbsintWideModel(
        ntuple(Returns(0.0), 70),
        (
            a = absint_wide_field([1.0, 2.0], 0.0), b = absint_wide_field([0.0, 0.0], 0.0),
            c = absint_wide_field([0.0, 0.0], 0.0), d = absint_wide_field([3.0, 4.0], 2.0),
        ),
        0.0,
    )
    dm = Enzyme.make_zero(m)
    autodiff(Reverse, absint_wide_loss, Active, Duplicated(m, dm))
    @test dm.vel.a.data ≈ [6.0, 8.0]
    @test dm.vel.d.data ≈ [2.0, 4.0]
    @test dm.vel.d.pad[1] ≈ 11.0
end

@noinline absint_closure_call(f) = f()
# Re-capturing `f` in a new closure copies it by value; on Julia 1.13 that copy
# is a memcpy spanning `f`'s leading reference field and the bits after it.
@noinline absint_closure_wrap(f) = absint_closure_call(() -> f())

function absint_closure_recapture(x, t)
    r = Ref(0)
    return absint_closure_wrap(() -> x[1] * t + r[])
end

@testset "Absint memcpy of a closure re-captured by value" begin
    x = [2.0]
    dx = zero(x)
    autodiff(Reverse, absint_closure_recapture, Active, Duplicated(x, dx), Const(0.5))
    @test dx ≈ [0.5]
end

Base.@noinline absint_undef_barrier(f, args...; kwargs...) = f(args...; kwargs...)

struct AbsintAnyBox
    fn::Any
end
(box::AbsintAnyBox)(a, b) = box.fn(a, b)

struct AbsintTwoPtrs{T, C}
    tunable::T
    caches::C
end

struct AbsintPtrAndInt{U}
    u::U
    i::Int
end

function absint_undef_loss(p, box, s)
    absint_undef_barrier(box, p, (s,))
    return sum(p.tunable)
end

@testset "Absint memcpy from a stack slot that is never written" begin
    # On 1.13 the tracked slots of `p` travel in a separate roots object, so SROA
    # leaves the slice of the argument tuple's data half that would hold them
    # unwritten and unread -- but still memcpys it into the varargs tuple. That
    # copy reads only undefined bytes and has no type to find.
    p = AbsintTwoPtrs([2.0], [0.0])
    dp = Enzyme.make_zero(p)
    s = AbsintPtrAndInt([1.0, 1.0], 0)
    box = AbsintAnyBox((a, b) -> nothing)
    autodiff(
        set_runtime_activity(Reverse), Const(absint_undef_loss), Active,
        Duplicated(p, dp), Const(box), Const(s),
    )
    @test dp.tunable == [1.0]
    @test dp.caches == [0.0]
end

abstract type SlotAbs end
struct SlotConst{T} <: SlotAbs
    σ::T
end

const SLOT_KEEP = Any[]

function slot_stores_constant(x)
    dists = SlotAbs[SlotConst{Float64}(1.0)]
    push!(SLOT_KEEP, dists)
    return @inbounds dists[1].σ
end

# `f` returns the value loaded from the global slot `gv`, in the shape Julia's codegen gives a
# reference to a Julia value: an untracked load, cast into the tracked address space.
function slot_module(name::String)
    T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
    T_pjlvalue = LLVM.PointerType(T_jlvalue)
    T_prjlvalue = LLVM.PointerType(T_jlvalue, 10)

    mod = LLVM.Module("slots")
    gv = LLVM.GlobalVariable(mod, T_pjlvalue, name)
    fn = LLVM.Function(mod, "f", LLVM.FunctionType(T_prjlvalue))
    value = LLVM.IRBuilder() do builder
        LLVM.position!(builder, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
        loaded = LLVM.load!(builder, T_pjlvalue, gv)
        tracked = LLVM.addrspacecast!(builder, loaded, T_prjlvalue)
        LLVM.ret!(builder, tracked)
        tracked
    end
    return mod, gv, value
end

# A slot without an initializer has no address of the value it refers to in the IR. The
# compilation's table of slots is what tells `absint` which Julia value a load of it yields.
@testset "absint resolves a symbolic slot from the context" begin
    LLVM.Context() do ctx
        mod, gv, value = slot_module("slot")

        # Outside of a compilation, nothing knows the slot.
        @test Enzyme.Compiler.absint(value, nothing) == (false, nothing)

        # A compilation that has no record of the slot does not know either.
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        @test Enzyme.Compiler.absint(value, enzyme_ctx) == (false, nothing)

        enzyme_ctx.julia_values["slot"] = SlotConst{Float64}
        @test Enzyme.Compiler.absint(value, enzyme_ctx) == (true, SlotConst{Float64})
        @test Enzyme.Compiler.abs_typeof(value, enzyme_ctx) ==
            (true, Core.Typeof(SlotConst{Float64}), GPUCompiler.BITS_REF)

        # `nothing` is a value like any other, not a miss.
        enzyme_ctx.julia_values["slot"] = nothing
        @test Enzyme.Compiler.absint(value, enzyme_ctx) == (true, nothing)
        @test Enzyme.Compiler.abs_typeof(value, enzyme_ctx) ==
            (true, Nothing, GPUCompiler.BITS_REF)
        LLVM.dispose(mod)
    end
end

# GVN merges loads of one slot into a phi; in a loop, the value carried around may come back to
# the phi through casts, which tell nothing new about the object.
@testset "absint resolves a loop phi of a slot load through casts" begin
    LLVM.Context() do ctx
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_pjlvalue = LLVM.PointerType(T_jlvalue)
        T_prjlvalue = LLVM.PointerType(T_jlvalue, 10)
        T_pdjlvalue = LLVM.PointerType(T_jlvalue, 11)
        mod = LLVM.Module("slots")
        gv = LLVM.GlobalVariable(mod, T_pjlvalue, "slot")
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(T_prjlvalue, [LLVM.Int1Type()]))
        phi = LLVM.IRBuilder() do B
            entry, loop, exit = (LLVM.BasicBlock(fn, n) for n in ("entry", "loop", "exit"))
            LLVM.position!(B, LLVM.at_end(entry))
            tracked = LLVM.addrspacecast!(B, LLVM.load!(B, T_pjlvalue, gv), T_prjlvalue)
            LLVM.br!(B, loop)
            LLVM.position!(B, LLVM.at_end(loop))
            phi = LLVM.phi!(B, T_prjlvalue)
            back = LLVM.addrspacecast!(B, LLVM.addrspacecast!(B, phi, T_pdjlvalue), T_prjlvalue)
            append!(phi.incoming, [(tracked, entry), (back, loop)])
            LLVM.br!(B, fn.parameters[1], loop, exit)
            LLVM.position!(B, LLVM.at_end(exit))
            LLVM.ret!(B, phi)
            phi
        end
        @test LLVM.verify(mod) === nothing

        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        enzyme_ctx.julia_values["slot"] = SlotConst{Float64}
        @test Enzyme.Compiler.absint(phi, enzyme_ctx) == (true, SlotConst{Float64})
        LLVM.dispose(mod)
    end
end

# A slot whose initializer holds the address stays readable, with or without a table.
@testset "absint still decodes a baked slot" begin
    LLVM.Context() do ctx
        mod, gv, value = slot_module("slot")
        addr = UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), SlotConst{Float64}))
        T_pjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]))
        word = LLVM.ConstantInt(LLVM.IntType(8 * sizeof(UInt)), addr)
        gv.initializer = LLVM.const_inttoptr(word, T_pjlvalue)

        for enzyme_ctx in (nothing, Enzyme.Compiler.EnzymeContext(Base.get_world_counter()))
            @test Enzyme.Compiler.absint(value, enzyme_ctx) == (true, SlotConst{Float64})
            @test Enzyme.Compiler.abs_typeof(value, enzyme_ctx) ==
                (true, Core.Typeof(SlotConst{Float64}), GPUCompiler.BITS_REF)
        end
        LLVM.dispose(mod)
    end
end

# The loads of the slots in `julia_values` in `mod`, and how many of them `absint` resolves to
# that value as part of the compilation `enzyme_ctx`.
function count_slot_loads(mod::LLVM.Module, julia_values::Dict{String, Any}, enzyme_ctx::Enzyme.Compiler.EnzymeContext)
    nslots = 0
    nresolved = 0
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.LoadInst || continue
        gv = inst.operands[1]
        gv isa LLVM.GlobalVariable || continue
        haskey(julia_values, gv.name) || continue
        nslots += 1
        legal, val = Enzyme.Compiler.absint(inst, enzyme_ctx, false, true)
        if legal && val === julia_values[gv.name]
            nresolved += 1
        end
    end
    return nslots, nresolved
end

# GPUCompiler reports the object behind each slot of the module it emits, as `gv_to_value` (1.x)
# or as relocation records (2.x); the table is filled from that, and resolves every load of a slot.
@testset "the table is filled from what GPUCompiler reports" begin
    world = Base.get_world_counter()
    mi = Enzyme.Compiler.my_methodinstance(Forward, typeof(slot_stores_constant), Tuple{Float64}, world)
    config = GPUCompiler.CompilerConfig(
        Enzyme.Compiler.DefaultCompilerTarget(),
        Enzyme.Compiler.PrimalCompilerParams(Enzyme.API.DEM_ForwardMode);
        kernel = false, libraries = true, toplevel = false, optimize = false,
        cleanup = false, only_entry = false, validate = false, entry_abi = :specfunc,
    )
    job = GPUCompiler.CompilerJob(mi, config, world)
    GPUCompiler.JuliaContext() do _
        GPUCompiler.prepare_job!(job)
        mod, meta = GPUCompiler.emit_llvm(job)

        enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
        Enzyme.Compiler.record_julia_values!(enzyme_ctx, job, meta)
        # The slots GPUCompiler reported a value for: copied from `gv_to_value` on 1.x, read
        # straight from the relocation records on 2.x.
        julia_values = Dict{String, Any}()
        for gv in mod.globals
            found = Enzyme.Compiler.slot_value(enzyme_ctx, gv.name)
            found === nothing || (julia_values[gv.name] = something(found))
        end
        @static if VERSION < v"1.11-"
            # Julia 1.10's codegen writes the address of an object into the IR, not a slot, so
            # neither GPUCompiler major reports one.
            @test isempty(julia_values)
        else
            @test !isempty(julia_values)
            @test SlotConst{Float64}(1.0) in values(julia_values)
            # The host back-end bakes, so every slot has an address too.
            @test all(name -> Enzyme.Compiler.slot_address(enzyme_ctx, name) !== nothing, keys(julia_values))
            @static if Enzyme.Compiler.HAS_GPUCOMPILER_2
                # GPUCompiler 2.x leaves the slots of a job compiled on behalf of another
                # symbolic: without the table there is nothing in the IR to read the value from.
                nslots, nresolved = count_slot_loads(mod, julia_values, Enzyme.Compiler.EnzymeContext(world))
                @test nslots > 0
                @test nresolved == 0
            end
            nslots, nresolved = count_slot_loads(mod, julia_values, enzyme_ctx)
            @test nslots > 0
            @test nresolved == nslots
        end
    end
end

# Folding a constant load takes the object from the table too, so it holds when the address in
# the IR does not say the same: here the initializer points at one tuple, the table at another.
# Read straight out of an `Any` container, so that the address taken is that of a box that stays
# alive; an immutable passed to `jl_value_ptr` from a concretely typed variable is boxed afresh.
const SLOT_BAKED = Ref{Any}(("slot-baked",))
const SLOT_RECORDED = Ref{Any}(("slot-recorded",))

@testset "constant-load folding takes the slot's object from the table" begin
    LLVM.Context() do ctx
        mod, gv, value = slot_module("slot")
        gv.metadata["julia.constgv"] = LLVM.MDNode(LLVM.Metadata[])
        addr = UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), SLOT_BAKED[]))
        T_pjlvalue = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]))
        word = LLVM.ConstantInt(LLVM.IntType(8 * sizeof(UInt)), addr)
        gv.initializer = LLVM.const_inttoptr(word, T_pjlvalue)

        # A compilation with no record of the slot decodes the initializer.
        empty_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        folded = Enzyme.Compiler.try_replace_constant_load!(value, empty_ctx; do_replace = false)
        @test folded !== value
        @test Enzyme.Compiler.absint(folded, empty_ctx) == (true, SLOT_BAKED[])

        recorded_ptr = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), SLOT_RECORDED[])
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        Enzyme.Compiler.record_julia_value!(enzyme_ctx, "slot", SLOT_RECORDED[], recorded_ptr)
        folded = Enzyme.Compiler.try_replace_constant_load!(value, enzyme_ctx; do_replace = false)
        @test Enzyme.Compiler.absint(folded, enzyme_ctx) == (true, SLOT_RECORDED[])

        # The address is what the slot will hold. GPUCompiler 2.x reports an immutable value as
        # emitted and the address of the instance it roots, which may be another, egal one: the
        # fold takes the object at the address.
        egal = Ref{Any}((string("slot-", "recorded"),))
        @test egal[] === SLOT_RECORDED[]
        @test ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), egal[]) != recorded_ptr
        egal_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        Enzyme.Compiler.record_julia_value!(egal_ctx, "slot", egal[], recorded_ptr)
        folded = Enzyme.Compiler.try_replace_constant_load!(value, egal_ctx; do_replace = false)
        obj = egal_ctx.inserted_values[folded.name[(ncodeunits("ejl_") + 1):end]]
        @test ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), obj) == recorded_ptr

        # A value recorded without an address belongs to a slot the back-end keeps symbolic:
        # the initializer is what is left to go by.
        empty!(enzyme_ctx.julia_slot_addrs)
        folded = Enzyme.Compiler.try_replace_constant_load!(value, enzyme_ctx; do_replace = false)
        @test Enzyme.Compiler.absint(folded, enzyme_ctx) == (true, SLOT_BAKED[])

        # Without an initializer, as Enzyme keeps slots until the module is linked, the
        # record is all there is: the load still folds, into a global named after the object.
        Enzyme.Compiler.record_julia_value!(enzyme_ctx, "slot", SLOT_RECORDED[], recorded_ptr)
        gv.initializer = nothing
        folded = Enzyme.Compiler.try_replace_constant_load!(value, enzyme_ctx; do_replace = false)
        @test Enzyme.Compiler.absint(folded, enzyme_ctx) == (true, SLOT_RECORDED[])
        @test !occursin(string(UInt(recorded_ptr)), folded.name)

        # Nor without an address.
        empty!(enzyme_ctx.julia_slot_addrs)
        @test Enzyme.Compiler.try_replace_constant_load!(value, enzyme_ctx; do_replace = false) === value
        # Nor is a slot without an initializer folded when nothing records it.
        @test Enzyme.Compiler.try_replace_constant_load!(value, empty_ctx; do_replace = false) === value
        LLVM.dispose(mod)
    end
end

# Enzyme gives a Julia value that it inserts a name that says nothing about the value, and
# records the value in the table of the compilation, not in a global map. The module takes the
# table along.
@testset "inserted Julia values are named, not addressed" begin
    val = SlotConst{Float64}(2.5)
    enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
    key = Enzyme.insert_julia_value!(enzyme_ctx, val)
    @test startswith(key, "inserted\$")
    @test !occursin(string(UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), val))), key)
    @test enzyme_ctx.inserted_values[key] === val
    @test !haskey(Enzyme.Compiler.JuliaEnzymeNameMap, key)
    # The same value is the same name; another value is another one.
    @test Enzyme.insert_julia_value!(enzyme_ctx, val) == key
    @test Enzyme.insert_julia_value!(enzyme_ctx, SlotConst{Float64}(3.5)) != key

    # Analysis finds the value through the compilation's table, and so does a later compilation
    # that links the module in, from the table the module takes along.
    LLVM.Context() do ctx
        mod = LLVM.Module("inserted")
        gv = LLVM.GlobalVariable(mod, LLVM.StructType(LLVM.LLVMType[]), "ejl_" * key, Enzyme.Compiler.Tracked)
        # A compilation that neither inserted the value nor linked in a module with it has no
        # business with the global.
        @test_throws AssertionError Enzyme.Compiler.absint(gv, Enzyme.Compiler.EnzymeContext(Base.get_world_counter()))
        @test_throws AssertionError Enzyme.Compiler.absint(gv, nothing)
        @test Enzyme.Compiler.absint(gv, enzyme_ctx) == (true, val)
        table = Enzyme.Compiler.julia_value_table(enzyme_ctx, mod)
        @test table.inserted == Dict(key => val)
        later_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        Enzyme.Compiler.merge_julia_value_table!(later_ctx, mod, table)
        @test Enzyme.Compiler.absint(gv, later_ctx) == (true, val)
        LLVM.dispose(mod)
    end
end

# Two compilations give names independently. Before a module is linked into a different
# compilation, its names must agree with the names of that compilation: one name for one
# object, and one object for one name.
@testset "merging a table renames the globals of its module" begin
    LLVM.Context() do ctx
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        world = Base.get_world_counter()
        a = SlotConst{Float64}(11.5)
        b = SlotConst{Float64}(12.5)
        c = SlotConst{Float64}(13.5)

        # The module uses the key of `a` for `b`, and a different key for `a`.
        outer = Enzyme.Compiler.EnzymeContext(world)
        ka = Enzyme.insert_julia_value!(outer, a)
        inserted = Dict{String, Any}(ka => b, "inserted\$other" => a, "inserted\$new" => c)
        mod = LLVM.Module("incoming")
        gb = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * ka, Enzyme.Compiler.Tracked)
        ga = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_inserted\$other", Enzyme.Compiler.Tracked)
        gc = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_inserted\$new", Enzyme.Compiler.Tracked)
        merged = Enzyme.Compiler.merge_inserted_values!(outer, mod, inserted)
        @test LLVM.name(ga) == "ejl_" * ka
        @test LLVM.name(gc) == "ejl_inserted\$new"
        kb = LLVM.name(gb)[(ncodeunits("ejl_") + 1):end]
        @test kb != ka
        @test !haskey(inserted, kb)
        @test outer.inserted_values[ka] === a
        @test outer.inserted_values[kb] === b
        @test outer.inserted_values["inserted\$new"] === c
        @test merged == Dict{String, Any}(ka => a, kb => b, "inserted\$new" => c)
        @test inserted == Dict{String, Any}(ka => b, "inserted\$other" => a, "inserted\$new" => c)
        @test Enzyme.insert_julia_value!(outer, b) == kb
        @test Enzyme.Compiler.absint(gb, outer) == (true, b)
        LLVM.dispose(mod)

        # The module uses the two keys of the compilation the other way round.
        outer = Enzyme.Compiler.EnzymeContext(world)
        ka = Enzyme.insert_julia_value!(outer, a)
        kb = Enzyme.insert_julia_value!(outer, b)
        mod = LLVM.Module("swapped")
        gb = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * ka, Enzyme.Compiler.Tracked)
        ga = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * kb, Enzyme.Compiler.Tracked)
        merged = Enzyme.Compiler.merge_inserted_values!(outer, mod, Dict{String, Any}(ka => b, kb => a))
        @test LLVM.name(ga) == "ejl_" * ka
        @test LLVM.name(gb) == "ejl_" * kb
        @test merged == Dict{String, Any}(ka => a, kb => b)
        @test length(outer.inserted_values) == 2
        LLVM.dispose(mod)

        # The module does not refer to `c`, thus the compilation does not take `c` up.
        outer = Enzyme.Compiler.EnzymeContext(world)
        mod = LLVM.Module("unused")
        ga = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_inserted\$1", Enzyme.Compiler.Tracked)
        merged = Enzyme.Compiler.merge_inserted_values!(outer, mod, Dict{String, Any}("inserted\$1" => a, "inserted\$2" => c))
        @test merged == Dict{String, Any}("inserted\$1" => a)
        @test outer.inserted_values == Dict{String, Any}("inserted\$1" => a)
        LLVM.dispose(mod)

        # The module has a global with the new name that is not in its table. The value of
        # that global is not known, thus the merge stops.
        outer = Enzyme.Compiler.EnzymeContext(world)
        ka = Enzyme.insert_julia_value!(outer, a)
        mod = LLVM.Module("stray")
        LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * ka, Enzyme.Compiler.Tracked)
        LLVM.GlobalVariable(mod, T_jlvalue, "ejl_inserted\$other", Enzyme.Compiler.Tracked)
        @test_throws ErrorException Enzyme.Compiler.merge_inserted_values!(outer, mod, Dict{String, Any}("inserted\$other" => a))
        LLVM.dispose(mod)
    end
end

# The name of a binding resolves to the address of the value of the binding. Thus a binding and
# its value get one name. Only Julia 1.10 and 1.11 keep the value in the binding.
const BOUND_SLOT_CONST = SlotConst{Float64}(21.5)
@testset "a binding and its value have one name" begin
    binding = GlobalRef(@__MODULE__, :BOUND_SLOT_CONST).binding
    if isdefined(binding, :value)
        world = Base.get_world_counter()
        # The binding comes first, then the value: the table keeps the value.
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
        key = Enzyme.insert_julia_value!(enzyme_ctx, binding)
        @test enzyme_ctx.inserted_values[key] === binding
        @test Enzyme.insert_julia_value!(enzyme_ctx, BOUND_SLOT_CONST) == key
        @test enzyme_ctx.inserted_values[key] === BOUND_SLOT_CONST
        @test Enzyme.insert_julia_value!(enzyme_ctx, binding) == key
        @test enzyme_ctx.inserted_values[key] === BOUND_SLOT_CONST
        @test length(enzyme_ctx.inserted_values) == 1

        LLVM.Context() do ctx
            T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
            # A module that names the binding goes into a compilation that names the value.
            outer = Enzyme.Compiler.EnzymeContext(world)
            kv = Enzyme.insert_julia_value!(outer, BOUND_SLOT_CONST)
            mod = LLVM.Module("binding")
            gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_inserted\$other", Enzyme.Compiler.Tracked)
            merged = Enzyme.Compiler.merge_inserted_values!(outer, mod, Dict{String, Any}("inserted\$other" => binding))
            @test LLVM.name(gv) == "ejl_" * kv
            @test merged == Dict{String, Any}(kv => BOUND_SLOT_CONST)

            # The binding of a well-known value gets the well-known name.
            fn = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
            LLVM.IRBuilder() do B
                LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
                f64 = GlobalRef(Core, :Float64).binding
                g = Enzyme.unsafe_to_llvm(B, f64; insert_name_if_not_exists = "slot", enzyme_ctx = outer)
                @test LLVM.name(g) == "ejl_jl_float64_type"
                LLVM.ret!(B)
            end
            @test length(outer.inserted_values) == 1
            LLVM.dispose(mod)
        end
    end
end

# The values a compilation inserted stay local to the module that refers to them and its table:
# linking the module writes their addresses in, and nothing of them is kept in a global.
@testset "linking a module bakes the values inserted into it" begin
    LLVM.Context() do ctx
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Enzyme.Compiler.Tracked)
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        val = Ref{Any}(SlotConst{Float64}(4.5))
        key = Enzyme.insert_julia_value!(enzyme_ctx, val[])
        mod = LLVM.Module("linked")
        gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * key, Enzyme.Compiler.Tracked)
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(T_prjlvalue))
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
            LLVM.ret!(B, gv)
        end
        table = Enzyme.Compiler.julia_value_table(enzyme_ctx, mod)
        Enzyme.Compiler.bake_inserted_values!(mod, table.inserted)
        @test !haskey(mod.globals, "ejl_" * key)
        @test occursin("inttoptr", string(mod))
        @test LLVM.verify(mod) === nothing
        LLVM.dispose(mod)
    end
end

# Enzyme works on a module with its slots as declarations, the way GPUCompiler 2.x hands over a
# job compiled on behalf of another, and writes the addresses back in when it is linked.
# Julia 1.10's codegen writes the address of an object into the IR, not a slot. GPUCompiler 2.x
# leaves the slots of this job without an initializer to begin with.
@static if VERSION >= v"1.11-" && !Enzyme.Compiler.HAS_GPUCOMPILER_2
    @testset "slots stay symbolic until the module is linked" begin
        world = Base.get_world_counter()
        mi = Enzyme.Compiler.my_methodinstance(Forward, typeof(slot_stores_constant), Tuple{Float64}, world)
        config = GPUCompiler.CompilerConfig(
            Enzyme.Compiler.DefaultCompilerTarget(),
            Enzyme.Compiler.PrimalCompilerParams(Enzyme.API.DEM_ForwardMode);
            kernel = false, libraries = true, toplevel = false, optimize = false,
            cleanup = false, only_entry = false, validate = false, entry_abi = :specfunc,
        )
        job = GPUCompiler.CompilerJob(mi, config, world)
        GPUCompiler.JuliaContext() do _
            GPUCompiler.prepare_job!(job)
            mod, meta = GPUCompiler.emit_llvm(job)
            enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
            Enzyme.Compiler.record_julia_values!(enzyme_ctx, job, meta)
            julia_values = enzyme_ctx.julia_values
            baked = Dict(
                gv.name => string(gv.initializer) for gv in mod.globals
                    if haskey(julia_values, gv.name)
            )
            @test !isempty(baked)

            Enzyme.Compiler.make_slots_symbolic!(mod, enzyme_ctx)
            for name in keys(baked)
                gv = mod.globals[name]
                @test LLVM.isdeclaration(gv)
                @test gv.constant
            end
            # The addresses of the values are gone from the module.
            str = string(mod)
            for name in keys(baked)
                addr = enzyme_ctx.julia_slot_addrs[name]
                @test !occursin("i64 $(reinterpret(UInt, addr)) to", str)
            end
            # Analysis sees through the slots all the same.
            nslots, nresolved = count_slot_loads(mod, julia_values, enzyme_ctx)
            @test nslots > 0
            @test nresolved == nslots
            # The module takes its part of the table along, and a later compilation that links it
            # in sees through its slots from that.
            value_table = Enzyme.Compiler.julia_value_table(enzyme_ctx, mod)
            @test Set(keys(value_table.slots)) == Set(keys(baked))
            later_ctx = Enzyme.Compiler.EnzymeContext(world)
            nslots, nresolved = count_slot_loads(mod, julia_values, later_ctx)
            @test nresolved == 0
            Enzyme.Compiler.merge_julia_value_table!(later_ctx, mod, value_table)
            nslots, nresolved = count_slot_loads(mod, julia_values, later_ctx)
            @test nresolved == nslots

            Enzyme.Compiler.resolve_slots!(mod, value_table)
            for (name, init) in baked
                gv = mod.globals[name]
                @test !LLVM.isdeclaration(gv)
                @test string(gv.initializer) == init
            end
            @test LLVM.verify(mod) === nothing
        end
    end
end

# Reflection shows the code that runs, so the slots are linked as `_thunk` links them.
@static if VERSION >= v"1.11-"
    @testset "reflection links the slots" begin
        GPUCompiler.JuliaContext() do _
            # `slot_stores_constant` is not inferred to return a `Float64`: an `Active` return is not
            # supported, so the return is `Const`.
            _, mod = Enzyme.Compiler.reflect(slot_stores_constant, Const, Tuple{Active{Float64}}; second_stage = false)
            slots = [gv for gv in mod.globals if haskey(gv.metadata, "julia.constgv")]
            @test !isempty(slots)
            @test all(!LLVM.isdeclaration, slots)
        end
        @test !isempty(sprint(io -> Enzyme.Compiler.enzyme_code_llvm(io, slot_stores_constant, Const, Tuple{Active{Float64}})))
    end
end

# GPUCompiler 1.x resolves nothing in device code, so the Julia values Enzyme refers to there by
# name get their address when the derivative is handed over.
@testset "Julia-value globals of a device module are baked on GPUCompiler 1.x" begin
    LLVM.Context() do ctx
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Enzyme.Compiler.Tracked)
        mod = LLVM.Module("device")
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        key = Enzyme.insert_julia_value!(enzyme_ctx, SlotConst{Float64})
        gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_" * key, Enzyme.Compiler.Tracked)
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(T_prjlvalue))
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
            LLVM.ret!(B, gv)
        end
        Enzyme.Compiler.bake_julia_value_globals!(mod, enzyme_ctx.inserted_values)
        @test !haskey(mod.globals, "ejl_" * key)
        @test occursin("inttoptr", string(mod))
        @test LLVM.verify(mod) === nothing
        LLVM.dispose(mod)
    end
end

struct NestedVecSol
    u::Vector{Vector{Float64}}
    t::Vector{Float64}
    x::Float64
end

@noinline copy_nested_sol(s::NestedVecSol) = NestedVecSol(copy(s.u), s.t, s.x)

@noinline function pack_nested_sol!(dest::Matrix{Float64}, s::NestedVecSol, flag::Bool)
    s2 = flag ? copy_nested_sol(s) : s
    for j in axes(dest, 2), i in axes(dest, 1)
        @inbounds dest[i, j] = s2.u[j][i]
    end
    return dest
end

function nested_vec_phi_loss(p::Vector{Float64})
    s = NestedVecSol([[p[1], 2 * p[2]], [3 * p[1], 4 * p[2]], [5 * p[1], 6 * p[2]]], [0.0, 0.5, 1.0], 1.0)
    dest = Matrix{Float64}(undef, 2, 3)
    pack_nested_sol!(dest, s, false)
    return sum(dest)
end

@testset "Dynamic index of nested Vector across aggregate PHI" begin
    @test Enzyme.gradient(set_runtime_activity(Reverse), nested_vec_phi_loss, [1.0, 2.0])[1] ≈ [9.0, 12.0]
end

# Broadcasting over arrays of structs with an inline field that has padding: the element's
# non-pointer bytes are copied untyped (as `[N x i64]` / through SROA stack slots), and the
# element offset `(i - 1) * sizeof(T)` is folded to `add (mul %i, sizeof(T)), -sizeof(T)`.
struct InlinePaddedSp
    d::Int
    dual::Bool
end
struct InlineDataSp
    d::Int
    e::Int
end
struct VecWithInline{S}
    data::Vector{Float64}
    sp::S
end
inline_same(t::VecWithInline) = VecWithInline(copy(t.data), t.sp)
inline_reorder(t::VecWithInline) = VecWithInline(copy(t.data), (t.sp[end], Base.front(t.sp)...))
inline_val(t::VecWithInline) = sum(abs2, t.data)
inline_pairval(p) = inline_val(p[1]) + inline_val(p[2])
inline_same_pair(p) = inline_same.(p)

@testset "Broadcast over structs with an inline padded field" begin
    sps = (
        InlinePaddedSp(2, true),
        InlineDataSp(2, 3),
        (InlinePaddedSp(1, true), InlinePaddedSp(2, false), InlinePaddedSp(3, true)),
        (InlineDataSp(1, 2), InlineDataSp(3, 4)),
    )
    @testset "$(typeof(sp)) $dims" for sp in sps, dims in ((4,), (2, 3))
        fs = Any[
            x -> sum(inline_val, inline_same.(x)),
            x -> sum(inline_val, map(inline_same, x)),
            x -> sum(inline_val, [inline_same(t) for t in x]),
        ]
        if sp isa Tuple
            push!(fs, x -> sum(inline_val, inline_reorder.(x)))
        end
        for f in fs
            x = [VecWithInline(randn(3), sp) for _ in CartesianIndices(dims)]
            dx = Enzyme.make_zero(x)
            autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
            @test all(dt.data ≈ 2 .* t.data for (t, dt) in zip(x, dx))
        end
    end
    @testset "Matrix of tuples" for f in (
            x -> sum(inline_pairval, map(inline_same_pair, x)),
            x -> sum(inline_pairval, inline_same_pair.(x)),
        )
        x = [(VecWithInline(randn(3), InlinePaddedSp(1, true)), VecWithInline(randn(3), InlinePaddedSp(2, false))) for _ in 1:2, _ in 1:2]
        dx = Enzyme.make_zero(x)
        autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
        @test all(all(dt.data ≈ 2 .* t.data for (t, dt) in zip(p, dp)) for (p, dp) in zip(x, dx))
    end
end

absint_findall(v) = findall(>(0.5), v)
absint_sortperm(v) = sortperm(v; rev = true)[1:2]
absint_sortperm_inactive(v) = sortperm(v; rev = true)[1:2]
Enzyme.EnzymeRules.inactive(::typeof(absint_sortperm_inactive), args...) = true
@noinline absint_with_ind(pick, v) = (ind = pick(v); (v[ind], ind))
absint_sum_with_ind(pick, v) = sum(absint_with_ind(pick, v)[1])

@testset "Absint return type of julia call returning integer array" begin
    v = [1.0, 0.2, 0.9]
    dv = [1.0, 2.0, 3.0]
    for pick in (absint_findall, absint_sortperm, absint_sortperm_inactive)
        res = autodiff(Forward, absint_with_ind, Duplicated, Const(pick), Duplicated(v, dv))[1]
        @test res[1] ≈ [1.0, 3.0]
        @test res[2] == [1, 3]
        res = autodiff(Forward, absint_with_ind, BatchDuplicated, Const(pick), BatchDuplicated(v, (dv, 2dv)))[1]
        @test res[1][1] ≈ [1.0, 3.0]
        @test res[2][1] ≈ [2.0, 6.0]
        dv2 = zero(v)
        autodiff(Reverse, absint_sum_with_ind, Active, Const(pick), Duplicated(v, dv2))
        @test dv2 ≈ [1.0, 0.0, 1.0]
    end
end

@noinline absint_prep_reshape(x) = (x, reshape(Int32[2, 3], 1, 1, :))
absint_reshape_loss(x) = (r = absint_prep_reshape(x); sum(abs2, r[1]) + sum(r[2]))

@testset "Absint integer array returned next to active argument" begin
    x = [1.0 2.0; 3.0 4.0]
    @test Enzyme.gradient(Reverse, absint_reshape_loss, x)[1] ≈ 2x
end

struct InnerParmAllocartTest
    a::Float64
    b::Float64
    c::Float64
    d::Float64
    e::Float64
    n::Int
end
@noinline innerparm_allocart_use(s::InnerParmAllocartTest) = s.a + s.e
innerparm_allocart_entry(s::InnerParmAllocartTest) = innerparm_allocart_use(s)

@testset "enzymejl_allocart metadata on .innerparm allocas" begin
    Enzyme.Compiler.JuliaContext() do ctx
        entry_fn, mod = Enzyme.Compiler.reflect(
            innerparm_allocart_entry,
            Active,
            Tuple{Active{InnerParmAllocartTest}};
            run_enzyme = false,
            optimize = false,
            second_stage = false,
        )
        innerparms = LLVM.AllocaInst[
            inst for bb in entry_fn.blocks for inst in bb.instructions if
                inst isa LLVM.AllocaInst && endswith(LLVM.name(inst), ".innerparm")
        ]
        @test !isempty(innerparms)
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        for inst in innerparms
            @test haskey(inst.metadata, "enzymejl_allocart")
            legal, T, byref = Enzyme.Compiler.abs_typeof(inst, enzyme_ctx)
            @test legal
            @test T === InnerParmAllocartTest
            @test byref == GPUCompiler.MUT_REF
        end
    end
end

mutable struct NonSretInactiveHandle
    handle::Ptr{Cvoid}
end
Enzyme.EnzymeRules.inactive_type(::Type{NonSretInactiveHandle}) = true

mutable struct NonSretMixedTLS
    idx::Int32
    handles::Vector{Union{Nothing, NonSretInactiveHandle}}
    active_bufs::Vector{Any}
end

@noinline function get_non_sret_mixed_tls()
    tls = task_local_storage()
    if haskey(tls, :ENZYME_TEST_NON_SRET_MIXED_TLS)
        return tls[:ENZYME_TEST_NON_SRET_MIXED_TLS]::NonSretMixedTLS
    else
        st = NonSretMixedTLS(Int32(0), Union{Nothing, NonSretInactiveHandle}[nothing], Any[])
        tls[:ENZYME_TEST_NON_SRET_MIXED_TLS] = st
        return st
    end
end

@noinline function make_non_sret_handle(st::NonSretMixedTLS)
    return NonSretInactiveHandle(Ptr{Cvoid}(Int(st.idx)))
end
Enzyme.EnzymeRules.inactive_noinl(::typeof(make_non_sret_handle), args...) = nothing

@noinline function non_sret_active_op(x::Vector{Float64}, y::Vector{Float64}; handle = nothing)
    x[1] = y[1] * 2.0
    return nothing
end
Enzyme.EnzymeRules.inactive_kwarg(
    ::typeof(non_sret_active_op), ::Vector{Float64}, ::Vector{Float64}; kwargs...
) = nothing

function non_sret_mixed_tls_caller(x::Vector{Float64}, y::Vector{Float64})
    st = get_non_sret_mixed_tls()
    i = st.idx + 1
    h = if st.handles[i] === nothing
        st.handles[i] = make_non_sret_handle(st)
    else
        st.handles[i]::NonSretInactiveHandle
    end
    non_sret_active_op(x, y; handle = h)
    return nothing
end

@testset "abs_typeof on non-sret CallInst returns" begin
    x = [0.0]
    dx = [0.0]
    y = [3.0]
    dy = [1.0]
    autodiff(Forward, non_sret_mixed_tls_caller, Duplicated(x, dx), Duplicated(y, dy))
    @test x == [6.0]
    @test dx == [2.0]

    x = [0.0]
    dx = [1.0]
    y = [3.0]
    dy = [0.0]
    autodiff(Reverse, non_sret_mixed_tls_caller, Duplicated(x, dx), Duplicated(y, dy))
    @test dy == [2.0]
end

struct AbsIntNthFieldBox
    x::Float64
end

mutable struct AbsIntNthFieldMutBox
    x::Float64
end

@testset "absint and abs_typeof on jl_get_nth_field_checked" begin
    LLVM.Context() do ctx
        mod = LLVM.Module("nthfield_test")
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, 10)
        T_i64 = LLVM.Int64Type()
        nth_fn = LLVM.Function(mod, "ijl_get_nth_field_checked", LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_i64]))
        f = LLVM.Function(mod, "entry", LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue]))
        bb = LLVM.BasicBlock(f, "entry")
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        tup = (AbsIntNthFieldBox(1.5), AbsIntNthFieldMutBox(2.5))
        gv_tup = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_inserted\$1", 10)
        enzyme_ctx.inserted_values["inserted\$1"] = tup

        gv_mut = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_inserted\$2", 10)
        enzyme_ctx.inserted_values["inserted\$2"] = AbsIntNthFieldMutBox(3.5)

        c0, c1, c_oob, c_mut = LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(bb))
            ft = LLVM.function_type(nth_fn)
            c0 = LLVM.call!(B, ft, nth_fn, [gv_tup, LLVM.ConstantInt(T_i64, 0)])
            c1 = LLVM.call!(B, ft, nth_fn, [gv_tup, LLVM.ConstantInt(T_i64, 1)])
            c_oob = LLVM.call!(B, ft, nth_fn, [gv_tup, LLVM.ConstantInt(T_i64, 5)])
            c_mut = LLVM.call!(B, ft, nth_fn, [gv_mut, LLVM.ConstantInt(T_i64, 0)])
            LLVM.ret!(B)
            (c0, c1, c_oob, c_mut)
        end

        legal, val = Enzyme.Compiler.absint(c0, enzyme_ctx)
        @test legal && val === AbsIntNthFieldBox(1.5)
        legal, T, byref = Enzyme.Compiler.abs_typeof(c0, enzyme_ctx)
        @test legal && T === AbsIntNthFieldBox && byref == GPUCompiler.BITS_REF

        legal, val = Enzyme.Compiler.absint(c1, enzyme_ctx)
        @test legal && val === tup[2]
        legal, T, byref = Enzyme.Compiler.abs_typeof(c1, enzyme_ctx)
        @test legal && T === AbsIntNthFieldMutBox && byref == GPUCompiler.MUT_REF

        @test !Enzyme.Compiler.absint(c_oob, enzyme_ctx)[1]
        @test !Enzyme.Compiler.abs_typeof(c_oob, enzyme_ctx)[1]

        # Mutable container: absint must not fold the field value, but abs_typeof still knows the field type.
        @test !Enzyme.Compiler.absint(c_mut, enzyme_ctx)[1]
        legal, T, byref = Enzyme.Compiler.abs_typeof(c_mut, enzyme_ctx)
        @test legal && T === Float64 && byref == GPUCompiler.BITS_REF

        LLVM.dispose(mod)
    end
end

@testset "absint and abs_typeof on jl_f_apply_type and jl_f_has_free_typevars" begin
    LLVM.Context() do ctx
        mod = LLVM.Module("apply_type_test")
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, 10)
        T_fnptr = LLVM.PointerType(LLVM.FunctionType(T_prjlvalue, [T_prjlvalue]; vararg = true))
        julia_call = LLVM.Function(mod, "julia.call", LLVM.FunctionType(T_prjlvalue, [T_fnptr, T_prjlvalue]; vararg = true))
        apply_type_fn = LLVM.Function(mod, "jl_f_apply_type", LLVM.FunctionType(T_prjlvalue, [T_prjlvalue]; vararg = true))
        has_free_tv_fn = LLVM.Function(mod, "jl_f_has_free_typevars", LLVM.FunctionType(T_prjlvalue, [T_prjlvalue]; vararg = true))
        f = LLVM.Function(mod, "entry", LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue]))
        unknown = only(f.parameters)
        bb = LLVM.BasicBlock(f, "entry")
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())

        function add_inserted(idx, val)
            gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_inserted\$$idx", 10)
            enzyme_ctx.inserted_values["inserted\$$idx"] = val
            return gv
        end

        gv_vec = add_inserted(1, Vector)
        gv_f64 = add_inserted(2, Float64)
        gv_va = add_inserted(3, Vararg)
        gv_union = add_inserted(4, Union)
        gv_intval = add_inserted(5, 1)
        gv_free_tv = add_inserted(6, Vector{TypeVar(:T)})
        @static if isdefined(Core, :TypeEgal)
            gv_typeegal = add_inserted(7, Core.TypeEgal)
        end

        null_ptr = LLVM.null(T_prjlvalue)
        jc_ft = LLVM.function_type(julia_call)

        calls = LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(bb))
            c_vec_exact = LLVM.call!(B, jc_ft, julia_call, [apply_type_fn, null_ptr, gv_vec, gv_f64])
            c_vec_unknown = LLVM.call!(B, jc_ft, julia_call, [apply_type_fn, null_ptr, gv_vec, unknown])
            c_va_unknown = LLVM.call!(B, jc_ft, julia_call, [apply_type_fn, null_ptr, gv_va, unknown])
            c_union_unknown = LLVM.call!(B, jc_ft, julia_call, [apply_type_fn, null_ptr, gv_union, unknown])
            c_has_free = LLVM.call!(B, jc_ft, julia_call, [has_free_tv_fn, null_ptr, unknown])
            te_calls = @static if isdefined(Core, :TypeEgal)
                (
                    exact = LLVM.call!(B, jc_ft, julia_call, [apply_type_fn, null_ptr, gv_typeegal, gv_f64]),
                    unknown = LLVM.call!(B, jc_ft, julia_call, [apply_type_fn, null_ptr, gv_typeegal, unknown]),
                    nested_partial = LLVM.call!(B, jc_ft, julia_call, [apply_type_fn, null_ptr, gv_typeegal, c_vec_unknown]),
                    free_tv = LLVM.call!(B, jc_ft, julia_call, [apply_type_fn, null_ptr, gv_typeegal, gv_free_tv]),
                    non_type = LLVM.call!(B, jc_ft, julia_call, [apply_type_fn, null_ptr, gv_typeegal, gv_intval]),
                    bad_arity = LLVM.call!(B, jc_ft, julia_call, [apply_type_fn, null_ptr, gv_typeegal, gv_f64, gv_f64]),
                )
            else
                nothing
            end
            LLVM.ret!(B)
            (; c_vec_exact, c_vec_unknown, c_va_unknown, c_union_unknown, c_has_free, te_calls)
        end

        @test Enzyme.Compiler.absint(calls.c_vec_exact, enzyme_ctx, false) == (true, Vector{Float64})
        @test Enzyme.Compiler.abs_typeof(calls.c_vec_exact, enzyme_ctx, false) == (true, Core.Typeof(Vector{Float64}), GPUCompiler.BITS_REF)
        @test Enzyme.Compiler.abs_typeof(calls.c_vec_exact, enzyme_ctx, true) == (true, Core.Typeof(Vector{Float64}), GPUCompiler.BITS_REF)

        @test Enzyme.Compiler.absint(calls.c_vec_unknown, enzyme_ctx, false) == (false, nothing)
        @test Enzyme.Compiler.absint(calls.c_vec_unknown, enzyme_ctx, true) == (true, Vector)
        @test Enzyme.Compiler.abs_typeof(calls.c_vec_unknown, enzyme_ctx, false) == (false, nothing, nothing)
        @test Enzyme.Compiler.abs_typeof(calls.c_vec_unknown, enzyme_ctx, true) == (true, Type, GPUCompiler.BITS_REF)

        @test Enzyme.Compiler.abs_typeof(calls.c_va_unknown, enzyme_ctx, true) == (true, Core.TypeofVararg, GPUCompiler.BITS_REF)
        @test Enzyme.Compiler.abs_typeof(calls.c_union_unknown, enzyme_ctx, true) == (true, Union{Type, TypeVar}, GPUCompiler.BITS_REF)
        @test Enzyme.Compiler.abs_typeof(calls.c_has_free, enzyme_ctx, false) == (true, Bool, GPUCompiler.MUT_REF)

        @static if isdefined(Core, :TypeEgal)
            te = calls.te_calls
            @test Enzyme.Compiler.absint(te.exact, enzyme_ctx, false) == (true, Core.TypeEgal{Float64})
            @test Enzyme.Compiler.absint(te.exact, enzyme_ctx, true) == (true, Core.TypeEgal{Float64})
            @test Enzyme.Compiler.abs_typeof(te.exact, enzyme_ctx, false) == (true, Core.TypeEgal{Core.TypeEgal{Float64}}, GPUCompiler.BITS_REF)
            @test Enzyme.Compiler.abs_typeof(te.exact, enzyme_ctx, true) == (true, Core.TypeEgal{Core.TypeEgal{Float64}}, GPUCompiler.BITS_REF)

            @test Enzyme.Compiler.absint(te.unknown, enzyme_ctx, false) == (false, nothing)
            @test Enzyme.Compiler.absint(te.unknown, enzyme_ctx, true) == (true, Type)
            @test Enzyme.Compiler.abs_typeof(te.unknown, enzyme_ctx, false) == (false, nothing, nothing)
            @test Enzyme.Compiler.abs_typeof(te.unknown, enzyme_ctx, true) == (true, Type, GPUCompiler.BITS_REF)

            @test Enzyme.Compiler.absint(te.nested_partial, enzyme_ctx, false) == (false, nothing)
            @test Enzyme.Compiler.absint(te.nested_partial, enzyme_ctx, true) == (true, Type)
            @test Enzyme.Compiler.abs_typeof(te.nested_partial, enzyme_ctx, true) == (true, Type, GPUCompiler.BITS_REF)

            for invalid in (te.free_tv, te.non_type, te.bad_arity)
                @test Enzyme.Compiler.absint(invalid, enzyme_ctx, false) == (false, nothing)
                @test Enzyme.Compiler.absint(invalid, enzyme_ctx, true) == (false, nothing)
            end
        end

        LLVM.dispose(mod)
    end
end

function absint_dynamic_typeof_dt(r::Ref{DataType}, x::Float64)
    T = Core.Typeof(r[])
    return T === Core.Typeof(Float64) ? 2.0 * x : 3.0 * x
end

function absint_dynamic_typeof_any(r::Ref{Any}, x::Float64)
    T = Core.Typeof(r[])
    return T === Core.Typeof(Float64) ? 2.0 * x : 3.0 * x
end

@testset "Dynamic Core.Typeof differentiation" begin
    @test autodiff(Reverse, absint_dynamic_typeof_dt, Active, Const(Ref{DataType}(Float64)), Active(3.0)) == ((nothing, 2.0),)
    @test autodiff(Reverse, absint_dynamic_typeof_dt, Active, Const(Ref{DataType}(Int)), Active(3.0)) == ((nothing, 3.0),)
    @test autodiff(set_runtime_activity(Reverse), absint_dynamic_typeof_dt, Active, Const(Ref{DataType}(Float64)), Active(3.0)) == ((nothing, 2.0),)
    @test autodiff(Forward, absint_dynamic_typeof_dt, Const(Ref{DataType}(Float64)), Duplicated(3.0, 1.0)) == (2.0,)
    @test autodiff(Forward, absint_dynamic_typeof_dt, Const(Ref{DataType}(Int)), Duplicated(3.0, 1.0)) == (3.0,)

    @test autodiff(Reverse, absint_dynamic_typeof_any, Active, Const(Ref{Any}(Float64)), Active(3.0)) == ((nothing, 2.0),)
    @test autodiff(Reverse, absint_dynamic_typeof_any, Active, Const(Ref{Any}(Int)), Active(3.0)) == ((nothing, 3.0),)
    @test autodiff(Reverse, absint_dynamic_typeof_any, Active, Const(Ref{Any}(1.5)), Active(3.0)) == ((nothing, 3.0),)
    @test autodiff(Forward, absint_dynamic_typeof_any, Const(Ref{Any}(Float64)), Duplicated(3.0, 1.0)) == (2.0,)
end

struct AbsintBigSrc
    head::NTuple{64, Float64}
    tail_vec::Vector{Float64}
    tail_int::Int
end

function absint_apply_template(src, template)
    if template isa UnitRange{Int}
        return collect(src.head[template])
    elseif template isa Val{:vec}
        return src.tail_vec .+ src.tail_int
    else
        throw(MethodError(absint_apply_template, (src, template)))
    end
end

function absint_bigsrc_loss(t)
    src = AbsintBigSrc(Tuple(t[1] .* collect(1:64)), [2.0 * t[1]], length(t))
    return sum(mapreduce(Base.Fix1(absint_apply_template, src), vcat, (1:4, Val(:vec))))
end

function absint_bigsrc_direct_loss(t)
    src = AbsintBigSrc(Tuple(t[1] .* collect(1:64)), [2.0 * t[1]], length(t))
    return src.head[1] + src.head[4] + src.tail_vec[1] + src.tail_int
end

# Exceeds Julia's default `max_methods` (3), so Julia infers `Any` for `Any` input.
absint_many_f64(x::Int) = Float64(x)
absint_many_f64(x::Float64) = x
absint_many_f64(x::Float32) = Float64(x)
absint_many_f64(x::Int32) = Float64(x)
absint_many_f64(x::UInt8) = Float64(x)

absint_one_f64(x) = Float64(x)::Float64
@inline absint_hide_callee(x) = Base.inferencebarrier(x)

function absint_dyn_setindex_float64(z::Vector{Float64}, out::Vector{Float32})
    @inbounds out[1] = Float64(Base.inferencebarrier(z[1]))
    return nothing
end

function absint_dyn_setindex_many(z::Vector{Float64}, out::Vector{Float32})
    @inbounds out[1] = absint_many_f64(Base.inferencebarrier(z[1]))
    return nothing
end

function absint_dyn_setindex_hidden(z::Vector{Float64}, out::Vector{Float32})
    f = absint_hide_callee(absint_one_f64)
    @inbounds out[1] = f(z[1])
    return nothing
end

@noinline function absint_dyn_store_f32!(out::Vector{Float32}, @nospecialize(y))
    @inbounds out[1] = y
    return nothing
end

function absint_dyn_interproc_arg(z::Vector{Float64}, out::Vector{Float32})
    f = absint_hide_callee(absint_one_f64)
    absint_dyn_store_f32!(out, f(z[1]))
    return nothing
end

@noinline function absint_dyn_return_any(x::Float64)
    f = absint_hide_callee(absint_one_f64)
    return f(x)
end

function absint_dyn_interproc_ret(z::Vector{Float64}, out::Vector{Float32})
    @inbounds out[1] = absint_dyn_return_any(z[1])
    return nothing
end

absint_dyn_inval_fn(x) = 1
@noinline absint_dyn_add_out!(out::Vector{Float64}, y) = (@inbounds out[1] += y; nothing)
function absint_dyn_inval_caller(z::Vector{Float64}, out::Vector{Float64})
    f = absint_hide_callee(absint_dyn_inval_fn)
    absint_dyn_add_out!(out, f(z[1]))
    return nothing
end

@testset "Absint return type of dynamic calls with a constant callee" begin
    # `AbsintBigSrc(...)` is dispatched dynamically since `Tuple(...)` has no
    # inferable length; inference proves its concrete return type so fields past
    # `MaxTypeOffset` (such as `tail_int` at offset 520) are typed from its layout.
    @test Enzyme.gradient(set_runtime_activity(Reverse), Const(absint_bigsrc_loss), [0.5])[1] ≈ [12.0]
    @test Enzyme.gradient(set_runtime_activity(Forward), Const(absint_bigsrc_direct_loss), [0.5])[1] ≈ [7.0]
    @test Enzyme.gradient(set_runtime_activity(Reverse), Const(absint_bigsrc_direct_loss), [0.5])[1] ≈ [7.0]

    # Dynamic calls whose result is wider in Julia's own IR (`> max_methods`,
    # LLVM-only constant callee, or `Any`-typed interprocedural call/return)
    # must not be over-typed into contradicting dead union-split paths.
    for fn in (
            absint_dyn_setindex_float64,
            absint_dyn_setindex_many,
            absint_dyn_setindex_hidden,
            absint_dyn_interproc_arg,
            absint_dyn_interproc_ret,
        )
        z = [2.0]
        dz = [0.0]
        out = Float32[0]
        dout = Float32[1]
        autodiff(Reverse, fn, Const, Duplicated(z, dz), Duplicated(out, dout))
        @test dz ≈ [1.0]
    end

    # Adding a new method must invalidate a thunk that relied on inferring a
    # dynamic call's concrete return type.
    let z = [3.0], dz = [0.0], out = [0.0], dout = [1.0]
        autodiff(set_runtime_activity(Reverse), absint_dyn_inval_caller, Const, Duplicated(z, dz), Duplicated(out, dout))
        @test out == [1.0]
        @test dz == [0.0]
    end
    @eval absint_dyn_inval_fn(x::Float64) = 2.0 * x
    let z = [3.0], dz = [0.0], out = [0.0], dout = [1.0]
        autodiff(set_runtime_activity(Reverse), absint_dyn_inval_caller, Const, Duplicated(z, dz), Duplicated(out, dout))
        @test out == [6.0]
        @test dz ≈ [2.0]
    end

    # Direct unit checks on `abs_typeof` for `julia.call` and `callconv == 37`.
    LLVM.Context() do ctx
        mod = LLVM.Module("dyn_call_rt_test")
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, 10)
        T_fnptr = LLVM.PointerType(LLVM.FunctionType(T_prjlvalue, [T_prjlvalue]; vararg = true))
        julia_call = LLVM.Function(mod, "julia.call", LLVM.FunctionType(T_prjlvalue, [T_fnptr, T_prjlvalue]; vararg = true))
        apply_generic = LLVM.Function(mod, "ijl_apply_generic", LLVM.FunctionType(T_prjlvalue, [T_prjlvalue]; vararg = true))
        jl_typeof = LLVM.Function(mod, "julia.typeof", LLVM.FunctionType(T_prjlvalue, [T_prjlvalue]))
        f = LLVM.Function(mod, "entry", LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue]))
        unknown = only(f.parameters)
        bb = LLVM.BasicBlock(f, "entry")

        world = Base.get_world_counter()
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(world)
        enzyme_ctx.interp = Enzyme.Compiler.primal_interp_world(Reverse, world)

        function add_inserted(idx, val)
            gv = LLVM.GlobalVariable(mod, T_jlvalue, "ejl_inserted\$$idx", 10)
            enzyme_ctx.inserted_values["inserted\$$idx"] = val
            return gv
        end

        gv_bigsrc = add_inserted(1, AbsintBigSrc)
        gv_f64 = add_inserted(2, Float64)
        gv_len = add_inserted(3, length)
        gv_typeof = add_inserted(4, typeof)
        gv_one = add_inserted(5, absint_one_f64)

        jc_ft = LLVM.function_type(julia_call)
        ag_ft = LLVM.function_type(apply_generic)
        to_ft = LLVM.function_type(jl_typeof)

        calls = LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(bb))
            c_bigsrc = LLVM.call!(B, jc_ft, julia_call, [apply_generic, gv_bigsrc, unknown, unknown, unknown])
            c_cc37 = LLVM.call!(B, ag_ft, apply_generic, [gv_bigsrc, unknown, unknown, unknown])
            c_cc37.callconv = 37
            c_f64 = LLVM.call!(B, jc_ft, julia_call, [apply_generic, gv_f64, unknown])
            c_len = LLVM.call!(B, jc_ft, julia_call, [apply_generic, gv_len, unknown])
            c_typeof = LLVM.call!(B, jc_ft, julia_call, [apply_generic, gv_typeof, unknown])
            c_checked = LLVM.call!(B, jc_ft, julia_call, [apply_generic, gv_one, unknown])
            LLVM.call!(B, to_ft, jl_typeof, [c_checked])
            LLVM.ret!(B)
            (; c_bigsrc, c_cc37, c_f64, c_len, c_typeof, c_checked)
        end

        @test Enzyme.Compiler.abs_typeof(calls.c_bigsrc, enzyme_ctx) == (true, AbsintBigSrc, GPUCompiler.MUT_REF)
        @test Enzyme.Compiler.abs_typeof(calls.c_cc37, enzyme_ctx) == (true, AbsintBigSrc, GPUCompiler.MUT_REF)
        @test Enzyme.Compiler.abs_typeof(calls.c_f64, enzyme_ctx) == (false, nothing, nothing)
        @test Enzyme.Compiler.abs_typeof(calls.c_len, enzyme_ctx) == (false, nothing, nothing)
        @test Enzyme.Compiler.abs_typeof(calls.c_typeof, enzyme_ctx) == (false, nothing, nothing)
        @test Enzyme.Compiler.abs_typeof(calls.c_checked, enzyme_ctx) == (false, nothing, nothing)
        @test !isempty(enzyme_ctx.edges)

        LLVM.dispose(mod)
    end
end
