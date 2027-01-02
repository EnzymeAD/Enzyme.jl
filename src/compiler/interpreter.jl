module Interpreter
import Enzyme: API
using Core.Compiler:
    AbstractInterpreter,
    InferenceResult,
    InferenceParams,
    InferenceState,
    OptimizationParams,
    MethodInstance
using GPUCompiler: @safe_debug
using GPUCompiler
if VERSION < v"1.11.0-DEV.1552"
    using GPUCompiler: CodeCache, @safe_debug
    using Core.Compiler: WorldView
end
const HAS_INTEGRATED_CACHE = VERSION >= v"1.11.0-DEV.1552"

import ..Enzyme
import ..EnzymeRules
import ..cached_has_frule, ..cached_has_rrule, ..cached_is_inactive, ..cached_is_inactive_noinl, ..cached_has_attribute_preserving_rule, ..method_tables

@static if VERSION ≥ v"1.11.0-DEV.1498"
    import Core.Compiler: get_inference_world
    using Base: get_world_counter
else
    import Core.Compiler: get_world_counter, get_world_counter as get_inference_world
end

function rule_backedge_holder end

function rule_backedge_holder_generator(world::UInt, source, self, ft::Type)
    @nospecialize

    code = Any[Core.Compiler.ReturnNode(world)]
    ci = Core.Compiler.create_fresh_codeinfo(rule_backedge_holder, source, world, Core.svec(Symbol("#self#"), :ft), code)

    edges = Any[]

    if ft == typeof(EnzymeRules.augmented_primal)
        sig = Tuple{typeof(EnzymeRules.augmented_primal), <:RevConfig, <:Annotation, Type{<:Annotation}, Vararg{Annotation}}
    elseif ft == typeof(EnzymeRules.forward)
        sig = Tuple{typeof(EnzymeRules.forward), <:FwdConfig, <:Annotation, Type{<:Annotation}, Vararg{Annotation}}
    else
        sig = Tuple{typeof(EnzymeRules.inactive), Vararg{Annotation}}
    end
    add_edge!(edges, sig)

    ci.edges = edges

    return ci
end

@eval Base.@assume_effects :removable :foldable :nothrow @inline function rule_backedge_holder(ft)
    # `@assume_effects` and `@inline` add their tags to the first `:meta` of the body. If that
    # is the `generated_only` meta, Julia 1.14.0-beta2 does not see it and uses the empty
    # fallback body (fixed by JuliaLang/julia#65531). This empty `:meta` takes the tags.
    $(Expr(:meta))
    $(Expr(:meta, :generated_only))
    $(Expr(:meta, :generated, rule_backedge_holder_generator))
end

# Concrete wrapper around an arbitrary `Core.Compiler.MethodTableView` so
# `EnzymeInterpreter{T}` stays a single non-MT-parameterized type (avoiding
# duplicate `Core.Compiler` / `Enzyme.Compiler` specializations per backend
# method-table view) while giving `Core.Compiler.findall` and `findsup` concrete
# return types. Without this, having >4 `MethodTableView` subtypes loaded (e.g.
# `GPUCompiler.MethodTableStack`, `CompilerCaching.StackedMethodTable`) causes
# `findall(sig, method_table(interp))` inside `Core.Compiler.find_union_split_method_matches`
# to infer as `Any`, turning `1:length(thismatches)` into `(:)(::Int, ::Real)` ->
# `promote` -> `Base.sametype_error` -> `Base.show(::IO, ::Type)` and invalidating
# `Core.Compiler` + `EnzymeInterpreter` on any `Base.show(::IO, ::Type{T})` definition.
struct EnzymeMethodTableView <: Core.Compiler.MethodTableView
    table::Core.Compiler.MethodTableView
end
EnzymeMethodTableView(view::EnzymeMethodTableView) = view

Core.Compiler.isoverlayed(view::EnzymeMethodTableView)::Bool =
    Core.Compiler.isoverlayed(view.table)::Bool

@static if VERSION >= v"1.14.0-DEV.3088"
    function Core.Compiler.findall(
            @nospecialize(sig::Type),
            view::EnzymeMethodTableView;
            limit::Int = -1,
            include_ambiguous::Bool = false,
        )::Union{Nothing, Core.Compiler.MethodLookupResult}
        return Core.Compiler.findall(sig, view.table; limit, include_ambiguous)::Union{Nothing, Core.Compiler.MethodLookupResult}
    end
elseif HAS_INTEGRATED_CACHE
    function Core.Compiler.findall(
            @nospecialize(sig::Type),
            view::EnzymeMethodTableView;
            limit::Int = -1,
        )::Union{Nothing, Core.Compiler.MethodLookupResult}
        return Core.Compiler.findall(sig, view.table; limit)::Union{Nothing, Core.Compiler.MethodLookupResult}
    end
else
    function Core.Compiler.findall(
            @nospecialize(sig::Type),
            view::EnzymeMethodTableView;
            limit::Int = -1,
        )::Union{Nothing, Core.Compiler.MethodMatchResult}
        return Core.Compiler.findall(sig, view.table; limit)::Union{Nothing, Core.Compiler.MethodMatchResult}
    end
end

@static if HAS_INTEGRATED_CACHE
    function Core.Compiler.findsup(
            @nospecialize(sig::Type),
            view::EnzymeMethodTableView,
        )::Tuple{Union{Core.MethodMatch, Nothing}, Core.Compiler.WorldRange}
        return Core.Compiler.findsup(sig, view.table)::Tuple{Union{Core.MethodMatch, Nothing}, Core.Compiler.WorldRange}
    end
else
    function Core.Compiler.findsup(
            @nospecialize(sig::Type),
            view::EnzymeMethodTableView,
        )::Tuple{Union{Core.MethodMatch, Nothing}, Core.Compiler.WorldRange, Bool}
        return Core.Compiler.findsup(sig, view.table)::Tuple{Union{Core.MethodMatch, Nothing}, Core.Compiler.WorldRange, Bool}
    end
end

method_tables(view::EnzymeMethodTableView) = method_tables(view.table)
@inline Enzyme.has_method(@nospecialize(sig::Type), world::UInt, view::EnzymeMethodTableView) =
    Enzyme.has_method(sig, world, view.table)
@inline Enzyme.lookup_world(
    @nospecialize(sig::Type),
    world::UInt,
    view::EnzymeMethodTableView,
    min_world::Ref{UInt},
    max_world::Ref{UInt},
) = Enzyme.lookup_world(sig, world, view.table, min_world, max_world)

@static if isdefined(GPUCompiler, :method_table_view_world)
    GPUCompiler.method_table_view_world(view::EnzymeMethodTableView) =
        GPUCompiler.method_table_view_world(view.table)
end
@static if isdefined(GPUCompiler, :overlay_tables)
    GPUCompiler.overlay_tables(view::EnzymeMethodTableView) =
        GPUCompiler.overlay_tables(view.table)
end

struct EnzymeInterpreter{T} <: AbstractInterpreter
    @static if HAS_INTEGRATED_CACHE
        token::Any
    else
        code_cache::CodeCache
    end
    method_table::EnzymeMethodTableView

    # Cache of inference results for this particular interpreter
    local_cache::@static if isdefined(Core.Compiler, :InferenceCache)
        Core.Compiler.InferenceCache
    else
        Vector{InferenceResult}
    end
    # The world age we're working inside of
    world::UInt

    # Parameters for inference and optimization
    inf_params::InferenceParams
    opt_params::OptimizationParams

    forward_rules::Bool
    reverse_rules::Bool
    inactive_rules::Bool
    broadcast_rewrite::Bool

    # When false, leave the check for within_autodiff to the handler.
    within_autodiff_rewrite::Bool

    # When true (host JIT on Julia 1.12+ with GPUCompiler 2), do not infer a function
    # that has a forward, reverse, or inactive rule and that Julia calls rather than
    # inlines: give it a stub `CodeInstance` instead (see `try_stub_custom_rule`). Derived
    # from the `EnzymeCacheToken` so the interpreter and its cache partition cannot
    # disagree.
    stub_custom_rules::Bool

    handler::T
end

const SigCacheLock = ReentrantLock()
const InterpreterLock = ReentrantLock()
const SigCache = Dict{Tuple, Dict{UInt, Base.IdSet{Type}}}()
function get_rule_signatures(f, TT, world)
    subdict = lock(SigCacheLock) do
        if haskey(SigCache, (f, TT))
            SigCache[(f, TT)]
        else
            tmp = Dict{UInt, Base.IdSet{Type}}()
            SigCache[(f, TT)] = tmp
            tmp
        end
    end

    return lock(SigCacheLock) do
        if haskey(subdict, world)
            return subdict[world]
        end

        fwdrules_meths = Base._methods(f, TT, -1, world)::Vector
        sigs = Type[]
        for rule in fwdrules_meths
            push!(sigs, (rule::Core.MethodMatch).method.sig)
        end
        result = Base.IdSet{Type}(sigs)

        subdict[world] = result
        return result
    end
end

# Whether the rules an interpreter uses (`nothing`: it uses none of this kind) are other than
# those the results in its cache were made with (`nothing`: none were yet).
rules_changed(rules, last) = rules !== nothing && last !== nothing && !rule_sigs_equal(rules, last)

function rule_sigs_equal(a, b)
    if length(a) != length(b)
        return false
    end
    for v in a
        if v in b
            continue
        end
        return false
    end
    return true
end

# Before Julia 1.11: for each private inference cache, the rules (forward, reverse, inactive)
# its results were made with.
const LastRuleWorlds = IdDict{Any, Any}()

function token_stub_custom_rules(@nospecialize(cache_or_token))::Bool
    return @static if HAS_INTEGRATED_CACHE
        cache_or_token isa Enzyme.Compiler.EnzymeCacheToken && cache_or_token.stub_custom_rules
    else
        false
    end
end

function EnzymeInterpreter(
        cache_or_token,
        mt::Union{Nothing, Core.MethodTable, Core.Compiler.MethodTableView},
        world::UInt,
        forward_rules::Bool,
        reverse_rules::Bool,
        inactive_rules::Bool,
        broadcast_rewrite::Bool = true,
        within_autodiff_rewrite::Bool = true,
        handler = nothing,
    )
    @assert world <= Base.get_world_counter()

    parms = @static if VERSION >= v"1.12.0-DEV.1017"
        InferenceParams()
    else
        InferenceParams(; unoptimize_throw_blocks = false)
    end

    @static if HAS_INTEGRATED_CACHE

    else
        fwdrules = if forward_rules
            get_rule_signatures(EnzymeRules.forward, Tuple{<:FwdConfig, <:Annotation, Type{<:Annotation}, Vararg{Annotation}}, world)
        else
            nothing
        end

        revrules = if reverse_rules
            get_rule_signatures(EnzymeRules.augmented_primal, Tuple{<:RevConfig, <:Annotation, Type{<:Annotation}, Vararg{Annotation}}, world)
        else
            nothing
        end

        inarules = if inactive_rules
            get_rule_signatures(EnzymeRules.inactive, Tuple{Vararg{Any}}, world)
        else
            nothing
        end

        cache_or_token = cache_or_token::CodeCache
        # The inference results in the cache were made with the rules of `last`: they are
        # of no use with other rules. Each cache has its own `last`: the forward and the
        # reverse mode caches both depend on the `inactive` rules, and emptying the one
        # that asks first must not make the other look current.
        Base.@lock InterpreterLock begin
            last = get(LastRuleWorlds, cache_or_token, (nothing, nothing, nothing))
            if rules_changed(fwdrules, last[1]) || rules_changed(revrules, last[2]) || rules_changed(inarules, last[3])
                Base.empty!(cache_or_token)
            end
            LastRuleWorlds[cache_or_token] = (
                fwdrules === nothing ? last[1] : fwdrules,
                revrules === nothing ? last[2] : revrules,
                inarules === nothing ? last[3] : inarules,
            )
        end
    end

    # accept a method table view as is, e.g. from `GPUCompiler.method_table_view`, which a
    # back-end may use to stack several method tables
    if mt === nothing
        mt = Core.Compiler.InternalMethodTable(world)
    elseif mt isa Core.MethodTable
        mt = Core.Compiler.OverlayMethodTable(world, mt)
    end
    mt = EnzymeMethodTableView(mt)

    return EnzymeInterpreter(
        cache_or_token,
        mt,

        # Initially empty cache
        (
            @static if isdefined(Core.Compiler, :InferenceCache)
                Core.Compiler.InferenceCache()
            else
                Vector{InferenceResult}()
            end
        ),

        # world age counter
        world,

        # parameters for inference and optimization
        parms,
        OptimizationParams(),
        forward_rules::Bool,
        reverse_rules::Bool,
        inactive_rules::Bool,
        broadcast_rewrite::Bool,
        within_autodiff_rewrite::Bool,
        token_stub_custom_rules(cache_or_token),
        handler
    )
end

EnzymeInterpreter(
    cache_or_token,
    mt::Union{Nothing, Core.MethodTable, Core.Compiler.MethodTableView},
    world::UInt,
    mode::API.CDerivativeMode,
    inactive_rules::Bool,
    broadcast_rewrite::Bool = true,
    within_autodiff_rewrite::Bool = true,
    handler = nothing,
) = EnzymeInterpreter(cache_or_token, mt, world, mode == API.DEM_ForwardMode, mode == API.DEM_ReverseModeCombined || mode == API.DEM_ReverseModePrimal || mode == API.DEM_ReverseModeGradient, inactive_rules, broadcast_rewrite, within_autodiff_rewrite, handler)

function EnzymeInterpreter(
        interp::EnzymeInterpreter;
        cache_or_token = (
            @static if HAS_INTEGRATED_CACHE
                interp.token
            else
                interp.code_cache
            end
        ),
        mt = interp.method_table,
        local_cache = interp.local_cache,
        world = interp.world,
        inf_params = interp.inf_params,
        opt_params = interp.opt_params,
        forward_rules = interp.forward_rules,
        reverse_rules = interp.reverse_rules,
        inactive_rules = interp.inactive_rules,
        broadcast_rewrite = interp.broadcast_rewrite,
        within_autodiff_rewrite = interp.within_autodiff_rewrite,
        handler = interp.handler
    )
    return EnzymeInterpreter(
        cache_or_token,
        EnzymeMethodTableView(mt),
        local_cache,
        world,
        inf_params,
        opt_params,
        forward_rules,
        reverse_rules,
        inactive_rules,
        broadcast_rewrite,
        within_autodiff_rewrite,
        token_stub_custom_rules(cache_or_token),
        handler
    )
end

Core.Compiler.InferenceParams(@nospecialize(interp::EnzymeInterpreter)) = interp.inf_params
Core.Compiler.OptimizationParams(@nospecialize(interp::EnzymeInterpreter)) = interp.opt_params
get_inference_world(@nospecialize(interp::EnzymeInterpreter)) = interp.world
Core.Compiler.get_inference_cache(@nospecialize(interp::EnzymeInterpreter)) = interp.local_cache

@static if HAS_INTEGRATED_CACHE
    Core.Compiler.cache_owner(@nospecialize(interp::EnzymeInterpreter)) = interp.token
else
    Core.Compiler.code_cache(@nospecialize(interp::EnzymeInterpreter)) =
        WorldView(interp.code_cache, interp.world)
end

# No need to do any locking since we're not putting our results into the runtime cache
Core.Compiler.lock_mi_inference(@nospecialize(::EnzymeInterpreter), ::MethodInstance) = nothing
Core.Compiler.unlock_mi_inference(@nospecialize(::EnzymeInterpreter), ::MethodInstance) = nothing

Core.Compiler.may_optimize(@nospecialize(::EnzymeInterpreter)) = true
Core.Compiler.may_compress(@nospecialize(::EnzymeInterpreter)) = true
# Before Julia 1.12.0-DEV.1823, codegen looks up callees in our cache itself and
# re-infers discarded ones with NativeInterpreter (bypassing our interpreter).
# From 1.12.0-DEV.1823 onward, GPUCompiler/CompilerCaching recovers discarded
# non-inlineable sources by re-inferring them at top level with our interpreter,
# which avoids retaining cycle-limited inference trees (e.g. nested `_foldl_impl`).
Core.Compiler.may_discard_trees(@nospecialize(::EnzymeInterpreter)) = VERSION >= v"1.12.0-DEV.1823"
if isdefined(Core.Compiler, :verbose_stmt_inf)
    Core.Compiler.verbose_stmt_info(@nospecialize(::EnzymeInterpreter)) = false
end

Core.Compiler.method_table(@nospecialize(interp::EnzymeInterpreter)) = interp.method_table

@static if isdefined(Core.Compiler, :handle_task_call!)
    # On Julia 1.14, the inliner can add a third argument to a `Core._task` call: the
    # `CodeInstance` that the task invokes. The owner of that `CodeInstance` is the Enzyme
    # cache. Enzyme does not add its code to the JIT of Julia, thus the runtime cannot invoke
    # it, and the task fails with `Failed to invoke or compile external codeinst`.
    # Do not add the argument. The task then calls its function by dynamic dispatch.
    Core.Compiler.handle_task_call!(
        ::Core.Compiler.IRCode,
        ::Int,
        ::Expr,
        ::Core.Compiler.TaskCallInfo,
        ::Core.Compiler.InliningState{<:EnzymeInterpreter},
    ) = nothing
end

function is_alwaysinline_func(@nospecialize(TT))::Bool
    isa(TT, DataType) || return false
    @static if VERSION ≥ v"1.11-"
        if !isempty(TT.parameters) && TT.parameters[1] === typeof(Core.memoryref)
            return true
        end
    end
    return false
end

function is_primitive_func(@nospecialize(TT))::Bool
    isa(TT, DataType) || return false
    ft = TT.parameters[1]
    if ft == typeof(Enzyme.pmap)
        return true
    end
    match = Enzyme.Compiler.find_math_method(ft, TT.parameters[2:end])[1]
    if match !== nothing
        return true
    end

    # FIXME(@wsmoses): For which types should we not inline?
    if ft === typeof(Base.wait) ||
            ft === typeof(Base._wait) ||
            ft === typeof(Base.enq_work) ||
            ft === typeof(Base.Threads.threadid) ||
            ft == typeof(Base.Threads.nthreads) ||
            ft === typeof(Base.Threads.threading_run)
        return true
    end

    if ft isa DataType && ft.name.name == Symbol("#do_ccall") && string(ft.name.module) == "FunctionWrappers"
        return true
    end

    return false
end

function isKWCallSignature(@nospecialize(TT))::Bool
    return TT <: Tuple{typeof(Core.kwcall), Any, Any, Vararg}
end

function simplify_kw(@nospecialize(specTypes))
    if isKWCallSignature(specTypes)
        return Base.tuple_type_tail(Base.tuple_type_tail(specTypes))
    else
        return specTypes
    end
end

include("tfunc.jl")

import Core.Compiler: CallInfo

struct NoInlineCallInfo <: CallInfo
    info::CallInfo # wrapped call
    tt::Any # ::Type
    kind::Symbol
    # Since Julia 1.14, the inliner reads the field `edge` of the call info of a
    # `Core.invoke` call, as `InvokeCallInfo` has it. `abstract_call_known` gives this
    # call info to an `invoke(f, ci, args...)` that it analyzes as `f(args...)`. `nothing`
    # tells the inliner that the call has no CodeInstance that it must keep.
    edge::Nothing
    NoInlineCallInfo(@nospecialize(info::CallInfo), @nospecialize(tt), kind::Symbol) =
        new(info, tt, kind, nothing)
end
Core.Compiler.nsplit_impl(info::NoInlineCallInfo) = Core.Compiler.nsplit(info.info)
Core.Compiler.getsplit_impl(info::NoInlineCallInfo, idx::Int) =
    Core.Compiler.getsplit(info.info, idx)
Core.Compiler.getresult_impl(info::NoInlineCallInfo, idx::Int) =
    Core.Compiler.getresult(info.info, idx)
if VERSION >= v"1.12.0-DEV.1531"
    Core.Compiler.add_edges_impl(edges::Vector{Any}, info::NoInlineCallInfo) =
        Core.Compiler.add_edges!(edges, info.info)
end


import .EnzymeRules: FwdConfig, RevConfig, Annotation
using Core.Compiler: ArgInfo, StmtInfo, AbsIntState

"""
    enzyme_call_kind(interp, specTypes) -> Union{Nothing, Symbol}

Say how Enzyme handles a call of the signature `specTypes`, or `nothing` when
it handles it like any other call:

- `:primitive`: Enzyme differentiates the call itself (`is_primitive_func`).
- `:inactive`, `:frule`, `:rrule`: the signature has a rule of that kind, and
  `interp` has that kind of rule enabled.

Always-inlined functions (`is_alwaysinline_func`) return `nothing` here so they
are never wrapped in `NoInlineCallInfo`; their inlining is ensured at the
callee's cost-model / optimization step so the tree is retained under
`may_discard_trees`.

Every place that decides whether a call needs Enzyme's handling asks this, so
that a call reaches the pipeline the same way whichever path inference took to
it: `FutureCallinfoByType` for an ordinary call, and `invoked_ci_needs_rule`
for `invoke(f, ci, args...)`.
"""
function enzyme_call_kind(@nospecialize(interp::EnzymeInterpreter), @nospecialize(specTypes))::Union{Nothing, Symbol}
    is_primitive_func(specTypes) && return :primitive
    is_alwaysinline_func(specTypes) && return nothing
    method_table = Core.Compiler.method_table(interp)
    if interp.inactive_rules && cached_is_inactive(specTypes, interp.world, method_table)
        return :inactive
    elseif interp.forward_rules && cached_has_frule(specTypes, interp.world, method_table)
        return :frule
    elseif interp.reverse_rules && cached_has_rrule(specTypes, interp.world, method_table)
        return :rrule
    end
    return nothing
end

# Julia 1.14 (JuliaLang/julia commit 62ca97f6) adds a `vtypes` argument after
# `si` (or after `atype`) to `abstract_call`, `abstract_call_known` and
# `abstract_call_gf_by_type`. An override with the old signature is not called.
const HAS_CALL_VTYPES = hasmethod(
    Core.Compiler.abstract_call_known,
    Tuple{AbstractInterpreter, Any, ArgInfo, StmtInfo, Nothing, AbsIntState, Int},
)

@inline function invoke_abstract_call_known(
        interp::AbstractInterpreter, @nospecialize(f), arginfo::ArgInfo, si::StmtInfo,
        @nospecialize(vtypes), sv::AbsIntState, max_methods::Int
    )
    @static if HAS_CALL_VTYPES
        return Base.@invoke Core.Compiler.abstract_call_known(
            interp::AbstractInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            vtypes::Union{Core.Compiler.VarTable, Nothing},
            sv::AbsIntState,
            max_methods::Int,
        )
    else
        return Base.@invoke Core.Compiler.abstract_call_known(
            interp::AbstractInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            sv::AbsIntState,
            max_methods::Int,
        )
    end
end

@inline function call_abstract_call(
        interp::AbstractInterpreter, arginfo::ArgInfo, si::StmtInfo,
        @nospecialize(vtypes), sv::AbsIntState, max_methods::Int = typemin(Int)
    )
    @static if HAS_CALL_VTYPES
        return Core.Compiler.abstract_call(interp, arginfo, si, vtypes, sv, max_methods)
    else
        return Core.Compiler.abstract_call(interp, arginfo, si, sv, max_methods)
    end
end

struct FutureCallinfoByType
    atype::Any
end

@inline function (closure::FutureCallinfoByType)(ret::Core.Compiler.CallMeta, @nospecialize(interp::AbstractInterpreter), sv::AbsIntState)
    atype = closure.atype
    callinfo = ret.info

    kind = enzyme_call_kind(interp, simplify_kw(atype))
    if kind !== nothing
        callinfo = NoInlineCallInfo(callinfo, atype, kind)
    end
    @static if VERSION ≥ v"1.11-"
        return Core.Compiler.CallMeta(ret.rt, ret.exct, ret.effects, callinfo)
    else
        return Core.Compiler.CallMeta(ret.rt, ret.effects, callinfo)
    end
end

@static if HAS_CALL_VTYPES
    function Core.Compiler.abstract_call_gf_by_type(
            @nospecialize(interp::EnzymeInterpreter),
            @nospecialize(f),
            arginfo::ArgInfo,
            si::StmtInfo,
            @nospecialize(atype),
            @nospecialize(vtypes::Union{Core.Compiler.VarTable, Nothing}),
            sv::AbsIntState,
            max_methods::Int,
        )
        ret = @invoke Core.Compiler.abstract_call_gf_by_type(
            interp::AbstractInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            atype::Any,
            vtypes::Union{Core.Compiler.VarTable, Nothing},
            sv::AbsIntState,
            max_methods::Int,
        )
        return Core.Compiler.Future{Core.Compiler.CallMeta}(FutureCallinfoByType(atype), ret, interp, sv)
    end
end

function Core.Compiler.abstract_call_gf_by_type(
        @nospecialize(interp::EnzymeInterpreter),
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        @nospecialize(atype),
        sv::AbsIntState,
        max_methods::Int,
    )

    ret = @invoke Core.Compiler.abstract_call_gf_by_type(
        interp::AbstractInterpreter,
        f::Any,
        arginfo::ArgInfo,
        si::StmtInfo,
        atype::Any,
        sv::AbsIntState,
        max_methods::Int,
    )

    if isdefined(Core.Compiler, :Future) # if stackless inference
        return Core.Compiler.Future{Core.Compiler.CallMeta}(FutureCallinfoByType(atype), ret, interp, sv)
    end

    return FutureCallinfoByType(atype)(ret, interp, sv)
end


# Say if the compiler both understands `invoke(f, ci::CodeInstance, args...)` during
# inference (`InvokeCICallInfo`, Julia 1.12+) and lowers it to a direct `:invoke`
# (Julia 1.13+). The 1.12 inliner lowers only `Core.invoke` calls with an
# `InvokeCallInfo`, so there such calls stay runtime `invoke` calls.
const HAS_INVOKE_CI_LOWERING = VERSION >= v"1.13-"

@static if HAS_INVOKE_CI_LOWERING
    """
        invoked_ci_needs_rule(interp, ci::CodeInstance)::Bool

    Say if the signature `invoke(f, ci, args...)` targets needs Enzyme's own call
    handling: it is a primitive, or it has an inactive, forward or reverse rule
    under `interp` (see `enzyme_call_kind`). An always-inlined signature does
    not: the inliner gives it a body like any other call.
    """
    function invoked_ci_needs_rule(@nospecialize(interp::EnzymeInterpreter), ci::Core.CodeInstance)::Bool
        CC = Core.Compiler
        abi = @static if isdefined(Core.Compiler, :get_ci_abi)
            CC.get_ci_abi(ci)
        else
            CC.get_ci_mi(ci).specTypes
        end
        return enzyme_call_kind(interp, simplify_kw(abi)) !== nothing
    end
end

@static if VERSION >= v"1.11-"
    function force_inlineable(
            mi::MethodInstance,
            declared_inline::Bool,
            declared_noinline::Bool,
            @nospecialize(rt),
        )
        declared_noinline && return false
        isa(mi.def, Method) || return false
        sig = Base.unwrap_unionall(mi.specTypes)
        (isa(sig, DataType) && sig.name === Tuple.name) || return false
        is_alwaysinline_func(simplify_kw(sig)) || return false
        (declared_inline || rt !== Union{}) || return false
        return true
    end

    @static if isdefined(Core.Compiler, :compute_inlining_cost)
        # Julia 1.13+: mark `is_alwaysinline_func` callees cheap during cost
        # calculation so their IR is retained under `may_discard_trees` and
        # inlined normally (preserving call-site guards and const-prop).
        function Core.Compiler.inline_cost_model(
                @nospecialize(interp::EnzymeInterpreter),
                result::Core.Compiler.InferenceResult,
                inline_flag::UInt8,
                ir::Core.Compiler.IRCode,
            )
            if force_inlineable(
                    result.linfo,
                    inline_flag === Core.Compiler.SRC_FLAG_DECLARED_INLINE,
                    inline_flag === Core.Compiler.SRC_FLAG_DECLARED_NOINLINE,
                    Core.Compiler.widenslotwrapper(result.result),
                )
                return Core.Compiler.MIN_INLINE_COST
            end
            return @invoke Core.Compiler.inline_cost_model(
                interp::AbstractInterpreter,
                result::Core.Compiler.InferenceResult,
                inline_flag::UInt8,
                ir::Core.Compiler.IRCode,
            )
        end
    else
        # Julia 1.11-1.12: mark `is_alwaysinline_func` callees inlineable at
        # optimization finish so `maybe_compress_codeinfo` retains their IR
        # under `may_discard_trees` and the inliner inlines them normally.
        function Core.Compiler.finish(
                @nospecialize(interp::EnzymeInterpreter),
                opt::Core.Compiler.OptimizationState,
                ir::Core.Compiler.IRCode,
                caller::Core.Compiler.InferenceResult,
            )
            ret = @invoke Core.Compiler.finish(
                interp::AbstractInterpreter,
                opt::Core.Compiler.OptimizationState,
                ir::Core.Compiler.IRCode,
                caller::Core.Compiler.InferenceResult,
            )
            src = opt.src
            if src isa Core.CodeInfo && force_inlineable(
                    opt.linfo,
                    Core.Compiler.is_declared_inline(src),
                    Core.Compiler.is_declared_noinline(src),
                    Core.Compiler.widenslotwrapper(caller.result),
                )
                Core.Compiler.set_inlineable!(src, true)
            end
            return ret
        end
    end
end

let # overload `inlining_policy`
    @static if VERSION ≥ v"1.11.0-DEV.879"
        sigs_ex = :(
            @nospecialize(interp::EnzymeInterpreter),
            @nospecialize(src),
            @nospecialize(info::Core.Compiler.CallInfo),
            stmt_flag::UInt32,
        )
        args_ex = :(
            interp::AbstractInterpreter,
            src::Any,
            info::Core.Compiler.CallInfo,
            stmt_flag::UInt32,
        )
    else
        sigs_ex = :(
            @nospecialize(interp::EnzymeInterpreter),
            @nospecialize(src),
            @nospecialize(info::Core.Compiler.CallInfo),
            stmt_flag::UInt8,
            mi::MethodInstance,
            argtypes::Vector{Any},
        )
        args_ex = :(
            interp::AbstractInterpreter,
            src::Any,
            info::Core.Compiler.CallInfo,
            stmt_flag::UInt8,
            mi::MethodInstance,
            argtypes::Vector{Any},
        )
    end
    @static if isdefined(Core.Compiler, :inlining_policy)
        @eval function Core.Compiler.inlining_policy($(sigs_ex.args...))
            if info isa NoInlineCallInfo
                if info.kind === :primitive
                    @safe_debug "Blocking inlining for primitive func" info.tt
                elseif info.kind === :inactive
                    @safe_debug "Blocking inlining due to inactive rule" info.tt
                elseif info.kind === :frule
                    @safe_debug "Blocking inlining due to frule" info.tt
                else
                    @assert info.kind === :rrule
                    @safe_debug "Blocking inlining due to rrule" info.tt
                end
                return nothing
            end
            return @invoke Core.Compiler.inlining_policy($(args_ex.args...))
        end
    else
        @eval function Core.Compiler.src_inlining_policy($(sigs_ex.args...))
            if info isa NoInlineCallInfo
                if info.kind === :primitive
                    @safe_debug "Blocking inlining for primitive func" info.tt
                elseif info.kind === :inactive
                    @safe_debug "Blocking inlining due to inactive rule" info.tt
                elseif info.kind === :frule
                    @safe_debug "Blocking inlining due to frule" info.tt
                else
                    @assert info.kind === :rrule
                    @safe_debug "Blocking inlining due to rrule" info.tt
                end

                return false
            end
            # The source of a custom-rule stub is a placeholder. Its cost says not
            # to inline it, which a call-site `@inline` would override.
            is_custom_rule_stub_src(src) && return false
            return @invoke Core.Compiler.src_inlining_policy($(args_ex.args...))
        end
    end
end

import Core.Compiler:
    abstract_call,
    abstract_call_known,
    ArgInfo,
    StmtInfo,
    AbsIntState,
    get_max_methods,
    CallMeta,
    Effects,
    NoCallInfo,
    widenconst,
    MethodResultPure

@static if VERSION < v"1.11.0-"
else
    @inline function myunsafe_copyto!(dest::MemoryRef{T}, src::MemoryRef{T}, n) where {T}
        Base.@_terminates_globally_notaskstate_meta
        # if dest.length < n
        #     throw(BoundsError(dest, 1:n))
        # end
        # if src.length < n
        #     throw(BoundsError(src, 1:n))
        # end
        t1 = Base.@_gc_preserve_begin dest
        t2 = Base.@_gc_preserve_begin src
        Base.memmove(pointer(dest), pointer(src), n * Base.aligned_sizeof(T))
        Base.@_gc_preserve_end t2
        Base.@_gc_preserve_end t1
        return dest
    end
end


# julia> @btime Base.copyto!(dst, src);
#   668.438 ns (0 allocations: 0 bytes)

# inp = rand(2,3,4,5);
# src = Base.Broadcast.preprocess(inp, convert(Base.Broadcast.Broadcasted{Nothing}, Base.Broadcast.instantiate(Base.broadcasted(Main.sin, inp))));
#
# idx = Base.eachindex(src);
#
# src2 = sin.(inp);
#
# dst = zero(inp);
# lindex_v1(idx, dst, src);
# @assert dst == sin.(inp)
#
# dst = zero(inp);
# lindex_v1(idx, dst, src2);
# @assert dst == sin.(inp)
#
# @btime lindex_v1(idx, dst, src)
# # 619.140 ns (0 allocations: 0 bytes)
#
# @btime lindex_v1(idx, dst, src2)
# # 153.258 ns (0 allocations: 0 bytes)

@generated function lindex_v1(idx::BC2, dest, src) where {BC2}
    if BC2 <: Base.CartesianIndices
        nloops = BC2.parameters[1]
        exprs = Expr[]
        tot = :true
        idxs = Symbol[]
        lims = Symbol[]
        for i in 1:nloops
            sym = Symbol("lim_$i")
            push!(lims, sym)
            sidx = Symbol("idx_$i")
            push!(idxs, sidx)
            push!(
                exprs, quote
                    $sym = idx.indices[$i].stop
                end
            )
            if tot == :true
                tot = quote
                    $sym != 0
                end
            else
                tot = quote
                    $tot && ($sym != 0)
                end
            end
        end

        loops = quote
            @inbounds dest[$(idxs...)] = @inbounds Base.Broadcast._broadcast_getindex(src, Base.CartesianIndex($(idxs...)))
        end

        # for (sidx, lim) in zip(reverse(idxs), reverse(lims))
        for (sidx, lim) in zip(idxs, lims)
            loops = quote
                let $sidx = 0
                    @inbounds while true
                        $sidx += 1
                        $loops
                        if $sidx == $lim
                            break
                        end
                        $(Expr(:loopinfo, Symbol("julia.simdloop"), nothing))  # Mark loop as SIMD loop
                    end
                end
            end
        end

        return quote
            Base.@_inline_meta
            $(exprs...)
            if $tot
                $loops
            end
        end
    else
        return quote
            Base.@_inline_meta
            @inbounds @simd for I in idx
                dest[I] = src[I]
            end
        end
    end
end

# inp = rand(2,3,4,5);
# # inp = [2.0 3.0; 4.0 5.0; 7.0 9.0]
# src = Base.Broadcast.preprocess(inp, convert(Base.Broadcast.Broadcasted{Nothing}, Base.Broadcast.instantiate(Base.broadcasted(Main.sin, inp))));
#
# idx = Base.eachindex(src);
#
# src2 = sin.(inp);
#
# dst = zero(inp);
# lindex_v2(idx, dst, src);
# @assert dst == sin.(inp)
#
# dst = zero(inp);
# lindex_v2(idx, dst, src2);
# @assert dst == sin.(inp)
#
# @btime lindex_v2(idx, dst, src)
# # 1.634 μs (0 allocations: 0 bytes)
#
# @btime lindex_v2(idx, dst, src2)
# # 1.617 μs (0 allocations: 0 bytes)
@inline linear_getindex(b::Base.Broadcast.Extruded, i::Int) = linear_getindex(b.x, i)
@inline linear_getindex(bc::Base.Broadcast.Broadcasted, i::Int) = bc.f(map(Base.Fix2(linear_getindex, i), bc.args)...)
@inline linear_getindex(a::AbstractArray, i::Int) = @inbounds a[i]
@inline linear_getindex(x::Number, i::Int) = x
@inline linear_getindex(x::Ref, i::Int) = x[]

@generated function lindex_v2(idx::BC2, dest, src, ::Val{Checked} = Val(true)) where {BC2, Checked}
    if BC2 <: Base.CartesianIndices
        nloops = BC2.parameters[1]
        exprs = Union{Expr, Symbol}[]
        tot = :true
        idxs = Symbol[]
        lims = Symbol[]

        total = :1
        for i in 1:nloops
            sym = Symbol("lim_$i")
            push!(lims, sym)
            sidx = Symbol("idx_$i")
            push!(idxs, sidx)
            push!(
                exprs, quote
                    $sym = idx.indices[$i].stop
                end
            )
            if tot == :true
                tot = quote
                    $sym != 0
                end
                total = sym
            else
                tot = quote
                    $tot && ($sym != 0)
                end
                total = quote
                    $total * $sym
                end
            end
        end

        push!(
            exprs, quote
                total = $total
            end
        )

        lexprs = Expr[]

        if Checked
            for (lidx, lim) in zip(idxs, lims)
                push!(
                    lexprs, quote
                        $lidx = Base.urem_int(tmp, $lim) + 1
                        tmp = Base.udiv_int(tmp, $lim)
                    end
                )
            end
            get_expr = quote
                @inbounds Base.Broadcast._broadcast_getindex(src, Base.CartesianIndex($(idxs...)))
            end
        else
            get_expr = quote
                @inbounds linear_getindex(src, I + 1)
            end
        end

        return quote
            Base.@_inline_meta
            $(exprs...)
            if $tot
                let I = 0
                    @inbounds while true
                        let tmp = I
                            $(lexprs...)
                            @inbounds dest[I + 1] = $get_expr
                        end
                        I += 1
                        if I == total
                            break
                        end
                        $(Expr(:loopinfo, Symbol("julia.simdloop"), nothing))  # Mark loop as SIMD loop
                    end
                end
            end
        end
    else
        return quote
            Base.@_inline_meta
            @inbounds @simd for I in idx
                dest[I] = src[I]
            end
        end
    end
end


# inp = rand(2,3,4,5);
# src = Base.Broadcast.preprocess(inp, convert(Base.Broadcast.Broadcasted{Nothing}, Base.Broadcast.instantiate(Base.broadcasted(Main.sin, inp))));
#
# idx = Base.eachindex(src);
#
# src2 = sin.(inp);
#
# dst = zero(inp);
# lindex_v3(idx, dst, src);
# @assert dst == sin.(inp)
#
# dst = zero(inp);
# lindex_v3(idx, dst, src2);
# @assert dst == sin.(inp)
#
# @btime lindex_v3(idx, dst, src)
# # 568.065 ns (0 allocations: 0 bytes)

# @btime lindex_v3(idx, dst, src2)
# # 23.906 ns (0 allocations: 0 bytes)
@generated function lindex_v3(idx::BC2, dest, src) where {BC2}
    if BC2 <: Base.CartesianIndices
        nloops = BC2.parameters[1]
        exprs = Union{Expr, Symbol}[]
        tot = :true
        idxs = Symbol[]
        lims = Symbol[]

        condition = :true
        todo = Tuple{Type, Tuple}[(src, ())]

        function index(x, ::Tuple{})
            return x
        end

        function index(x, path)
            if path[1] isa Symbol
                return quote
                    $(index(x, Base.tail(path))).$(path[1])
                end
            else
                return quote
                    getindex($(index(x, Base.tail(path))), $(path[1]))
                end
            end
        end

        legal = true
        while length(todo) != 0
            cur, path = pop!(todo)
            if cur <: AbstractArray
                if condition == :true
                    condition = quote
                        idx.indices == axes($(index(:src, path)))
                    end
                else
                    condition = quote
                        $condition && idx.indices == axes($(index(:src, path)))
                    end
                end
                continue
            end
            if cur <: Base.Broadcast.Extruded
                if condition == :true
                    condition = quote
                        all(($(index(:src, path))).keeps)
                    end
                else
                    condition = quote
                        $condition && all(($(index(:src, path))).keeps)
                    end
                end
                push!(todo, (cur.parameters[1], (:x, path...)))
                continue
            end
            if cur == src && cur <: Base.Broadcast.Broadcasted
                for (i, v) in enumerate(cur.parameters[4].parameters)
                    push!(todo, (v, (i, :args, path...)))
                end
                continue
            end
            if cur <: AbstractFloat
                continue
            end
            legal = false
        end

        if legal
            return quote
                Base.@_inline_meta
                if $condition
                    lindex_v2(idx, dest, src, Val(false))
                else
                    lindex_v1(idx, dest, src)
                end
            end
        else
            return quote
                Base.@_inline_meta
                lindex_v1(idx, dest, src)
            end
        end
    else
        return quote
            Base.@_inline_meta
            @inbounds @simd for I in idx
                dest[I] = src[I]
            end
        end
    end
end

# Override Base.copyto!(dest::AbstractArray, bc::Broadcasted{Nothing}) with
#  a form which provides better analysis of loop indices
@inline function override_bc_copyto!(dest::AbstractArray, bc::Base.Broadcast.Broadcasted{Nothing})
    axdest = Base.axes(dest)
    axbc = Base.axes(bc)
    axdest == axbc || Base.Broadcast.throwdm(axdest, axbc)

    if bc.args isa Tuple{AbstractArray}
        A = bc.args[1]
        if axdest == Base.axes(A)
            if bc.f === Base.identity
                Base.copyto!(dest, A)
                return dest
            end
        end
    end

    # The existing code is rather slow for broadcast in practice: https://github.com/EnzymeAD/Enzyme.jl/issues/1434
    src = Base.Broadcast.preprocess(dest, bc)
    idx = Base.eachindex(src)
    @inline Enzyme.Compiler.Interpreter.lindex_v3(idx, dest, src)
    return dest
end

@generated function same_sized(x::Tuple)
    result = :true
    prev = nothing
    todo = Tuple{Expr, Type}[]
    for i in 1:length(x.parameters)
        push!(todo, (:(x[$i]), x.parameters[i]))
    end
    while length(todo) != 0
        expr, ty = pop!(todo)
        if ty <: Number || ty <: Base.RefValue
            continue
        end
        if ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle, Nothing}
            for i in 1:length(ty.parameters[4].parameters)
                push!(todo, (:($expr.args[$i]), ty.parameters[4].parameters[i]))
            end
            continue
        end
        @assert ty <: AbstractArray
        if prev == nothing
            prev = quote
                sz = size($expr)
            end
            continue
        end
        if result == :true
            result = quote
                sz == size($expr)
            end
        else
            result = quote
                $result && sz == size($expr)
            end
        end
    end
    if result == :true
        return quote
            Base.@_inline_meta
            true
        end
    end
    return quote
        Base.@_inline_meta
        $prev
        return $result
    end
end

@generated function first_array(x::Tuple)
    result = :true
    prev = nothing
    todo = Tuple{Expr, Type}[]
    for i in 1:length(x.parameters)
        push!(todo, (:(x[$i]), x.parameters[i]))
    end
    while length(todo) != 0
        expr, ty = pop!(todo)
        if ty <: Number || ty <: Base.RefValue
            continue
        end
        if ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle, Nothing}
            for i in 1:length(ty.parameters[4].parameters)
                push!(todo, (:($expr.args[$i]), ty.parameters[4].parameters[i]))
            end
            continue
        end
        @assert ty <: AbstractArray
        return quote
            Base.@_inline_meta
            $expr
        end
    end
    return quote
        Base.@_inline_meta
        throw(AssertionError("No array"))
    end
end


Base.@propagate_inbounds @inline overload_broadcast_getindex(A::Union{Ref, AbstractArray{<:Any, 0}, Number}, I) = A[] # Scalar-likes can just ignore all indices
Base.@propagate_inbounds @inline overload_broadcast_getindex(::Ref{Type{T}}, I) where {T} = T
# Tuples are statically known to be singleton or vector-like
Base.@propagate_inbounds @inline overload_broadcast_getindex(A::Tuple{Any}, I) = A[1]
Base.@propagate_inbounds @inline overload_broadcast_getindex(A::Tuple, I) = error("unhandled") # A[I[1]]
Base.@propagate_inbounds @generated function overload_broadcast_getindex(bc::Base.Broadcast.Broadcasted, I)
    args = Expr[]
    for i in 1:length(bc.parameters[4].parameters)
        push!(args, Expr(:call, overload_broadcast_getindex, :(bc.args[$i]), :I))
    end
    expr = Expr(:call, Base.Broadcast._broadcast_getindex_evalf, :(bc.f), args...)
    return quote
        Base.@_inline_meta
        $expr
    end
end

Base.@propagate_inbounds @inline overload_broadcast_getindex(A, I) = @inbounds A[I]

# Return true if each of `argtypes[first:end]` is a subtype of `Array`.
function all_array_types(argtypes::Vector{Any}, first::Int)::Bool
    for i in first:length(argtypes)
        widenconst(argtypes[i]) <: Array || return false
    end
    return true
end

macro simdloop()
    return Expr(:loopinfo, Symbol("julia.simdloop"), nothing)
end

struct OverrideBCMaterialize{ElType}
end

@inline function (::OverrideBCMaterialize{ElType})(bc) where {ElType}
    if bc.args isa Tuple{AbstractArray} && bc.f === Base.identity
        return copy(bc.args[1])
    end
    dest = @inline similar(bc, ElType)
    if same_sized(bc.args)
        # dest = @inline similar(first_array(bc.args), ElType)
        @inbounds for I in 1:length(bc)
            val = overload_broadcast_getindex(bc, I)
            dest[I] = val
            @simdloop
        end
        return dest
    else
        # The existing code is rather slow for broadcast in practice: https://github.com/EnzymeAD/Enzyme.jl/issues/1434
        src = @inline Base.Broadcast.preprocess(nothing, bc)
        idx = Base.eachindex(src)
        @inline Enzyme.Compiler.Interpreter.lindex_v3(idx, dest, src)
        return dest
    end
end

@inline function override_bc_foldl(op, init, itr)
    # Unroll the while loop once; if init is known, the call to op may
    # be evaluated at compile time
    y = iterate(itr)
    y === nothing && return init
    v = op(init, y[1])

    if same_sized(itr.args)
        @inbounds for I in 2:length(itr)
            val = overload_broadcast_getindex(itr, I)
            v = op(v, val)
            @simdloop
        end
    else
        while true
            y = iterate(itr, y[2])
            y === nothing && break
            v = op(v, y[1])
        end
    end
    return v
end

const LinearArrayOrSubArray = Union{Array, SubArray{<:Any, <:Any, <:Array, <:Any, true}}

@inline function override_bc_mapreduceimpl(
        f, op, A::Base.AbstractArrayOrBroadcasted,
        ifirst::Integer, ilast::Integer, blksize::Int
    )
    if ifirst == ilast
        @inbounds a1 = A[ifirst]
        return Base.mapreduce_first(f, op, a1)
    else
        # sequential portion
        @inbounds a1 = A[ifirst]
        v = f(a1)
        for i in (ifirst + 1):ilast
            @inbounds ai = A[i]
            v = op(v, f(ai))
            @simdloop
        end
        return v
    end
end

# The redirect in `abstract_call_known` is only valid once inlined, so this shim
# must stay `@inline`. The body lives in a separate, not-inlined function so that
# callers such as `Base._mapreduce_dim`, which only pass `f` along, stay small
# enough to inline. Otherwise they are compiled despecialized on `f::Function`
# and called dynamically (e.g. under `sum(log, x)`).
@inline override_bc_mapreduce(f, op, ::Base.IndexLinear, A::Base.AbstractArrayOrBroadcasted) =
    bc_mapreduce(f, op, A)

function bc_mapreduce(f::F, op::OP, A::Base.AbstractArrayOrBroadcasted) where {F, OP}
    inds = Base.LinearIndices(A)
    n = length(inds)
    if n == 0
        return Base.mapreduce_empty_iter(f, op, A, Base.IteratorEltype(A))
    elseif n == 1
        @inbounds a1 = A[first(inds)]
        return Base.mapreduce_first(f, op, a1)
    else
        @inbounds i = first(inds)
        @inbounds a1 = A[i]
        s = f(a1)
        while i < last(inds)
            @inbounds Ai = A[i += 1]
            s = op(s, f(Ai))
            @simdloop
        end
        return s
    end
end


struct MultiOp{Position, NumUsed, F1, F2}
    f1::F1
    f2::F2
end

@generated function (m::MultiOp{Position, NumUsed})(args::Vararg{Any, N}) where {N, Position, NumUsed}
    f2args = Union{Symbol, Expr}[]
    for i in Position:(Position + NumUsed)
        push!(f2args, :(args[$i]))
    end
    f1args = Union{Symbol, Expr}[]
    for i in 1:Position
        push!(f1args, :(args[$i]))
    end
    push!(
        f1args, quote
            f2($(f2args...))
        end
    )
    for i in (Position + NumUsed):N
        push!(f1args, :(args[$i]))
    end
    return quote
        Base.@_inline_meta
        f1($(f1args...))
    end
end

@inline function bc_or_array_or_number_ty(@nospecialize(Ty::Type), midnothing::Bool = true)::Bool
    if (midnothing && Ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle, Nothing}) ||
            (!midnothing && Ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
        argsT = Ty.parameters[4]
        argsT isa DataType || return false
        for p in argsT.parameters
            bc_or_array_or_number_ty(p, midnothing) || return false
        end
        return true
    else
        return Ty <: AbstractArray || Ty <: Number || Ty <: Base.RefValue
    end
end

@inline function has_array(@nospecialize(Ty::Type), midnothing::Bool = true)::Bool
    if (midnothing && Ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle, Nothing}) ||
            (!midnothing && Ty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
        argsT = Ty.parameters[4]
        argsT isa DataType || return false
        for p in argsT.parameters
            has_array(p, midnothing) && return true
        end
        return false
    else
        return Ty <: AbstractArray
    end
end

@generated function isa_bc_or_array_or_number(x)::Bool
    res = bc_or_array_or_number_ty(x)
    return quote
        Base.@_inline_meta
        $res
    end
end

@inline function num_or_eltype(@nospecialize(Ty))::Type
    if Ty <: AbstractArray
        eltype(Ty)
    else
        return Ty
    end
end

# Element types of the broadcast arguments, queried strictly one after the other
# (Julia >= 1.12 only; the fields hold `Core.Compiler.Future{Type}`s).
#
# Querying a nested `Broadcasted` argument runs its function through
# `abstract_call`, which may push a new inference frame under `sv` and hand back
# a pending `Future`. Issuing the query for the next argument before that frame
# has finished leaves two live sibling frames under `sv`. Julia's own inference
# never does that: it waits for each edge before starting the next one. Since
# Julia 1.13 `merge_call_chain!` walks `cycle_parent` from the caller up to the
# frame that closes a cycle, and a sibling is not on that path, so a call from
# the second sibling back into the first fails with
# `TypeError: typeassert expected InferenceState, got Nothing`
# (broadcasting `g.(h.(x), k.(x))` where `k` calls `h`, e.g. in Comrade).
# Julia 1.12 silently mislabelled the cycle instead.
if VERSION < v"1.12"
    ## Computation of inferred result type, for empty and concretely inferred cases only
    ty_broadcast_getindex_eltype(state::NamedTuple, bc::Type{<:Base.Broadcast.Broadcasted}) = ty_combine_eltypes(state, bc.parameters[3], (bc.parameters[4].parameters...,))
    ty_broadcast_getindex_eltype(state::NamedTuple, A) = eltype(A)  # Tuple, Array, etc.

    ty_eltypes(state::NamedTuple, ::Tuple{}) = Tuple{}
    ty_eltypes(state::NamedTuple, t::Tuple{Any}) = Iterators.TupleOrBottom(ty_broadcast_getindex_eltype(state, t[1]))
    ty_eltypes(state::NamedTuple, t::Tuple{Any, Any}) = Iterators.TupleOrBottom(ty_broadcast_getindex_eltype(state, t[1]), ty_broadcast_getindex_eltype(state, t[2]))
    ty_eltypes(state::NamedTuple, t::Tuple) = (TT = ty_eltypes(state, Base.tail(t)); TT === Union{} ? Union{} : Iterators.TupleOrBottom(ty_broadcast_getindex_eltype(state, t[1]), TT.parameters...))

    # Inferred eltype of result of broadcast(f, args...)
    function ty_combine_eltypes(state::NamedTuple, f, args::Tuple)
        (; interp, sv, max_methods) = state
        argT = ty_eltypes(state, args)
        argT === Union{} && return Union{}
        preprom = abstract_call(
            interp,
            ArgInfo(nothing, Any[f, argT.parameters...]),
            StmtInfo(true),
            sv,
            max_methods,
        )
        return Base.promote_typejoin_union(widenconst(preprom.rt))
    end
else
    mutable struct SequentialEltypes
        const state::NamedTuple
        const args::Tuple
        const eltypes::Vector{Any}
        const ret::Core.Compiler.Future{Type}
        pending::Core.Compiler.Future{Type}
    end

    function (se::SequentialEltypes)(interp, sv)
        while true
            isready(se.pending) || return false
            push!(se.eltypes, se.pending[])
            i = length(se.eltypes) + 1
            if i > length(se.args)
                se.ret[] = Iterators.TupleOrBottom(se.eltypes...)
                return true
            end
            se.pending = ty_broadcast_getindex_eltype(se.state, se.args[i])
        end
        return
    end

    ## Computation of inferred result type, for empty and concretely inferred cases only
    ty_broadcast_getindex_eltype(state::NamedTuple, bc::Type{<:Base.Broadcast.Broadcasted})::Core.Compiler.Future{Type} = ty_combine_eltypes(state, bc.parameters[3], (bc.parameters[4].parameters...,))
    ty_broadcast_getindex_eltype(state::NamedTuple, A)::Core.Compiler.Future{Type} = Core.Compiler.Future{Type}(eltype(A))  # Tuple, Array, etc.

    ty_eltypes(state::NamedTuple, ::Tuple{})::Core.Compiler.Future{Type} = Core.Compiler.Future{Type}(Tuple{})
    function ty_eltypes(state::NamedTuple, t::Tuple)::Core.Compiler.Future{Type}
        (; interp, sv) = state
        se = SequentialEltypes(
            state,
            t,
            Any[],
            Core.Compiler.Future{Type}(),
            ty_broadcast_getindex_eltype(state, t[1]),
        )
        se(interp, sv) || push!(sv.tasks, se)
        return se.ret
    end

    struct CombineEltypesContinuation
        ret::Core.Compiler.Future{Type}
        preprom::Core.Compiler.Future{CallMeta}
    end
    function (cec::CombineEltypesContinuation)(interp, sv)
        isready(cec.preprom) || return false
        retty = widenconst(cec.preprom[].rt)
        cec.ret[] = Base.promote_typejoin_union(retty)
        return true
    end

    struct CombineEltypes
        f::Any
        ret::Core.Compiler.Future{Type}
        argT::Core.Compiler.Future{Type}
        max_methods::Int
    end
    function (ce::CombineEltypes)(interp, sv)
        isready(ce.argT) || return false
        argT = ce.argT[]
        if argT === Union{}
            ce.ret[] = Union{}
            return true
        end
        params = (Base.unwrap_unionall(argT)::DataType).parameters::Core.SimpleVector
        preprom = call_abstract_call(
            interp,
            ArgInfo(nothing, Any[ce.f, params...]),
            StmtInfo(true, false),
            nothing,
            sv,
            ce.max_methods,
        )::Core.Compiler.Future{CallMeta}
        cont = CombineEltypesContinuation(ce.ret, preprom)
        cont(interp, sv) || push!(sv.tasks, cont)
        return true
    end

    # Inferred eltype of result of broadcast(f, args...)
    function ty_combine_eltypes(state::NamedTuple, f, args::Tuple)::Core.Compiler.Future{Type}
        (; interp, sv, max_methods) = state
        argT = ty_eltypes(state, args)
        ret = Core.Compiler.Future{Type}()
        finish = CombineEltypes(f, ret, argT, max_methods)
        finish(interp, sv) || push!(sv.tasks, finish)
        return ret
    end

    struct BroadcastRewriterContinuation
        ret::Core.Compiler.Future{CallMeta}
        retFuture::Core.Compiler.Future{CallMeta}
    end
    function (brc::BroadcastRewriterContinuation)(interp, sv)
        isready(brc.retFuture) || return false
        brc.ret[] = brc.retFuture[]
        return true
    end

    struct broadcast_rewriter
        ret::Core.Compiler.Future{CallMeta}
        ElType::Core.Compiler.Future{Type}
        fargs::Union{Nothing, Vector{Any}}
        argtypes::Vector{Any}
        si::StmtInfo
        vtypes::Any
        max_methods::Int
        f::Any
        arginfo::ArgInfo
    end
    function (bcr::broadcast_rewriter)(interp, sv)
        (; ret, ElType, fargs, argtypes, si, vtypes, max_methods, f, arginfo) = bcr
        isready(ElType) || return false
        ElType = ElType[]
        retFuture = if ElType !== Union{} && Base.isconcretetype(ElType)
            fn2 = Enzyme.Compiler.Interpreter.OverrideBCMaterialize{ElType}()
            arginfo2 = ArgInfo(
                fargs isa Nothing ? nothing : [:(fn2), fargs[2:end]...],
                [Core.Const(fn2), argtypes[2:end]...],
            )
            invoke_abstract_call_known(interp, fn2, arginfo2, si, vtypes, sv, max_methods)
        else
            if interp.handler !== nothing
                return interp.handler(interp, f, arginfo, si, sv, max_methods)
            end
            invoke_abstract_call_known(interp, f, arginfo, si, vtypes, sv, max_methods)
        end::Core.Compiler.Future{CallMeta}

        cont = BroadcastRewriterContinuation(ret, retFuture)
        cont(interp, sv) || push!(sv.tasks, cont)
        return true
    end
end

struct FuncWrapperRewriter{Ret, ArgsT}
end

@inline function (fnwr::FuncWrapperRewriter{Ret, ArgsT})(f, args) where {Ret, ArgsT}
    closure = f.obj[]
    res = closure(args...)
    return res::Ret
end

@static if HAS_CALL_VTYPES
    function abstract_call_known(
            interp::EnzymeInterpreter,
            @nospecialize(f),
            arginfo::ArgInfo,
            si::StmtInfo,
            @nospecialize(vtypes::Union{Core.Compiler.VarTable, Nothing}),
            sv::AbsIntState,
            max_methods::Int = get_max_methods(interp, f, sv),
        )
        return enzyme_abstract_call_known(interp, f, arginfo, si, vtypes, sv, max_methods)
    end
else
    function abstract_call_known(
            interp::EnzymeInterpreter,
            @nospecialize(f),
            arginfo::ArgInfo,
            si::StmtInfo,
            sv::AbsIntState,
            max_methods::Int = get_max_methods(interp, f, sv),
        )
        return enzyme_abstract_call_known(interp, f, arginfo, si, nothing, sv, max_methods)
    end
end

function enzyme_abstract_call_known(
        interp::EnzymeInterpreter{Handler},
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        @nospecialize(vtypes),
        sv::AbsIntState,
        max_methods::Int,
    ) where {Handler}

    (; fargs, argtypes) = arginfo

    @static if HAS_INVOKE_CI_LOWERING
        # `abstract_invoke` handles `invoke(f, ci::CodeInstance, args...)`. It skips
        # `abstract_call_gf_by_type`, so the call gets no rule marking. It also keeps
        # the given CodeInstance instead of the one Enzyme inferred, so the code is
        # emitted again, without the `enzymejl_mi` attributes the rule handlers read.
        # A rule defines the call's semantics whichever method the CodeInstance
        # pinned. Thus, when the signature has one, analyze the plain `f(args...)`.
        if f === Core.invoke && length(argtypes) >= 3
            citype = argtypes[3]
            if citype isa Core.Const && citype.val isa Core.CodeInstance &&
                    invoked_ci_needs_rule(interp, citype.val)
                argtypes′ = Core.Compiler.invoke_rewrite(argtypes)
                fargs′ = fargs === nothing ? nothing : Core.Compiler.invoke_rewrite(fargs)
                # `abstract_call` handles a known callee and one without a
                # singleton type, such as a callable struct or a closure
                # instance, alike. Both reach `abstract_call_gf_by_type`.
                return call_abstract_call(interp, ArgInfo(fargs′, argtypes′), si, vtypes, sv)
            end
        end
    end

    if interp.within_autodiff_rewrite && f === Enzyme.within_autodiff
        if length(argtypes) != 1
            @static if VERSION < v"1.11.0-"
                return CallMeta(Union{}, Effects(), NoCallInfo())
            elseif VERSION < v"1.12.0-"
                return CallMeta(Union{}, Union{}, Effects(), NoCallInfo())
            else
                return Core.Compiler.Future{Core.Compiler.CallMeta}(CallMeta(Union{}, Union{}, Effects(), NoCallInfo()))
            end
        end
        @static if VERSION < v"1.11.0-"
            return CallMeta(
                Core.Const(true),
                Core.Compiler.EFFECTS_TOTAL,
                MethodResultPure(),
            )
        elseif VERSION < v"1.12.0-"
            return CallMeta(
                Core.Const(true),
                Union{},
                Core.Compiler.EFFECTS_TOTAL,
                MethodResultPure(),
            )
        else
            return Core.Compiler.Future{Core.Compiler.CallMeta}(
                CallMeta(
                    Core.Const(true),
                    Union{},
                    Core.Compiler.EFFECTS_TOTAL,
                    MethodResultPure(),
                )
            )
        end
    end

    let ft = Core.Compiler.widenconst(argtypes[1])
        if ft isa DataType && ft.name.name == Symbol("#do_ccall") && string(ft.name.module) == "FunctionWrappers"
            ft2 = Core.Compiler.widenconst(argtypes[2])
            # The FunctionWrapper type may be only partially known during
            # abstract interpretation (a UnionAll), rewrite only fully
            # determined calls:
            if ft2 isa DataType && length(ft2.parameters) >= 2
                Ret = ft2.parameters[1]
                ArgsT = ft2.parameters[2]
                arginfo2 = ArgInfo(
                    fargs isa Nothing ? nothing :
                        [:(FuncWrapperRewriter{Ret, ArgsT}), fargs[2:end]...],
                    [Core.Const(FuncWrapperRewriter{Ret, ArgsT}()), argtypes[2:end]...],
                )
                return invoke_abstract_call_known(interp, FuncWrapperRewriter{Ret, ArgsT}(), arginfo2, si, vtypes, sv, max_methods)
            end
        end
    end

    if interp.broadcast_rewrite
        @static if isdefined(Base, :_broadcast_preserving_zero_d)
            # Since Julia 1.14, `+` and `-` of `Array`s call `map`. The iterator of `map` holds
            # all the arrays. If one array is active and one is constant, Enzyme then
            # reports an EnzymeRuntimeActivityError. Use the broadcast implementation, as
            # Julia 1.13 does. Enzyme replaces that broadcast with its own loop.
            if f === Base._broadcast_preserving_zero_d && length(argtypes) >= 4 &&
                    all_array_types(argtypes, 3)

                arginfo2 = ArgInfo(
                    fargs isa Nothing ? nothing :
                        [:(Base.broadcast_preserving_zero_d), fargs[2:end]...],
                    [Core.Const(Base.broadcast_preserving_zero_d), argtypes[2:end]...],
                )

                return invoke_abstract_call_known(interp, Base.broadcast_preserving_zero_d, arginfo2, si, vtypes, sv, max_methods)
            end
        end
        if f === Base.copyto! && length(argtypes) == 3
            # Ideally we just override uses of the AbstractArray base class, but
            # I don't know how to override the method in base, without accidentally overriding
            # it for say CuArray or other users. For safety, we only override for Array
            if widenconst(argtypes[2]) <: Array &&
                    widenconst(argtypes[3]) <: Base.Broadcast.Broadcasted{Nothing}

                arginfo2 = ArgInfo(
                    fargs isa Nothing ? nothing :
                        [:(Enzyme.Compiler.Interpreter.override_bc_copyto!), fargs[2:end]...],
                    [Core.Const(Enzyme.Compiler.Interpreter.override_bc_copyto!), argtypes[2:end]...],
                )

                return invoke_abstract_call_known(interp, Enzyme.Compiler.Interpreter.override_bc_copyto!, arginfo2, si, vtypes, sv, max_methods)
            end
        end

        if f === Base.mapreduce_impl &&  length(argtypes) == 7
            if widenconst(argtypes[4]) <: LinearArrayOrSubArray &&
                    widenconst(argtypes[5]) <: Integer &&
                    widenconst(argtypes[6]) <: Integer &&
                    widenconst(argtypes[7]) <: Int
                arginfo2 = ArgInfo(
                    fargs isa Nothing ? nothing :
                        [:(Enzyme.Compiler.Interpreter.override_bc_mapreduceimpl), fargs[2:end]...],
                    [Core.Const(Enzyme.Compiler.Interpreter.override_bc_mapreduceimpl), argtypes[2:end]...],
                )

                return invoke_abstract_call_known(interp, Enzyme.Compiler.Interpreter.override_bc_mapreduceimpl, arginfo2, si, vtypes, sv, max_methods)
            end
        end

        if f === Base._mapreduce &&  length(argtypes) == 5
            if widenconst(argtypes[4]) <: Base.IndexLinear &&
                    widenconst(argtypes[5]) <: LinearArrayOrSubArray
                arginfo2 = ArgInfo(
                    fargs isa Nothing ? nothing :
                        [:(Enzyme.Compiler.Interpreter.override_bc_mapreduce), fargs[2:end]...],
                    [Core.Const(Enzyme.Compiler.Interpreter.override_bc_mapreduce), argtypes[2:end]...],
                )

                return invoke_abstract_call_known(interp, Enzyme.Compiler.Interpreter.override_bc_mapreduce, arginfo2, si, vtypes, sv, max_methods)
            end
        end

        if f === Base._foldl_impl &&  length(argtypes) == 4

            bcty = widenconst(argtypes[4])


            if widenconst(argtypes[3]) <: Base._InitialValue &&
                    bcty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle} &&
                    (ndims(bcty)::Int >= 2) &&
                    bc_or_array_or_number_ty(bcty, false) && has_array(bcty, false)

                arginfo2 = ArgInfo(
                    fargs isa Nothing ? nothing :
                        [:(Enzyme.Compiler.Interpreter.override_bc_foldl), fargs[2:end]...],
                    [Core.Const(Enzyme.Compiler.Interpreter.override_bc_foldl), argtypes[2:end]...],
                )

                return invoke_abstract_call_known(interp, Enzyme.Compiler.Interpreter.override_bc_foldl, arginfo2, si, vtypes, sv, max_methods)
            end
        end
    end

    @static if VERSION < v"1.11.0-"
    else
        if f === Base.unsafe_copyto! && length(argtypes) == 4 &&
                widenconst(argtypes[2]) <: Base.MemoryRef &&
                widenconst(argtypes[3]) == widenconst(argtypes[2]) &&
                Base.allocatedinline(eltype(widenconst(argtypes[2]))) && Base.isbitstype(eltype(widenconst(argtypes[2])))

            arginfo2 = ArgInfo(
                fargs isa Nothing ? nothing :
                    [:(Enzyme.Compiler.Interpreter.myunsafe_copyto!), fargs[2:end]...],
                [Core.Const(Enzyme.Compiler.Interpreter.myunsafe_copyto!), argtypes[2:end]...],
            )
            return invoke_abstract_call_known(interp, Enzyme.Compiler.Interpreter.myunsafe_copyto!, arginfo2, si, vtypes, sv, max_methods)
        end
    end
    if interp.broadcast_rewrite && f === Base.materialize && length(argtypes) == 2
        bcty = widenconst(argtypes[2])
        if Base.isconcretetype(bcty) && bcty <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle, Nothing} && bc_or_array_or_number_ty(bcty) && has_array(bcty)
            ElType = ty_broadcast_getindex_eltype((; interp, sv, max_methods), bcty)
            if VERSION < v"1.12"
                if ElType !== Union{} && Base.isconcretetype(ElType)
                    fn2 = Enzyme.Compiler.Interpreter.OverrideBCMaterialize{ElType}()
                    arginfo2 = ArgInfo(
                        fargs isa Nothing ? nothing : [:(fn2), fargs[2:end]...],
                        [Core.Const(fn2), argtypes[2:end]...],
                    )

                    return invoke_abstract_call_known(interp, fn2, arginfo2, si, vtypes, sv, max_methods)
                end
            else
                ret = Core.Compiler.Future{Core.Compiler.CallMeta}()
                bcr = broadcast_rewriter(
                    ret,
                    ElType,
                    fargs,
                    argtypes,
                    si,
                    vtypes,
                    max_methods,
                    f,
                    arginfo
                )
                bcr = bcr(interp, sv) || push!(sv.tasks, bcr)
                return ret
            end
        end
    end
    if interp.handler !== nothing
        return interp.handler(interp, f, arginfo, si, sv, max_methods)
    end

    return invoke_abstract_call_known(interp, f, arginfo, si, vtypes, sv, max_methods)
end

"""
    codeinst_entry(ci::CodeInstance) -> (specptr, invoke)

Compile `ci` if needed and return its two entry points. `specptr` is the
specialized-signature entry, or `C_NULL` when `ci` only got a boxed
`jl_fptr_args` entry. `invoke` is the boxed `invoke(F, args, nargs, ci)`
entry, or `C_NULL` when `ci` could not be compiled.
"""
function codeinst_entry(ci::Core.CodeInstance)
    @static if VERSION >= v"1.12-"
        specsigflags = Ref{UInt8}(0)
        invoke = Ref{Ptr{Cvoid}}(C_NULL)
        specptr = Ref{Ptr{Cvoid}}(C_NULL)
        waitcompile = Cint(1)
        @ccall jl_read_codeinst_invoke(
            ci::Any, specsigflags::Ptr{UInt8}, invoke::Ptr{Ptr{Cvoid}},
            specptr::Ptr{Ptr{Cvoid}}, waitcompile::Cint
        )::Cvoid
        flags = specsigflags[]
        invokeptr = invoke[]
        specfptr = specptr[]
    else
        # `jl_compile_method_internal` (see `codeinst` in callconv.jl) returns
        # only after the JIT stored `specptr` and `invoke` and set bit 1 of
        # `specsigflags`, which says that both are final.
        invokeptr = @atomic :acquire ci.invoke
        specfptr = @atomic :acquire ci.specptr
        # Julia 1.10 names the flag `isspecsig`, 1.11 `specsigflags`. Both are
        # `Bool`, and only the latter is atomic.
        flags = @static if hasfield(Core.CodeInstance, :specsigflags)
            @atomic :acquire ci.specsigflags
        else
            ci.isspecsig
        end
    end
    # Bit 0 says that specptr is the specialized-signature entry, not a
    # jl_fptr_args entry.
    specialized = (flags & 0b1) != 0
    return (specialized ? specfptr : C_NULL, invokeptr)
end

# A function with a forward, reverse, or inactive rule is not inferred when
# `interp.stub_custom_rules` is set. Its `CodeInstance` in Enzyme's cache is a stub
# instead: it has the return type, the effects and the world range of the natively compiled
# `CodeInstance`, and a placeholder for source. Julia's codegen emits the placeholder with
# the function's specialized signature, and `prepare_llvm` turns that into a declaration
# (see `stub_primal_function!`).
#
# The placeholder is not what the function does: read as code, it never returns. Nothing
# in inference may read it. The inliner does not (`src_inlining_policy`), and neither does
# constant propagation (`bail_out_const_call` and `concrete_eval_invoke` below).

# The name of the first slot of a stub's source, which tells it from any other source.
const CUSTOM_RULE_STUB_SLOTNAME = Symbol("#enzyme_custom_rule_stub#")

function is_custom_rule_stub_src(@nospecialize(src))::Bool
    src isa Core.CodeInfo || return false
    slotnames = src.slotnames
    return !isempty(slotnames) && slotnames[1] === CUSTOM_RULE_STUB_SLOTNAME
end

# GPUCompiler wraps host jobs in a method-table view containing its empty
# `GLOBAL_METHOD_TABLE`, for which `Core.Compiler.isoverlayed` returns `true` even
# though no overlay methods exist. Check whether the view has any real overlay table.
function has_overlay_methods(@nospecialize(view::Core.Compiler.MethodTableView))::Bool
    Core.Compiler.isoverlayed(view) || return false
    mts = method_tables(view)::Tuple
    for i in 1:length(mts)
        mt = mts[i]
        if mt === GPUCompiler.GLOBAL_METHOD_TABLE && (@atomic :monotonic (mt::Core.MethodTable).defs) === nothing
            continue
        end
        return true
    end
    return false
end

# Julia 1.14 adds an `edgerecursed` argument to `typeinf_edge`. An override with the old
# signature is not called.
const HAS_TYPEINF_EDGE_RECURSED = hasmethod(
    Core.Compiler.typeinf_edge,
    Tuple{AbstractInterpreter, Method, Any, Core.SimpleVector, AbsIntState, Bool, Bool, Bool},
)
# Julia 1.14 removes `jl_update_codeinst`: `jl_fill_codeinst` takes the source and the
# inference timings too. The same Julia has `store_backedges` say whether the edges gave no
# backedge twice, for the `CI_FLAGS_UNIQUE_BACKEDGES` flag.
const HAS_MERGED_FILL_CODEINST = isdefined(Core.Compiler, :CI_FLAGS_UNIQUE_BACKEDGES)

@static if VERSION >= v"1.12-"
    function is_custom_rule_stub_ci(ci::Core.CodeInstance)::Bool
        return is_custom_rule_stub_src(@atomic :monotonic ci.inferred)
    end

    function make_custom_rule_stub_codeinfo(mi::MethodInstance, world::UInt, @nospecialize(RT))::Core.CodeInfo
        m = mi.def::Method
        slotnames = Symbol[Symbol(:arg, i) for i in 1:Int(m.nargs)]
        slotnames[1] = CUSTOM_RULE_STUB_SLOTNAME
        src = Enzyme.Compiler.create_fresh_codeinfo(nothing, m, world, slotnames, Any[Core.Compiler.ReturnNode()])
        src.debuginfo = Core.DebugInfo(mi)
        src.slottypes = Any[(mi.specTypes::DataType).parameters...]
        src.ssavaluetypes = Any[Union{}]
        src.rettype = RT
        src.parent = mi
        Core.Compiler.set_inlineable!(src, false)
        return src
    end

    """
        try_stub_custom_rule(interp, mi) -> Union{Nothing, CodeInstance}

    Return the stub of `mi` in the cache of `interp`, making it first when `mi` is to be
    stubbed and the cache has no `CodeInstance` for it. Return `nothing` when `mi` is
    inferred like any other function: `interp` does not stub or has an overlay method
    table, the cache already holds its inferred code, it has no forward, reverse, or
    inactive (`inactive` / `inactive_noinl`) rule (see `enzyme_call_kind`), its rule keeps
    the attributes of its body, or Julia has no natively compiled entry point with the
    specialized signature to call in its place (see `Enzyme.Compiler.native_codeinst`).
    """
    function try_stub_custom_rule(@nospecialize(interp::EnzymeInterpreter), mi::MethodInstance)::Union{Nothing, Core.CodeInstance}
        interp.stub_custom_rules || return nothing
        has_overlay_methods(Core.Compiler.method_table(interp)) && return nothing
        cache = Core.Compiler.code_cache(interp)
        existing = Core.Compiler.get(cache, mi, nothing)
        if existing isa Core.CodeInstance
            return is_custom_rule_stub_ci(existing) ? existing : nothing
        end

        m = mi.def
        specTypes = mi.specTypes
        (m isa Method && !m.isva && specTypes isa DataType) || return nothing
        length(specTypes.parameters) == Int(m.nargs) || return nothing
        simp = simplify_kw(specTypes)
        kind = enzyme_call_kind(interp, simp)
        if kind === :frule || kind === :rrule
            cached_has_attribute_preserving_rule(simp, interp.world) && return nothing
        elseif kind === :inactive
            # `EnzymeRules.inactive` functions are never differentiated.
        elseif kind === nothing &&
                interp.inactive_rules &&
                !is_alwaysinline_func(simp) &&
                cached_is_inactive_noinl(simp, interp.world, Core.Compiler.method_table(interp))
            # `EnzymeRules.inactive_noinl` functions are never differentiated; inlineable
            # ones remain inlineable because `call_convention === :call` below rejects them.
        else
            return nothing
        end

        native_ci = Enzyme.Compiler.codeinst(mi, interp.world)
        native_ci === nothing && return nothing
        native_ci.def === mi || return nothing
        native_ci.rettype === Union{} && return nothing
        Enzyme.Compiler.call_convention(mi, native_ci) === :call || return nothing
        codeinst_entry(native_ci)[1] == C_NULL && return nothing

        # Fill and publish `ci` as `Core.Compiler.finish!(interp, mi, ci, src)` does for
        # source that is not inferred, but with the types and effects of the native code.
        RT = native_ci.rettype
        exct = native_ci.exctype
        effects = native_ci.ipo_purity_bits
        min_world = native_ci.min_world
        max_world = native_ci.max_world
        edges = Core.svec(native_ci)
        src = make_custom_rule_stub_codeinfo(mi, interp.world, RT)
        di = src.debuginfo
        ci = Core.Compiler.engine_reserve(interp, mi)
        try
            existing = Core.Compiler.get(cache, mi, nothing)
            if existing isa Core.CodeInstance
                return is_custom_rule_stub_ci(existing) ? existing : nothing
            end
            @static if HAS_MERGED_FILL_CODEINST
                unique_backedges = max_world == typemax(UInt) && Core.Compiler.store_backedges(ci, edges)
                ccall(
                    :jl_fill_codeinst,
                    Cvoid,
                    (Any, Any, Any, Any, Any, Int32, UInt, UInt, UInt32, Any, Float64, Float64, Float64, Any, Any),
                    ci, RT, exct, nothing, src, Int32(0), min_world, max_world, effects, nothing, 0.0, 0.0, 0.0, di, edges,
                )
                if unique_backedges
                    @atomic :monotonic ci.flags |= Core.Compiler.CI_FLAGS_UNIQUE_BACKEDGES
                end
            else
                max_world == typemax(UInt) && Core.Compiler.store_backedges(ci, edges)
                ccall(
                    :jl_fill_codeinst,
                    Cvoid,
                    (Any, Any, Any, Any, Int32, UInt, UInt, UInt32, Any, Any, Any),
                    ci, RT, exct, nothing, Int32(0), min_world, max_world, effects, nothing, di, edges,
                )
                ccall(
                    :jl_update_codeinst,
                    Cvoid,
                    (Any, Any, Int32, UInt, UInt, UInt32, Any, Float64, Float64, Float64, Any, Any),
                    ci, src, Int32(0), min_world, max_world, effects, nothing, 0.0, 0.0, 0.0, di, edges,
                )
            end
            cache[mi] = ci
            return ci
        finally
            Core.Compiler.engine_reject(interp, ci)
        end
    end

    function Core.Compiler.typeinf_ext(
            @nospecialize(interp::EnzymeInterpreter),
            mi::MethodInstance,
            source_mode::UInt8,
        )
        # A stub has all the source there is, whatever `source_mode` asks for.
        stub_ci = try_stub_custom_rule(interp, mi)
        stub_ci === nothing || return stub_ci
        return @invoke Core.Compiler.typeinf_ext(
            interp::AbstractInterpreter,
            mi::MethodInstance,
            source_mode::UInt8,
        )
    end

    # `typeinf_edge` first looks the target of the call up in the cache. Put the stub there
    # before it does: it then returns the stub as the cached result of the call.
    @static if HAS_TYPEINF_EDGE_RECURSED
        function Core.Compiler.typeinf_edge(
                @nospecialize(interp::EnzymeInterpreter),
                method::Method,
                @nospecialize(atype),
                sparams::Core.SimpleVector,
                caller::AbsIntState,
                edgecycle::Bool,
                edgelimited::Bool,
                edgerecursed::Bool,
            )
            if interp.stub_custom_rules
                try_stub_custom_rule(interp, Core.Compiler.specialize_method(method, atype, sparams))
            end
            return @invoke Core.Compiler.typeinf_edge(
                interp::AbstractInterpreter,
                method::Method,
                atype::Any,
                sparams::Core.SimpleVector,
                caller::AbsIntState,
                edgecycle::Bool,
                edgelimited::Bool,
                edgerecursed::Bool,
            )
        end
    else
        function Core.Compiler.typeinf_edge(
                @nospecialize(interp::EnzymeInterpreter),
                method::Method,
                @nospecialize(atype),
                sparams::Core.SimpleVector,
                caller::AbsIntState,
                edgecycle::Bool,
                edgelimited::Bool,
            )
            if interp.stub_custom_rules
                try_stub_custom_rule(interp, Core.Compiler.specialize_method(method, atype, sparams))
            end
            return @invoke Core.Compiler.typeinf_edge(
                interp::AbstractInterpreter,
                method::Method,
                atype::Any,
                sparams::Core.SimpleVector,
                caller::AbsIntState,
                edgecycle::Bool,
                edgelimited::Bool,
            )
        end
    end

    # Constant propagation into a call: semi-concrete interpretation reads the cached
    # source of the callee, and the other kinds infer its body, which a stub is there to
    # avoid.
    function Core.Compiler.bail_out_const_call(
            @nospecialize(interp::EnzymeInterpreter),
            result::Core.Compiler.MethodCallResult,
            si::StmtInfo,
            match::Core.MethodMatch,
            sv::AbsIntState,
        )
        if interp.stub_custom_rules && result.edge isa Core.CodeInstance && is_custom_rule_stub_ci(result.edge)
            return true
        end
        return @invoke Core.Compiler.bail_out_const_call(
            interp::AbstractInterpreter,
            result::Core.Compiler.MethodCallResult,
            si::StmtInfo,
            match::Core.MethodMatch,
            sv::AbsIntState,
        )
    end

    # Semi-concrete interpretation of a caller also descends into the source of the
    # `CodeInstance`s that caller invokes. Reading a stub's placeholder there would tell it
    # that the call never returns. Answer as for a `CodeInstance` without source: nothing is
    # known beyond what the stub already says.
    function Core.Compiler.concrete_eval_invoke(
            @nospecialize(interp::EnzymeInterpreter),
            ci::Core.CodeInstance,
            argtypes::Vector{Any},
            parent::Core.Compiler.IRInterpretationState,
        )
        if interp.stub_custom_rules && is_custom_rule_stub_ci(ci)
            effects = Core.Compiler.decode_effects(ci.ipo_purity_bits)
            return Pair{Any, Tuple{Bool, Bool}}(nothing, (Core.Compiler.is_nothrow(effects), Core.Compiler.is_noub(effects)))
        end
        return @invoke Core.Compiler.concrete_eval_invoke(
            interp::AbstractInterpreter,
            ci::Core.CodeInstance,
            argtypes::Vector{Any},
            parent::Core.Compiler.IRInterpretationState,
        )
    end
else
    is_custom_rule_stub_ci(::Core.CodeInstance)::Bool = false
end

end
