# Which rules apply to a call, and what keeps code built from the answer current.
#
# Whether a call of signature `specTypes` has a rule of some kind (`forward`,
# `augmented_primal`, `inactive`, ...) is a method lookup. Code Enzyme compiles bakes the
# answer in, so it has to be invalidated when a method defined or deleted later changes the
# answer. This follows the model of the activity results (src/analyses/activity.jl):
#
# - An answer is a record ([`RuleAnswer`](@ref)): the value, the lookups it made (misses
#   included) and the worlds the lookups hold in. The records are kept in a table
#   (`RuleAnswerCache`), where an entry answers the worlds of its range.
# - A compilation notes the answers it used in its context (`EnzymeContext.rule_deps`),
#   those its inference used included (`collect_inference_rule_deps!`).
# - The code built from the compilation (the generated `thunk`) takes native edges for the
#   lookups of those answers and is bounded by the worlds they hold in (`add_rule_edges!`).
#   Julia then invalidates the code when a method changes one of the lookups, and verifies
#   them when a package image loads.

import EnzymeCore.EnzymeRules: FwdConfig, RevConfig

"""
    RuleLookup

One method lookup a rule answer depends on: the methods of `table` matching `sig` were
`methods` (empty for a lookup that found none). `table` is `nothing` for the internal
method table and a `Core.MethodTable` for an overlay table. Any other method table view
cannot be split into tables; its lookup holds only in the world it was made in.
"""
struct RuleLookup
    sig::Any
    table::Any
    methods::Vector{Any}
end

"""
    RuleAnswer

The answer `value` to a rule query, with what it takes to tell where else it holds: the
`lookups` it was computed from, and `min_world:max_world`, the worlds it is known to hold
in.
"""
struct RuleAnswer
    value::Bool
    lookups::Vector{RuleLookup}
    min_world::UInt
    max_world::UInt
end

# The newest answer for each lookup signature and stack of method tables. An entry answers
# the worlds of its range and is replaced by an answer for a newer one. Nothing invalidates
# an entry, so its range ends at the newest world it was known to hold in when it was made:
# later worlds ask again.
# The worlds are those of this session; `clear_caches!` empties the table.
# The table compares signatures by identity (see `rule_query_sig`). `hash(::Type)` is
# `jl_type_hash`, which falls back to a hash shared by many types when a signature contains a
# `Union` (for instance every `Tuple{typeof(inactive), typeof(isnothing), Union{Nothing, ...}}`),
# so a `Dict` keyed on the signature degrades into linear scans calling `jl_types_equal` on
# each colliding entry. An equal signature that is not identical only misses, and the answer
# is looked up again.
const RuleAnswerCache = IdDict{Tuple{Any, Any}, RuleAnswer}()
const RuleAnswerCacheLock = ReentrantLock()

# One object, so that the signatures built with it are the same object for the same query.
const AnyAnnotationType = Type{<:Annotation}

function annotate_arg(@nospecialize(T))
    if Base.isvarargtype(T)
        VA = T::Core.TypeofVararg
        E = EnzymeRules._annotation_query(Annotation, Core.Compiler.unwrapva(VA))
        return isdefined(VA, :N) ? Vararg{E, VA.N} : Vararg{E}
    end
    return EnzymeRules._annotation_query(Annotation, T)
end

"""
    rule_query_sig(rule, specTypes)

The signature looked up to tell whether a call of signature `specTypes` has a method of
`rule`: the rule function applied to the annotated arguments for `forward` and
`augmented_primal` (as `EnzymeRules.has_frule_from_sig` and `has_rrule_from_sig` build
it), and to the call's own arguments for the other rules.

`Tuple{<:Annotation{T}}` and `Tuple{Annotation{T}}` are the same type, so the signature
of a `specTypes` without free type variables is written without any. It then is the same
object for the same query, and can be used as a key. The annotation of an argument is the
one `EnzymeRules._rule_query` uses (`EnzymeRules._annotation_query`), which on Julia 1.14
also finds the rules written for `Const{Type{S}}`.
"""
function rule_query_sig(@nospecialize(rule), @nospecialize(specTypes::Type))
    if rule === EnzymeRules.forward || rule === EnzymeRules.augmented_primal
        Config = rule === EnzymeRules.forward ? FwdConfig : RevConfig
        if specTypes isa DataType && !Base.has_free_typevars(specTypes)
            params = Any[typeof(rule), Config, annotate_arg(specTypes.parameters[1]), AnyAnnotationType]
            for i in 2:length(specTypes.parameters)
                push!(params, annotate_arg(specTypes.parameters[i]))
            end
            return Tuple{params...}
        end
        query = EnzymeRules._rule_query(Config, specTypes)
        return Base.rewrap_unionall(Tuple{typeof(rule), Base.unwrap_unionall(query).parameters...}, query)
    end
    return Base.signature_type(rule, specTypes)
end

# The method tables a rule lookup under the method table view `view` looks into, in order,
# before the internal one. `nothing` stands for the internal table alone.
rule_tables(::Nothing) = ()
rule_tables(@nospecialize(view::Core.Compiler.MethodTableView)) = method_tables(view)

function lookup_rule_methods(@nospecialize(sig), @nospecialize(table), world::UInt, min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt})
    lo = Ref{UInt}(typemin(UInt))
    hi = Ref{UInt}(typemax(UInt))
    matches = Base._methods_by_ftype(sig, table, -1, world, false, lo, hi, Ptr{Int32}(C_NULL))
    min_world[] = max(min_world[], lo[])
    max_world[] = min(max_world[], hi[])
    return matches
end

function matched_methods(matches::Vector)
    methods = Vector{Any}(undef, length(matches))
    for i in 1:length(matches)
        methods[i] = (matches[i]::Core.MethodMatch).method
    end
    return methods
end

# Answer the lookup of `sig` in `world`, recording every lookup made: the overlay tables in
# their order, and the internal table unless an overlay match fully covers the signature,
# as `Core.Compiler.findall` on an `OverlayMethodTable` does.
function compute_rule_answer(@nospecialize(sig), world::UInt, tables::Tuple, @nospecialize(view))::RuleAnswer
    if !(ccall(:jl_method_table_for, Any, (Any,), sig) isa Core.MethodTable)
        # No method table can hold a method for this signature, in any world.
        return RuleAnswer(false, RuleLookup[], typemin(UInt), typemax(UInt))
    end
    # The lookups below hold at least up to the newest world there is now; read it before
    # them. A generator is not told the newest world (it gets `typemax`): there, the answer
    # is known to hold up to `world` only.
    newest = Base.get_world_counter()
    if newest == typemax(UInt)
        newest = world
    end
    lookups = RuleLookup[]
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))
    value = false
    covered = false
    for table in tables
        if !(table isa Core.MethodTable)
            # A view Enzyme cannot split into tables: ask it as a whole, for this world only.
            result = Core.Compiler.findall(sig, view; limit = -1)
            if !(result === nothing || result === missing)
                matches = @static isdefined(Core.Compiler, :MethodMatchResult) ? result.matches : result
                value = !Core.Compiler.isempty(matches)
            end
            return RuleAnswer(value, RuleLookup[RuleLookup(sig, view, Any[])], world, world)
        end
        matches = lookup_rule_methods(sig, table, world, min_world, max_world)
        if !(matches isa Vector)
            return RuleAnswer(false, RuleLookup[RuleLookup(sig, view, Any[])], world, world)
        end
        push!(lookups, RuleLookup(sig, table, matched_methods(matches)))
        if !isempty(matches)
            value = true
            if (matches[end]::Core.MethodMatch).fully_covers
                covered = true
                break
            end
        end
    end
    if !covered
        matches = lookup_rule_methods(sig, nothing, world, min_world, max_world)
        if !(matches isa Vector)
            return RuleAnswer(false, RuleLookup[RuleLookup(sig, view, Any[])], world, world)
        end
        push!(lookups, RuleLookup(sig, nothing, matched_methods(matches)))
        value |= !isempty(matches)
    end
    return RuleAnswer(value, lookups, min_world[], min(max_world[], newest))
end

"""
    rule_answer(sig, world, view)

The [`RuleAnswer`](@ref) to whether a method matches `sig` in `world`, looked up under the
method table view `view` (`nothing` for the internal table): from `RuleAnswerCache`, or
from the lookup when the table has no entry that holds in `world`.

The answer is not noted with a compilation: see [`rule_sig_answer`](@ref).
"""
function rule_answer(@nospecialize(sig), world::UInt, @nospecialize(view))::RuleAnswer
    tables = rule_tables(view)
    # A signature with free type variables is a new object each time it is built.
    cacheable = !Base.has_free_typevars(sig)
    key = (sig, tables)
    if cacheable
        cached = @lock RuleAnswerCacheLock get(RuleAnswerCache, key, nothing)
        if cached !== nothing && cached.min_world <= world <= cached.max_world
            return cached
        end
    end
    answer = compute_rule_answer(sig, world, tables, view)
    if cacheable
        @lock RuleAnswerCacheLock begin
            current = get(RuleAnswerCache, key, nothing)
            if current === nothing || current.max_world <= answer.max_world
                RuleAnswerCache[key] = answer
            end
        end
    end
    return answer
end

"""
    rule_sig_answer(sig, world, view)

The [`rule_answer`](@ref) for `sig`, noted in the context of the compilation that asks
(`record_rule_answer!`): the code built from the compilation gets its edges
(`add_rule_edges!`). It is an error to ask outside of a compilation.
"""
function rule_sig_answer(@nospecialize(sig), world::UInt, @nospecialize(view))::RuleAnswer
    return record_rule_answer!(Enzyme.enzyme_context(), rule_answer(sig, world, view))
end

function record_rule_answer!(ctx::EnzymeContext, answer::RuleAnswer)
    if !isempty(answer.lookups)
        push!(ctx.rule_deps, answer)
    end
    return answer
end

"""
    inference_rule_answer(sig, world, view)

The value of the [`rule_answer`](@ref) for `sig`, for the `EnzymeInterpreter`. Inference
under the interpreter also runs outside of a compilation (the return type of a primal,
another compiler that builds on the interpreter): the answer is noted when there is a
compilation to note it in. The inference result carries the signature either way
(`EnzymeRuleDeps`), and a compilation that uses the result asks it again.
"""
function inference_rule_answer(@nospecialize(sig), world::UInt, @nospecialize(view))::Bool
    answer = rule_answer(sig, world, view)
    if isassigned(ENZYME_CONTEXT)
        record_rule_answer!(ENZYME_CONTEXT[], answer)
    end
    return answer.value
end

"""
    rule_applies(rule, specTypes, world, view)

Whether a call of signature `specTypes` has a method of `rule` in `world`, looked up under
the method table view `view` (`nothing` for the internal table). See
[`rule_sig_answer`](@ref).
"""
function rule_applies(@nospecialize(rule), @nospecialize(specTypes::Type), world::UInt, @nospecialize(view))::Bool
    return rule_sig_answer(rule_query_sig(rule, specTypes), world, view).value
end

cached_has_frule(specTypes::Type, world::UInt, method_table)::Bool =
    rule_applies(EnzymeRules.forward, specTypes, world, method_table)
cached_has_rrule(specTypes::Type, world::UInt, method_table)::Bool =
    rule_applies(EnzymeRules.augmented_primal, specTypes, world, method_table)
cached_is_inactive(specTypes::Type, world::UInt, method_table)::Bool =
    rule_applies(EnzymeRules.inactive, specTypes, world, method_table)
cached_is_inactive_noinl(specTypes::Type, world::UInt, method_table)::Bool =
    rule_applies(EnzymeRules.inactive_noinl, specTypes, world, method_table)
cached_is_inactive_kwarg(specTypes::Type, world::UInt, method_table = nothing)::Bool =
    rule_applies(EnzymeRules.inactive_kwarg, specTypes, world, method_table)
cached_noalias(specTypes::Type, world::UInt, method_table)::Bool =
    rule_applies(EnzymeRules.noalias, specTypes, world, method_table)
cached_has_attribute_preserving_rule(specTypes::Type, world::UInt)::Bool =
    rule_applies(EnzymeRules.has_attribute_preserving_rule, specTypes, world, nothing)
cached_has_readonly_rule(specTypes::Type, world::UInt)::Bool =
    rule_applies(EnzymeRules.has_readonly_rule, specTypes, world, nothing)

"""
    record_rule_lookup!(ft, tt, world, view)

Note in the compilation's context that it depends on the methods of the rule function of
type `ft` that match the arguments `tt` in `world`. For the lookups of the rule method to
call (`my_methodinstance`), which pick one method: a method that matches the signature
and is defined later may be the one to call instead.
"""
function record_rule_lookup!(@nospecialize(ft::Type), @nospecialize(tt::Type), world::UInt, @nospecialize(view))
    rule_sig_answer(Tuple{ft, tt.parameters...}, world, view)
    return nothing
end

"""
    has_rule_method(sig, world, view)

Whether one method is the method to call for the rule signature `sig` in `world`
(`Enzyme.has_method`), looked up under the method table view `view`. The lookup is noted
in the compilation's context, as [`record_rule_lookup!`](@ref) does.
"""
function has_rule_method(@nospecialize(sig::Type), world::UInt, @nospecialize(view))::Bool
    rule_sig_answer(sig, world, view)
    return Enzyme.has_method(sig, world, view)
end

## what the inference results of the `EnzymeInterpreter` depend on

# The interpreter decides inlining from rule answers (`Interpreter.enzyme_call_kind`), so
# the code of an inference result depends on them, and so does everything compiled from
# it. An inference result is cached, and a later compilation that takes it from the cache
# makes none of its queries. So each result carries the signatures its frame (and the
# constant-propagation frames under it) looked up, as an `EnzymeRuleDeps` among its
# `analysis_results`: it is kept with the `CodeInstance`, also in a package image. A
# compilation asks them again for every `CodeInstance` its code is built from
# (`collect_inference_rule_deps!`), in its own world: the answers are the ones inference
# used, since the cache token of the interpreter carries the set of rules (see
# `EnzymeCacheToken`), and they are its own from there on.
#
# The `CodeInstance`s a result is built from are those its edges list, which a
# `CodeInstance` keeps since Julia 1.12. Before, nothing tells what an inference result
# was built from, and code keeps the edges of every rule (`add_coarse_rule_edges!`).
const HAS_PRECISE_RULE_EDGES = VERSION >= v"1.12.0-DEV.1531"

struct EnzymeRuleDeps
    sigs::Vector{Any}
end

# The rule signatures an Enzyme-owned `CodeInstance` (or an inference result) carries.
function rule_deps_of(@nospecialize(x))::Union{Nothing, EnzymeRuleDeps}
    @static if HAS_PRECISE_RULE_EDGES
        results = x.analysis_results
        while results isa Core.Compiler.AnalysisResults && isdefined(results, :next)
            r = results.result
            r isa EnzymeRuleDeps && return r
            results = results.next
        end
    end
    return nothing
end

"""
    collect_inference_rule_deps!(ctx, interp, mi)

Note in the compilation context `ctx` the rule answers the code inferred for `mi` under
`interp` depends on: those of its `CodeInstance` and of every Enzyme-owned `CodeInstance`
it reaches through its edges, whose code may have been inlined into it.

When that cannot be told, `ctx.rule_coarse` is set, and the code built from the
compilation takes the edges of every rule.
"""
function collect_inference_rule_deps!(ctx::EnzymeContext, @nospecialize(interp), mi::Core.MethodInstance)
    @static if HAS_PRECISE_RULE_EDGES
        root = Core.Compiler.get(Core.Compiler.code_cache(interp), mi, nothing)
        if !(root isa Core.CodeInstance)
            ctx.rule_coarse = true
            return nothing
        end
        world = interp.world
        view = Core.Compiler.method_table(interp)
        seen = ctx.rule_cis
        stack = Core.CodeInstance[root]
        while !isempty(stack)
            ci = pop!(stack)
            ci in seen && continue
            push!(seen, ci)
            deps = rule_deps_of(ci)
            if deps !== nothing
                for sig in deps.sigs
                    answer = rule_sig_answer(sig, world, view)
                    isempty(answer.lookups) || push!(ctx.rule_deps, answer)
                end
            end
            isdefined(ci, :edges) || continue
            for edge in ci.edges
                if edge isa Core.MethodInstance
                    edge = Core.Compiler.get(Core.Compiler.code_cache(interp), edge, nothing)
                end
                if edge isa Core.CodeInstance && edge.owner isa EnzymeCacheToken && !(edge in seen)
                    push!(stack, edge)
                end
            end
        end
    else
        ctx.rule_coarse = true
    end
    return nothing
end

## the edges of code built from rule answers

"""
    RuleDeps

The rule answers a compilation used (`answers`, [`RuleAnswer`](@ref)s), for
[`add_rule_edges!`](@ref). `coarse` says that they are not all of them: the code then
depends on every rule.
"""
mutable struct RuleDeps
    const answers::Base.IdSet{Any}
    coarse::Bool
end
RuleDeps() = RuleDeps(Base.IdSet{Any}(), !HAS_PRECISE_RULE_EDGES)

function Base.union!(deps::RuleDeps, other::RuleDeps)
    union!(deps.answers, other.answers)
    deps.coarse |= other.coarse
    return deps
end

function same_methods(matches::Vector, methods::Vector{Any})
    length(matches) == length(methods) || return false
    for match in matches
        found = false
        for m in methods
            if (match::Core.MethodMatch).method === m
                found = true
                break
            end
        end
        found || return false
    end
    return true
end

"""
    add_rule_lookup_edges!(edges, sig, table, world, min_world, max_world)

Add the edges for code that depends on the methods of `table` (`nothing` for the internal
method table) that match `sig` in `world`:

- the signature in its method table, so that a method defined later that matches it
  where none did invalidates the code;
- each method that matched, as the method instance of the match, so that a method that
  takes over from it, or its deletion, invalidates the code;
- since Julia 1.12, both as the record of the lookup, which Julia verifies against the
  loaded methods when a package image loads (it does not verify an edge on a bare
  signature).

An edge only catches methods defined after the code is cached. `min_world` and `max_world`
are narrowed to the worlds the lookup holds in; the caller bounds the code it returns
with them ([`bound_worlds!`](@ref)).
"""
function add_rule_lookup_edges!(edges::Vector{Any}, @nospecialize(sig), table::Union{Nothing, Core.MethodTable}, world::UInt, min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt})
    matches = lookup_rule_methods(sig, table, world, min_world, max_world)
    mt = table === nothing ? ccall(:jl_method_table_for, Any, (Any,), sig) : table
    @static if VERSION < v"1.12-"
        push!(edges, mt)
        push!(edges, sig)
    else
        push!(edges, sig)
        push!(edges, mt)
    end
    if !(matches isa Vector)
        # Not a lookup Julia answers in full: the code holds in `world` only.
        min_world[] = max(min_world[], world)
        max_world[] = min(max_world[], world)
        return edges
    end
    @static if VERSION >= v"1.12-"
        push!(edges, length(matches))
        push!(edges, sig)
    end
    for match in matches
        match = match::Core.MethodMatch
        push!(
            edges, ccall(
                :jl_specializations_get_linfo, Ref{Core.MethodInstance},
                (Any, Any, Any), match.method, match.spec_types, match.sparams
            )
        )
    end
    return edges
end

# Julia keeps the edges on a signature (`add_rule_lookup_edges!`) in one list per method
# table and walks the list to add one, and again for every method defined in the table. A
# compilation looks up some thousand rule signatures, nearly all of which find nothing.
# With an edge for each of them on each piece of code, adding the edges of a thunk costs
# more than compiling it after a handful of thunks, and grows with every thunk after.
#
# So the edge on a signature is taken once per session, by the code of a generated function
# (`rule_edge`), and the code built from rule answers takes an edge on that code, which
# costs nothing to add: Julia invalidates it with the code it depends on. And it is taken
# on the group of the lookup instead of on the lookup: all the lookups of the rules of one
# function share it. The group is a property of the functions a compilation calls, whereas
# the signatures grow with every type they are called with. A rule for a function a piece
# of code does not call leaves the code alone; a rule for one it calls invalidates it,
# also when it is for other argument types.

"""
    rule_group_sig(sig)

The signature the edges of a rule lookup of `sig` are taken on: every method of the rule
function for the function the lookup is about, whatever its other arguments. `sig` is a
subtype of it, so a method that changes the lookup changes the group. `nothing` when the
function cannot be told from `sig`; the edges are then taken on `sig` itself.

    Tuple{typeof(inactive), typeof(f), Float64}
        -> Tuple{typeof(inactive), typeof(f), Vararg{Any}}
    Tuple{typeof(forward), FwdConfig, Annotation{typeof(f)}, Type{<:Annotation}, Annotation{Float64}}
        -> Tuple{typeof(forward), Any, Annotation{typeof(f)}, Vararg{Any}}
"""
function rule_group_sig(@nospecialize(sig))
    (sig isa DataType && sig <: Tuple && !Base.has_free_typevars(sig)) || return nothing
    params = sig.parameters
    isempty(params) && return nothing
    prefix = Any[]
    i = 1
    if params[1] === typeof(Core.kwcall) && length(params) >= 3
        # A rule called with keyword arguments: `kwcall(kwargs, rule, args...)`.
        push!(prefix, params[1])
        push!(prefix, Any)
        i = 3
    end
    R = params[i]
    Base.isvarargtype(R) && return nothing
    push!(prefix, R)
    group = if (R === typeof(EnzymeRules.forward) || R === typeof(EnzymeRules.augmented_primal) || R === typeof(EnzymeRules.reverse)) &&
            length(params) >= i + 2 && !Base.isvarargtype(params[i + 1]) && !Base.isvarargtype(params[i + 2])
        # `rule(config, func::Annotation{F}, ...)`
        func = params[i + 2]
        if func isa DataType && func <: Annotation && !isempty(func.parameters)
            func = Annotation{func.parameters[1]}
        end
        Tuple{prefix..., Any, func, Vararg{Any}}
    elseif length(params) >= i + 1 && !Base.isvarargtype(params[i + 1])
        # `rule(func::F, ...)`
        Tuple{prefix..., params[i + 1], Vararg{Any}}
    else
        Tuple{prefix..., Vararg{Any}}
    end
    return sig <: group ? group : nothing
end

function rule_edge end

function rule_edge_generator(world::UInt, source::Union{Method, LineNumberNode}, S, self, _)
    @nospecialize
    code = Any[Core.Compiler.ReturnNode(nothing)]
    ci = create_fresh_codeinfo(rule_edge, source, world, Core.svec(Symbol("#self#"), :S), code)
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))
    ci.edges = add_rule_lookup_edges!(Any[], S, nothing, world, min_world, max_world)
    bound_worlds!(ci, min_world, max_world)
    return ci
end

# The generated wrapper `rule_edge` is defined in src/late_generated.jl; see the note there.
#
# Its code holds the edges on the rule signature `S` in the internal method table (see
# above). It returns nothing: what matters is the `CodeInstance` Julia keeps of each
# specialization, with the edges, and with the world range the lookup holds in: open when
# it is made, and closed by the invalidation of one of its edges. A piece of code that
# takes an edge on the instance that holds in its world is invalidated with it. The
# instances precompile, and are verified against the loaded methods when the image loads.
# `RuleEdgeMethod`, the method of `rule_edge`, is defined with it.

"""
    add_rule_group_edge!(edges, group, world, min_world, max_world)

Add the edge for code that depends on the methods matching the rule signature `group` in
the internal method table in `world`: an edge on the code of `rule_edge(group)` that
holds in `world`, which has the edges of the lookup (`add_rule_lookup_edges!`).
`min_world` and `max_world` are narrowed to the worlds it holds in.
"""
function add_rule_group_edge!(edges::Vector{Any}, @nospecialize(group::Type), world::UInt, min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt})
    sig = Tuple{typeof(rule_edge), Type{group}}
    mi = ccall(
        :jl_specializations_get_linfo, Ref{Core.MethodInstance},
        (Any, Any, Any), RuleEdgeMethod, sig, Core.svec(group)
    )
    ci = constant_code_instance(mi, world)
    if ci === nothing
        Core.Compiler.return_type(sig, world)
        ci = constant_code_instance(mi, world)
    end
    if ci === nothing
        # Inference kept no code for the call: take the edges of the lookup here.
        return add_rule_lookup_edges!(edges, group, nothing, world, min_world, max_world)
    end
    min_world[] = max(min_world[], ci.min_world)
    max_world[] = min(max_world[], ci.max_world)
    @static if VERSION >= v"1.12-"
        push!(edges, ci)
    else
        push!(edges, mi)
    end
    return edges
end

"""
    add_overlay_rule_edges!(edges, sig, table, world, min_world, max_world)

Add the edges for code that depends on the methods of the overlay method table `table`
that match `sig` in `world`, and narrow `min_world` and `max_world` to the worlds the
lookup holds in.

Before Julia 1.12 these are the edges of the lookup ([`add_rule_lookup_edges!`](@ref)):
Julia keeps the edge on a signature in the method table it is for. Since Julia 1.12 they
are the methods that matched, so that the code is invalidated when one of them is replaced
or deleted. An edge on a signature is then checked against a method defined in any method
table, overlay tables included, and the caller takes the one of the internal method table
([`add_rule_edges!`](@ref)). The record of the lookup is left out: Julia verifies it
against the internal method table when a package image loads, where it would never hold.
Nor does Julia then check the edge on a signature against the overlay tables
(JuliaLang/julia#63959): code in a package image that depends on a lookup that found
nothing in an overlay table does not notice a rule defined there before the image loads.
"""
function add_overlay_rule_edges!(edges::Vector{Any}, @nospecialize(sig), table::Core.MethodTable, world::UInt, min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt})
    @static if VERSION < v"1.12-"
        return add_rule_lookup_edges!(edges, sig, table, world, min_world, max_world)
    else
        matches = lookup_rule_methods(sig, table, world, min_world, max_world)
        if !(matches isa Vector)
            # Not a lookup Julia answers in full: the code holds in `world` only.
            min_world[] = max(min_world[], world)
            max_world[] = min(max_world[], world)
            return edges
        end
        for match in matches
            match = match::Core.MethodMatch
            push!(
                edges, ccall(
                    :jl_specializations_get_linfo, Ref{Core.MethodInstance},
                    (Any, Any, Any), match.method, match.spec_types, match.sparams
                )
            )
        end
        return edges
    end
end

# The edge on the rule signature `sig` in the internal method table: the one of its group,
# once for the signatures in `seen`.
function add_rule_signature_edge!(edges::Vector{Any}, seen::Base.IdSet{Any}, @nospecialize(sig), world::UInt, min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt})
    group = rule_group_sig(sig)
    key = group === nothing ? sig : group
    key in seen && return edges
    push!(seen, key)
    if group === nothing
        add_rule_lookup_edges!(edges, sig, nothing, world, min_world, max_world)
    else
        add_rule_group_edge!(edges, group, world, min_world, max_world)
    end
    return edges
end

"""
    add_rule_edges!(edges, deps, Mode, world, min_world, max_world)

Add the edges that keep code built in `world` from the rule answers `deps` current, and
narrow `min_world` and `max_world` to the worlds the answers hold in; the caller bounds
the code it returns with them ([`bound_worlds!`](@ref)).

For each lookup in the internal method table, the edge is the one of its group
([`add_rule_group_edge!`](@ref)). A lookup in an overlay method table has the edges of
[`add_overlay_rule_edges!`](@ref), and since Julia 1.12 the edge of its group as well:
Julia then checks the edges on a signature against a method defined in any method table,
so the edge of the group also tells of a rule a back-end defines in its overlay table.
When `deps` does not have all the answers the code depends on, the edges are those of
every rule (`add_coarse_rule_edges!`).
"""
function add_rule_edges!(edges::Vector{Any}, deps::RuleDeps, Mode::API.CDerivativeMode, world::UInt, min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt})
    if deps.coarse
        add_coarse_rule_edges!(edges, Mode, world, min_world, max_world)
    end
    seen = Base.IdSet{Any}()
    for answer in deps.answers
        answer = answer::RuleAnswer
        # An answer made in another world (that of a thunk this code contains, say) has to
        # be the answer in this one.
        holds = answer.min_world <= world <= answer.max_world
        for lookup in answer.lookups
            table = lookup.table
            if !(table === nothing || table isa Core.MethodTable)
                # Not a lookup that can be told to hold in another world.
                min_world[] = max(min_world[], world)
                max_world[] = min(max_world[], world)
                continue
            end
            if !holds
                matches = lookup_rule_methods(lookup.sig, table, world, Ref{UInt}(typemin(UInt)), Ref{UInt}(typemax(UInt)))
                if !(matches isa Vector) || !same_methods(matches, lookup.methods)
                    min_world[] = max(min_world[], world)
                    max_world[] = min(max_world[], world)
                end
            end
            if table === nothing
                add_rule_signature_edge!(edges, seen, lookup.sig, world, min_world, max_world)
            else
                usig = Base.unwrap_unionall(lookup.sig)
                rule = usig isa DataType && !isempty(usig.parameters) ? usig.parameters[1] : Any
                rule = (rule isa Type && !Base.has_free_typevars(rule)) ? rule : Any
                key = (rule, table)
                if !(key in seen)
                    push!(seen, key)
                    add_overlay_rule_edges!(edges, Tuple{rule, Vararg{Any}}, table, world, min_world, max_world)
                end
                @static if VERSION >= v"1.12-"
                    add_rule_signature_edge!(edges, seen, lookup.sig, world, min_world, max_world)
                end
            end
        end
    end
    return edges
end

"""
    clear_rule_caches!()

Forget the rule answers of this session (see `clear_caches!`).
"""
function clear_rule_caches!()
    @lock RuleAnswerCacheLock empty!(RuleAnswerCache)
    return nothing
end
