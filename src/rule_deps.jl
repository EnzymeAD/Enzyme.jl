# Which rules apply to a call.
#
# Whether a call of signature `specTypes` has a rule of some kind (`forward`,
# `augmented_primal`, `inactive`, ...) is a method lookup. An answer is a record
# ([`RuleAnswer`](@ref)): the value, the lookups it made (misses included) and the worlds
# the lookups hold in. The records are kept in a table (`RuleAnswerCache`), where an entry
# answers the worlds of its range.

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
    rule_sig_answer(sig, world, view)

The [`RuleAnswer`](@ref) to whether a method matches `sig` in `world`, looked up under the
method table view `view` (`nothing` for the internal table): from `RuleAnswerCache`, or
from the lookup when the table has no entry that holds in `world`.
"""
function rule_sig_answer(@nospecialize(sig), world::UInt, @nospecialize(view))::RuleAnswer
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
    rule_applies(rule, specTypes, world, view)

Whether a call of signature `specTypes` has a method of `rule` in `world`, looked up under
the method table view `view` (`nothing` for the internal table). See
[`rule_sig_answer`](@ref).
"""
function rule_applies(@nospecialize(rule), @nospecialize(specTypes::Type), world::UInt, @nospecialize(view))::Bool
    return rule_sig_answer(rule_query_sig(rule, specTypes), world, view).value
end

function is_isbits_deepcopy(@nospecialize(specTypes::Type))::Bool
    specTypes isa DataType || return false
    length(specTypes.parameters) == 2 || return false
    specTypes.parameters[1] === typeof(Base.deepcopy) || return false
    T = specTypes.parameters[2]
    if T isa DataType
        return Base.isbitstype(T)
    elseif T isa Union
        return Base.isbitsunion(T)
    end
    return false
end

# Whether a call of signature `specTypes` should dispatch to a custom rule of
# kind `rule` (`EnzymeRules.forward` or `EnzymeRules.augmented_primal`).
# `Base.deepcopy` short-circuits `isbitstype(typeof(x)) && return x`, so its
# built-in rule is unnecessary for `isbitstype`/`isbitsunion` values and
# blocking inlining would force its `@nospecialize` argument to be boxed and
# called dynamically. Still honour any user-defined rule outside `Enzyme`.
function has_custom_rule(@nospecialize(rule), @nospecialize(specTypes::Type), world::UInt, @nospecialize(view))::Bool
    answer = rule_sig_answer(rule_query_sig(rule, specTypes), world, view)
    answer.value || return false
    if is_isbits_deepcopy(specTypes)
        for lookup in answer.lookups
            if !(lookup.table === nothing || lookup.table isa Core.MethodTable)
                return true
            end
            for m in lookup.methods
                (m::Method).module === Enzyme || return true
            end
        end
        return false
    end
    return true
end

cached_has_frule(specTypes::Type, world::UInt, method_table)::Bool =
    has_custom_rule(EnzymeRules.forward, specTypes, world, method_table)
cached_has_rrule(specTypes::Type, world::UInt, method_table)::Bool =
    has_custom_rule(EnzymeRules.augmented_primal, specTypes, world, method_table)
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
    clear_rule_caches!()

Forget the rule answers of this session (see `clear_caches!`).
"""
function clear_rule_caches!()
    @lock RuleAnswerCacheLock empty!(RuleAnswerCache)
    return nothing
end
