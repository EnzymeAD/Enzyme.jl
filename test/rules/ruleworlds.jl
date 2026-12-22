module RuleWorlds

# A thunk is compiled for the world it is asked for in, and holds only in the worlds the
# rule lookups of its compilation hold in. `ruleinvalidation.jl` walks forward in time; the
# cases here ask for a derivative in an older world after the rules changed in a newer one,
# as code does that is still running in the world it was started in (a task, a testset
# body, a function that loads a package). An edge cannot cover those: it only catches a
# method defined after the code was cached.

using Test
using Enzyme
import .EnzymeRules: forward, inactive

# The rule exists before anything is compiled, and the older world asks first.
older_first(x) = x^2
older_first_grad() = autodiff(Forward, older_first, Duplicated(1.0, 1.0))[1]

@testset "compiled first in a world from before the rule" begin
    w_before = Base.get_world_counter()
    @eval forward(config, ::Const{typeof(older_first)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated) =
        10 + 2 * x.val * x.dval
    @eval forward(config, func::Const{typeof(older_first)}, ::Type{<:Duplicated}, x::Duplicated) =
        Duplicated(func.val(x.val), 10 + 2 * x.val * x.dval)
    @test Base.invoke_in_world(w_before, older_first_grad) == 2.0
    # The thunk of the older world must not be the one the newest world gets.
    @test Base.invokelatest(older_first_grad) == 12.0
end

# The newest world compiles first, then an older one, then the newest asks again.
added_callee(x) = x * x
added_outer(x) = added_callee(x) * 3.0
added_grad() = autodiff(Forward, added_outer, Duplicated(2.0, 1.0))[1]

@testset "an older world asked between two calls of the newest" begin
    w_before = Base.get_world_counter()
    @eval inactive(::typeof(added_callee), args...) = nothing
    @test Base.invokelatest(added_grad) == 0.0
    @test Base.invoke_in_world(w_before, added_grad) == 12.0
    @test Base.invokelatest(added_grad) == 0.0
end

# The same with a rule that the newest world no longer has.
deleted_callee(x) = x * x
deleted_outer(x) = deleted_callee(x) * 3.0
deleted_grad() = autodiff(Forward, deleted_outer, Duplicated(2.0, 1.0))[1]
deleted_rules() = methods(inactive, Tuple{typeof(deleted_callee), Vararg{Any}})

@testset "a rule deleted in the newest world" begin
    @eval inactive(::typeof(deleted_callee), args...) = nothing
    w_rule = Base.get_world_counter()
    for m in Base.invokelatest(deleted_rules)
        Base.delete_method(m)
    end
    @test Base.invokelatest(deleted_grad) == 12.0
    @test Base.invoke_in_world(w_rule, deleted_grad) == 0.0
    @test Base.invokelatest(deleted_grad) == 12.0
end

deleted_fwd_callee(x) = x * x
deleted_fwd_outer(x) = deleted_fwd_callee(x) * 3.0
deleted_fwd_grad() = autodiff(Forward, deleted_fwd_outer, Duplicated(2.0, 1.0))[1]
deleted_fwd_rules() = methods(forward, Tuple{Any, Const{typeof(deleted_fwd_callee)}, Vararg{Any}})

@testset "a forward rule deleted in the newest world" begin
    @eval forward(config, ::Const{typeof(deleted_fwd_callee)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated) =
        100.0 * x.dval
    @eval forward(config, func::Const{typeof(deleted_fwd_callee)}, ::Type{<:Duplicated}, x::Duplicated) =
        Duplicated(func.val(x.val), 100.0 * x.dval)
    w_rule = Base.get_world_counter()
    for m in Base.invokelatest(deleted_fwd_rules)
        Base.delete_method(m)
    end
    @test Base.invokelatest(deleted_fwd_grad) == 12.0
    @test Base.invoke_in_world(w_rule, deleted_fwd_grad) == 300.0
    @test Base.invokelatest(deleted_fwd_grad) == 12.0
end

# A thunk compiled before the rule is still the right one for a world between its
# compilation and the rule.
between(x) = x^2
between_grad() = autodiff(Forward, between, Duplicated(1.0, 1.0))[1]
between_unrelated() = 1

@testset "a world between the compilation and the rule" begin
    @test Base.invokelatest(between_grad) == 2.0
    @eval between_unrelated() = 2
    w_between = Base.get_world_counter()
    @eval forward(config, ::Const{typeof(between)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated) =
        10 + 2 * x.val * x.dval
    @eval forward(config, func::Const{typeof(between)}, ::Type{<:Duplicated}, x::Duplicated) =
        Duplicated(func.val(x.val), 10 + 2 * x.val * x.dval)
    @test Base.invoke_in_world(w_between, between_grad) == 2.0
    @test Base.invokelatest(between_grad) == 12.0
end

@testset "diagnostic formatting respects compilation world" begin
    @test Enzyme._safe_string(Float64) == "Float64"
    @test Enzyme._safe_show_backtrace(StackTraces.StackFrame[]) isa String

    code = raw"""
        import Enzyme
        using Test

        struct WorldShowFoo end
        w0 = Base.get_world_counter()

        Base.show(io::IO, ::Type{WorldShowFoo}) = print(io, "SHOW_AT_W1")
        w1 = Base.get_world_counter()

        Base.show(io::IO, ::Type{WorldShowFoo}) = print(io, "SHOW_AT_W2")

        @generated function format_in_frozen(::Val{W_frozen}, ::Val{W_target}, ::Type{T}) where {W_frozen, W_target, T}
            s = Enzyme.@with Enzyme.ENZYME_CONTEXT => Enzyme.EnzymeContext(W_target) begin
                Core._call_in_world_total(W_frozen, Enzyme._safe_string, T)
            end
            return :($s)
        end

        ctx1 = Enzyme.EnzymeContext(w1)
        Enzyme.@with Enzyme.ENZYME_CONTEXT => ctx1 begin
            @test Base.invoke_in_world(w0, Enzyme._safe_string, WorldShowFoo) == "SHOW_AT_W1"
        end
        @test format_in_frozen(Val(w0), Val(w1), WorldShowFoo) == "SHOW_AT_W1"
        @test Enzyme._safe_string(WorldShowFoo) == "SHOW_AT_W2"
    """
    exec = String[
        arg for arg in Base.julia_cmd().exec if !(
                startswith(arg, "--check-bounds") ||
                startswith(arg, "--code-coverage") ||
                startswith(arg, "--track-allocation") ||
                startswith(arg, "--inline") ||
                startswith(arg, "--pkgimages")
            )
    ]
    push!(exec, "--pkgimages=yes")
    @test success(`$(Cmd(exec)) --project=$(Base.active_project()) --startup-file=no -e $code`)
end

end # module
