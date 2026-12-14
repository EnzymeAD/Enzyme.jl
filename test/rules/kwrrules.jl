module KWReverseRules

    using Enzyme
    using Enzyme.EnzymeRules
    using Test

    function f_kw(x; kwargs...)
        return x^2
    end

    import .EnzymeRules: augmented_primal, reverse
    using .EnzymeRules

    function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(f_kw)}, ::Type{<:Active}, x::Active; kwargs...)
        @assert length(overwritten(config)) == 2
        if needs_primal(config)
            return AugmentedReturn(func.val(x.val), nothing, nothing)
        else
            return AugmentedReturn(nothing, nothing, nothing)
        end
    end

    function reverse(config::RevConfigWidth{1}, ::Const{typeof(f_kw)}, dret::Active, tape, x::Active; kwargs...)
        # TODO do we want kwargs here?
        @assert length(overwritten(config)) == 2
        if needs_primal(config)
            return (10 + 2 * x.val * dret.val,)
        else
            return (100 + 2 * x.val * dret.val,)
        end
    end

    @test Enzyme.autodiff(Enzyme.Reverse, f_kw, Active(2.0))[1][1] ≈ 104.0

    # TODO: autodiff wrapper with kwargs support
    g(x, y) = f_kw(x; val = y)

    @test Enzyme.autodiff(Enzyme.Reverse, g, Active(2.0), Const(42.0))[1][1] ≈ 104.0


    function f_kw2(x; kwargs...)
        return x^2
    end

    function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(f_kw2)}, ::Type{<:Active}, x::Active)
        if needs_primal(config)
            return AugmentedReturn(func.val(x.val), nothing, nothing)
        else
            return AugmentedReturn(nothing, nothing, nothing)
        end
    end

    function reverse(config::RevConfigWidth{1}, ::Const{typeof(f_kw2)}, dret::Active, tape, x::Active)
        if needs_primal(config)
            return (10 + 2 * x.val * dret.val,)
        else
            return (100 + 2 * x.val * dret.val,)
        end
    end

    # Test that this errors due to missing kwargs in rule definition
    g2(x, y) = f_kw2(x; val = y)
    @test_throws MethodError autodiff(Reverse, g2, Active(2.0), Const(42.0))[1][1]


    function f_kw3(x; val = nothing)
        return x^2
    end

    function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(f_kw3)}, ::Type{<:Active}, x::Active; dval = nothing)
        if needs_primal(config)
            return AugmentedReturn(func.val(x.val), nothing, nothing)
        else
            return AugmentedReturn(nothing, nothing, nothing)
        end
    end

    function reverse(config::RevConfigWidth{1}, ::Const{typeof(f_kw3)}, dret::Active, tape, x::Active; dval = nothing)
        if needs_primal(config)
            return (10 + 2 * x.val * dret.val,)
        else
            return (100 + 2 * x.val * dret.val,)
        end
    end

    # Test that this errors due to missing kwargs in rule definition
    g3(x, y) = f_kw3(x; val = y)
    @test_throws MethodError autodiff(Reverse, g3, Active(2.0), Const(42.0))[1][1]

    function f_kw4(x; y = 2.0)
        return x * y
    end

    function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(f_kw4)}, ::Type{<:Active}, x::Active; y)
        @assert length(overwritten(config)) == 2
        if needs_primal(config)
            return AugmentedReturn(func.val(x.val), nothing, nothing)
        else
            return AugmentedReturn(nothing, nothing, nothing)
        end
    end

    function reverse(config::RevConfigWidth{1}, ::Const{typeof(f_kw4)}, dret::Active, tape, x::Active; y)
        @assert length(overwritten(config)) == 2
        return (1000 * y + 2 * x.val * dret.val,)
    end

    # Test that this errors due to missing kwargs in rule definition
    g4(x, y) = f_kw4(x; y)
    @test autodiff(Reverse, g4, Active(2.0), Const(42.0))[1][1] ≈ 42004.0
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(Reverse, g4, Active(2.0), Active(42.0))[1]

    # Issue #4094: non-constant kwargs NamedTuple with inline roots (Julia 1.12+)
    function f_kw_rooted(x; vec, flag = true)
        return flag ? x * vec[1] : x
    end
    function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(f_kw_rooted)}, ::Type{<:Active}, x::Active; vec, flag = true)
        return AugmentedReturn(needs_primal(config) ? func.val(x.val; vec, flag) : nothing, nothing, nothing)
    end
    function reverse(config::RevConfigWidth{1}, ::Const{typeof(f_kw_rooted)}, dret::Active, tape, x::Active; vec, flag = true)
        return (100 + 2 * x.val * dret.val,)
    end

    function f_kw_str_scale(x; tag = "", scale = 1.0)
        return isempty(tag) ? x : x * scale
    end
    function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(f_kw_str_scale)}, ::Type{<:Active}, x::Active; tag = "", scale = 1.0)
        return AugmentedReturn(needs_primal(config) ? func.val(x.val; tag, scale) : nothing, nothing, nothing)
    end
    function reverse(config::RevConfigWidth{1}, ::Const{typeof(f_kw_str_scale)}, dret::Active, tape, x::Active; tag = "", scale = 1.0)
        return (100 + 2 * x.val * dret.val,)
    end

    g_kw_rooted(x, v) = f_kw_rooted(x; vec = v, flag = true)
    g_kw_str_scale(x, s) = f_kw_str_scale(x; tag = "abc", scale = s)
    @test autodiff(Reverse, g_kw_rooted, Active, Active(2.0), Const([3.0]))[1][1] ≈ 104.0
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(Reverse, g_kw_rooted, Active, Active(2.0), Duplicated([3.0], [0.0]))
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(set_runtime_activity(Reverse), g_kw_rooted, Active, Active(2.0), Duplicated([3.0], [0.0]))
    @test_throws Enzyme.Compiler.NonConstantKeywordArgException autodiff(Reverse, g_kw_str_scale, Active, Active(2.0), Active(5.0))

    struct Closure2
        v::Vector{Float64}
        str::String
    end

    function (cl::Closure2)(x; width = 7)
        val = cl.v[1] * x * width
        cl.v[1] = 0.0
        return val
    end

    function wrapclos(cl, x)
        return cl(x; width = 9)
    end

    function EnzymeRules.augmented_primal(
            config::RevConfigWidth{1}, func::Const{Closure2},
            ::Type{<:Active}, args::Vararg{Active, N}; width = 7
        ) where {N}
        vec = copy(func.val.v)
        pval = func.val(args[1].val)
        primal = if EnzymeRules.needs_primal(config)
            pval
        else
            nothing
        end
        return AugmentedReturn(primal, nothing, vec)
    end

    function EnzymeRules.reverse(
            config::RevConfigWidth{1}, func::Const{Closure2},
            dret::Active, tape, args::Vararg{Active, N}; width = 7
        ) where {N}
        dargs = ntuple(Val(N)) do i
            7 * args[1].val * dret.val + tape[1] * 1000 + width * 100000
        end
        return dargs
    end

    @testset "KWClosure rule" begin
        cl = Closure2([3.14], "3.14")
        res = autodiff(Reverse, wrapclos, Active, Const(cl), Active(2.7))[1][2]
        @test res ≈ 7 * 2.7 + 3.14 * 1000 + 9 * 100000
        @test cl.v[1] ≈ 0.0
    end

end # KWReverseRules

module RootedEnzymeKwargBug

    using Test
    using Enzyme
    using Enzyme.EnzymeRules
    import .EnzymeRules: augmented_primal, reverse
    using .EnzymeRules

    # A function with an EnzymeRules custom rule, called via `Core.kwcall`.
    # Its kwargs deliberately mix a `Vector{Float64}` (a rooted/heap pointer) and
    # `Float64` scalars (non-rooted but active-by-default) — mirroring solve's
    # `(; saveat=[...], abstol=1e-6, reltol=1e-3)`.
    function f(x; saveat, abstol, reltol)
        return sum(abs2, x) * abstol
    end

    Enzyme.EnzymeRules.inactive_kwarg(::typeof(f), x; saveat, abstol, reltol) = nothing

    function augmented_primal(
            config::RevConfigWidth{1}, func::Const{typeof(f)},
            ::Type{<:Active}, x::Duplicated; saveat, abstol, reltol
        )
        primal = needs_primal(config) ? func.val(x.val; saveat, abstol, reltol) : nothing
        return AugmentedReturn(primal, nothing, nothing)
    end

    function reverse(
            config::RevConfigWidth{1}, ::Const{typeof(f)},
            dret::Active, tape, x::Duplicated; saveat, abstol, reltol
        )
        x.dval .+= 2 .* x.val .* abstol .* dret.val
        return (nothing,)
    end

    # Hide `f` behind a `Ref{Any}` so the call site is type-unstable: Enzyme can't
    # infer the callee and must route the kwcall through `runtime_generic_augfwd`
    # (the "path that's not inferred"), exactly as `solve` is reached in the real case.
    # The kwargs are literals here, so the whole kwargs NamedTuple is Constant — but
    # it contains the active-ish Vector + Floats.
    const FREF = Ref{Any}(f)
    g(x) = FREF[](x; saveat = [0.1, 0.2], abstol = 1.0e-6, reltol = 1.0e-3)

    @testset "KWClosure rule" begin
        x = [1.0, 0.1]
        dx = zero(x)
        autodiff(set_runtime_activity(Reverse), g, Active, Duplicated(x, dx))
    end

    struct KWClos
        v::Vector{Float64}
        s::Float64
    end

    f_kw6(c, x; tol) = c.v[1] * x

    function augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(f_kw6)}, ::Type{<:Active}, c, x::Active; tol)
        primal = needs_primal(config) ? func.val(c.val, x.val; tol) : nothing
        return AugmentedReturn(primal, nothing, nothing)
    end

    function reverse(config::RevConfigWidth{1}, ::Const{typeof(f_kw6)}, dret::Active, tape, c, x::Active; tol)
        return (nothing, c.val.v[1] * dret.val)
    end

    g6(p, tol) = Base.inferencebarrier(f_kw6)(KWClos(p, 1.0), p[2]; tol)

    # The augmented primal caches an argument on the tape before rejecting the
    # differentiable kwarg, so the reverse pass must get that tape to reach the
    # same error (#3781). Whether the kwargs are found to be differentiable
    # depends on the Julia version; if they are not, the rule applies.
    @testset "Differentiable kwarg with cached argument" begin
        dp = zeros(2)
        res = try
            autodiff(Reverse, g6, Active, Duplicated([1.5, 0.7], dp), Active(1.0e-8))
        catch err
            err
        end
        if res isa Exception
            @test res isa Enzyme.Compiler.NonConstantKeywordArgException
        else
            @test res == ((nothing, 0.0),)
            @test dp == [0.0, 1.5]
        end
    end

end # module
