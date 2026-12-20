module RuleInvalidation

using Test
using Enzyme
import .EnzymeRules: forward, inactive

issue696(x) = x^2
call_issue696(args...) = issue696(args...)

@test autodiff(Forward, issue696, Duplicated(1.0, 1.0))[1] ≈ 2.0
@test autodiff(Forward, call_issue696, Duplicated(1.0, 1.0))[1] ≈ 2.0

# should invalidate cache for the previous result
forward(config, ::Const{typeof(issue696)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated) =
    10 + 2 * x.val * x.dval
forward(config, func::Const{typeof(issue696)}, ::Type{<:Duplicated}, x::Duplicated) =
    Duplicated(func.val(x.val), 10 + 2 * x.val * x.dval)

@test autodiff(Forward, issue696, Duplicated(1.0, 1.0))[1] ≈ 12.0
@test autodiff(Forward, call_issue696, Duplicated(1.0, 1.0))[1] ≈ 12.0

# should invalidate cache for the previous result again
forward(config, ::Const{typeof(issue696)}, ::Type{<:DuplicatedNoNeed}, x::Duplicated) =
    20 + 2 * x.val * x.dval
forward(config, func::Const{typeof(issue696)}, ::Type{<:Duplicated}, x::Duplicated) =
    Duplicated(func.val(x.val), 20 + 2 * x.val * x.dval)

@test autodiff(Forward, issue696, Duplicated(1.0, 1.0))[1] ≈ 22.0
@test autodiff(Forward, call_issue696, Duplicated(1.0, 1.0))[1] ≈ 22.0

# check that `Base.delete_method` works as expected
# Loop required because on 1.12 delete_method uncovers the previous method
while !isempty(methods(forward, Tuple{Any, Const{typeof(issue696)}, Vararg{Any}}))
    for m in methods(forward, Tuple{Any, Const{typeof(issue696)}, Vararg{Any}})
        Base.delete_method(m)
    end
end
@test autodiff(Forward, issue696, Duplicated(1.0, 1.0))[1] ≈ 2.0
@test autodiff(Forward, call_issue696, Duplicated(1.0, 1.0))[1] ≈ 2.0

# now test invalidation for `inactive`
inactive(::typeof(issue696), args...) = nothing
@test autodiff(Forward, issue696, Duplicated(1.0, 1.0))[1] ≈ 0.0
@test autodiff(Forward, call_issue696, Duplicated(1.0, 1.0))[1] ≈ 0.0

# check that `Base.delete_method` works as expected
for m in methods(inactive, Tuple{typeof(issue696), Vararg{Any}})
    Base.delete_method(m)
end

# The thunk has an edge on the `inactive` method it was built from, so deleting the method
# invalidates it (an edge on the signature alone does so only since Julia 1.13.1,
# JuliaLang/julia#63227).
@test autodiff(Forward, issue696, Duplicated(1.0, 1.0))[1] ≈ 2.0
@test autodiff(Forward, call_issue696, Duplicated(1.0, 1.0))[1] ≈ 2.0

# A rule that only a nested compilation uses: an `autodiff_deferred` job, or an `autodiff`
# inside the differentiated code, whose thunk the outer compilation imports. The outer
# thunk is built from the rule lookups of the inner one, so deleting the rule invalidates
# it. Two outer functions share the inner compilation: the second takes it from the cache.
nested_g(x; a = 1.0) = a * x * x
nested_inner(x) = nested_g(x) + 1
nested_deferred1(x) = autodiff_deferred(Forward, Const(nested_inner), Duplicated, Duplicated(x, 1.0))[1] * x
nested_deferred2(x) = autodiff_deferred(Forward, Const(nested_inner), Duplicated, Duplicated(x, 1.0))[1] * x * 2
nested_autodiff1(x) = autodiff(Forward, nested_inner, Duplicated(x, 1.0))[1] * x
nested_autodiff2(x) = autodiff(Forward, nested_inner, Duplicated(x, 1.0))[1] * x * 2
nested_grad(f) = autodiff(Forward, f, Duplicated(3.0, 1.0))[1]
const nested_outers = (nested_deferred1, nested_deferred2, nested_autodiff1, nested_autodiff2)

function delete_all(f, sig)
    # Deleting a method that replaced another brings the replaced one back (since Julia 1.12).
    while !isempty(methods(f, sig))
        for m in methods(f, sig)
            Base.delete_method(m)
        end
    end
    return nothing
end

@testset "inactive rule used only by a nested compilation" begin
    @eval inactive(::typeof(nested_g), args...) = nothing
    @test Base.invokelatest(map, nested_grad, nested_outers) == (0.0, 0.0, 0.0, 0.0)
    delete_all(inactive, Tuple{typeof(nested_g), Vararg{Any}})
    @test Base.invokelatest(map, nested_grad, nested_outers) == (12.0, 24.0, 12.0, 24.0)
end

# The rule says that the derivative of `nested_g` is 100, so the outer functions are
# `100x` and `200x`. Without it, they are `2x^2` and `4x^2`.
function nested_fwd(config, func, x, s)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(func.val(x.val), s * x.dval)
    elseif EnzymeRules.needs_shadow(config)
        return s * x.dval
    elseif EnzymeRules.needs_primal(config)
        return func.val(x.val)
    else
        return nothing
    end
end

@testset "keyword forward rule used only by a nested compilation" begin
    @eval forward(config::EnzymeRules.FwdConfig, func::Const{typeof(nested_g)}, RT::Type{<:Annotation}, x::Duplicated; a = 1.0) =
        nested_fwd(config, func, x, 100.0)
    @test Base.invokelatest(map, nested_grad, nested_outers) == (100.0, 200.0, 100.0, 200.0)
    delete_all(forward, Tuple{EnzymeRules.FwdConfig, Const{typeof(nested_g)}, Vararg{Any}})
    @test Base.invokelatest(map, nested_grad, nested_outers) == (12.0, 24.0, 12.0, 24.0)
end

# The same with the InlineABI: the code of the inner thunk is an `llvmcall` in the inner
# thunk, which the outer compilation sees through inference, not imported from
# `autodiff_cache`. The outer thunk is invalidated through the inference edge on the inner
# thunk.
inline_g(x) = x * x
inline_inner(x) = inline_g(x) + 1
const FwdInline = Enzyme.set_abi(Forward, Enzyme.InlineABI)
inline_outer1(x) = autodiff(FwdInline, inline_inner, Duplicated(x, 1.0))[1] * x
inline_outer2(x) = autodiff(FwdInline, inline_inner, Duplicated(x, 1.0))[1] * x * 2
inline_alone() = autodiff(FwdInline, inline_inner, Duplicated(3.0, 1.0))[1]
inline_nested() = (nested_grad(inline_outer1), nested_grad(inline_outer2))

@testset "inactive rule used only by a nested InlineABI compilation" begin
    @eval inactive(::typeof(inline_g), args...) = nothing
    @test Base.invokelatest(inline_alone) == 0.0
    @test Base.invokelatest(inline_nested) == (0.0, 0.0)
    delete_all(inactive, Tuple{typeof(inline_g), Vararg{Any}})
    @test Base.invokelatest(inline_alone) == 6.0
    # On Julia 1.10 the outer thunks keep the derivative of the deleted rule: the edge
    # through the inference of the inner thunk does not reach them.
    @test Base.invokelatest(inline_nested) == (12.0, 24.0) broken = VERSION < v"1.11"
end

end # module
