module RuleSnapshot

# A rule that both modes depend on reaches both of them. Before Julia 1.11 Enzyme keeps the
# inference results of forward and of reverse mode in a cache each, and empties a cache when
# the rules it was filled under have changed. Both depend on the `inactive` rules: the mode
# that asks first after one is defined must not make the cache of the other look current.

using Test
using Enzyme
import .EnzymeRules: inactive

callee(x) = x * x
outer(x) = callee(x) * 3.0

fwd() = autodiff(Forward, outer, Duplicated(2.0, 1.0))[1]
rev() = autodiff(Reverse, outer, Active(2.0))[1][1]

# Both modes infer `outer` with `callee` inlined.
@test fwd() == 12.0
@test rev() == 12.0

inactive(::typeof(callee), args...) = nothing

# Forward mode asks first.
@test fwd() == 0.0
@test rev() == 0.0

end # module
