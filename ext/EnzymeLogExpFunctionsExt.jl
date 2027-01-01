module EnzymeLogExpFunctionsExt

using LogExpFunctions
using Enzyme

function __init__()
    Enzyme.Compiler.known_ops[typeof(LogExpFunctions.xlogy)] = (:xlogy_jl, 2, nothing)
    Enzyme.Compiler.known_ops[typeof(LogExpFunctions.xlog1py)] = (:xlog1py_jl, 2, nothing)
    Enzyme.Compiler.known_ops[typeof(LogExpFunctions.xexpy)] = (:xexpy_jl, 2, nothing)
    Enzyme.Compiler.known_ops[typeof(LogExpFunctions.xlogx)] = (:xlogx_jl, 1, nothing)
    Enzyme.Compiler.known_ops[typeof(LogExpFunctions.logistic)] = (:logistic_jl, 1, nothing)
    Enzyme.Compiler.known_ops[typeof(LogExpFunctions.logaddexp)] = (:logaddexp_jl, 2, nothing)
    Enzyme.Compiler.known_ops[typeof(LogExpFunctions.logsubexp)] = (:logsubexp_jl, 2, nothing)
    return nothing
end

end
