module CallbackWorldTests

using Enzyme
using Test

_cb_version() = 1

function _call_cb_in_ctx(cptr::Ptr{Cvoid}, world::UInt)
    return Enzyme.@with Enzyme.ENZYME_CONTEXT => Enzyme.EnzymeContext(world) begin
        ccall(cptr, Int, ())
    end
end

@testset "callback_cfunction compiler_world restoration" begin
    old_world = Base.get_world_counter()
    cptr = Enzyme.@callback_cfunction(_cb_version, Int, ())
    @eval _cb_version() = 2

    # Without an active EnzymeContext, callback runs in the current TLS world.
    @test ccall(cptr, Int, ()) == 2

    # With an active EnzymeContext captured at `old_world`, callback restores `compiler_world`.
    res = Base.invoke_in_world(old_world, _call_cb_in_ctx, cptr, old_world)
    @test res == 1
end

@testset "CheckNan sanitize callback" begin
    f_nan(x) = sin(x) / x
    @test isnan(autodiff(Reverse, f_nan, Active(0.0))[1][1])
    prev = Enzyme.Compiler.CheckNan[]
    try
        Enzyme.Compiler.CheckNan[] = true
        g_nan(x) = sin(x) / x
        @test_throws Enzyme.Compiler.EnzymeNoDerivativeError autodiff(Reverse, g_nan, Active(0.0))
    finally
        Enzyme.Compiler.CheckNan[] = prev
    end
end

end # module CallbackWorldTests
