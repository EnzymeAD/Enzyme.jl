using Enzyme, Test

@testset "lazy compiler initialization" begin
    # The handlers that `Compiler` registers reach the compiler, so it and its JIT are set up
    # on first use and have no `__init__`, which would be a root of a program that `juliac`
    # trims. `API` and `FFI` keep one, which only runs if Julia's code generator is loaded.
    for mod in (Enzyme.Compiler, Enzyme.Compiler.JIT)
        @test !isdefined(mod, :__init__)
    end
    for mod in (Enzyme.API, Enzyme.Compiler.FFI)
        @test isdefined(mod, :__init__)
    end
    @test Enzyme.has_codegen()

    # Setting libEnzyme CL flags before the first differentiation must not be clobbered when
    # lazy compiler initialization runs.
    code = """
    using Enzyme
    Enzyme.API.typeWarning!(true)
    Enzyme.API.zcache!(false)
    Enzyme.API.memmove_warning!(true)
    Enzyme.API.EnzymeNonPower2Cache!(true)
    Enzyme.API.fast_math!(true)
    res = Enzyme.autodiff(Reverse, x -> x * x * x, Active(2.0))[1][1]
    tw = Enzyme.API.EnzymeGetCLBool(cglobal((:EnzymeTypeWarning, Enzyme.API.libEnzyme)))
    zc = Enzyme.API.EnzymeGetCLBool(cglobal((:EnzymeZeroCache, Enzyme.API.libEnzyme)))
    mw = Enzyme.API.EnzymeGetCLBool(cglobal((:EnzymeMemmoveWarning, Enzyme.API.libEnzyme)))
    np = Enzyme.API.EnzymeGetCLBool(cglobal((:EnzymeNonPower2Cache, Enzyme.API.libEnzyme)))
    fm = Enzyme.API.EnzymeGetCLBool(cglobal((:EnzymeFastMath, Enzyme.API.libEnzyme)))
    print(res, " ", Int(tw), " ", Int(zc), " ", Int(mw), " ", Int(np), " ", Int(fm))
    """
    out = IOBuffer()
    err = IOBuffer()
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "lazy-init child failed:\n", String(take!(err)))
    @test ok
    if ok
        fields = split(String(take!(out)))
        @test length(fields) == 6
        if length(fields) == 6
            @test parse(Float64, fields[1]) ≈ 12.0
            @test fields[2:6] == ["1", "0", "1", "1", "1"]
        end
    end
end
