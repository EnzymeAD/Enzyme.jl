using Enzyme, Test

@testset "lazy compiler initialization" begin
    # None of the compiler/API/JIT/FFI modules may define `__init__`, so `using Enzyme`
    # avoids eager compiler setup and `juliac --trim` does not root the compiler into
    # trimmed binaries.
    for mod in (
            Enzyme.API,
            Enzyme.Compiler,
            Enzyme.Compiler.JIT,
            Enzyme.Compiler.FFI,
            Enzyme.Compiler.FFI.BLASSupport,
        )
        @test !isdefined(mod, :__init__)
    end

    # Setting libEnzyme CL flags before the first differentiation must not be clobbered when
    # lazy compiler initialization runs.
    code = """
    using Enzyme
    Enzyme.API.typeWarning!(true)
    Enzyme.API.zcache!(false)
    Enzyme.API.memmove_warning!(true)
    Enzyme.API.EnzymeNonPower2Cache!(true)
    res = Enzyme.autodiff(Reverse, x -> x * x * x, Active(2.0))[1][1]
    tw = Enzyme.API.EnzymeGetCLBool(cglobal((:EnzymeTypeWarning, Enzyme.API.libEnzyme)))
    zc = Enzyme.API.EnzymeGetCLBool(cglobal((:EnzymeZeroCache, Enzyme.API.libEnzyme)))
    mw = Enzyme.API.EnzymeGetCLBool(cglobal((:EnzymeMemmoveWarning, Enzyme.API.libEnzyme)))
    np = Enzyme.API.EnzymeGetCLBool(cglobal((:EnzymeNonPower2Cache, Enzyme.API.libEnzyme)))
    print(res, " ", Int(tw), " ", Int(zc), " ", Int(mw), " ", Int(np))
    """
    out = IOBuffer()
    err = IOBuffer()
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "lazy-init child failed:\n", String(take!(err)))
    @test ok
    if ok
        fields = split(String(take!(out)))
        @test length(fields) == 5
        if length(fields) == 5
            @test parse(Float64, fields[1]) ≈ 12.0
            @test fields[2:5] == ["1", "0", "1", "1"]
        end
    end
end
