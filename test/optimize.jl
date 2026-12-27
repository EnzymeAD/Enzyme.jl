using Enzyme, LinearAlgebra, Test
using Random, Statistics

# check that our broadcast interpreter fix is correct for scalars
function bcast_sum(A)
    s = 0.0
    for i in 1:3
        s += abs2.(A[i])
    end
    return s
end
@testset "Broadcast interpreter" begin
    @test autodiff(Forward, bcast_sum, Duplicated([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]))[1] ≈ 28.0
end

function gcloaded_fixup(dest, src)
    N = size(src)
    dat = src.data
    len = N[1]

    i = 1
    while true
        j = 1
        while true
            ld = @inbounds if i <= j
                dat[(i - 1) * 2 + j]
            else
                dat[(j - 1) * 2 + i]
            end
            @inbounds dest[(i - 1) * 2 + j] = ld
            if j == len
                break
            end
            j += 1
        end
        if i == len
            break
        end
        i += 1
    end
    return nothing
end

@testset "GCLoaded fixup" begin
    H = Hermitian(Matrix([4.0 1.0; 2.0 5.0]))
    dest = Matrix{Float64}(undef, 2, 2)

    Enzyme.autodiff(
        ForwardWithPrimal,
        gcloaded_fixup,
        Const,
        Const(dest),
        Const(H),
    )[1]
    @test dest ≈ [4.0 2.0; 2.0 5.0]
    dest = Matrix{Float64}(undef, 2, 2)
    gcloaded_fixup(dest, H)
    @test dest ≈ [4.0 2.0; 2.0 5.0]
end

struct MyNormal
    sigma::Float64
    off::Float64
end

struct MvLocationScale{
        S, D, L,
    }
    location::L
    scale::S
    dist::D
end

@noinline function law(dist, flat::AbstractVector)
    n_dims = div(length(flat), 2)
    data = first(flat, n_dims)
    scale = Diagonal(data)
    return MvLocationScale(nothing, scale, dist)
end

function destructure(q::MvLocationScale)
    return diag(q.scale)
end


myxval(d::MyNormal, z::Real) = muladd(d.sigma, z, d.off)

function myrand!(rng::AbstractRNG, d::MyNormal, A::AbstractArray{<:Real})
    # randn!(rng, A)
    map!(Base.Fix1(myxval, d), A, A)
    return A
end

function man(q::MvLocationScale)
    dist = MyNormal(1.0, 0.0)

    out = ones(2, 3) # Array{Float64}(undef, (2,3))
    @inbounds myrand!(Random.default_rng(), dist, out)

    return q.scale[1] * out
end

function estimate_repgradelbo_ad_forward(params, dist)
    q = law(dist, params)
    samples = man(q)
    return mean(samples)
end

@testset "Removed undef arguments" begin
    T = Float64
    d = 2
    dist = MyNormal(1.0, 0.0)
    q = MvLocationScale(zeros(T, d), Diagonal(ones(T, d)), dist)
    params = destructure(q)

    ∇x = zero(params)
    fill!(∇x, zero(eltype(∇x)))

    estimate_repgradelbo_ad_forward(params, dist)

    Enzyme.autodiff(
        set_runtime_activity(Enzyme.ReverseWithPrimal),
        estimate_repgradelbo_ad_forward,
        Enzyme.Active,
        Enzyme.Duplicated(params, ∇x),
        Enzyme.Const(dist)
    )
end

@noinline function mc_g(i, _not_used)
    k = (0.25)
    return (i, k)
end

function mc_f(_not_used)
    i = (0.0, 3.9555)
    t = mc_g(i, _not_used)
    return t[1][2]
end

@testset "Memcopy of constant" begin
    @test Enzyme.autodiff(Enzyme.Forward, mc_f, Duplicated(2.7, 1.0))[1] ≈ 0.0
end

module RetTypeMod
    using Enzyme
    struct Stacked
    end

    @inline function myrand(td::Stacked, num_samples::Int)
        return Base.inferencebarrier(ones(1))
    end

    struct TestProb1 end

    logdensity(::TestProb1, θ) = sum(θ)

    struct TestProb2 end

    logdensity(::TestProb2, θ) = sum(θ)

    struct MvLocationScale
    end

    # This specialization improves AD performance of the sampling path
    @inline function myrand(
            q::MvLocationScale, num_samples::Int
        )
        return ones(5, num_samples)
    end

    function mymean(problem, A::AbstractArray)
        isempty(A) && return sum(Base.Fix1(logdensity, problem), A)
        x1 = sum(@inbounds first(A))
        return 1.0
    end

    function estimate_repgradelbo_ad_forward(problem, model)
        zs = myrand(model, 10)
        return mymean(problem, eachcol(zs))
    end

    function main()
        d = 5
        for prob in [TestProb1(), TestProb2()]
            q = if prob isa TestProb1
                MvLocationScale()
            else
                Stacked()
            end

            Enzyme.autodiff(
                Enzyme.Reverse,
                estimate_repgradelbo_ad_forward,
                Enzyme.Active,
                Enzyme.Const(prob),
                Enzyme.Const(q),
            )
        end
        return
    end

end

@testset "Indirect function call return type analysis" begin
    RetTypeMod.main()
end

const LBT = LinearAlgebra.BLAS.libblastrampoline

@noinline function blasdot(x, y)
    n = length(x)
    s = GC.@preserve x y begin
        DX, incx = LinearAlgebra.BLAS.vec_pointer_stride(x)
        DY, incy = LinearAlgebra.BLAS.vec_pointer_stride(y)
        result = Ref{ComplexF64}()
        ccall(
            (LinearAlgebra.BLAS.@blasfunc(cblas_zdotc_sub), LBT), Cvoid,
            (LinearAlgebra.BLAS.BlasInt, Ptr{ComplexF64}, LinearAlgebra.BLAS.BlasInt, Ptr{ComplexF64}, LinearAlgebra.BLAS.BlasInt, Ptr{ComplexF64}),
            n, DX, incx, DY, incy, result
        )
        result[]
    end
    return s
end

function fwd(x, y)
    return blasdot(x, y)
end

@testset "Parameter removal" begin
    # Test that we do not remove parameters, or replace with undef, any parameters from externally linked code (even if replaced via blas)
    fn = sprint() do io
        @test_warn r"Using fallback BLAS replacements for" Enzyme.Compiler.enzyme_code_llvm(io, fwd, Const, Tuple{Const{Vector{ComplexF64}}, Const{Vector{ComplexF64}}}; dump_module = true)
    end

    for s in split(fn, "\n")
        if occursin(s, "ejlstr")
            @test !(occursin(" undef", s) || occursin(" poison", s))
        end
    end

    # Now actually run it to make sure it doesn't crash (regression test for macOS ARM64)
    x = randn(ComplexF64, 3)
    y = randn(ComplexF64, 3)
    autodiff(Forward, Const(fwd), Const, Const(x), Const(y))
    @test true
end

@noinline readonly_arg_norm(c, b) = sqrt(c[1]^2 + c[2]^2 + c[3]^2 + b)

function readonly_arg_loop(s, coords)
    E = 0.0
    for i in eachindex(coords)
        E += readonly_arg_norm(coords[i], s * i)
    end
    return E
end

@testset "Read-only callee reading a reused argument slot" begin
    # Each tuple is passed through the same stack slot. The reverse pass stores
    # it again before calling the callee's derivative, which reads it. Marking
    # that derivative read-only must keep it reading argument memory, or the
    # stores are dropped and every iteration sees the last tuple.
    cs = [(i * 0.3, 0.1i^2 % 1.0, 0.2) for i in 1:6]
    exact = sum(i / (2 * sqrt(sum(abs2, cs[i]) + 1.3i)) for i in 1:6)
    @test autodiff(Reverse, readonly_arg_loop, Active, Active(1.3), Const(cs))[1][1] ≈ exact
end

@testset "set_readonly keeps every location" begin
    MemoryEffects = Enzyme.Compiler.LLVM.MemoryEffects
    RO = Enzyme.Compiler.set_readonly(MemoryEffects(:readwrite))
    @test RO == MemoryEffects(:read)
end

# A loop whose body calls a function that only writes on a throwing path (the
# bounds check) and loads an array's `Memory` pointer: the load must be hoisted,
# or Enzyme caches a GC pointer per iteration and the tape grows with the loop.
@noinline lookup_or_throw(r, i) = r[i]
function sum_squares_indirect(x, r)
    a = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        j = lookup_or_throw(r, i)
        a[i] = x[j] * x[j]
    end
    return sum(a)
end
function sum_squares_indirect_grad!(dx, x, r)
    Enzyme.autodiff(Reverse, sum_squares_indirect, Active, Duplicated(x, dx), Const(r))
    return nothing
end

@testset "Loop-invariant load hoisted past a read-only-or-throw call" begin
    function bytes(n)
        x = 0.5 .+ collect(1:n) ./ n
        r = collect(1:n)
        dx = zero(x)
        sum_squares_indirect_grad!(dx, x, r)
        @test dx ≈ 2 .* x
        return @allocated sum_squares_indirect_grad!(dx, x, r)
    end
    # Only `a` and its shadow may grow with `n`; a per-iteration tape of the
    # `Memory` pointer and its shadow would double that. Relies on
    # EnzymeAD/Enzyme#3264 (Enzyme_jll 0.0.296), which states
    # `enzyme_ReadOnlyOrThrow` in LLVM memory attributes so that LICM can hoist
    # the load past `lookup_or_throw`.
    @test bytes(2000) - bytes(10) < 3 * sizeof(Float64) * (2000 - 10)
end

function horner_loop(x, n)
    s = 0.0
    for _ in 1:n
        s = s * x + 1.0
    end
    return s
end
function horner_fixed(x)
    s = 0.0
    for _ in 1:8
        s = s * x + 1.0
    end
    return s
end
pre_ad_ir(f, types) = sprint() do io
    Enzyme.Compiler.enzyme_code_llvm(io, f, Active, types; run_enzyme = false, second_stage = false)
end

@testset "Unrolling before AD" begin
    # A loop with a runtime trip count is not runtime unrolled, as the reverse
    # pass inherits the loop's shape.
    ir = pre_ad_ir(horner_loop, Tuple{Active{Float64}, Const{Int}})
    @test count("fmul", ir) == 1
    # A loop with a small constant trip count is still fully unrolled.
    ir = pre_ad_ir(horner_fixed, Tuple{Active{Float64}})
    @test count("fmul", ir) == 8

    # d/dx of sum_{k=0}^{n-1} x^k
    x = 0.5
    @test autodiff(Reverse, horner_loop, Active, Active(x), Const(9))[1][1] ≈ sum(k * x^(k - 1) for k in 1:8)
    @test autodiff(Reverse, horner_fixed, Active, Active(x))[1][1] ≈ sum(k * x^(k - 1) for k in 1:7)
end

function sum_squares_ptr(x)
    s = 0.0
    # Load through a pointer so the loop has no bounds checks, and vectorizes
    # also under `--check-bounds=yes`.
    GC.@preserve x begin
        p = pointer(x)
        @simd for i in 1:length(x)
            s += abs2(unsafe_load(p, i))
        end
    end
    return s
end

@testset "Reverse loop vectorizes without gathers" begin
    x = collect(1.0:100.0)
    dx = zero(x)
    autodiff(Reverse, sum_squares_ptr, Active, Duplicated(x, dx))
    @test dx ≈ 2 .* x
    # Unrolling the reverse loop before vectorizing it left a strided loop that
    # the vectorizer could only vectorize with gathers and scatters.
    ir = sprint() do io
        Enzyme.Compiler.enzyme_code_llvm(io, sum_squares_ptr, Active, Tuple{Duplicated{Vector{Float64}}})
    end
    @test !occursin("masked.gather", ir)
    @test !occursin("masked.scatter", ir)
end

mutable struct TypeNamesPair
    a::Vector{Float64}
    b::Float64
end
typenames_loss(p::TypeNamesPair) = sum(abs2, p.a) * p.b

@testset "EmitTypeNames" begin
    # The printed type names are debug output only; turning them on must not change
    # the derivative.
    Enzyme.Compiler.EmitTypeNames[] = true
    try
        p = TypeNamesPair([1.0, 2.0], 3.0)
        dp = TypeNamesPair([0.0, 0.0], 0.0)
        autodiff(Reverse, typenames_loss, Active, Duplicated(p, dp))
        @test dp.a ≈ [6.0, 12.0]
        @test dp.b ≈ 5.0
    finally
        Enzyme.Compiler.EmitTypeNames[] = false
    end
end

# The fake use that keeps the argument of a function with a custom rule alive
# must survive in a nounwind function, or the Attributor drops stores of fields
# the primal body does not read but the rule does (#3733).
struct FakeUseCache
    du::Vector{Float64}
    dual_du::Vector{Float64}
end
fakeuse_tmp(c::FakeUseCache) = c.du

fakeuse_shadow(c::FakeUseCache) = FakeUseCache(zero(c.du), zero(c.dual_du))

function Enzyme.EnzymeRules.forward(
        config::Enzyme.EnzymeRules.FwdConfig, ::Const{typeof(fakeuse_tmp)},
        ::Type{<:Annotation}, c::Const{FakeUseCache}
    )
    s = fakeuse_shadow(c.val).du
    return Enzyme.EnzymeRules.needs_primal(config) ? Duplicated(c.val.du, s) : s
end

function fakeuse_square!(du, u, c)
    o = fakeuse_tmp(c)
    o .= u .* u
    du .= o
    return nothing
end

@testset "Fake use survives in a nounwind function" begin
    c = FakeUseCache(zeros(3), zeros(3))
    x = [1.0, 2.0, 3.0]
    dx = zeros(3)
    ddx = zeros(3)
    autodiff(Forward, fakeuse_square!, Duplicated(dx, ddx), Duplicated(x, [1.0, 0, 0]), Const(c))
    @test ddx == [2.0, 0.0, 0.0]
end

# A temporary large enough that its buffer is malloc'd rather than pooled.
function scaled_first(a)
    t = similar(a)
    t .= a .* 2
    return t[1]
end

function scaled_first_grads!(dx, x, n)
    for _ in 1:n
        fill!(dx, 0)
        autodiff(Reverse, Const(scaled_first), Active, Duplicated(x, dx))
    end
    return nothing
end

@static if VERSION >= v"1.11"
    @testset "Shadow memory length is set before the next safepoint" begin
        x = randn(1000)
        dx = zeros(1000)
        scaled_first_grads!(dx, x, 10)
        @test dx[1] == 2.0
        GC.gc()
        before = Base.gc_num()
        scaled_first_grads!(dx, x, 100_000)
        # An unset length makes the GC account a huge malloc'd buffer as
        # promoted, which forces full collections.
        @test Base.GC_Diff(Base.gc_num(), before).full_sweep == 0
    end
end

function nested_foldl_log(alpha, X)::Float64
    return sum(col -> sum(p -> (p[1] - 1.0) * log(p[2]), zip(alpha, col)), eachcol(X))
end

@testset "Nested foldl does not retain cycle-limited inference tree" begin
    alpha = fill(2.0, 5)
    X = fill(0.2, 5, 10)
    expected = (alpha .- 1.0) ./ X

    dX = zero(X)
    autodiff(set_runtime_activity(Reverse, true), Const(nested_foldl_log), Active, Const(alpha), Duplicated(X, dX))
    @test dX ≈ expected

    res = autodiff(set_runtime_activity(Forward, true), Const(nested_foldl_log), Duplicated, Const(alpha), Duplicated(X, ones(size(X))))[1]
    @test res ≈ sum(expected)

    @static if VERSION >= v"1.12.0-DEV.1823"
        TT = Tuple{Const{Vector{Float64}}, Duplicated{Matrix{Float64}}}
        for (mode, ret) in ((Enzyme.API.DEM_ForwardMode, Duplicated), (Enzyme.API.DEM_ReverseModeCombined, Active))
            ir = sprint() do io
                Enzyme.Compiler.enzyme_code_llvm(
                    io, nested_foldl_log, ret, TT;
                    mode, RuntimeActivity = true, dump_module = true,
                )
            end
            in_foldl = false
            found_foldl = false
            has_runtime_generic = false
            for line in split(ir, '\n')
                if startswith(line, "define ")
                    in_foldl = occursin("_foldl_impl", line)
                    found_foldl |= in_foldl
                elseif in_foldl && occursin("runtime_generic", line)
                    has_runtime_generic = true
                end
            end
            @test found_foldl
            @test !has_runtime_generic
        end
    end
end

@noinline function safepoint_check_valid(v::Vector{Float64}, k::Int)
    s = true
    GC.@preserve v begin
        p = pointer(v)
        for i in 1:8
            s &= isfinite(unsafe_load(p, i + (k & 7)))
        end
    end
    return s
end

@noinline function safepoint_make_and_check(x::Vector{Float64})
    v = similar(x)
    @inbounds for i in eachindex(x)
        v[i] = x[i] * 2.0 + 1.0
    end
    ok = true
    for k in 1:16
        ok &= safepoint_check_valid(v, k)
    end
    return v, ok
end

function safepoint_readonly_outer(x::Vector{Float64})
    v, ok = safepoint_make_and_check(x)
    return ok ? sum(v) : 0.0
end

@noinline function safepoint_math_kernel(x::Vector{Float64})
    work = Vector{Float64}(undef, length(x))
    s = 0.0
    @inbounds for i in eachindex(x)
        z = tanh(x[i])
        work[i] = sqrt(1.0 - z * z)
        s += z * work[i]
    end
    return s
end

@testset "Safepoint-reaching functions drop readonly before GC lowering (#4348, #4054)" begin
    function is_non_safepoint_attr(body::AbstractString)
        occursin(r"\b(readonly|readnone|argmemonly)\b", body) && return true
        m = match(r"memory\(([^)]+)\)", body)
        m === nothing && return false
        spec = m.captures[1]
        !occursin("write", spec) && return true
        return occursin(r"^argmem:\s*\w+$", strip(spec))
    end

    # Before post_optimize! (second_stage = false), the read-only callee remains read-only
    # so pre-GC optimizations and AD can exploit it; after GC lowering (second_stage = true),
    # it must allow inaccessiblemem writes so LateLowerGCFrame roots live objects across it.
    function check_safepoint_fn_effects(f, TT)
        ir = sprint() do io
            Enzyme.Compiler.enzyme_code_llvm(
                io, f, Active, TT;
                second_stage = true, dump_module = true, raw = true, debuginfo = :none,
            )
        end
        non_sp_groups = Set{String}()
        for line in split(ir, '\n')
            m = match(r"^attributes #(\d+) = \{ (.+) \}$", line)
            m === nothing && continue
            is_non_safepoint_attr(m.captures[2]) && push!(non_sp_groups, m.captures[1])
        end
        # Every defined function with a lowered volatile safepoint load must not use
        # a non-safepoint attribute group.
        cur_attr = nothing
        checked = 0
        for line in split(ir, '\n')
            if startswith(line, "define ")
                m = match(r"#(\d+)\s*(?:!dbg !\d+\s*)?\{$", line)
                cur_attr = m === nothing ? nothing : m.captures[1]
            elseif line == "}"
                cur_attr = nothing
            elseif cur_attr !== nothing && occursin("load volatile i64", line) && occursin("%safepoint", line)
                @test !(cur_attr in non_sp_groups)
                checked += 1
            end
        end
        return checked
    end

    @test check_safepoint_fn_effects(safepoint_readonly_outer, Tuple{Duplicated{Vector{Float64}}}) >= 1
    @test check_safepoint_fn_effects(safepoint_math_kernel, Tuple{Duplicated{Vector{Float64}}}) >= 1

    # Verify read-only detection still marks `safepoint_check_valid` before GC lowering.
    pre_ir = sprint() do io
        Enzyme.Compiler.enzyme_code_llvm(
            io, safepoint_readonly_outer, Active, Tuple{Duplicated{Vector{Float64}}};
            second_stage = false, dump_module = true, raw = true, debuginfo = :none,
        )
    end
    m_def = match(r"define [^\n]*@julia_safepoint_check_valid[^\n]*#(\d+)", pre_ir)
    @test m_def !== nothing
    if m_def !== nothing
        grp = m_def.captures[1]
        m_attr = match(Regex("attributes #$grp = \\{ ([^\\n]+) \\}"), pre_ir)
        @test m_attr !== nothing && is_non_safepoint_attr(m_attr.captures[1])
    end

    # Numerical sanity check (both FFIABI and DefaultABI/llvmcall paths).
    x = fill(1.5, 32)
    dx = zero(x)
    _, v = autodiff(ReverseWithPrimal, safepoint_readonly_outer, Active, Duplicated(x, dx))
    @test v ≈ 4.0 * length(x)
    @test dx ≈ fill(2.0, length(x))

    fill!(dx, 0.0)
    _, v_def = autodiff(
        set_abi(ReverseWithPrimal, Enzyme.DefaultABI),
        safepoint_readonly_outer,
        Active,
        Duplicated(x, dx),
    )
    @test v_def ≈ 4.0 * length(x)
    @test dx ≈ fill(2.0, length(x))

    xm = [0.1 * i for i in 1:6]
    dxm = zero(xm)
    autodiff(Reverse, safepoint_math_kernel, Active, Duplicated(xm, dxm))
    @test dxm ≈ [sech(t)^2 * ((1 - 2 * tanh(t)^2) / sqrt(1 - tanh(t)^2)) for t in xm]
end

const _GC_ALLOC_DO_GC = Ref(false)

@noinline _gc_alloc_hook(y::Vector{Float64}) = sum(y)

function Enzyme.EnzymeRules.augmented_primal(
        config::Enzyme.EnzymeRules.RevConfig,
        ::Const{typeof(_gc_alloc_hook)},
        ::Type{<:Active},
        y::Duplicated{Vector{Float64}},
    )
    return Enzyme.EnzymeRules.AugmentedReturn(
        Enzyme.EnzymeRules.needs_primal(config) ? sum(y.val) : nothing,
        nothing,
        nothing,
    )
end

function Enzyme.EnzymeRules.reverse(
        ::Enzyme.EnzymeRules.RevConfig,
        ::Const{typeof(_gc_alloc_hook)},
        dret::Active,
        tape,
        y::Duplicated{Vector{Float64}},
    )
    if _GC_ALLOC_DO_GC[]
        GC.gc(true)
    end
    y.dval .+= dret.val
    return (nothing,)
end

@static if VERSION >= v"1.11"
    @inline _gc_alloc_unchecked_get(x::Vector{Float64}, i::Int) =
        Core.memoryrefget(Core.memoryrefnew(x.ref, i, false), :not_atomic, false)
    @inline _gc_alloc_unchecked_set!(x::Vector{Float64}, v::Float64, i::Int) =
        Core.memoryrefset!(Core.memoryrefnew(x.ref, i, false), v, :not_atomic, false)
else
    @inline _gc_alloc_unchecked_get(x::Vector{Float64}, i::Int) = Base.arrayref(false, x, i)
    @inline _gc_alloc_unchecked_set!(x::Vector{Float64}, v::Float64, i::Int) = Base.arrayset(false, x, v, i)
end

@noinline function _gc_alloc_callee_arr(x::Vector{Float64}, w::Vector{Float64})
    n = length(x)
    y = Vector{Float64}(undef, n)
    # Use unchecked access so `--check-bounds=yes` does not emit bounds-error uses of `x` that force taping it.
    for i in 1:n
        _gc_alloc_unchecked_set!(y, 2.0 * _gc_alloc_unchecked_get(x, i) + _gc_alloc_unchecked_get(w, i), i)
    end
    return _gc_alloc_hook(y)
end

@noinline function _gc_alloc_caller_arr(t::Float64, w::Vector{Float64})
    x = [t]
    a = _gc_alloc_callee_arr(x, w)
    return a * a
end

function _gc_alloc_top_arr(t::Float64, w::Vector{Float64}, ::Val)
    s = 0.0
    for i in 1:2
        s += _gc_alloc_caller_arr(t + Float64(i), w)
    end
    return s
end

mutable struct _GCAllocMutBox
    ptr::UInt64
    mem::Vector{Float64}
    len::Int
end

@noinline function _gc_alloc_callee_box(b::_GCAllocMutBox, w::Vector{Float64})
    n = b.len
    y = Vector{Float64}(undef, n)
    m = b.mem
    for i in 1:n
        _gc_alloc_unchecked_set!(y, 2.0 * _gc_alloc_unchecked_get(m, i) + _gc_alloc_unchecked_get(w, i), i)
    end
    return _gc_alloc_hook(y)
end

@noinline function _gc_alloc_caller_box(t::Float64, w::Vector{Float64})
    b = _GCAllocMutBox(0, [t], 1)
    a = _gc_alloc_callee_box(b, w)
    return a * a
end

function _gc_alloc_top_box(t::Float64, w::Vector{Float64}, ::Val)
    s = 0.0
    for i in 1:2
        s += _gc_alloc_caller_box(t + Float64(i), w)
    end
    return s
end

mutable struct _GCAllocFooRA
    x::Float64
    v::Vector{Float64}
end

@noinline function _gc_alloc_write_x!(f::_GCAllocFooRA, val::Float64)
    f.x = val
    return nothing
end

function _gc_alloc_foo_phi(v::Vector{Float64}, flag::Bool)
    f = flag ? _GCAllocFooRA(0.0, v) : _GCAllocFooRA(1.0, v)
    f.x = v[1]^2
    return f
end

function _gc_alloc_foo_writeonly(v::Vector{Float64})
    f = _GCAllocFooRA(0.0, v)
    _gc_alloc_write_x!(f, v[1]^2)
    return f
end

mutable struct _GCAllocPoison24
    a::UInt64
    b::UInt64
    c::UInt64
end

@testset "GC-safe initialization of allocs across safepoints" begin
    keep_poison = Any[]
    function poison_32b_pool!()
        arr = Vector{_GCAllocPoison24}(undef, 20_000)
        for i in eachindex(arr)
            arr[i] = _GCAllocPoison24(0xdeadbeef00000001, 0xdeadbeefcafebabe, 0x0000000000000001)
        end
        empty!(keep_poison)
        for i in 1:2:length(arr)
            push!(keep_poison, arr[i])
        end
        arr = nothing
        GC.gc(true)
        return nothing
    end

    # On Julia 1.11+, the rematerialized shadow Array in DEM_ReverseModeGradient must have
    # its GC pointer field zeroed before the immediately following primal Array allocation.
    @static if VERSION >= v"1.11"
        ir = sprint() do io
            Enzyme.Compiler.enzyme_code_llvm(
                io, _gc_alloc_top_arr, Active, Tuple{Active{Float64}, Duplicated{Vector{Float64}}, Const{Val{false}}};
                mode = Enzyme.API.DEM_ReverseModeCombined,
                return_primal = true,
                dump_module = true,
                optimize = true,
            )
        end
        in_split = false
        saw_alloc1 = false
        saw_null_before_alloc2 = false
        saw_alloc2 = false
        for line in split(ir, '\n')
            if startswith(line, "define ")
                in_split = occursin("diffejulia__gc_alloc_caller_arr", line) && occursin(".", line)
            elseif in_split
                if occursin("ijl_gc_pool_alloc", line) || occursin("ijl_gc_small_alloc", line)
                    if !saw_alloc1
                        saw_alloc1 = true
                    elseif !saw_alloc2
                        saw_alloc2 = true
                    end
                elseif saw_alloc1 && !saw_alloc2 && occursin("store ", line) && occursin(" null,", line)
                    saw_null_before_alloc2 = true
                end
            end
        end
        @test saw_alloc1 && saw_alloc2 && saw_null_before_alloc2
    end

    # End-to-end live GC test: previously crashed in `gc_mark_outrefs` on Julia 1.10 (mutable
    # struct) and Julia 1.11 (Vector and mutable struct) when `RunAttributor` dropped the
    # unread GC pointer field store before a callee that triggered GC.
    saved_attr = Enzyme.Compiler.RunAttributor[]
    try
        for run_attr in (VERSION < v"1.12" ? (false, true) : (false,))
            Enzyme.Compiler.RunAttributor[] = run_attr
            tag = Const(Val(run_attr))
            for abi in (Enzyme.FFIABI, Enzyme.DefaultABI)
                mode = set_abi(ReverseWithPrimal, abi)
                w = [1.5]
                dw = [0.0]
                _GC_ALLOC_DO_GC[] = false
                autodiff(mode, _gc_alloc_top_arr, Active, Active(1.0), Duplicated(w, dw), tag)
                autodiff(mode, _gc_alloc_top_box, Active, Active(1.0), Duplicated(w, dw), tag)
                poison_32b_pool!()
                _GC_ALLOC_DO_GC[] = true
                for k in 1:3
                    dw[1] = 0.0
                    t = 1.0 + 0.01 * k
                    r1 = autodiff(mode, _gc_alloc_top_arr, Active, Active(t), Duplicated(w, dw), tag)
                    expected_val = (2 * (t + 1) + 1.5)^2 + (2 * (t + 2) + 1.5)^2
                    expected_dt = 4 * (2 * (t + 1) + 1.5) + 4 * (2 * (t + 2) + 1.5)
                    @test r1[2] ≈ expected_val
                    @test r1[1][1] ≈ expected_dt
                    @test dw[1] ≈ expected_dt / 2

                    dw[1] = 0.0
                    r2 = autodiff(mode, _gc_alloc_top_box, Active, Active(t), Duplicated(w, dw), tag)
                    @test r2[2] ≈ expected_val
                    @test r2[1][1] ≈ expected_dt
                    @test dw[1] ≈ expected_dt / 2
                end
            end
        end
    finally
        _GC_ALLOC_DO_GC[] = false
        Enzyme.Compiler.RunAttributor[] = saved_attr
    end

    # Kept primal allocations whose stores were erased by `isNoNeed` under runtime activity
    # (ReverseSplitNoPrimal) must also have their GC pointer fields initialized before GC.
    for (fn, args_fn) in (
            (_gc_alloc_foo_phi, (v, dv) -> (Duplicated(v, dv), Const(true))),
            (_gc_alloc_foo_writeonly, (v, dv) -> (Duplicated(v, dv),)),
        )
        fwd, rev = autodiff_thunk(
            set_runtime_activity(ReverseSplitNoPrimal),
            Const{typeof(fn)},
            Duplicated,
            typeof.(args_fn([3.0], [0.0]))...,
        )
        v = [3.0]
        dv = [0.0]
        poison_32b_pool!()
        for _ in 1:5
            dv[1] = 0.0
            tape, _, df = fwd(Const(fn), args_fn(v, dv)...)
            GC.gc(true)
            df.x = 1.0
            rev(Const(fn), args_fn(v, dv)..., tape)
            GC.gc(true)
            @test dv[1] ≈ 6.0
        end
    end
end
