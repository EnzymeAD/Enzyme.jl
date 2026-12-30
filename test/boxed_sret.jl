using Enzyme, Test

# When a tuple or NamedTuple has pointers and any field offset past 65,535 bytes
# (fielddesc_type > 1 in Julia), Julia sets jl_datatype_isinlinealloc == 0 and
# stores that field as a boxed pointer (ptr addrspace(10)) inside enclosing sret
# structs. The ABI wrapper must allocate a box for the field instead of writing
# the unboxed aggregate over the 8-byte pointer slot.

struct BoxedSretMixed
    v::Vector{Float64}
    pad::NTuple{750, Float64}
end

struct BoxedSretAllPtr
    xs::NTuple{824, Vector{Float64}}
end

@noinline function f_boxed_sret_mixed(x::BoxedSretMixed)
    x.v[1] = x.v[1] * x.v[1]
    return x
end

@noinline function f_boxed_sret_allptr(p::BoxedSretAllPtr, x::Vector{Float64})
    p.xs[1][1] *= x[1]
    p.xs[824][1] *= x[1]
    return p
end

make_mixed_zero() = ntuple(Returns(0.0), Val(750))
make_mixed_shadow(i) = BoxedSretMixed([Float64(i)], make_mixed_zero())
make_allptr_vec(::Any) = [2.0]
make_allptr_shadow_vec(i) = [Float64(i)]
struct AllPtrShadowBuilder{I} end
(::AllPtrShadowBuilder{I})(::Any) where {I} = make_allptr_shadow_vec(I)
make_allptr_shadow(i) = BoxedSretAllPtr(ntuple(AllPtrShadowBuilder{i}(), Val(824)))
make_allptr_shadows(::Val{W}) where {W} = ntuple(make_allptr_shadow, Val(W))
make_unit_vec(::Any) = [1.0]

@testset "Boxed non-inline sret fields" begin
    @testset "Mixed pointers (returnRoots = true)" begin
        x1 = BoxedSretMixed([2.0], make_mixed_zero())
        dx1 = ntuple(make_mixed_shadow, Val(12))
        r_fwdp = autodiff(ForwardWithPrimal, f_boxed_sret_mixed, BatchDuplicated, BatchDuplicated(x1, dx1))
        GC.gc(true)
        @test r_fwdp[2].v[1] == 4.0
        for i in 1:12
            @test r_fwdp[1][i].v[1] == 4.0 * i
        end

        x2 = BoxedSretMixed([2.0], make_mixed_zero())
        dx2 = ntuple(make_mixed_shadow, Val(12))
        r_fwd = autodiff(Forward, f_boxed_sret_mixed, BatchDuplicated, BatchDuplicated(x2, dx2))
        GC.gc(true)
        for i in 1:12
            @test r_fwd[1][i].v[1] == 4.0 * i
        end
    end

    @testset "All pointers (returnRoots = false)" begin
        for mode in (ForwardWithPrimal, set_runtime_activity(ForwardWithPrimal))
            p = BoxedSretAllPtr(ntuple(make_allptr_vec, Val(824)))
            dp = make_allptr_shadows(Val(12))
            x = [3.0]
            dx = ntuple(make_unit_vec, Val(12))
            r = autodiff(mode, f_boxed_sret_allptr, BatchDuplicated, BatchDuplicated(p, dp), BatchDuplicated(x, dx))
            GC.gc(true)
            GC.gc(true)
            @test r[2].xs[1][1] == 6.0
            @test r[2].xs[824][1] == 6.0
            for i in 1:12
                @test r[1][i].xs[1][1] == 3.0 * i + 2.0
                @test r[1][i].xs[824][1] == 3.0 * i + 2.0
            end
        end
    end
end
