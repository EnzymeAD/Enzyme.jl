using Enzyme
using Enzyme.EnzymeRules
using Test

const U0_test = [2.0]

@testset "core fallback traversal" begin
    @testset "Dict metadata" begin
        mutable struct CustomStateFallback
            values::Vector{Float64}
            metadata::Dict{Symbol, Any}
        end

        function loss_fallback(p)
            s = CustomStateFallback(p .* 2.0, deepcopy(Dict{Symbol, Any}(:k => "v")))
            return sum(s.values)
        end

        p = [1.0, 2.0]
        grad = Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), loss_fallback, p)
        @test only(grad) ≈ [2.0, 2.0]
    end

    @testset "circular reference" begin
        mutable struct CyclicNode
            val::Vector{Float64}
            next::Any # Can be nothing or CyclicNode
        end

        function loss_cyclic(p)
            # Create a cycle: n1 -> n2 -> n1
            n1 = CyclicNode(p .* 3.0, nothing)
            n2 = CyclicNode(p .* 5.0, n1)
            n1.next = n2

            n1_copied = deepcopy(n1)
            # Both nodes are visited via recursion if cycle not memoized
            return sum(n1_copied.val) + sum(n1_copied.next.val)
        end

        p = [1.0, 1.0]
        grad = Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), loss_cyclic, p)
        @test only(grad) ≈ [8.0, 8.0]
    end

    @testset "multiple nested structs" begin
        mutable struct Leaf
            x::Vector{Float64}
        end
        mutable struct Branch
            leaf::Leaf
            coef::Float64
        end
        mutable struct Tree
            branch::Branch
        end

        function loss_tree(p)
            t = Tree(Branch(Leaf(p .* 10.0), 3.0))
            t_copied = deepcopy(t)
            return sum(t_copied.branch.leaf.x) * t_copied.branch.coef
        end

        p = [1.0, 2.0]
        grad = Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), loss_tree, p)
        # sum(10p) * 3 = 30 * sum(p) -> gradient is [30.0, 30.0]
        @test only(grad) ≈ [30.0, 30.0]
    end

    @testset "tuple and immutable accumulation" begin
        mutable struct PTupleAccum
            tspan::Tuple{Float64, Float64}
            u0::Vector{Float64}
        end

        f_tuple(x) = (q = deepcopy(PTupleAccum((0.0, 1.0), [x, 2x])); sum(q.u0))
        grad = Enzyme.gradient(Enzyme.Reverse, f_tuple, 2.0)
        @test grad[1] ≈ 3.0

        struct ImmutableSub
            val::Float64
        end
        mutable struct PImmutableAccum
            sub::ImmutableSub
            u0::Vector{Float64}
        end
        f_immutable(x) = (q = deepcopy(PImmutableAccum(ImmutableSub(5.0), [x, 2x])); sum(q.u0) + q.sub.val)
        grad2 = Enzyme.gradient(Enzyme.Reverse, f_immutable, 2.0)
        @test grad2[1] ≈ 3.0
    end

    @testset "runtime activity forward-mode deepcopy" begin
        struct Wrap
            v::Vector{Float64}
            tag::Int
        end

        f(w) = Base.deepcopy(w)
        w = Wrap([1.0, 2.0], 7)
        dw = Wrap([1.0, 0.0], 0)

        res = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Forward), Enzyme.Const(f), Enzyme.Duplicated, Enzyme.Duplicated(w, dw))
        @test res[1].v ≈ [1.0, 0.0]
    end

    @testset "forward-mode deepcopy with Const argument" begin
        f(x) = Base.deepcopy(x)
        x = [1.0, 2.0]

        # A Const argument has no shadow, but a Duplicated result may still be
        # requested (runtime-activity widening). The shadow of an inactive input
        # is zero. This exercises the issue MWE through the public API.
        for mode in (Enzyme.Forward, Enzyme.set_runtime_activity(Enzyme.Forward))
            res = Enzyme.autodiff(mode, Enzyme.Const(f), Enzyme.Duplicated, Enzyme.Const(x))
            @test res[1] ≈ [0.0, 0.0]
        end

        # Drive the rule methods directly to cover the Batch and NoNeed variants
        # the public API collapses to width-1 Duplicated when all args are Const.
        cfg1 = EnzymeRules.FwdConfig{true, true, 1, false, false}()
        cfg2 = EnzymeRules.FwdConfig{true, true, 2, false, false}()
        fc = Enzyme.Const(Base.deepcopy)
        xc = Enzyme.Const(x)

        dup = EnzymeRules.forward(cfg1, fc, Enzyme.Duplicated, xc)
        @test dup.val ≈ x
        @test dup.dval ≈ [0.0, 0.0]
        @test dup.val !== x

        dupnn = EnzymeRules.forward(cfg1, fc, Enzyme.DuplicatedNoNeed, xc)
        @test dupnn ≈ [0.0, 0.0]

        bdup = EnzymeRules.forward(cfg2, fc, Enzyme.BatchDuplicated, xc)
        @test bdup.val ≈ x
        @test length(bdup.dval) == 2
        @test all(d -> d ≈ [0.0, 0.0], bdup.dval)

        bdupnn = EnzymeRules.forward(cfg2, fc, Enzyme.BatchDuplicatedNoNeed, xc)
        @test length(bdupnn) == 2
        @test all(d -> d ≈ [0.0, 0.0], bdupnn)
    end

    @testset "captured constant array deepcopy" begin
        function loss_captured(p)
            copied = deepcopy((u0 = U0_test, p = p))
            return (copied.p[1] * copied.u0[1])^2
        end

        p = [2.0]
        mode = Enzyme.set_runtime_activity(Enzyme.Reverse)

        grad1 = only(Enzyme.gradient(mode, loss_captured, p))
        @test grad1 ≈ [16.0]
        @test U0_test ≈ [2.0]

        grad2 = only(Enzyme.gradient(mode, loss_captured, p))
        @test grad2 ≈ [16.0]
        @test U0_test ≈ [2.0]
    end

    @testset "forward and reverse deepcopy rule edge cases" begin
        # BatchDuplicatedNoNeed must deepcopy each batch shadow element
        x = [1.0, 2.0]
        dx1 = [3.0, 4.0]
        dx2 = [5.0, 6.0]
        res = Enzyme.autodiff(
            Enzyme.Forward,
            Enzyme.Const(Base.deepcopy),
            Enzyme.BatchDuplicated,
            Enzyme.BatchDuplicated(x, (dx1, dx2)),
        )
        @test res[1][1] ≈ dx1 && res[1][1] !== dx1
        @test res[1][2] ≈ dx2 && res[1][2] !== dx2

        # Const return in forward mode
        @test Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(Base.deepcopy), Enzyme.Const, Enzyme.Const(x)) == ()
        @test Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(Base.deepcopy), Enzyme.Const, Enzyme.Duplicated(x, dx1)) == ()
        primal_const = Enzyme.autodiff(Enzyme.ForwardWithPrimal, Enzyme.Const(Base.deepcopy), Enzyme.Const, Enzyme.Const(x))
        @test primal_const[1] ≈ x && primal_const[1] !== x
        primal_dup = Enzyme.autodiff(Enzyme.ForwardWithPrimal, Enzyme.Const(Base.deepcopy), Enzyme.Const, Enzyme.Duplicated(x, dx1))
        @test primal_dup[1] ≈ x && primal_dup[1] !== x

        # Reverse rule with Const argument and Duplicated return (runtime-activity widening)
        fc = Enzyme.Const(Base.deepcopy)
        cfg_rev1 = EnzymeRules.RevConfig{true, true, 1, (false, false), true, false}()
        @test EnzymeRules.reverse(cfg_rev1, fc, Enzyme.Duplicated{Vector{Float64}}, [1.0, 2.0], Enzyme.Const(x)) == (nothing,)

        # Reverse rule with Active argument and Const return (width 1 and batched)
        cfg_rev_c1 = EnzymeRules.RevConfig{false, false, 1, (false, false), false, false}()
        cfg_rev_c2 = EnzymeRules.RevConfig{false, false, 2, (false, false), false, false}()
        @test EnzymeRules.reverse(cfg_rev_c1, fc, Enzyme.Const{Float64}, nothing, Enzyme.Active(0.7)) == (0.0,)
        @test EnzymeRules.reverse(cfg_rev_c2, fc, Enzyme.Const{Float64}, nothing, Enzyme.Active(0.7)) == ((0.0, 0.0),)

        # Reverse rule with batched Active return and Const/Active argument
        @test EnzymeRules.reverse(cfg_rev_c1, fc, Enzyme.Active(1.5), nothing, Enzyme.Active(0.7)) == (1.5,)
        @test EnzymeRules.reverse(cfg_rev_c1, fc, Enzyme.Active(1.5), nothing, Enzyme.Const(0.7)) == (nothing,)
        @test EnzymeRules.reverse(cfg_rev_c2, fc, (Enzyme.Active(1.5), Enzyme.Active(2.5)), nothing, Enzyme.Active(0.7)) == ((1.5, 2.5),)
        @test EnzymeRules.reverse(cfg_rev_c2, fc, (Enzyme.Active(1.5), Enzyme.Active(2.5)), nothing, Enzyme.Const(0.7)) == (nothing,)
    end

    @testset "isbitstype and isbitsunion deepcopy (issue #4451)" begin
        struct BitsPair
            x::Float64
            k::Int
        end

        f_plain(p) = p[1]
        f_scalar(p) = deepcopy(p[1])
        f_tuple(p) = deepcopy((p[1], 1))[1]
        f_struct(p) = deepcopy(BitsPair(p[1], 3)).x
        f_union(c::Bool, p) = deepcopy(c ? p[1] : 1)::Float64
        f_const_use(p) = (x = deepcopy(p[1]); x > 0 ? p[1] * 2.0 : p[1] * 3.0)
        f_vararg(args...) = deepcopy(args...)

        function check_zero_alloc()
            p = [0.7]
            dp = [0.0]
            d = Duplicated(p, dp)
            d_fwd = Duplicated(p, [1.0])

            # Warmup
            autodiff(Reverse, Const(f_scalar), Active, d)
            autodiff(ReverseWithPrimal, Const(f_plain), Active, d)
            autodiff(ReverseWithPrimal, Const(f_scalar), Active, d)
            autodiff(Forward, Const(f_scalar), Duplicated, d_fwd)
            autodiff(ForwardWithPrimal, Const(f_scalar), Duplicated, d_fwd)
            autodiff(set_runtime_activity(Reverse), Const(f_scalar), Active, d)
            autodiff(set_runtime_activity(Forward), Const(f_scalar), Duplicated, d_fwd)
            autodiff(Reverse, Const(f_tuple), Active, d)
            autodiff(Reverse, Const(f_struct), Active, d)
            autodiff(Reverse, Const(f_union), Active, Const(true), d)

            dp .= 0
            @test (@allocated autodiff(Reverse, Const(f_scalar), Active, d)) == 0
            @test dp ≈ [1.0]

            dp .= 0
            plain_rwp = @allocated autodiff(ReverseWithPrimal, Const(f_plain), Active, d)
            dp .= 0
            @test (@allocated autodiff(ReverseWithPrimal, Const(f_scalar), Active, d)) <= plain_rwp
            @test dp ≈ [1.0]

            @test autodiff(Forward, Const(f_scalar), Duplicated, d_fwd) == (1.0,)
            @test (@allocated autodiff(Forward, Const(f_scalar), Duplicated, d_fwd)) == 0

            @test autodiff(ForwardWithPrimal, Const(f_scalar), Duplicated, d_fwd) == (1.0, 0.7)
            @test (@allocated autodiff(ForwardWithPrimal, Const(f_scalar), Duplicated, d_fwd)) == 0

            dp .= 0
            @test (@allocated autodiff(set_runtime_activity(Reverse), Const(f_scalar), Active, d)) == 0
            @test dp ≈ [1.0]

            @test autodiff(set_runtime_activity(Forward), Const(f_scalar), Duplicated, d_fwd) == (1.0,)
            @test (@allocated autodiff(set_runtime_activity(Forward), Const(f_scalar), Duplicated, d_fwd)) == 0

            dp .= 0
            @test (@allocated autodiff(Reverse, Const(f_tuple), Active, d)) == 0
            @test dp ≈ [1.0]

            dp .= 0
            @test (@allocated autodiff(Reverse, Const(f_struct), Active, d)) == 0
            @test dp ≈ [1.0]

            dp .= 0
            @test (@allocated autodiff(Reverse, Const(f_union), Active, Const(true), d)) == 0
            @test dp ≈ [1.0]

            return nothing
        end
        check_zero_alloc()

        # Const-used deepcopy, batched modes, top-level deepcopy, vararg splat
        p = [0.7]
        dp = [0.0]
        autodiff(Reverse, Const(f_const_use), Active, Duplicated(p, dp))
        @test dp ≈ [2.0]
        @test autodiff(Forward, Const(f_const_use), Duplicated, Duplicated(p, [1.0])) == (2.0,)

        dp1, dp2 = [0.0], [0.0]
        autodiff(Reverse, Const(f_scalar), Active, BatchDuplicated(p, (dp1, dp2)))
        @test dp1 ≈ [1.0] && dp2 ≈ [1.0]
        @test autodiff(Forward, Const(f_scalar), BatchDuplicated, BatchDuplicated(p, ([1.0], [2.0]))) == ((var"1" = 1.0, var"2" = 2.0),)

        @test autodiff(Reverse, Const(Base.deepcopy), Active, Active(0.7)) == ((1.0,),)
        @test autodiff(Forward, Const(Base.deepcopy), Duplicated, Duplicated(0.7, 1.0)) == (1.0,)
        @test autodiff(Forward, Const(Base.deepcopy), Duplicated, Const(0.7)) == (0.0,)

        @test autodiff(Reverse, Const(f_vararg), Active, Active(0.7)) == ((1.0,),)

        # Mixed bits + non-bits union still uses the deepcopy rule
        f_mixed_union(c::Bool, p) = c ? deepcopy(c ? p[1] : p)::Float64 : sum(deepcopy(c ? p[1] : p)::Vector{Float64})
        dp .= 0
        autodiff(Reverse, Const(f_mixed_union), Active, Const(false), Duplicated(p, dp))
        @test dp ≈ [1.0]

        # Custom user EnzymeRules on Base.deepcopy for an isbitstype are still honoured
        struct CustomRuleBits
            x::Float64
        end
        function EnzymeRules.augmented_primal(
                cfg::EnzymeRules.RevConfig,
                ::Const{typeof(Base.deepcopy)},
                ::Type{RT},
                x::Active{CustomRuleBits},
            ) where {RT}
            primal = EnzymeRules.needs_primal(cfg) ? x.val : nothing
            return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
        end
        function EnzymeRules.reverse(
                cfg::EnzymeRules.RevConfig,
                ::Const{typeof(Base.deepcopy)},
                dret::Active{CustomRuleBits},
                tape,
                x::Active{CustomRuleBits},
            )
            return (CustomRuleBits(7.0 * dret.val.x),)
        end
        function EnzymeRules.forward(
                cfg::EnzymeRules.FwdConfig,
                ::Const{typeof(Base.deepcopy)},
                RT::Type{<:Duplicated},
                x::Duplicated{CustomRuleBits},
            )
            return EnzymeRules.forward_rule_return_type(cfg, RT)(x.val, CustomRuleBits(7.0 * x.dval.x))
        end
        function EnzymeRules.forward(
                cfg::EnzymeRules.FwdConfig,
                ::Const{typeof(Base.deepcopy)},
                ::Type{<:DuplicatedNoNeed},
                x::Duplicated{CustomRuleBits},
            )
            return CustomRuleBits(7.0 * x.dval.x)
        end
        f_custom_rule(x) = deepcopy(CustomRuleBits(x)).x
        @test autodiff(Reverse, Const(f_custom_rule), Active, Active(0.7)) == ((7.0,),)
        @test autodiff(Forward, Const(f_custom_rule), Duplicated, Duplicated(0.7, 1.0)) == (7.0,)
    end
end

@testset "Reverse deepcopy with mixed shadows" begin
    struct MixedCopyCache
        rate::Float64
        buf::Vector{Float64}
        alias::Tuple{Vector{Float64}}
    end
    struct MixedCopySolution
        u::Vector{Float64}
        cache::MixedCopyCache
    end
    MixedCopyCache(rate, buf) = MixedCopyCache(rate, buf, (buf,))

    solution_loss(s) = sum(abs2, deepcopy(s).u)
    function cache_loss(c)
        d = deepcopy(c)
        return d.rate * sum(d.buf) + sum(only(d.alias))
    end
    constructed_loss(p) = cache_loss(MixedCopyCache(p[1], [1.0, 3.0]))
    function cache_loss!(out, c)
        out[] = cache_loss(c)
        return nothing
    end

    @testset "Duplicated solution with mixed cache" begin
        x = MixedCopySolution([2.0, 3.0], MixedCopyCache(0.7, [1.0]))
        dx = make_zero(x)
        autodiff(set_runtime_activity(Reverse), solution_loss, Active, Duplicated(x, dx))
        @test dx.u == [4.0, 6.0]
        @test iszero(dx.cache.rate)
        @test dx.cache.buf == [0.0]
    end

    for mode in (Reverse, set_runtime_activity(Reverse))
        @testset "Constructed cache with $mode" begin
            @test only(Enzyme.gradient(mode, constructed_loss, [2.0])) == [4.0]
        end

        @testset "Single mixed shadow with $mode" begin
            c = MixedCopyCache(2.0, [1.0, 3.0])
            buf = [5.0, 7.0]
            dc = Ref(MixedCopyCache(-1.0, buf))
            autodiff(mode, cache_loss, Active, MixedDuplicated(c, dc))
            @test dc[].rate == 3.0
            @test buf == [8.0, 10.0]
            @test dc[].buf === only(dc[].alias) === buf
            @test c.buf == [1.0, 3.0]
        end

        @testset "Batched mixed shadows with $mode" begin
            c = MixedCopyCache(2.0, [1.0, 3.0])
            bufs = ([5.0, 7.0], [-2.0, -3.0])
            dc = (Ref(MixedCopyCache(-1.0, bufs[1])), Ref(MixedCopyCache(3.0, bufs[2])))
            out, seeds = Ref(0.0), (Ref(1.0), Ref(-2.0))
            autodiff(mode, cache_loss!, Const, BatchDuplicated(out, seeds), BatchMixedDuplicated(c, dc))
            @test out[] == 12.0
            @test (dc[1][].rate, dc[2][].rate) == (3.0, -5.0)
            @test bufs == ([8.0, 10.0], [-8.0, -9.0])
            @test all(i -> dc[i][].buf === only(dc[i][].alias) === bufs[i], 1:2)
        end
    end

    @testset "Runtime-inactive nested buffer" begin
        buf = [1.0, 3.0]
        c = MixedCopyCache(2.0, buf)
        dc = Ref(MixedCopyCache(0.0, buf))
        autodiff(set_runtime_activity(Reverse), cache_loss, Active, MixedDuplicated(c, dc))
        @test dc[].rate == 4.0
        @test buf == [1.0, 3.0]
        @test dc[].buf === only(dc[].alias) === buf
    end
end
