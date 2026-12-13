using EnzymeCore
using EnzymeCore: InlineABI, ReverseModeSplit, Split, Combined, set_runtime_activity, set_err_if_func_written, set_abi
using Test

@testset "Split / unsplit mode" begin
    @test Split(Reverse) == ReverseSplitNoPrimal
    @test Split(ReverseWithPrimal) == ReverseSplitWithPrimal
    @test Split(ReverseSplitNoPrimal) == ReverseSplitNoPrimal
    @test Split(ReverseSplitWithPrimal) == ReverseSplitWithPrimal

    @test Split(set_runtime_activity(Reverse)) == set_runtime_activity(ReverseSplitNoPrimal)
    @test Split(set_err_if_func_written(Reverse)) == set_err_if_func_written(ReverseSplitNoPrimal)
    @test Split(set_abi(Reverse, InlineABI)) == set_abi(ReverseSplitNoPrimal, InlineABI)

    @test Split(Reverse, Val(:ReturnShadow), Val(:Width), Val(:ModifiedBetween), Val(:ShadowInit)) == ReverseModeSplit{false, :ReturnShadow, false, false, :Width, :ModifiedBetween, EnzymeCore.DefaultABI, false, false, :ShadowInit, -1}()

    @test Combined(Reverse) == Reverse
    @test Combined(ReverseWithPrimal) == ReverseWithPrimal
    @test Combined(ReverseSplitNoPrimal) == Reverse
    @test Combined(ReverseSplitWithPrimal) == ReverseWithPrimal

    @test Combined(set_runtime_activity(ReverseSplitNoPrimal)) == set_runtime_activity(Reverse)
    @test Combined(set_err_if_func_written(ReverseSplitNoPrimal)) == set_err_if_func_written(Reverse)
    @test Combined(set_abi(ReverseSplitNoPrimal, InlineABI)) == set_abi(Reverse, InlineABI)
end

@testset "Max tape fields" begin
    using EnzymeCore: max_tape_fields, set_max_tape_fields, clear_max_tape_fields, set_strong_zero, set_runtime_activity
    using EnzymeCore.EnzymeRules: RevConfig, set_config

    @test max_tape_fields(Forward) == -1
    @test max_tape_fields(typeof(Forward)) == -1

    for mode in (Reverse, ReverseWithPrimal, ReverseSplitNoPrimal, ReverseSplitWithPrimal)
        @test max_tape_fields(mode) == -1
        @test max_tape_fields(typeof(mode)) == -1

        m16 = set_max_tape_fields(mode, 16)
        @test max_tape_fields(m16) == 16
        @test max_tape_fields(typeof(m16)) == 16
        @test set_max_tape_fields(mode, Val(16)) === m16
        @test set_max_tape_fields(mode, Int32(16)) === m16
        @test set_max_tape_fields(mode, m16) === m16
        @test set_max_tape_fields(m16, Forward) === mode
        @test set_max_tape_fields(m16, -1) === mode
        @test set_max_tape_fields(m16, -5) === mode
        @test clear_max_tape_fields(m16) === mode

        m0 = set_max_tape_fields(mode, 0)
        @test max_tape_fields(m0) == 0

        # Preserved by other mode modifiers and set_config
        @test max_tape_fields(set_runtime_activity(m16)) == 16
        @test max_tape_fields(set_strong_zero(m16)) == 16
        @test max_tape_fields(set_err_if_func_written(m16)) == 16
        @test max_tape_fields(EnzymeCore.clear_err_if_func_written(set_err_if_func_written(m16))) == 16
        @test max_tape_fields(set_abi(m16, InlineABI)) == 16
        @test max_tape_fields(EnzymeCore.WithPrimal(m16)) == 16
        @test max_tape_fields(EnzymeCore.NoPrimal(m16)) == 16
        @test max_tape_fields(set_config(m16, RevConfig{false, true, 1, (), true, true}())) == 16
    end

    @test Split(set_max_tape_fields(Reverse, 16)) === set_max_tape_fields(ReverseSplitNoPrimal, 16)
    @test Combined(set_max_tape_fields(ReverseSplitNoPrimal, 16)) === set_max_tape_fields(Reverse, 16)
end

@testset "Strong zero" begin
    using EnzymeCore: set_strong_zero, clear_strong_zero, strong_zero
    using EnzymeCore.EnzymeRules: FwdConfig, RevConfig

    for mode in (Forward, Reverse)
        @test strong_zero(set_strong_zero(mode))
        @test !strong_zero(clear_strong_zero(set_strong_zero(mode)))
        @test set_strong_zero(mode, true) === set_strong_zero(mode)
        @test set_strong_zero(set_strong_zero(mode), false) === mode
        @test set_strong_zero(mode, set_strong_zero(mode)) === set_strong_zero(mode)
    end

    # Take the setting from a rule config, independently of runtime activity
    for (config_sz, config_rt) in (
            (
                FwdConfig{false, true, 1, false, true}(),
                FwdConfig{false, true, 1, true, false}(),
            ),
            (
                RevConfig{false, true, 1, (), false, true}(),
                RevConfig{false, true, 1, (), true, false}(),
            ),
        )
        for mode in (Forward, Reverse)
            @test set_strong_zero(mode, config_sz) === set_strong_zero(mode)
            @test set_strong_zero(mode, config_rt) === mode
            @test set_runtime_activity(mode, config_rt) === set_runtime_activity(mode)
            @test set_runtime_activity(mode, config_sz) === mode
        end
    end
end

@testset "set_config" begin
    using EnzymeCore: set_strong_zero, set_runtime_activity
    using EnzymeCore.EnzymeRules: FwdConfig, RevConfig, set_config

    for mode in (Forward, ForwardWithPrimal, Reverse, ReverseWithPrimal, ReverseSplitNoPrimal)
        for rt in (false, true), sz in (false, true)
            expected = set_strong_zero(set_runtime_activity(mode, rt), sz)
            @test set_config(mode, FwdConfig{false, true, 1, rt, sz}()) === expected
            @test set_config(mode, RevConfig{true, false, 2, (), rt, sz}()) === expected
            # Settings of `mode` are overwritten by `config`
            @test set_config(set_strong_zero(set_runtime_activity(mode)), FwdConfig{false, true, 1, rt, sz}()) === expected
        end
    end
end
