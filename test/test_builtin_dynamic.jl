module TestBuiltinDynamic
    using Enzyme
    using Test

    mutable struct MyStructBuiltinDynamic
        x::Float64
    end

    const f_ref_builtin_dynamic = Ref{Any}(Core.getfield)

    function loss_builtin_dynamic(obj)
        f = f_ref_builtin_dynamic[]
        val = f(obj, :x)::Float64
        return val * val
    end

    function apply_type_splat_vec_dyn(x)
        f = Base.inferencebarrier((i, y) -> x)
        t = Base.inferencebarrier(Any[Int, Integer])
        T = Core.apply_type(Tuple, typeof(f), t...)
        return T isa DataType ? x : 2x
    end

    function apply_type_vararg_dyn(x)
        T = Core.apply_type(Base.inferencebarrier(Vararg), Int)
        return T isa Core.TypeofVararg ? x : 2x
    end

    function apply_type_typevar_dyn(x)
        T = Core.apply_type(Base.inferencebarrier(Union), Base.inferencebarrier(TypeVar(:T)))
        return T isa TypeVar ? x : 2x
    end

    function run_test()
        return @testset "Builtin dynamic dispatch runtime AD" begin
            obj = MyStructBuiltinDynamic(2.0)
            d_obj = MyStructBuiltinDynamic(0.0)
            autodiff(Reverse, loss_builtin_dynamic, Duplicated(obj, d_obj))
            @test d_obj.x ≈ 4.0

            @test autodiff(Reverse, apply_type_splat_vec_dyn, Active, Active(3.0)) == ((1.0,),)
            @test autodiff(set_runtime_activity(Reverse), apply_type_splat_vec_dyn, Active, Active(3.0)) == ((1.0,),)
            @test autodiff(Forward, apply_type_splat_vec_dyn, Duplicated(3.0, 1.0)) == (1.0,)

            @test autodiff(Reverse, apply_type_vararg_dyn, Active, Active(3.0)) == ((1.0,),)
            @test autodiff(Forward, apply_type_vararg_dyn, Duplicated(3.0, 1.0)) == (1.0,)

            @test autodiff(Reverse, apply_type_typevar_dyn, Active, Active(3.0)) == ((1.0,),)
            @test autodiff(Forward, apply_type_typevar_dyn, Duplicated(3.0, 1.0)) == (1.0,)
        end
    end
end

TestBuiltinDynamic.run_test()
