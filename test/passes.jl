using Enzyme, LLVM, Test
using FileCheck
import Libdl
import GPUCompiler


@testset "Partial return preservation" begin
    @test @filecheck begin
        # Both stores into the freshly allocated struct must be preserved.
        # Match without spelling out the pointer type so this works under both
        # opaque (`ptr addrspace(10)`) and typed (`{} addrspace(10)*`) pointers.
        @check_label "@inner"
        @check "store atomic"
        @check_same "%v1"
        @check "store atomic"
        @check_same "%v2"
        LLVM.Context() do ctx
            mod = parse(
                LLVM.Module, """
                source_filename = "start"
                target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
                target triple = "x86_64-linux-gnu"

                declare noalias nonnull {} addrspace(10)* @julia.gc_alloc_obj({}**, i64, {} addrspace(10)*) local_unnamed_addr #5

                define internal fastcc nonnull {} addrspace(10)* @inner({} addrspace(10)* %v1, {} addrspace(10)* %v2) {
                top:
                  %newstruct = call noalias nonnull dereferenceable(16) {} addrspace(10)* @julia.gc_alloc_obj({}** null, i64 16, {} addrspace(10)* addrspacecast ({}* inttoptr (i64 129778359735376 to {}*) to {} addrspace(10)*)) #30
                  %a31 = addrspacecast {} addrspace(10)* %newstruct to {} addrspace(10)* addrspace(11)*
                  %a32 = getelementptr inbounds {} addrspace(10)*, {} addrspace(10)* addrspace(11)* %a31, i64 1
                  store atomic {} addrspace(10)* %v1, {} addrspace(10)* addrspace(11)* %a31 release, align 8
                  %a33 = addrspacecast {} addrspace(10)* %newstruct to i8 addrspace(11)*
                  %a34 = getelementptr inbounds i8, i8 addrspace(11)* %a33, i64 8
                  %a35 = bitcast i8 addrspace(11)* %a34 to {} addrspace(10)* addrspace(11)*
                  store atomic {} addrspace(10)* %v2, {} addrspace(10)* addrspace(11)* %a35 release, align 8
                  ret {} addrspace(10)* %newstruct
                }

                define {} addrspace(10)* @caller({} addrspace(10)* %v1, {} addrspace(10)* %v2) {
                top:
                  %ac = call fastcc nonnull {} addrspace(10)* @inner({} addrspace(10)* %v1, {} addrspace(10)* %v2)
                  %b = addrspacecast {} addrspace(10)* %ac to {} addrspace(10)* addrspace(11)*
                  %c = load atomic {} addrspace(10)*, {} addrspace(10)* addrspace(11)* %b unordered, align 8
                  ret {} addrspace(10)* %c
                }

                attributes #5 = { inaccessiblememonly mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(1) "enzyme_no_escaping_allocation" "enzymejl_world"="31504" }
                """
            )

            Enzyme.Compiler.removeDeadArgs!(mod, Enzyme.Compiler.JIT.get_tm(), false)
            string(mod)
        end
    end
end


@testset "Dead return removal" begin
    @test @filecheck begin
        # The call to the (now dead) callee is removed, leaving only `ret void`,
        # and the callee itself is deleted from the module.
        @check_label "define void @caller"
        @check_next "top:"
        @check_next "ret void"
        @check_not "@julia_MyPrognosticVars_161"
        LLVM.Context() do ctx
            mod = parse(
                LLVM.Module, """
                source_filename = "start"
                target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
                target triple = "x86_64-linux-gnu"

                declare noalias nonnull {} addrspace(10)* @julia.gc_alloc_obj({}**, i64, {} addrspace(10)*) local_unnamed_addr #5

                define internal fastcc nonnull {} addrspace(10)* @julia_MyPrognosticVars_161({} addrspace(10)* %v1, {} addrspace(10)* %v2) {
                top:
                  %newstruct = call noalias nonnull dereferenceable(16) {} addrspace(10)* @julia.gc_alloc_obj({}** null, i64 16, {} addrspace(10)* addrspacecast ({}* inttoptr (i64 129778359735376 to {}*) to {} addrspace(10)*)) #30
                  %a31 = addrspacecast {} addrspace(10)* %newstruct to {} addrspace(10)* addrspace(11)*
                  %a32 = getelementptr inbounds {} addrspace(10)*, {} addrspace(10)* addrspace(11)* %a31, i64 1
                  store atomic {} addrspace(10)* %v1, {} addrspace(10)* addrspace(11)* %a31 release, align 8
                  %a33 = addrspacecast {} addrspace(10)* %newstruct to i8 addrspace(11)*
                  %a34 = getelementptr inbounds i8, i8 addrspace(11)* %a33, i64 8
                  %a35 = bitcast i8 addrspace(11)* %a34 to {} addrspace(10)* addrspace(11)*
                  store atomic {} addrspace(10)* %v2, {} addrspace(10)* addrspace(11)* %a35 release, align 8
                  ret {} addrspace(10)* %newstruct
                }

                define void @caller({} addrspace(10)* %v1, {} addrspace(10)* %v2) {
                top:
                  %ac = call fastcc nonnull {} addrspace(10)* @julia_MyPrognosticVars_161({} addrspace(10)* %v1, {} addrspace(10)* %v2)
                  ret void
                }

                attributes #5 = { inaccessiblememonly mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(1) "enzyme_no_escaping_allocation" "enzymejl_world"="31504" }
                """
            )

            Enzyme.Compiler.removeDeadArgs!(mod, Enzyme.Compiler.JIT.get_tm(), false)
            string(mod)
        end
    end
end

@testset "Return roots preservation" begin
    @test @filecheck begin
        # The dead `%data` argument is dropped from the call, but the `sret` and
        # `enzymejl_returnRoots` arguments must be preserved (roots last).
        @check_label "define void @caller"
        @check "call void @julia_dims_4189"
        @check_same "sret"
        @check_same "enzymejl_returnRoots"
        @check_same "%roots)"
        LLVM.Context() do ctx
            mod = parse(
                LLVM.Module, """
                define private void @julia_dims_4189({ double, {} addrspace(10)*, {} addrspace(10)* }* sret({ double, {} addrspace(10)*, {} addrspace(10)* }) %res, [2 x {} addrspace(10)*]* "enzymejl_returnRoots"="2", double addrspace(11)* %data) #0 {
                top:
                  %val = load double, double addrspace(11)* %data, align 8
                  store { double, {} addrspace(10)*, {} addrspace(10)* } zeroinitializer, { double, {} addrspace(10)*, {} addrspace(10)* }* %res
                  ret void
                }

                define void @caller({} addrspace(10)* %v1, {} addrspace(10)* %v2, double addrspace(11)* %data) {
                top:
                  %sret = alloca { double, {} addrspace(10)*, {} addrspace(10)* }
                  %roots = alloca [2 x {} addrspace(10)*]
                  call void @julia_dims_4189({ double, {} addrspace(10)*, {} addrspace(10)* }* sret({ double, {} addrspace(10)*, {} addrspace(10)* }) %sret, [2 x {} addrspace(10)*]* "enzymejl_returnRoots"="2" %roots, double addrspace(11)* %data)
                  ret void
                }

                attributes #0 = { nofree nosync nounwind willreturn noinline "enzyme_inactive" }
                """
            )

            Enzyme.Compiler.removeDeadArgs!(mod, Enzyme.Compiler.JIT.get_tm(), true)
            string(mod)
        end
    end
end

if VERSION >= v"1.12"
    @testset "Keep unused roots of split returns" begin
        for union_return in (false, true), constant_roots in (false, true)
            LLVM.Context() do _
                buffer_type = union_return ? "[8 x i8]" : "{ i8, {} addrspace(10)* }"
                buffer_attr = union_return ? "\"enzymejl_sret_union_bytes\"=\"8\"" : "sret($buffer_type)"
                return_type = union_return ? "{ {} addrspace(10)*, i8 }" : "void"
                return_inst = union_return ? "ret $return_type { {} addrspace(10)* null, i8 1 }" : "ret void"
                call_result = union_return ? "%result = " : ""
                selector = union_return ? "%selector = extractvalue $return_type %result, 1" : ""
                ret_value = union_return ? "%selector" : "0"
                global_roots = constant_roots ? "@roots = internal global [1 x {} addrspace(10)*] zeroinitializer" : ""
                local_roots = constant_roots ? "" : "%roots = alloca [1 x {} addrspace(10)*]"
                roots_argument = constant_roots ? "@roots" : "%roots"
                ir = """
                $global_roots
                define internal $return_type @split($buffer_type* $buffer_attr %data, [1 x {} addrspace(10)*]* "enzymejl_returnRoots"="1" %roots, i8 %unused) {
                    %payload = getelementptr $buffer_type, $buffer_type* %data, i32 0, i32 0
                    store i8 42, i8* %payload
                    %root = getelementptr [1 x {} addrspace(10)*], [1 x {} addrspace(10)*]* %roots, i32 0, i32 0
                    store {} addrspace(10)* null, {} addrspace(10)** %root
                    $return_inst
                }
                define i8 @caller() {
                    %data = alloca $buffer_type
                    $local_roots
                    $(call_result)call $return_type @split($buffer_type* $buffer_attr %data, [1 x {} addrspace(10)*]* "enzymejl_returnRoots"="1" $roots_argument, i8 3)
                    $selector
                    %payload = getelementptr $buffer_type, $buffer_type* %data, i32 0, i32 0
                    %loaded = load i8, i8* %payload
                    %sum = add i8 %loaded, $ret_value
                    ret i8 %sum
                }
                """
                LLVM.@dispose mod = parse(LLVM.Module, ir) begin
                    callee = mod.functions["split"]
                    @test Enzyme.Compiler.needs_split_return_roots(callee, Int32(2))
                    @test !Enzyme.Compiler.needs_split_return_roots(callee, Int32(3))
                    push!(callee.parameter_attributes[2], Enzyme.Compiler.nocapture_attr())
                    Enzyme.Compiler.propagate_returned!(mod)
                    LLVM.verify(mod)
                    callee = mod.functions["split"]
                    @test length(callee.parameters) == 2
                    @test length(callee.parameters) >= 2 && haskey(callee.parameter_attributes[2], "enzymejl_returnRoots")
                end
            end
        end
    end

    @testset "Recognize nonadjacent return roots" begin
        LLVM.Context() do _
            ir = """
            define void @inspect({ i8, {} addrspace(10)* }* sret({ i8, {} addrspace(10)* }) %data, i8 %separator, {} addrspace(10)** "enzymejl_returnRoots"="1" %roots, {} addrspace(10)** "enzymejl_returnRoots_v"="1" %unused) {
                %root = load {} addrspace(10)*, {} addrspace(10)** %roots
                ret void
            }
            """
            LLVM.@dispose mod = parse(LLVM.Module, ir) begin
                callee = mod.functions["inspect"]
                @test Enzyme.Compiler.needs_split_return_roots(callee, 3)
                @test Enzyme.Compiler.needs_split_return_roots(callee, 4)
            end
        end
    end

    @testset "Unused return roots stay in Julia's convention alone" begin
        LLVM.Context() do _
            tracked_pointer = LLVM.PointerType(LLVM.StructType(LLVM.LLVMType[]), Enzyme.Compiler.Tracked)
            shadow_type = LLVM.StructType(LLVM.LLVMType[LLVM.Int8Type(), tracked_pointer])
            shadow_type_address = UInt(Base.unsafe_convert(LLVM.API.LLVMTypeRef, shadow_type))
            ir = """
            define void @julia({ i8, {} addrspace(10)* }* sret({ i8, {} addrspace(10)* }) %data, {} addrspace(10)** "enzymejl_returnRoots"="1" %roots) {
                ret void
            }
            define internal i8 @reverse({ i8, {} addrspace(10)* }* "enzyme_sret"="$shadow_type_address" %shadow, [1 x {} addrspace(10)*]* "enzymejl_returnRoots"="1" %roots) {
                %scalar = getelementptr { i8, {} addrspace(10)* }, { i8, {} addrspace(10)* }* %shadow, i32 0, i32 0
                %gradient = load i8, i8* %scalar
                ret i8 %gradient
            }
            define i8 @reverse_caller({ i8, {} addrspace(10)* }* %shadow) {
                %gradient = call i8 @reverse({ i8, {} addrspace(10)* }* %shadow, [1 x {} addrspace(10)*]* undef)
                ret i8 %gradient
            }
            """
            LLVM.@dispose mod = parse(LLVM.Module, ir) begin
                @test Enzyme.Compiler.needs_split_return_roots(mod.functions["julia"], 2)
                reverse_fn = mod.functions["reverse"]
                @test Enzyme.sret_ty(reverse_fn, 1) == shadow_type
                @test !Enzyme.Compiler.needs_split_return_roots(reverse_fn, 2)
                Enzyme.Compiler.propagate_returned!(mod)
                LLVM.verify(mod)
                @test length(mod.functions["reverse"].parameters) == 1
            end
        end
    end

    # Roots without their buffer would be as wrong as a buffer without its roots.
    @testset "Remove the buffer and the roots of an ignored return together" begin
        LLVM.Context() do _
            ir = """
            define internal void @split({ i8, {} addrspace(10)* }* sret({ i8, {} addrspace(10)* }) %data, [1 x {} addrspace(10)*]* "enzymejl_returnRoots"="1" %roots, i8* %out) noinline {
                %payload = getelementptr { i8, {} addrspace(10)* }, { i8, {} addrspace(10)* }* %data, i32 0, i32 0
                store i8 42, i8* %payload
                %root = getelementptr [1 x {} addrspace(10)*], [1 x {} addrspace(10)*]* %roots, i32 0, i32 0
                store {} addrspace(10)* null, {} addrspace(10)** %root
                store i8 7, i8* %out
                ret void
            }
            define void @caller(i8* %out) {
                %data = alloca { i8, {} addrspace(10)* }
                %roots = alloca [1 x {} addrspace(10)*]
                call void @split({ i8, {} addrspace(10)* }* sret({ i8, {} addrspace(10)* }) %data, [1 x {} addrspace(10)*]* "enzymejl_returnRoots"="1" %roots, i8* %out)
                ret void
            }
            """
            LLVM.@dispose mod = parse(LLVM.Module, ir) begin
                for index in 1:2
                    push!(mod.functions["split"].parameter_attributes[index], Enzyme.Compiler.nocapture_attr())
                end
                Enzyme.Compiler.propagate_returned!(mod)
                LLVM.verify(mod)
                @test length(mod.functions["split"].parameters) == 1
            end
        end
    end
end

@testset "Recursively dead function removal" begin
    @test @filecheck begin
        # Both the recursive function and its callee are dead and must be removed.
        @check_not "@dead_recursive_fn"
        @check_not "@dead_callee"
        LLVM.Context() do ctx
            mod = parse(
                LLVM.Module, """
                source_filename = "start"
                target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
                target triple = "x86_64-linux-gnu"

                define internal fastcc void @dead_callee(i32* nocapture %arg) {
                top:
                  %val = load i32, i32* %arg, align 4
                  ret void
                }

                define internal fastcc void @dead_recursive_fn(i32* %arg) {
                top:
                  call fastcc void @dead_recursive_fn(i32* %arg)
                  call fastcc void @dead_callee(i32* %arg)
                  ret void
                }
                """
            )

            Enzyme.Compiler.removeDeadArgs!(mod, Enzyme.Compiler.JIT.get_tm(), false)
            string(mod)
        end
    end
end

@testset "Mismatched calling convention/function type DAE safety" begin
    @test @filecheck begin
        # The call site bitcasts the callee to a mismatched function type, so DAE
        # must leave the callee untouched: both of its arguments are preserved.
        @check "define internal fastcc void @callee("
        @check_same "%arg1"
        @check_same "%arg2"
        LLVM.Context() do ctx
            mod = parse(
                LLVM.Module, """
                source_filename = "start"
                target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
                target triple = "x86_64-linux-gnu"

                define internal fastcc void @callee(i32* %arg1, i32* %arg2) {
                top:
                  store i32 42, i32* %arg1, align 4
                  ret void
                }

                define void @caller(i32 addrspace(10)* %arg1, i32 addrspace(10)* %arg2) {
                top:
                  call fastcc void (i32 addrspace(10)*, i32 addrspace(10)*) bitcast (void (i32*, i32*)* @callee to void (i32 addrspace(10)*, i32 addrspace(10)*)*)(i32 addrspace(10)* %arg1, i32 addrspace(10)* %arg2)
                  ret void
                }
                """
            )

            Enzyme.Compiler.removeDeadArgs!(mod, Enzyme.Compiler.JIT.get_tm(), false)
            string(mod)
        end
    end
end

@testset "import_cached_autodiff!" begin
    LLVM.Context() do ctx
        # A cached thunk's bitcode carries the Julia functions it calls. Two
        # modules importing it would both define `@julia_shared`, and
        # `compile_unhooked` links every deferred module into one (#2788), so
        # the blob must be imported once and declared everywhere else.
        blob = parse(
            LLVM.Module,
            """
            define i64 @thunk(i64 %x) {
              %r = call i64 @julia_shared(i64 %x)
              ret i64 %r
            }
            define i64 @julia_shared(i64 %x) {
              %r = add i64 %x, 1
              ret i64 %r
            }
            """,
        )
        buf = convert(LLVM.MemoryBuffer, blob)
        bitcode = String(convert(Vector{UInt8}, buf))
        LLVM.dispose(buf)

        ptr = reinterpret(Ptr{Cvoid}, UInt(0x2788))
        Enzyme.Compiler.autodiff_cache[ptr] = Enzyme.Compiler.CachedThunk("thunk", bitcode, Enzyme.Compiler.JuliaValueTable())
        # A second thunk whose entry has the same name (JuliaLang/julia#60031).
        other_ptr = reinterpret(Ptr{Cvoid}, UInt(0x4078))
        Enzyme.Compiler.autodiff_cache[other_ptr] = Enzyme.Compiler.CachedThunk("thunk", bitcode, Enzyme.Compiler.JuliaValueTable())
        try
            Enzyme.@with Enzyme.Compiler.ENZYME_CONTEXT =>
                Enzyme.Compiler.EnzymeContext(GPUCompiler.tls_world_age()) begin
                FT = LLVM.FunctionType(LLVM.Int64Type(), [LLVM.Int64Type()])

                first_mod = LLVM.Module("first")
                imported = Enzyme.Compiler.import_cached_autodiff!(first_mod, ptr, FT)
                @test !LLVM.isdeclaration(imported)
                # Externally visible, so the modules that only declare the entry
                # bind to this definition when everything is linked together.
                @test imported.linkage == LLVM.Linkage.External
                @test haskey(first_mod.functions, "julia_shared")

                second_mod = LLVM.Module("second")
                declared = Enzyme.Compiler.import_cached_autodiff!(second_mod, ptr, FT)
                @test LLVM.isdeclaration(declared)
                # The blob is not imported a second time, so nothing it carries
                # is defined twice.
                @test !haskey(second_mod.functions, "julia_shared")
                @test LLVM.name(declared) == LLVM.name(imported)

                # The entry of the second thunk gets a different name.
                other = Enzyme.Compiler.import_cached_autodiff!(first_mod, other_ptr, FT)
                @test !LLVM.isdeclaration(other)
                @test !LLVM.isdeclaration(imported)
                @test LLVM.name(other) != LLVM.name(imported)

                entry = LLVM.name(imported)
                LLVM.link!(first_mod, second_mod)
                Enzyme.Compiler.internalize_imported_thunks!(first_mod)
                @test first_mod.functions[entry].linkage ==
                    LLVM.Linkage.Internal
            end
        finally
            delete!(Enzyme.Compiler.autodiff_cache, ptr)
            delete!(Enzyme.Compiler.autodiff_cache, other_ptr)
        end
    end
end

@noinline _imported_thunk_inner(x) = x[1]^2 + 3.0 * x[2]
@noinline _imported_thunk_call_inner(x) = Enzyme.gradient(Reverse, _imported_thunk_inner, x)[1][1]
@noinline _imported_thunk_target(x::Vector{Float64}) = sum(x)

@inline function Enzyme.EnzymeRules.augmented_primal(
        config::Enzyme.EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(_imported_thunk_target)},
        ::Type{<:Active},
        x::Duplicated{Vector{Float64}},
    )
    v = _imported_thunk_call_inner(x.val)
    primal = Enzyme.EnzymeRules.needs_primal(config) ? v : nothing
    return Enzyme.EnzymeRules.AugmentedReturn(primal, nothing, v)
end

@inline function Enzyme.EnzymeRules.reverse(
        config::Enzyme.EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(_imported_thunk_target)},
        dret::Active,
        tape,
        x::Duplicated{Vector{Float64}},
    )
    g = _imported_thunk_call_inner(x.val)
    x.dval[1] += dret.val * (g + tape)
    return (nothing,)
end

@testset "import_cached_autodiff! across nested_codegen! modules" begin
    # Populate `autodiff_cache` with the inner thunk before outer differentiation.
    @test Enzyme.gradient(Reverse, _imported_thunk_inner, [1.0, 2.0]) == ([2.0, 3.0],)
    # Outer primal (`sum`) does not reference the cached thunk; both `@inline` custom
    # rules emit via `nested_codegen!`, so the first imports the definition and the
    # second emits a declaration that must bind to it at link time.
    outer(x) = _imported_thunk_target(x)
    @test Enzyme.gradient(Reverse, outer, [2.0, 3.0]) == ([8.0, 0.0],)
end

@testset "link_split_existing!" begin
    LLVM.Context() do ctx
        # Test 1: Differing definitions are preserved as distinct internal specializations
        dst = parse(
            LLVM.Module,
            """
            define i64 @julia___dup(i64 %x) {
              %r = add i64 %x, 1
              ret i64 %r
            }
            define i64 @only_in_dst(i64 %x) {
              ret i64 %x
            }
            """,
        )
        src = parse(
            LLVM.Module,
            """
            define i64 @julia___dup(i64 %x) {
              %r = add i64 %x, 2
              ret i64 %r
            }
            define i64 @uses_dup(i64 %x) {
              %r = call i64 @julia___dup(i64 %x)
              ret i64 %r
            }
            """,
        )

        Enzyme.Compiler.link_split_existing!(dst, src)

        fns = dst.functions
        @test haskey(fns, "julia___dup")
        @test !LLVM.isdeclaration(fns["julia___dup"])
        @test fns["julia___dup"].linkage == LLVM.Linkage.External
        @test haskey(fns, "only_in_dst")
        @test haskey(fns, "uses_dup")
        usesfn = fns["uses_dup"]
        callinst = first(
            filter(
                Base.Fix2(isa, LLVM.CallInst),
                collect(first(usesfn.blocks).instructions),
            ),
        )
        called_fn = last(collect(callinst.operands))
        @test called_fn.linkage == LLVM.Linkage.Internal

        # Test 2: Identical definitions are folded by MergeFunctionsPass
        dst2 = parse(
            LLVM.Module,
            """
            define i64 @julia___dup(i64 %x) {
              %r = add i64 %x, 1
              ret i64 %r
            }
            """,
        )
        src2 = parse(
            LLVM.Module,
            """
            define i64 @julia___dup(i64 %x) {
              %r = add i64 %x, 1
              ret i64 %r
            }
            define i64 @uses_dup2(i64 %x) {
              %r = call i64 @julia___dup(i64 %x)
              ret i64 %r
            }
            """,
        )
        Enzyme.Compiler.link_split_existing!(dst2, src2)
        fns2 = dst2.functions
        @test haskey(fns2, "julia___dup")
        @test haskey(fns2, "uses_dup2")
        usesfn2 = fns2["uses_dup2"]
        callinst2 = first(
            filter(
                Base.Fix2(isa, LLVM.CallInst),
                collect(first(usesfn2.blocks).instructions),
            ),
        )
        @test last(collect(callinst2.operands)).name == "julia___dup"
    end
end

@testset "Literal-pointer symbol resolution" begin
    # `jl_lookup_code_address` can attribute two distinct pointers to the same
    # (nearest) symbol name on platforms with export-only symbol info. The
    # helpers below back the guards in `check_ir!` that keep such call sites
    # from being merged onto one restored address.
    libmpfr = Libdl.dlpath(Base.MPFR.libmpfr)
    hnd = Libdl.dlopen(libmpfr)
    p_add = Libdl.dlsym(hnd, :mpfr_add)
    p_sub = Libdl.dlsym(hnd, :mpfr_sub)
    @test Enzyme.Compiler.resolve_symbol_name("mpfr_add", libmpfr, p_add) == :match
    # A nearest-symbol misattribution must be detected, not trusted.
    @test Enzyme.Compiler.resolve_symbol_name("mpfr_add", libmpfr, p_sub) == :mismatch
    # The containing module is found via the loader, so an unloadable `file` (as
    # reported on Linux/macOS, where it is a source path) does not degrade the answer.
    @test Enzyme.Compiler.resolve_symbol_name("mpfr_add", "/not/a/library/add.c", p_add) ==
        :match
    @test Enzyme.Compiler.resolve_symbol_name("mpfr_add", "/not/a/library/add.c", p_sub) ==
        :mismatch
    @test Enzyme.Compiler.resolve_symbol_name("not_a_real_symbol_abcxyz", libmpfr, p_add) ==
        :unknown
    # A pointer outside any loaded module cannot be attributed at all.
    heapptr = Libc.malloc(8)
    @test Enzyme.Compiler.resolve_symbol_name("mpfr_add", "", heapptr) == :unknown
    Libc.free(heapptr)

    LLVM.Context() do ctx
        mod = parse(
            LLVM.Module,
            """
            declare void @foo() #0
            declare void @bar()
            attributes #0 = { "enzymejl_needs_restoration"="12345" }
            """,
        )
        @test Enzyme.Compiler.restoration_ptr(mod.functions["foo"]) == UInt(12345)
        @test Enzyme.Compiler.restoration_ptr(mod.functions["bar"]) === nothing
    end
end

# https://github.com/EnzymeAD/Enzyme.jl/issues/3284
# The `jl_get_abi_converter` lowering of `@cfunction` only exists on 1.12+, and
# older Julia's LLVM cannot parse the opaque-pointer IR below.
@static if VERSION >= v"1.12"

    @testset "Rewrite abi converter calls (1.12 pattern)" begin
        LLVM.Context() do ctx
            # Shape of the `@cfunction` dispatch site emitted by Julia 1.12's
            # codegen: `jl_get_abi_converter(ct, fptr, last_world, cfuncdata)` with
            # a six-slot cfuncdata whose third slot holds the in-module
            # `unspecialized` apply-generic thunk.
            mod = parse(
                LLVM.Module,
                """
                @jl_world_counter = external global i64
                @fptr = private global ptr @gfthunk
                @last_world = private global i64 0
                @declrt = private global ptr null
                @sigt = private global ptr null
                @cfuncdata = private global [6 x ptr] [ptr null, ptr null, ptr @gfthunk, ptr @declrt, ptr @sigt, ptr inttoptr (i64 1 to ptr)]

                declare ptr @jl_get_abi_converter(ptr, ptr, ptr, ptr)

                define internal double @gfthunk(double %0) {
                top:
                  ret double %0
                }

                define double @trampoline(ptr %ct, double %x) {
                top:
                  %last_world = load atomic i64, ptr @last_world acquire, align 8
                  %fptr = load atomic ptr, ptr @fptr monotonic, align 8
                  %world = load atomic i64, ptr @jl_world_counter acquire, align 8
                  %stale = icmp ne i64 %last_world, %world
                  br i1 %stale, label %guard_pass, label %guard_exit

                guard_pass:
                  %cw = call ptr @jl_get_abi_converter(ptr %ct, ptr @fptr, ptr @last_world, ptr @cfuncdata)
                  br label %guard_exit

                guard_exit:
                  %target = phi ptr [ %fptr, %top ], [ %cw, %guard_pass ]
                  %res = call double %target(double %x)
                  ret double %res
                }
                """,
            )
            Enzyme.Compiler.rewrite_abi_converter_calls!(mod, Enzyme.EnzymeContext(Base.get_world_counter()))
            @test @filecheck begin
                @check_label "define double @trampoline"
                @check_not "call ptr @jl_get_abi_converter"
                @check "phi ptr [ %fptr, %top ], [ @gfthunk, %guard_pass ]"
                string(mod)
            end
        end
    end

    @testset "Rewrite abi converter calls (1.13 pattern)" begin
        LLVM.Context() do ctx
            # Shape of the dispatch site emitted by Julia 1.13+:
            # `jl_get_abi_converter(ct, cfuncdata)` with an eight-slot cfuncdata
            # ([fptr, last_world, plast_codeinst, last_codeinst, unspecialized,
            # declrt, sigt, flags]) whose fifth slot holds the thunk.
            mod = parse(
                LLVM.Module,
                """
                @jl_world_counter = external global i64
                @declrt = private global ptr null
                @sigt = private global ptr null
                @cfuncdata = private global [8 x ptr] [ptr @gfthunk, ptr null, ptr null, ptr null, ptr @gfthunk, ptr @declrt, ptr @sigt, ptr inttoptr (i64 1 to ptr)]

                declare ptr @ijl_get_abi_converter(ptr, ptr)

                define internal double @gfthunk(double %0) {
                top:
                  ret double %0
                }

                define double @trampoline(ptr %ct, double %x) {
                top:
                  %last_world_p = getelementptr inbounds i64, ptr @cfuncdata, i32 1
                  %last_world = load atomic i64, ptr %last_world_p acquire, align 8
                  %fptr = load atomic ptr, ptr @cfuncdata monotonic, align 8
                  %world = load atomic i64, ptr @jl_world_counter acquire, align 8
                  %stale = icmp ne i64 %last_world, %world
                  br i1 %stale, label %guard_pass, label %guard_exit

                guard_pass:
                  %cw = call ptr @ijl_get_abi_converter(ptr %ct, ptr @cfuncdata)
                  br label %guard_exit

                guard_exit:
                  %target = phi ptr [ %fptr, %top ], [ %cw, %guard_pass ]
                  %res = call double %target(double %x)
                  ret double %res
                }
                """,
            )
            Enzyme.Compiler.rewrite_abi_converter_calls!(mod, Enzyme.EnzymeContext(Base.get_world_counter()))
            @test @filecheck begin
                @check_label "define double @trampoline"
                @check_not "call ptr @ijl_get_abi_converter"
                @check "phi ptr [ %fptr, %top ], [ @gfthunk, %guard_pass ]"
                string(mod)
            end
        end
    end

    struct _PassRooted
        a::Vector{Float64}
        b::Float64
    end

    @testset "Rewrite abi converter calls attaches gfthunk type attributes" begin
        sigt = Tuple{typeof(identity), _PassRooted}
        declrt = _PassRooted
        LLVM.Context() do ctx
            mod = parse(
                LLVM.Module,
                """
                @jl_world_counter = external global i64
                @declrt = external constant ptr
                @sigt = external constant ptr
                @cfuncdata = private global [8 x ptr] [ptr @gfthunk, ptr null, ptr null, ptr null, ptr @gfthunk, ptr @declrt, ptr @sigt, ptr inttoptr (i64 1 to ptr)]

                declare ptr @ijl_get_abi_converter(ptr, ptr)

                define internal void @gfthunk(ptr sret({ ptr addrspace(10), double }) %sret, ptr %roots, ptr addrspace(11) %arg, ptr %arg_roots) {
                top:
                  ret void
                }

                define void @trampoline(ptr %ct, ptr %sret, ptr %roots, ptr addrspace(11) %arg, ptr %arg_roots) {
                top:
                  %last_world_p = getelementptr inbounds i64, ptr @cfuncdata, i32 1
                  %last_world = load atomic i64, ptr %last_world_p acquire, align 8
                  %fptr = load atomic ptr, ptr @cfuncdata monotonic, align 8
                  %world = load atomic i64, ptr @jl_world_counter acquire, align 8
                  %stale = icmp ne i64 %last_world, %world
                  br i1 %stale, label %guard_pass, label %guard_exit

                guard_pass:
                  %cw = call ptr @ijl_get_abi_converter(ptr %ct, ptr @cfuncdata)
                  br label %guard_exit

                guard_exit:
                  %target = phi ptr [ %fptr, %top ], [ %cw, %guard_pass ]
                  call void %target(ptr sret({ ptr addrspace(10), double }) %sret, ptr %roots, ptr addrspace(11) %arg, ptr %arg_roots)
                  ret void
                }
                """,
            )
            enzyme_ctx = Enzyme.EnzymeContext(Base.get_world_counter())
            Enzyme.Compiler.record_julia_value!(enzyme_ctx, "declrt", declrt, Enzyme.Compiler.unsafe_to_pointer(declrt))
            Enzyme.Compiler.record_julia_value!(enzyme_ctx, "sigt", sigt, Enzyme.Compiler.unsafe_to_pointer(sigt))
            Enzyme.Compiler.rewrite_abi_converter_calls!(mod, enzyme_ctx)
            gf = mod.functions["gfthunk"]
            @test haskey(gf.function_attributes, "enzymejl_rt")
            @test haskey(gf.function_attributes, "enzymejl_sigt")
            @test haskey(gf.parameter_attributes[2], "enzymejl_returnRoots")
            @test @filecheck begin
                @check_label "define void @trampoline"
                @check "call void %target"
                @check_same "\"enzymejl_returnRoots\"=\"1\""
                string(mod)
            end
        end
    end

end # VERSION >= v"1.12"

# An addrspace(11) phi with argument-derived and poison incomings must be skipped by
# the `all_args` prefilter; the rewriter cannot handle a bare addrspace(11) argument.
@testset "nodecayed_phis! addrspace(11) phi with poison incoming" begin
    @test @filecheck begin
        # incomings: gep(arg, 8) and poison
        @check_label "@kernel_gep"
        @check_not "nodecayed"
        @check "phi"
        @check_same "addrspace(11)"
        @check_same "%gep"
        @check_same "poison"
        # zero-offset variant: the argument itself and poison
        @check_label "@kernel_direct"
        @check_not "nodecayed"
        @check "phi"
        @check_same "addrspace(11)"
        @check_same "%q"
        @check_same "poison"
        LLVM.Context() do ctx
            mod = parse(
                LLVM.Module, """
                source_filename = "start"
                target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
                target triple = "x86_64-linux-gnu"

                define i8 @kernel_gep(i1 %cond, i8 addrspace(11)* %g) #0 {
                top:
                  br i1 %cond, label %ok, label %guard

                ok:
                  %gep = getelementptr inbounds i8, i8 addrspace(11)* %g, i64 8
                  br label %merge

                guard:
                  br label %merge

                merge:
                  %p = phi i8 addrspace(11)* [ %gep, %ok ], [ poison, %guard ]
                  %ld = load i8, i8 addrspace(11)* %p, align 1
                  ret i8 %ld
                }

                define i8 @kernel_direct(i1 %cond, i8 addrspace(11)* %q) #0 {
                top:
                  br i1 %cond, label %ok2, label %guard2

                ok2:
                  br label %merge2

                guard2:
                  br label %merge2

                merge2:
                  %p2 = phi i8 addrspace(11)* [ %q, %ok2 ], [ poison, %guard2 ]
                  %ld2 = load i8, i8 addrspace(11)* %p2, align 1
                  ret i8 %ld2
                }

                attributes #0 = { "enzymejl_world"="1" }
                """
            )

            Enzyme.Compiler.nodecayed_phis!(mod)
            string(mod)
        end
    end
end


# The byte offset of a GEP can be negative. Julia 1.14 emits `getelementptr i8, ptr %p, i64 -8`
# for the next element of an iteration. An `add nuw` of such an offset is poison.
@testset "nodecayed_phis! negative GEP offset has no nuw flag" begin
    ir = LLVM.Context(; opaque_pointers = true) do ctx
        mod = parse(
            LLVM.Module, """
            source_filename = "start"
            target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
            target triple = "x86_64-linux-gnu"

            define double @kernel_neg(ptr addrspace(10) %a, i64 %n) #0 {
            top:
              %c = addrspacecast ptr addrspace(10) %a to ptr addrspace(11)
              %first = getelementptr inbounds i8, ptr addrspace(11) %c, i64 64
              br label %loop

            loop:
              %i = phi i64 [ 0, %top ], [ %inext, %loop ]
              %p = phi ptr addrspace(11) [ %first, %top ], [ %prev, %loop ]
              %s = phi double [ 0.0, %top ], [ %snext, %loop ]
              %v = load double, ptr addrspace(11) %p, align 8
              %snext = fadd double %s, %v
              %prev = getelementptr i8, ptr addrspace(11) %p, i64 -8
              %inext = add i64 %i, 1
              %done = icmp eq i64 %inext, %n
              br i1 %done, label %exit, label %loop

            exit:
              ret double %snext
            }

            attributes #0 = { "enzymejl_world"="1" }
            """
        )

        Enzyme.Compiler.nodecayed_phis!(mod)
        string(mod)
    end
    @test occursin("nodecayedoff.p = phi i64", ir)
    @test occursin(", -8", ir)
    @test !occursin("add nuw", ir)
end


# --- fix_decayaddr! -----------------------------------------------------------

struct DecayBig
    x::NTuple{100, Float64}
end

# `===` on a padding-free immutable this large lowers to `emit_bits_compare`,
# which decays both operands through `julia.pointer_from_objref` and compares
# them with `memcmp`; LLVM's `LibCallSimplifier::optimizeMemCmp` then rewrites
# that to `bcmp`, since the result feeds nothing but an `icmp eq ..., 0`.
# `@nospecialize` keeps the arguments boxed, so the operands are `addrspace(10)`
# and the decay is the one `fix_decayaddr!` has to deal with.
@noinline function decay_egal(@nospecialize(a), @nospecialize(b))
    return (a::DecayBig) === (b::DecayBig)
end

"""
    decay_egal_module()

The module Julia emits for [`decay_egal`](@ref), run through Enzyme's own
pre-AD optimization pipeline. Everything the test relies on -- the libcall, its
attributes, the `jl_roots` operand bundle -- comes from that emission rather
than from hand-written IR.

The module is generated straight into the active context, the same way
Enzyme's compile pipeline does it, rather than being round-tripped through
`code_llvm` text: Julia's own codegen context need not agree with a fresh
one on typed vs. opaque pointers (it does not on 1.11), and the text form
of the one cannot be parsed in the other.
"""
function decay_egal_module()
    target = Enzyme.Compiler.DefaultCompilerTarget()
    params = Enzyme.Compiler.PrimalCompilerParams(Enzyme.API.DEM_ForwardMode)
    mi = Enzyme.Compiler.my_methodinstance(nothing, typeof(decay_egal), Tuple{Any, Any})
    job = GPUCompiler.CompilerJob(
        mi,
        GPUCompiler.CompilerConfig(
            target, params;
            kernel = false, libraries = true, toplevel = true, optimize = false,
            cleanup = false, only_entry = false, validate = false,
        ),
    )
    GPUCompiler.prepare_job!(job)
    mod, _ = GPUCompiler.emit_llvm(job)
    Enzyme.Compiler.optimize!(mod, Enzyme.Compiler.JIT.get_tm(), #=enzyme_ctx=# nothing)
    return mod
end

"The `memcmp` / `bcmp` call in `mod`, or `nothing` if there is none."
function find_bits_compare(mod::LLVM.Module)
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        isa(inst, LLVM.CallInst) || continue
        callee = inst.called_operand
        isa(callee, LLVM.Function) || continue
        if callee.name in ("bcmp", "memcmp")
            return inst
        end
    end
    return nothing
end

"""
    collapse_decay!(call)

Rewrite each `julia.pointer_from_objref(addrspacecast p10 -> p11)` feeding
`call` into the direct `addrspacecast p10 -> p0` it stands for, and return how
many were rewritten. Neither Julia nor Enzyme's pre-AD pipeline forms that cast
here -- it is what a later simplification of the two-step derivation leaves
behind, and it is the input `fix_decayaddr!` has to repair.
"""
function collapse_decay!(call::LLVM.CallInst)
    n = 0
    for (i, arg) in enumerate(call.arguments)
        # With typed pointers the `{}*` result is bitcast to `i8*` first; look
        # through that to the derivation underneath.
        pfo = isa(arg, LLVM.BitCastInst) ? arg.operands[1] : arg
        isa(pfo, LLVM.CallInst) || continue
        callee = pfo.called_operand
        (isa(callee, LLVM.Function) && callee.name == "julia.pointer_from_objref") ||
            continue
        src = pfo.operands[1]
        isa(src, LLVM.AddrSpaceCastInst) || continue
        obj = src.operands[1]
        obj.value_type.addrspace == 10 || continue
        b = LLVM.IRBuilder()
        LLVM.position!(b, LLVM.before(call))
        call.operands[i] = LLVM.addrspacecast!(b, obj, arg.value_type)
        if arg != pfo && isempty(arg.uses)
            LLVM.erase!(arg)
        end
        isempty(pfo.uses) && LLVM.erase!(pfo)
        n += 1
    end
    return n
end

"Strip every read-only marker from `call` and from the function it calls."
function drop_readonly!(call::LLVM.CallInst)
    callee = call.called_operand::LLVM.Function
    for attrs in (callee.function_attributes, call.function_attributes)
        for attr in collect(attrs)
            if Enzyme.Compiler.is_readonly(attr)
                delete!(attrs, attr)
            end
        end
    end
    return nothing
end

@testset "fix_decayaddr! read-only libcall" begin
    GPUCompiler.JuliaContext() do ctx
        mod = decay_egal_module()
        cmp = find_bits_compare(mod)
        @test cmp !== nothing
        # The callee has to be read-only for the rewrite below to apply at all;
        # that is how Julia and LLVM annotate `memcmp` / `bcmp`.
        @test Enzyme.Compiler.is_readonly(cmp.called_operand::LLVM.Function)
        @test collapse_decay!(cmp) == 2

        @test @filecheck begin
            # Each decayed argument becomes a gc-preserved
            # `julia.pointer_from_objref`, which late GC lowering turns back
            # into the cast that was there. The operand bundle is untouched --
            # only the argument operands get rewritten.
            @check_label "@julia_decay_egal"
            @check "gc_preserve_begin"
            @check "julia.pointer_from_objref"
            @check "gc_preserve_begin"
            @check "julia.pointer_from_objref"
            @check "@{{(bcmp|memcmp)}}("
            @check_same "jl_roots"
            @check "gc_preserve_end"
            @check "gc_preserve_end"
            Enzyme.Compiler.fix_decayaddr!(mod)
            string(mod)
        end

        # Nothing decays straight out of the tracked address space any more.
        for f in mod.functions, bb in f.blocks, inst in bb.instructions
            if isa(inst, LLVM.AddrSpaceCastInst)
                @test !(
                    inst.operands[1].value_type.addrspace == 10 &&
                        inst.value_type.addrspace == 0
                )
            end
        end
    end
end

@testset "fix_decayaddr! non-read-only libcall still rejected" begin
    # Guard against the read-only path swallowing calls that write through the
    # decayed pointer: those still need an sret to copy the object back.
    GPUCompiler.JuliaContext() do ctx
        mod = decay_egal_module()
        cmp = find_bits_compare(mod)
        @test cmp !== nothing
        @test collapse_decay!(cmp) == 2
        drop_readonly!(cmp)
        @test !Enzyme.Compiler.is_readonly(cmp.called_operand::LLVM.Function)

        @test_throws AssertionError Enzyme.Compiler.fix_decayaddr!(mod)
    end
end

@testset "fix_decayaddr! derived pointer into a heap-promoted roots buffer" begin
    # Since Julia 1.13.1, codegen passes a pointer into a `returnRoots` buffer
    # on as another call's roots argument. When Enzyme moves that buffer to the
    # GC heap, the argument becomes a derived pointer into the new object, cast
    # back to addrspace 0. The roots must be copied into a stack slot instead.
    rooted = string(convert(UInt, pointer_from_objref(Tuple{Vector{Float64}, Int})))
    LLVM.Context() do ctx
        if LLVM.supports_typed_pointers(ctx)
            return
        end
        mod = parse(
            LLVM.Module, """
            source_filename = "start"
            target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
            target triple = "x86_64-linux-gnu"

            declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10))

            declare void @use_roots(ptr nocapture readonly "enzymejl_rooted_typ"="$rooted")

            define void @promoted() {
            top:
              %obj = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 32, ptr addrspace(10) null)
              %derived = addrspacecast ptr addrspace(10) %obj to ptr addrspace(11)
              %slot = getelementptr i8, ptr addrspace(11) %derived, i64 8
              %decayed = addrspacecast ptr addrspace(11) %slot to ptr
              call void @use_roots(ptr nocapture readonly %decayed)
              ret void
            }

            define void @untracked(ptr addrspace(11) %arg) {
            top:
              %decayed = addrspacecast ptr addrspace(11) %arg to ptr
              call void @use_roots(ptr nocapture readonly %decayed)
              ret void
            }
            """
        )
        @test @filecheck begin
            @check_label "@promoted"
            @check "%[[TMP:[0-9]+]] = alloca [1 x ptr addrspace(10)]"
            @check "%[[SLOT:.+]] = getelementptr i8, ptr addrspace(11)"
            @check "load [1 x ptr addrspace(10)], ptr addrspace(11) %[[SLOT]]"
            @check "store [1 x ptr addrspace(10)] {{.*}}, ptr %[[TMP]]"
            # LLVM 21+ prints `readonly captures(none)` instead of `nocapture readonly`.
            @check "call void @use_roots(ptr {{(nocapture readonly|readonly captures\\(none\\))}} %[[TMP]])"
            # A derived pointer that does not trace back to a tracked object
            # is left alone.
            @check_label "@untracked"
            @check "addrspacecast ptr addrspace(11) %arg to ptr"
            Enzyme.Compiler.fix_decayaddr!(mod)
            string(mod)
        end
    end
end

# --- unfold_root_phi_loads! ---------------------------------------------------

function root_phi_addrspaces(f::LLVM.Function)
    spaces = Int[]
    for bb in f.blocks, inst in bb.instructions
        if isa(inst, LLVM.PHIInst)
            push!(spaces, Int(inst.value_type.addrspace))
        end
    end
    return spaces
end

@testset "unfold_root_phi_loads!" begin
    LLVM.Context() do ctx
        mod = parse(
            LLVM.Module, """
            source_filename = "start"
            target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
            target triple = "x86_64-linux-gnu"

            define {} addrspace(10)* @diamond(i1 %cond, {} addrspace(10)** %arg) {
            top:
              %roots = alloca [2 x {} addrspace(10)*], align 8
              %r = bitcast [2 x {} addrspace(10)*]* %roots to {} addrspace(10)**
              br i1 %cond, label %a, label %b

            a:
              br label %merge

            b:
              br label %merge

            merge:
              %p = phi {} addrspace(10)** [ %r, %a ], [ %arg, %b ]
              %ld = load {} addrspace(10)*, {} addrspace(10)** %p, align 8
              ret {} addrspace(10)* %ld
            }

            define {} addrspace(10)* @selfref(i1 %cond) {
            top:
              %roots = alloca [2 x {} addrspace(10)*], align 8
              %r = bitcast [2 x {} addrspace(10)*]* %roots to {} addrspace(10)**
              br label %header

            header:
              %p = phi {} addrspace(10)** [ %r, %top ], [ %p, %latch ]
              %ld = load {} addrspace(10)*, {} addrspace(10)** %p, align 8
              br i1 %cond, label %latch, label %exit

            latch:
              br label %header

            exit:
              ret {} addrspace(10)* %ld
            }

            define {} addrspace(10)* @selfref_gep(i1 %cond) {
            top:
              %roots = alloca [2 x {} addrspace(10)*], align 8
              %r = bitcast [2 x {} addrspace(10)*]* %roots to {} addrspace(10)**
              br label %header

            header:
              %p = phi {} addrspace(10)** [ %r, %top ], [ %g, %latch ]
              %g = getelementptr inbounds {} addrspace(10)*, {} addrspace(10)** %p, i64 1
              %ld = load {} addrspace(10)*, {} addrspace(10)** %g, align 8
              br i1 %cond, label %latch, label %exit

            latch:
              br label %header

            exit:
              ret {} addrspace(10)* %ld
            }
            """
        )

        # The pass replaces the phi of root-array pointers with a phi of loads.
        diamond = mod.functions["diamond"]
        @test root_phi_addrspaces(diamond) == [0]
        @test Enzyme.Compiler.unfold_root_phi_loads!(diamond)
        @test root_phi_addrspaces(diamond) == [10]

        # The phi gets a value from its own block, and that value is the phi.
        # The pass must not change this function.
        selfref = mod.functions["selfref"]
        @test !Enzyme.Compiler.unfold_root_phi_loads!(selfref)
        @test root_phi_addrspaces(selfref) == [0]

        # The same, but the value from its own block is a GEP of the phi.
        selfref_gep = mod.functions["selfref_gep"]
        @test !Enzyme.Compiler.unfold_root_phi_loads!(selfref_gep)
        @test root_phi_addrspaces(selfref_gep) == [0]

        @test LLVM.verify(mod) === nothing
    end
end

@testset "unfold_root_phi_loads! with the load hoisted past the phi's block" begin
    # LLVM hoists the load of the merged root into a later block, such as the
    # preheader of the loop that uses it (`copyto!` from a row view on 1.13.1).
    LLVM.Context() do ctx
        mod = parse(
            LLVM.Module, """
            source_filename = "start"
            target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
            target triple = "x86_64-linux-gnu"

            declare i64 @llvm.smax.i64(i64, i64)
            declare void @fill({} addrspace(10)**)

            define {} addrspace(10)* @preheader(i1 %c, i64 %n, {} addrspace(10)** nonnull dereferenceable(8) %arg) {
            top:
              %roots = alloca {} addrspace(10)*, align 8
              br i1 %c, label %a, label %b

            a:
              call void @fill({} addrspace(10)** %roots)
              br label %merge

            b:
              br label %merge

            merge:
              %p = phi {} addrspace(10)** [ %roots, %a ], [ %arg, %b ]
              %m = call i64 @llvm.smax.i64(i64 %n, i64 0)
              %cc = icmp ult i64 %m, 4
              br i1 %cc, label %ph, label %exit

            ph:
              %ld = load {} addrspace(10)*, {} addrspace(10)** %p, align 8
              ret {} addrspace(10)* %ld

            exit:
              ret {} addrspace(10)* null
            }

            define {} addrspace(10)* @store_between(i1 %c, i64 %n, {} addrspace(10)** nonnull dereferenceable(8) %arg, i64* %out) {
            top:
              %roots = alloca {} addrspace(10)*, align 8
              br i1 %c, label %a, label %b

            a:
              call void @fill({} addrspace(10)** %roots)
              br label %merge

            b:
              br label %merge

            merge:
              %p = phi {} addrspace(10)** [ %roots, %a ], [ %arg, %b ]
              %cc = icmp ult i64 %n, 4
              br i1 %cc, label %ph, label %exit

            ph:
              store i64 %n, i64* %out, align 8
              %ld = load {} addrspace(10)*, {} addrspace(10)** %p, align 8
              ret {} addrspace(10)* %ld

            exit:
              ret {} addrspace(10)* null
            }

            define {} addrspace(10)* @not_dereferenceable(i1 %c, i64 %n, {} addrspace(10)** %arg) {
            top:
              %roots = alloca {} addrspace(10)*, align 8
              br i1 %c, label %a, label %b

            a:
              call void @fill({} addrspace(10)** %roots)
              br label %merge

            b:
              br label %merge

            merge:
              %p = phi {} addrspace(10)** [ %roots, %a ], [ %arg, %b ]
              %cc = icmp ult i64 %n, 4
              br i1 %cc, label %ph, label %exit

            ph:
              %ld = load {} addrspace(10)*, {} addrspace(10)** %p, align 8
              ret {} addrspace(10)* %ld

            exit:
              ret {} addrspace(10)* null
            }

            define {} addrspace(10)* @two_preds(i1 %c, i1 %d, {} addrspace(10)** nonnull dereferenceable(8) %arg) {
            top:
              %roots = alloca {} addrspace(10)*, align 8
              br i1 %c, label %a, label %b

            a:
              call void @fill({} addrspace(10)** %roots)
              br label %merge

            b:
              br label %merge

            merge:
              %p = phi {} addrspace(10)** [ %roots, %a ], [ %arg, %b ]
              br i1 %d, label %ph, label %other

            other:
              br label %ph

            ph:
              %ld = load {} addrspace(10)*, {} addrspace(10)** %p, align 8
              ret {} addrspace(10)* %ld
            }
            """
        )

        # A read-only intrinsic between the phi and the load does not block the
        # rewrite, and both incoming pointers may be loaded speculatively.
        preheader = mod.functions["preheader"]
        @test Enzyme.Compiler.unfold_root_phi_loads!(preheader)
        @test root_phi_addrspaces(preheader) == [10]

        # A store before the load could change what it reads.
        store_between = mod.functions["store_between"]
        @test !Enzyme.Compiler.unfold_root_phi_loads!(store_between)
        @test root_phi_addrspaces(store_between) == [0]

        # Loading the argument where the program did not is only safe when it is
        # known to be dereferenceable.
        not_dereferenceable = mod.functions["not_dereferenceable"]
        @test !Enzyme.Compiler.unfold_root_phi_loads!(not_dereferenceable)
        @test root_phi_addrspaces(not_dereferenceable) == [0]

        # The load's block has two predecessors, so the phi's block does not
        # lead straight to it.
        two_preds = mod.functions["two_preds"]
        @test !Enzyme.Compiler.unfold_root_phi_loads!(two_preds)
        @test root_phi_addrspaces(two_preds) == [0]

        @test LLVM.verify(mod) === nothing
    end
end

@testset "addrspace(11) argument phis are left alone" begin
    # LLVM 20 strength-reduces loop indices into pointer induction variables, so a
    # loop over an addrspace(11) argument (an SVector passed by reference) becomes
    # `phi [ %arg, %top ], [ gep(%inv, %iv), %latch ]` with a non-constant GEP index.
    # There is no addrspace(10) object to root such a phi with; `nodecayed_phis!`
    # must skip it instead of failing in `nodecayed_getparent`.
    @test @filecheck begin
        @check_label "define double @loop"
        @check_not "nodecayed."
        @check "%p = phi"
        @check_not "nodecayed."
        @check_label "define double @sel"
        @check_not "nodecayed."
        @check "%p = phi"
        @check_not "nodecayed."
        LLVM.Context() do ctx
            mod = parse(
                LLVM.Module, """
                define double @loop(double addrspace(11)* %arg, i64 %n) {
                top:
                  %inv = getelementptr double, double addrspace(11)* %arg, i64 -1
                  br label %loop

                loop:
                  %p = phi double addrspace(11)* [ %arg, %top ], [ %gep, %latch ]
                  %iv = phi i64 [ 1, %top ], [ %ivnext, %latch ]
                  %acc = phi double [ 0.0, %top ], [ %accnext, %latch ]
                  %v = load double, double addrspace(11)* %p, align 8
                  %accnext = fadd double %acc, %v
                  %done = icmp eq i64 %iv, %n
                  br i1 %done, label %exit, label %latch

                latch:
                  %ivnext = add i64 %iv, 1
                  %gep = getelementptr double, double addrspace(11)* %inv, i64 %ivnext
                  br label %loop

                exit:
                  ret double %accnext
                }

                define double @sel(double addrspace(11)* %a, double addrspace(11)* %b, i1 %c, i64 %n) {
                top:
                  %b1 = getelementptr double, double addrspace(11)* %b, i64 1
                  %s = select i1 %c, double addrspace(11)* %a, double addrspace(11)* %b1
                  br label %loop

                loop:
                  %p = phi double addrspace(11)* [ %s, %top ], [ %gep, %latch ]
                  %iv = phi i64 [ 1, %top ], [ %ivnext, %latch ]
                  %acc = phi double [ 0.0, %top ], [ %accnext, %latch ]
                  %v = load double, double addrspace(11)* %p, align 8
                  %accnext = fadd double %acc, %v
                  %done = icmp eq i64 %iv, %n
                  br i1 %done, label %exit, label %latch

                latch:
                  %ivnext = add i64 %iv, 1
                  %gep = getelementptr double, double addrspace(11)* %p, i64 %ivnext
                  br label %loop

                exit:
                  ret double %accnext
                }
                """
            )

            Enzyme.Compiler.nodecayed_phis!(mod)
            string(mod)
        end
    end
end

@testset "get_function! doesn't rename a clashing declaration" begin
    LLVM.Context() do ctx
        mod = parse(
            LLVM.Module, """
            @abort = external global i8

            declare void @existing(i64)
            """
        )
        FT = LLVM.FunctionType(LLVM.VoidType())
        @test_throws ArgumentError Enzyme.Compiler.get_function!(mod, "abort", FT)
        @test !haskey(mod.functions, "abort.1")

        existing = mod.functions["existing"]
        F, _ = Enzyme.Compiler.get_function!(mod, "existing", LLVM.FunctionType(LLVM.VoidType(), [LLVM.Int64Type()]))
        @test F == existing

        F, _ = Enzyme.Compiler.get_function!(mod, "fresh", FT)
        @test F.name == "fresh"
    end
end

@noinline _any_vec_or_bool(x::Vector{Float64}, cond::Bool)::Any = cond ? Base.inferencebarrier(2.0 .* x) : (x[1] > 0.0)

@testset "Julia runtime singleton globals marked enzyme_inactive" begin
    LLVM.Context() do ctx
        mod = parse(
            LLVM.Module,
            """
            @jl_true = external global i8
            @ijl_false = external global i8
            @jl_small_typeof = external global i8
            @jl_undefref_exception = external global i8
            @jl_float64_type = external global i8
            """,
        )
        Enzyme.Compiler.annotate!(mod)
        for gname in ("jl_true", "ijl_false", "jl_small_typeof", "jl_undefref_exception", "jl_float64_type")
            gv = mod.globals[gname]
            @test haskey(gv.metadata, "enzyme_inactive")
        end
        @test haskey(mod.globals["jl_float64_type"].metadata, "enzyme_ta_norecur")
    end

    # Boxed runtime Bool (@jl_true / @jl_false) merged into Any return across widths 1 and 2
    # in the same ORC JIT session must not emit duplicate @jl_true_shadow / @jl_false_shadow globals.
    th_b1 = Enzyme.autodiff_thunk(
        Enzyme.set_runtime_activity(ForwardWithPrimal),
        Const{typeof(_any_vec_or_bool)},
        Duplicated{Any},
        Duplicated{Vector{Float64}},
        Const{Bool},
    )
    dres_b1, pres_b1 = th_b1(Const(_any_vec_or_bool), Duplicated([1.0, 2.0], [0.5, -0.25]), Const(true))
    @test pres_b1 ≈ [2.0, 4.0]
    @test dres_b1 ≈ [1.0, -0.5]

    th_b2 = Enzyme.autodiff_thunk(
        Enzyme.set_runtime_activity(ForwardWithPrimal),
        Const{typeof(_any_vec_or_bool)},
        BatchDuplicated{Any, 2},
        BatchDuplicated{Vector{Float64}, 2},
        Const{Bool},
    )
    dres_b2, pres_b2 = th_b2(
        Const(_any_vec_or_bool),
        BatchDuplicated([1.0, 2.0], ([0.5, -0.25], [-1.0, 0.5])),
        Const(true),
    )
    @test pres_b2 ≈ [2.0, 4.0]
    @test dres_b2[1] ≈ [1.0, -0.5]
    @test dres_b2[2] ≈ [-2.0, 1.0]
end

# With opaque pointers a constant GEP into a global need not use the global's type:
# `prop_global!` must find the element the GEP addresses instead of reading its indices
# as a path from the global's type. See https://github.com/EnzymeAD/Enzyme.jl/pull/3957
@testset "prop_global! GEP with another source element type" begin
    LLVM.Context(; opaque_pointers = true) do ctx
        mod = parse(
            LLVM.Module, """
            @g = private unnamed_addr constant { [2 x i64] } { [2 x i64] [i64 1, i64 2] }
            @h = private unnamed_addr constant { [2 x i64], i64 } { [2 x i64] [i64 1, i64 2], i64 3 }

            define i64 @nested() {
              %p = getelementptr inbounds [2 x i64], ptr @g, i64 0, i64 1
              %v = load i64, ptr %p
              ret i64 %v
            }

            define i64 @trailing() {
              %p = getelementptr inbounds [2 x i64], ptr @h, i64 0, i64 1
              %v = load i64, ptr %p
              ret i64 %v
            }

            define i32 @unmatched() {
              %p = getelementptr inbounds { i32, i32 }, ptr @g, i64 0, i32 1
              %v = load i32, ptr %p
              ret i32 %v
            }
            """
        )
        for g in mod.globals
            Enzyme.Compiler.prop_global!(g)
        end
        @test LLVM.verify(mod) === nothing
        retval(name) = only(only(mod.functions[name].blocks).terminator.operands)
        # `[0, 1]` in `@g`, not the out-of-bounds field `[1]`
        @test convert(Int, retval("nested")) == 2
        # `[0, 1]` in `@h`, not the trailing field `[1]`
        @test convert(Int, retval("trailing")) == 2
        # no element of `@g` at offset zero has type `{ i32, i32 }`: left alone
        @test retval("unmatched") isa LLVM.LoadInst
    end
end

@testset "Constant-memory alias claims are dropped from functions to be inlined" begin
    LLVM.Context(; opaque_pointers = true) do ctx
        mod = parse(
            LLVM.Module, """
            source_filename = "start"
            target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
            target triple = "x86_64-linux-gnu"

            define double @rule(ptr addrspace(11) %n) alwaysinline {
            top:
              %c = load double, ptr addrspace(11) %n, align 8, !tbaa !6, !alias.scope !8, !noalias !9
              %m = load double, ptr addrspace(11) %n, align 8, !tbaa !1, !alias.scope !10, !noalias !11
              %r = fadd double %c, %m
              ret double %r
            }

            define double @notinlined(ptr addrspace(11) %n) {
            top:
              %c = load double, ptr addrspace(11) %n, align 8, !tbaa !6, !alias.scope !8, !noalias !9
              ret double %c
            }

            !0 = !{!"jtbaa"}
            !1 = !{!2, !2, i64 0}
            !2 = !{!"jtbaa_immut", !3, i64 0}
            !3 = !{!"jtbaa_value", !4, i64 0}
            !4 = !{!"jtbaa_data", !5, i64 0}
            !5 = !{!"jtbaa", !0, i64 0}
            !6 = !{!7, !7, i64 0, i64 0}
            !7 = !{!"jtbaa_const", !5, i64 0}
            !8 = !{!12}
            !9 = !{!13}
            !10 = !{!13}
            !11 = !{!12}
            !12 = !{!"jnoalias_const", !14}
            !13 = !{!"jnoalias_data", !14}
            !14 = !{!"jnoalias"}
            """
        )
        Enzyme.Compiler.remove_alwaysinline_roots!(mod)

        rule = [inst for bb in mod.functions["rule"].blocks for inst in bb.instructions if inst isa LLVM.LoadInst]
        # The load of constant memory loses the claim once the function can be
        # inlined into the one that initializes that memory...
        for kind in ("tbaa", "alias.scope", "noalias")
            @test !haskey(rule[1].metadata, kind)
            # ...and a load that makes no such claim keeps its metadata.
            @test haskey(rule[2].metadata, kind)
        end

        # A function that is not inlined keeps the claim, which holds there.
        kept = first(inst for bb in mod.functions["notinlined"].blocks for inst in bb.instructions if inst isa LLVM.LoadInst)
        for kind in ("tbaa", "alias.scope", "noalias")
            @test haskey(kept.metadata, kind)
        end
    end
end

@testset "memcpy to load/store keeps operand alignment" begin
    # The full-size memcpy into the stack slot becomes a load and a store. They
    # must use the memcpy's operand alignment, not the ABI alignment of the
    # slot's type (8 for double), which the source does not guarantee.
    @test @filecheck begin
        @check_label "@f"
        @check_not "llvm.memcpy"
        @check "load { double, double }"
        @check_same "align 1"
        @check "store { double, double }"
        @check_same "align 4"
        LLVM.Context() do ctx
            mod = parse(
                LLVM.Module, """
                source_filename = "start"
                target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
                target triple = "x86_64-linux-gnu"

                declare void @llvm.memcpy.p0i8.p0i8.i64(i8* noalias nocapture writeonly, i8* noalias nocapture readonly, i64, i1 immarg)

                define double @f(i8* %src) {
                top:
                  %slot = alloca { double, double }, align 16
                  %dst = bitcast { double, double }* %slot to i8*
                  call void @llvm.memcpy.p0i8.p0i8.i64(i8* align 4 %dst, i8* align 1 %src, i64 16, i1 false)
                  %p = bitcast { double, double }* %slot to double*
                  %v = load double, double* %p, align 8
                  ret double %v
                }
                """
            )
            Enzyme.Compiler.memcpy_alloca_to_loadstore(
                mod,
                Base.get_world_counter(),
                Enzyme.Compiler.EnzymeContext(Base.get_world_counter()),
            )
            string(mod)
        end
    end
end

@testset "emit_error on a SPIR-V target" begin
    # A device module has no Julia runtime: the error must go through GPUCompiler's
    # `gpu_report_exception`, not `jl_throw`. The data layout puts the message string in
    # addrspace(1).
    ir = LLVM.Context() do ctx
        mod = LLVM.Module("spirv")
        mod.triple = "spirv64-unknown-unknown"
        mod.datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1"
        f = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(f, "entry")))
            Enzyme.Compiler.emit_error(B, nothing, "boom")
            LLVM.unreachable!(B)
        end
        LLVM.verify(mod)
        string(mod)
    end
    @test occursin("call void @gpu_report_exception(", ir)
    @test occursin("call void @gpu_signal_exception()", ir)
    @test !occursin("jl_throw", ir)
    @test !occursin("julia.gc_alloc_obj", ir)
end

# A back-end that reports exceptions by throw site does not provide `gpu_report_exception`
# and the functions that go with it (#4154).
struct ExceptionSiteParams <: GPUCompiler.AbstractCompilerParams end
@static if isdefined(GPUCompiler, :uses_exception_sites)
    GPUCompiler.uses_exception_sites(@nospecialize(job::GPUCompiler.CompilerJob{<:Any, ExceptionSiteParams})) = true

    @testset "emit_error with exception sites" begin
        world = Base.get_world_counter()
        config = GPUCompiler.CompilerConfig(GPUCompiler.GCNCompilerTarget(; dev_isa = "gfx1030"), ExceptionSiteParams(); debug_level = 1)
        ctx = Enzyme.Compiler.EnzymeContext(world)
        ctx.primal_job = GPUCompiler.CompilerJob(GPUCompiler.methodinstance(typeof(identity), Tuple{Int}, world), config, world)
        ir = LLVM.Context() do _
            mod = LLVM.Module("gcn")
            mod.triple = "amdgcn-amd-amdhsa"
            f = LLVM.Function(mod, "f", LLVM.FunctionType(LLVM.VoidType()))
            LLVM.IRBuilder() do B
                LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(f, "entry")))
                Enzyme.@with Enzyme.ENZYME_CONTEXT => ctx Enzyme.Compiler.emit_error(B, nothing, "boom")
                LLVM.unreachable!(B)
            end
            LLVM.verify(mod)
            string(mod)
        end
        @test occursin("@gpu_exception_site(", ir)
        @test occursin("boom", ir)
        @test occursin("call void @llvm.trap()", ir)
        @test !occursin("gpu_report_exception", ir)
        @test !occursin("gpu_signal_exception", ir)
    end
end

@testset "preserve_safepoint_effects!" begin
    LLVM.Context() do ctx
        mod = LLVM.Module("safepoint_effects")
        T_void = LLVM.VoidType()
        T_i64 = LLVM.Int64Type()
        T_pi64 = LLVM.PointerType(T_i64)

        sp_ft = LLVM.FunctionType(T_void, [T_pi64])
        sp = LLVM.Function(mod, "julia.safepoint", sp_ft)
        sp.memory_effects = LLVM.MemoryEffects(argmem = :readwrite, inaccessiblemem = :readwrite)

        ext_ft = LLVM.FunctionType(T_i64, [T_i64])
        ext = LLVM.Function(mod, "external_helper", ext_ft)

        # 1. `readonly` leaf containing `julia.safepoint`
        leaf_ft = LLVM.FunctionType(T_i64, [T_pi64])
        leaf = LLVM.Function(mod, "leaf_safepoint", leaf_ft)
        leaf.memory_effects = LLVM.MemoryEffects(:read)
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(leaf, "top")))
            LLVM.call!(B, sp_ft, sp, [first(leaf.parameters)])
            v = LLVM.load!(B, T_i64, first(leaf.parameters))
            LLVM.ret!(B, v)
        end

        # 2. `readnone` transitive caller with a `readonly` call-site attribute
        caller_ft = LLVM.FunctionType(T_i64, [T_pi64])
        caller = LLVM.Function(mod, "caller_of_safepoint", caller_ft)
        caller.memory_effects = LLVM.MemoryEffects(:none)
        caller_call = LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(caller, "top")))
            c = LLVM.call!(B, leaf_ft, leaf, [first(caller.parameters)])
            c.memory_effects = LLVM.MemoryEffects(:read)
            LLVM.ret!(B, c)
            c
        end

        # 3. `argmemonly` function containing `julia.safepoint`
        argmem_fn = LLVM.Function(mod, "argmem_safepoint", leaf_ft)
        argmem_fn.memory_effects = LLVM.MemoryEffects(argmem = :readwrite)
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(argmem_fn, "top")))
            LLVM.call!(B, sp_ft, sp, [first(argmem_fn.parameters)])
            LLVM.ret!(B, LLVM.ConstantInt(T_i64, 0))
        end

        # 4. `writeonly` function containing `julia.safepoint`
        writeonly_fn = LLVM.Function(mod, "writeonly_safepoint", leaf_ft)
        writeonly_fn.memory_effects = LLVM.MemoryEffects(:write)
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(writeonly_fn, "top")))
            LLVM.call!(B, sp_ft, sp, [first(writeonly_fn.parameters)])
            LLVM.store!(B, LLVM.ConstantInt(T_i64, 1), first(writeonly_fn.parameters))
            LLVM.ret!(B, LLVM.ConstantInt(T_i64, 0))
        end

        # 5. Functions that do not reach `julia.safepoint` stay untouched
        pure_ft = LLVM.FunctionType(T_i64, [T_i64])
        pure_fn = LLVM.Function(mod, "pure_leaf", pure_ft)
        pure_fn.memory_effects = LLVM.MemoryEffects(:none)
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(pure_fn, "top")))
            LLVM.ret!(B, LLVM.add!(B, first(pure_fn.parameters), LLVM.ConstantInt(T_i64, 1)))
        end

        ext_caller = LLVM.Function(mod, "ext_readonly_caller", pure_ft)
        ext_caller.memory_effects = LLVM.MemoryEffects(:read)
        ext_call = LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(ext_caller, "top")))
            c = LLVM.call!(B, ext_ft, ext, [first(ext_caller.parameters)])
            c.memory_effects = LLVM.MemoryEffects(:read)
            LLVM.ret!(B, c)
            c
        end

        @test Enzyme.Compiler.preserve_safepoint_effects!(mod)
        # Idempotent on a second run.
        @test !Enzyme.Compiler.preserve_safepoint_effects!(mod)
        LLVM.verify(mod)

        for obj in (leaf, caller, caller_call, argmem_fn, writeonly_fn)
            eff = LLVM.MemoryEffects(obj.memory_effects)
            @test eff[:inaccessiblemem] == :readwrite
        end

        if LLVM.version() >= v"16"
            @test LLVM.MemoryEffects(leaf.memory_effects) ==
                LLVM.MemoryEffects(:read; inaccessiblemem = :readwrite)
            @test LLVM.MemoryEffects(caller.memory_effects) ==
                LLVM.MemoryEffects(inaccessiblemem = :readwrite)
            @test LLVM.MemoryEffects(argmem_fn.memory_effects) ==
                LLVM.MemoryEffects(argmem = :readwrite, inaccessiblemem = :readwrite)
            @test LLVM.MemoryEffects(writeonly_fn.memory_effects) ==
                LLVM.MemoryEffects(:write; inaccessiblemem = :readwrite)
        else
            @test LLVM.MemoryEffects(leaf.memory_effects) == LLVM.MemoryEffects(:readwrite)
            @test LLVM.MemoryEffects(caller.memory_effects) ==
                LLVM.MemoryEffects(inaccessiblemem = :readwrite)
            @test LLVM.MemoryEffects(argmem_fn.memory_effects) ==
                LLVM.MemoryEffects(argmem = :readwrite, inaccessiblemem = :readwrite)
            @test LLVM.MemoryEffects(writeonly_fn.memory_effects) ==
                LLVM.MemoryEffects(:readwrite)
        end

        @test LLVM.MemoryEffects(pure_fn.memory_effects) == LLVM.MemoryEffects(:none)
        @test LLVM.MemoryEffects(ext_caller.memory_effects) == LLVM.MemoryEffects(:read)
        @test LLVM.MemoryEffects(ext_call.memory_effects) == LLVM.MemoryEffects(:read)
    end
end

@testset "Dead julia.enzyme.ntuple_type elimination" begin
    LLVM.Context() do ctx
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, 10)
        T_size = convert(LLVM.LLVMType, Int)

        # 1. All calls unused: `define_ntuple_type!` erases the dead calls and removes the declaration.
        mod = LLVM.Module("dead_ntuple_only")
        nt_fn, nt_ft = Enzyme.Compiler.declare_ntuple_type!(mod)
        @test haskey(nt_fn.function_attributes, :willreturn)
        @test haskey(nt_fn.function_attributes, :nosync)
        @test haskey(nt_fn.function_attributes, :nounwind)

        caller = LLVM.Function(mod, "dead_caller", LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue, T_size]))
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(caller, "top")))
            p1, p2 = collect(caller.parameters)
            LLVM.call!(B, nt_ft, nt_fn, LLVM.Value[p1, p2])
            LLVM.ret!(B)
        end

        Enzyme.Compiler.define_ntuple_type!(mod)
        @test !haskey(mod.functions, "julia.enzyme.ntuple_type")
        @test !haskey(mod.functions, "ijl_svec_fill")
        @test !occursin("ntuple_type", string(caller))
        LLVM.verify(mod)

        # 2. Mixed dead and live calls: dead call is erased while live call keeps the body;
        # a call that only feeds a dead instruction is also DCE'd before inlining.
        mod2 = LLVM.Module("mixed_ntuple")
        nt_fn2, nt_ft2 = Enzyme.Compiler.declare_ntuple_type!(mod2)

        dead_f = LLVM.Function(mod2, "dead_user", LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue, T_size]))
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(dead_f, "top")))
            p1, p2 = collect(dead_f.parameters)
            LLVM.call!(B, nt_ft2, nt_fn2, LLVM.Value[p1, p2])
            LLVM.ret!(B)
        end

        indirect_dead_f = LLVM.Function(mod2, "indirect_dead_user", LLVM.FunctionType(LLVM.VoidType(), [T_prjlvalue, T_size]))
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(indirect_dead_f, "top")))
            p1, p2 = collect(indirect_dead_f.parameters)
            c = LLVM.call!(B, nt_ft2, nt_fn2, LLVM.Value[p1, p2])
            LLVM.addrspacecast!(B, c, LLVM.PointerType(T_jlvalue, 11))
            LLVM.ret!(B)
        end

        live_f = LLVM.Function(mod2, "live_user", LLVM.FunctionType(T_prjlvalue, [T_prjlvalue, T_size]))
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(live_f, "top")))
            p1, p2 = collect(live_f.parameters)
            c = LLVM.call!(B, nt_ft2, nt_fn2, LLVM.Value[p1, p2])
            LLVM.ret!(B, c)
        end

        Enzyme.Compiler.define_ntuple_type!(mod2)
        @test !occursin("ntuple_type", string(dead_f))
        @test occursin("ntuple_type", string(live_f))
        # DCE removes the indirectly dead call too, thanks to `willreturn` + `memory(none)`
        LLVM.run!(LLVM.DCEPass(), indirect_dead_f)
        @test !occursin("ntuple_type", string(indirect_dead_f))
        LLVM.verify(mod2)
    end
end

mutable struct _BoxedPair
    x::Float64
    y::Float64
end

struct _FullInitPair
    a::_BoxedPair
    b::_BoxedPair
    tag::Nothing
end

struct _NestedFullInit
    inner::_FullInitPair
    tag::Int
end

struct _PartialInitPair
    a::_BoxedPair
    b::_BoxedPair
    _PartialInitPair(a) = new(a)
end

@testset "mark_loads_dereferenceable! nonnull and align" begin
    @test Enzyme.Compiler.all_fields_initialized(_FullInitPair)
    @test Enzyme.Compiler.all_fields_initialized(_NestedFullInit)
    @test !Enzyme.Compiler.all_fields_initialized(_PartialInitPair)
    @test !Enzyme.Compiler.all_fields_initialized(Core.Box)
    @test !Enzyme.Compiler.all_fields_initialized(Base.RefValue{Vector{Float64}})
    @static if VERSION >= v"1.11"
        @test !Enzyme.Compiler.all_fields_initialized(Memory{Vector{Float64}})
        @test Enzyme.Compiler.all_fields_initialized(Vector{Float64})
    end

    LLVM.Context() do ctx
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, 10)
        T_pprjlvalue = LLVM.PointerType(T_prjlvalue)
        T_pair = Tuple{_BoxedPair, _BoxedPair}
        pair_size = Int64(Enzyme.Compiler.datatype_layoutsize(_BoxedPair))
        pair_align = Int64(Base.datatype_alignment(_BoxedPair))

        mod = LLVM.Module("mark_nonnull_test")
        for (name, rooted_ty, expect_nonnull) in [
                ("load_full", _FullInitPair, true),
                ("load_nested_full", _NestedFullInit, true),
                ("load_partial", _PartialInitPair, false),
            ]
            fn = LLVM.Function(mod, name, LLVM.FunctionType(T_prjlvalue, [T_pprjlvalue]))
            pattrs = fn.parameter_attributes[1]
            push!(pattrs, LLVM.StringAttribute("enzymejl_parmtype", string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(T_pair)))))
            push!(pattrs, LLVM.StringAttribute("enzymejl_parmtype_ref", string(UInt(GPUCompiler.BITS_REF))))
            push!(pattrs, LLVM.StringAttribute("enzymejl_rooted_typ", string(convert(UInt, Enzyme.Compiler.unsafe_to_pointer(rooted_ty)))))
            ld = LLVM.IRBuilder() do B
                LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "top")))
                p = first(fn.parameters)
                g = LLVM.inbounds_gep!(B, T_prjlvalue, p, [LLVM.ConstantInt(1)])
                v = LLVM.load!(B, T_prjlvalue, g)
                LLVM.ret!(B, v)
                v
            end
            @test Enzyme.Compiler.mark_loads_dereferenceable!(fn, nothing)
            @test !Enzyme.Compiler.mark_loads_dereferenceable!(fn, nothing)
            md = ld.metadata
            @test haskey(md, "align")
            @test convert(Int64, LLVM.Value(first(md["align"].operands))) == pair_align
            if expect_nonnull
                @test haskey(md, "nonnull")
                @test haskey(md, "dereferenceable")
                @test !haskey(md, "dereferenceable_or_null")
                @test convert(Int64, LLVM.Value(first(md["dereferenceable"].operands))) == pair_size
            else
                @test !haskey(md, "nonnull")
                @test !haskey(md, "dereferenceable")
                @test haskey(md, "dereferenceable_or_null")
                @test convert(Int64, LLVM.Value(first(md["dereferenceable_or_null"].operands))) == pair_size
            end
        end
        LLVM.verify(mod)
    end

    # End-to-end: writing to a closure-captured Vector after a may-throw math call
    # should hoist its Array/Memory loads out of the loop instead of taping them per iteration.
    function sin_cos_map(x)
        y = similar(x)
        Threads.@threads for i in eachindex(x)
            @inbounds y[i] = sin(x[i]) + cos(x[i])
        end
        return sum(y)
    end
    x = collect(range(0.1, 1.0, length = 1024))
    dx = zero(x)
    Enzyme.autodiff(Reverse, sin_cos_map, Active, Duplicated(x, dx))
    @test dx ≈ cos.(x) .- sin.(x)
    @static if v"1.12" <= VERSION < v"1.14-"
        ir = sprint() do io
            Enzyme.Compiler.enzyme_code_llvm(io, sin_cos_map, Active, Tuple{Duplicated{Vector{Float64}}}; dump_module = true)
        end
        @test !occursin("ijl_svec_fill", ir)
    end
end

@testset "decay_tracked_geps!" begin
    Compiler = Enzyme.Compiler
    LLVM.Context() do ctx
        T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Compiler.Tracked)
        T_slot = LLVM.PointerType(T_prjlvalue, Compiler.Tracked)
        T_i8 = LLVM.Int8Type()
        T_i8_tracked = LLVM.PointerType(T_i8, Compiler.Tracked)
        T_i8_derived = LLVM.PointerType(T_i8, Compiler.Derived)
        T_word = LLVM.IntType(8 * sizeof(Int))

        mod = LLVM.Module("tracked_gep")
        fn = LLVM.Function(mod, "f", LLVM.FunctionType(T_prjlvalue, LLVM.LLVMType[T_slot, T_word]))
        LLVM.IRBuilder() do B
            LLVM.position!(B, LLVM.at_end(LLVM.BasicBlock(fn, "entry")))
            g1 = LLVM.inbounds_gep!(B, T_prjlvalue, fn.parameters[1], LLVM.Value[fn.parameters[2]])
            v = LLVM.load!(B, T_prjlvalue, g1)
            g2 = LLVM.gep!(B, T_prjlvalue, fn.parameters[1], LLVM.Value[LLVM.ConstantInt(T_word, 1)])
            g3 = LLVM.inbounds_gep!(B, T_prjlvalue, g2, LLVM.Value[LLVM.ConstantInt(T_word, 1)])
            LLVM.store!(B, v, g3)
            bc = LLVM.bitcast!(B, g2, T_i8_tracked)
            LLVM.memset!(B, bc, LLVM.ConstantInt(T_i8, 0), LLVM.ConstantInt(T_word, 8), 0)
            dc = LLVM.addrspacecast!(B, bc, T_i8_derived)
            LLVM.store!(B, LLVM.ConstantInt(T_i8, 1), dc)
            LLVM.ret!(B, v)
        end

        @test Compiler.decay_tracked_geps!(mod)
        @test !Compiler.decay_tracked_geps!(mod)
        LLVM.verify(mod)
        has_tracked_gep = any(fn.blocks) do bb
            any(bb.instructions) do inst
                inst isa LLVM.GetElementPtrInst &&
                    inst.operands[1].value_type isa LLVM.PointerType &&
                    inst.operands[1].value_type.addrspace == Compiler.Tracked
            end
        end
        @test !has_tracked_gep
        LLVM.run!(GPUCompiler.GCInvariantVerifierPass(strong = true), mod)
        LLVM.dispose(mod)
    end
end

@testset "nodecayed_cut_failed! dead cut block and loop-header backedge" begin
    LLVM.Context() do ctx
        # Block `merge2` has an unrootable phi and is only reachable through `merge1`,
        # which also has an unrootable phi. `nodecayed_cut_failed!` must delete `merge2`
        # once as dead code instead of cutting and erasing it twice (#3856).
        mod = parse(
            LLVM.Module,
            """
            source_filename = "start"
            target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
            target triple = "x86_64-linux-gnu"

            declare void @use_derived(i8 addrspace(11)*)

            define void @dominated_cuts(i1 %c1, i1 %c2, i8 addrspace(11)* %arg, {} addrspace(10)* %obj) #0 {
            top:
              br i1 %c1, label %a1, label %b1

            a1:
              %bc1 = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
              %cast1 = addrspacecast i8 addrspace(10)* %bc1 to i8 addrspace(11)*
              br label %merge1

            b1:
              br label %merge1

            merge1:
              %p1 = phi i8 addrspace(11)* [ %cast1, %a1 ], [ %arg, %b1 ]
              call void @use_derived(i8 addrspace(11)* %p1)
              br i1 %c2, label %a2, label %b2

            a2:
              %bc2 = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
              %cast2 = addrspacecast i8 addrspace(10)* %bc2 to i8 addrspace(11)*
              br label %merge2

            b2:
              br label %merge2

            merge2:
              %p2 = phi i8 addrspace(11)* [ %cast2, %a2 ], [ %arg, %b2 ]
              call void @use_derived(i8 addrspace(11)* %p2)
              ret void
            }

            ; A loop header in `cut` has another phi whose backedge uses a value from
            ; the dead loop body; dropping dead incomings from cut blocks too allows
            ; the loop body to be erased cleanly (#4033).
            define i64 @loop_header_cut(i1 %c, i8 addrspace(11)* %arg, {} addrspace(10)* %obj) #0 {
            top:
              %bc = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
              %cast = addrspacecast i8 addrspace(10)* %bc to i8 addrspace(11)*
              br label %hdr

            hdr:
              %iv = phi i64 [ 0, %top ], [ %next, %body ]
              %p = phi i8 addrspace(11)* [ %arg, %top ], [ %cast, %body ]
              call void @use_derived(i8 addrspace(11)* %p)
              br i1 %c, label %body, label %exit

            body:
              %next = add i64 %iv, 1
              br label %hdr

            exit:
              ret i64 %iv
            }

            attributes #0 = { "enzymejl_world"="1" }
            """,
        )
        Enzyme.Compiler.nodecayed_phis!(mod)
        LLVM.verify(mod)
        @test !any(bb -> LLVM.name(bb) == "merge2", mod.functions["dominated_cuts"].blocks)
        @test !any(bb -> LLVM.name(bb) == "body", mod.functions["loop_header_cut"].blocks)
        @test @filecheck begin
            @check_label "@dominated_cuts"
            @check_label "merge1:"
            @check "unreachable"
            @check_label "@loop_header_cut"
            @check_label "hdr:"
            @check "unreachable"
            string(mod)
        end
    end
end
