# Enzyme release notes

All notable changes to Enzyme.jl are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

EnzymeCore.jl and EnzymeTestUtils.jl have their own release notes: [EnzymeCore](https://github.com/EnzymeAD/Enzyme.jl/blob/main/lib/EnzymeCore/CHANGELOG.md) and [EnzymeTestUtils](https://github.com/EnzymeAD/Enzyme.jl/blob/main/lib/EnzymeTestUtils/CHANGELOG.md).

For releases up to and including v0.13.221, see the [GitHub releases](https://github.com/EnzymeAD/Enzyme.jl/releases).

## Unreleased

### Changed

- On Julia 1.13.6 and later 1.13 releases, a derivative that Julia compiles into an image (a package image, or a program compiled by `juliac`) no longer stores the Julia values it refers to into globals each time it is called: Julia binds them to the code when it compiles it, and the thunk of the derivative no longer holds them. A program compiled with `--trim` is smaller, since its image no longer holds the LLVM IR of its derivatives. A thunk from `autodiff_thunk` with the `InlineABI` that a package creates while it precompiles has to be called there as well: called first by a process that loads the package image, it throws an error that says so.
- A thunk of the default ABI holds a `CodeInstance` for its entry point on Julia 1.12 and later (a handle on Julia 1.10 and 1.11), in place of the address of its code. A package can thus differentiate while it precompiles, and create thunks with `autodiff_thunk`, on every supported Julia version: a process that loads the package image compiles the derivative again when it first calls it. The `InlineABI` no longer stands in for the default ABI in a package image; it still does in a system image and in a program compiled by `juliac` [#3517].
- Forward mode with runtime activity now uses the native BLAS derivatives from Enzyme_jll, as forward mode without runtime activity already does. Enzyme no longer replaces these calls with the fallback implementations in this mode [#4292].

### Fixed

- Differentiating device code that can throw compiles again with GPU back-ends that report exceptions by throw site, such as CUDA.jl 6.6 and AMDGPU.jl 2.13. It failed with an unsupported call to `gpu_report_exception` [#4154].


## v0.13.224 - 2026-12-16

### Added

- Native derivatives for BLAS `trmv`, `trmm` and `trsm` in forward mode (real and complex) and for `trsm` in reverse mode (real), from Enzyme_jll. Enzyme no longer replaces these calls with the fallback implementation, which gave warnings and failed in forward mode, for example for `BLAS.trmm!`, `Matrix(::Cholesky)`, `UpperTriangular(u) * x` and `c / UpperTriangular(u)` [#4262].

### Changed

- The minimum version of Enzyme_jll is 0.0.317. This adds derivatives for `trsv`, `potrs` and blocked `potrf`, and fixes the "Illegal replace ficticious phi" error on Julia 1.10 and 1.11 [#4257], [#4285].

### Fixed

- Since Enzyme_jll 0.0.315: reverse-mode `getfield` with a field name known only at run time gave "type Nothing has no field" when no field can be active. Enzyme no longer emits the reverse call in this case. Also, the gradient of an active field read from an object that is overwritten later was silently lost [#4266], [#4283].
- An `orIn` assertion failure in type analysis for containers of abstract integer types, for example `Vector{Integer}`. Only primitive `Integer` and `Enum` types now get the integer type, and Enzyme looks at the fields of other subtypes, for example `BigInt` [#4280].
- With a package loaded after Enzyme, for example CUDA, the activity analysis called `eltype` in the world that Enzyme was loaded in. `CuPtr{Nothing}` was then not constant, and `remake_zero!` replaced the device pointer of a `CuArray` [#3806], [#4265].
- Julia 1.14: "Symbols not found: [ llvm.enzyme.lifetime_start ]" when a function calls a non-inlined function that returns a struct with GC roots through an sret [#4267].
- The reverse rule for `ldiv!` with a triangular matrix cached `Y` before the primal call and checked the wrong argument for overwrites, and ignored runtime activity [#4270].
- The forward rule for `ldiv!` with a `Cholesky` factorization ignored runtime activity and used the `uplo` of the shadow instead of the primal [#4268]. It also threw a `MethodError` for the default return activity (`DuplicatedNoNeed`) [#4264].
- A spurious `EnzymeRuntimeActivityError` for `Core.apply_type` through dynamic dispatch, for example from splatting. `Core.TypeofVararg` and `TypeVar` are now inactive [#4247].
- A segmentation fault in the GC for a `Core.SimpleVector` whose allocation is differentiated: Enzyme wrote `nothing` into its length field. On Julia 1.13.4 and later its length was also left uninitialized [#4246].
- `make_zero` of a `Core.SimpleVector` returned a one-element `svec`, which gave an `AssertionError` for splatted `SimpleVector`s, for example in `hasmethod` [#4244], [#4245].


## v0.13.223 - 2026-12-14

### Changed

- The minimum version of Enzyme_jll is 0.0.315.

### Fixed

- A custom rule got a tape of a type with a small type tag, such as `Int` or `Bool`, as an object that `isa` did not recognize, if its `augmented_primal` returns a union of `AugmentedReturn` types. On Julia 1.10 the reverse rule failed with "fatal error in type inference (type bound)"; on later versions a rule that tests `tape isa Int` could return a wrong gradient [#4233].
- Julia 1.12 and later: `autodiff` returned the wrong primal for a function that returns a `Union` of singletons with a `Type{Union{}}` or `typeof(Union{})` member, for example `nothing` where the function returns `Union{}`. Julia returns such a union as a box but holds it inline in a struct [#4234].
- Julia 1.12 and later: a function that returns a `Union` with a `Type{Union{}}` member could give an `UndefRefError` or a crash, because the members after it had the wrong selector index. On Julia 1.14 this also holds for `typeof(Union{})` [#4086].
- Julia 1.13 and later: a `Base.ScopedValues.LazyScopedValue` of a constant type was not treated as constant, as a `ScopedValue` is [#4226].
- Wrong type information for the result of a Julia call that is not returned through an sret, which could give errors when reading or writing an inactive field of a struct that also holds active data [#4225].
- Forward-mode `jacobian` and `gradient` threw a `MethodError` when the function returns a GPU array, for example a `CuArray` or `JLArray` [#4221].
- Chunked forward-mode `gradient` on GPU arrays fell back to scalar indexing, because `Enzyme.onehot(x, start, endl)` was not defined for `AbstractGPUArray` [#4048], [#4220].
- Julia 1.14.0-beta2: wrong reverse-mode gradients and crashes for calls that return a small `Union`, for example `foldr`, `mapfoldl` and `sum` over a `Set`. Since JuliaLang/julia#64927, a null pointer in a split union return tells the caller that the value is not boxed [#4086].
- Julia 1.14: functions and custom rules that return a small `Union` with a member that holds GC pointers, for example `Union{Nothing, Tuple{Float64, Vector{Float64}}}`. Since JuliaLang/julia#55045 Julia returns such a member unboxed, with its pointers in a return-roots argument [#4086].
- A reverse-mode custom rule for a function that returns an isbits `Union`, for example `Union{Nothing, Float64}`, failed to compile if the augmented rule had to return the primal or the shadow [#4086].
- A forward-mode custom rule for a function that returns an isbits `Union` gave an `EnzymeNoShadowError` when `autodiff` was called on that function itself [#4232].
- Julia 1.14: differentiation of `hcat`, `vcat` and `hvcat` of more than 32 numbers when SparseArrays is loaded. An `invoke` with a `Method` target in the runtime iterate path now uses the signature type of the `Method` [#4123].
- Julia 1.14: a segmentation fault or wrong results in loops over array elements, for example `zip` of views. The offset of a `MemoryRef` got the `nuw` flag when it was negative [#4180].
- Julia 1.11 and later: no type for some loads of the elements of a `Memory` at a dynamic index. The type of the memory now gives the element type of its data pointer (`julia.gc_loaded`), and a dynamic index with trailing constant indices selects the right field of the element [#4177].
- A load and a store that replace a `memcpy` into a stack slot could get a larger alignment than the `memcpy` operands give. They now use the alignment of the source and of the destination of the `memcpy` [#4230].
- A `MixedActivityError` in forward mode for a store of a field of a constant tuple, for example a batched insertion of a constant. Enzyme now deduces the value and the type of `jl_get_nth_field_checked` of a constant immutable object [#4227].


## v0.13.222 - 2026-12-13

### Changed

- Julia 1.14: Enzyme throws a `TypeArgumentRuleError` when the custom rule for a call has a `::Const{Type{T}}` argument for a type argument `T`. The annotation of a type argument is `Const{Core.TypeEgal{T}}`, and such a rule did not apply, without a message. In the rule, write `::Const{EnzymeCore.TypeEgal{T}}` for a fixed type `T`, and `::Const{<:Type{T}}` if `T` is a type variable [#4126].
- The minimum version of EnzymeCore is 0.8.29 [#4126].
- The minimum version of Enzyme_jll is 0.0.314 [#3765], [#4144].
- The minimum version of GPUCompiler on the 2.x line is 2.23. GPUCompiler 1.x from 1.23.1 is still supported [#4105].
- The minimum version of LLVM.jl is 10.5.2 [#4077], [#4078].

### Removed

- The internal wrappers `API.SetForMemSet!` and `API.EnzymeRemoveTrivialAtomicIncrements`, whose symbols libEnzyme does not export [#4127].

### Fixed

- Julia 1.14.0-beta2: "Unreachable reached" in almost every differentiated function. `Base.@assume_effects` added its tags to the `generated_only` meta of `active_reg_nothrow`, `primal_return_type` and `rule_backedge_holder`, and Julia then compiled their empty fallback bodies. Julia 1.14 after beta2 has the fix [JuliaLang/julia#65531](https://github.com/JuliaLang/julia/pull/65531) [#4231].
- An LLVM dominance error in reverse mode for `Threads.@threads` when the trailing `Bool` argument of `Base.Threads.threading_run` is computed inside a loop [#4202].
- An `IllegalTypeAnalysisException` under strict aliasing on the error path of `@sync` (`Base.sync_end(::Channel{Any})`). `Base.CompositeException` and its `push!` and `pushfirst!` methods are now inactive [#4198].
- Batched forward and reverse differentiation (`width > 1`, including `Enzyme.gradient(Forward, ...)` and `Enzyme.jacobian`) through `Task` creation / `Threads.@spawn` (`jl_new_task`, `Core._task`, `jl_set_task_threadpoolid`, `Base.enq_work`, `Base.wait`) [#4190].
- Julia 1.14: reverse mode through `Core._task` used the wrong argument of the call as the task closure when deciding what to cache [#4200].
- The errors `schedule: Task not runnable` and a missing `jl_enq_work` in reverse mode, when the task or the call that starts it is constant [#4201].
- A `TypeError` in `ccall` when differentiating a callable object annotated with `BatchMixedDuplicated` [#4197].
- An error `LLVM.DoubleType has no property addrspace` for a reverse-mode custom rule on the constructor of a struct that Julia returns through memory. Examples are a struct with five `Float64` fields, and each struct with a `Float64` field on a 32-bit platform. Enzyme used an argument of the call as the address of the return value [#4183].
- Julia 1.14: a failure to differentiate code that starts a task (`@spawn`, `@async`, `Threads.@threads`). The inliner of Julia adds a `CodeInstance` to the `Core._task` call, which the runtime cannot invoke for a function that Enzyme made [#4118].
- Julia 1.14: an `EnzymeRuntimeActivityError` for `+` and `-` of an active `Array` and a constant `Array`. Julia 1.14 uses `map` for these operations. Enzyme now uses the broadcast implementation, as on Julia 1.13 [#4179].
- Julia 1.14: the error "Attempt to use a freed reference" or a crash if the garbage collector ran between the forward pass and the reverse pass of a custom rule. The tape that the rule returned through a stack slot was not a GC root [#4178].
- Zero derivatives and wrong primals for `inv`, `1/z` and `sqrt` of a `Complex{Float32}`, in forward and reverse mode [#4150].
- A crash during garbage collection on Julia 1.12 and later. The return roots of a thunk call were not initialized [#4069].
- Very long compile times for functions with many basic blocks, for example large KernelAbstractions kernels. SimplifyCFG now runs before each run of the always-inliner [#4050].
- Julia 1.14: custom rules were not used, because inference inlined the function into its caller. The rewrites of broadcast, FunctionWrappers, `unsafe_copyto!`, `within_autodiff` and `invoke` did not run either [#3344].
- Julia 1.14: a `CallingConventionMismatchError` for custom rules [#4080].
- Julia 1.14: the errors `duplicate definition of symbol` and `Symbols not found` from the JIT. Each thunk now has its own JITDylib [#4078].
- Julia 1.14: differentiation of `Memory` allocations (`julia.gc_alloc_memory`) [#4081].
- Julia 1.14: support for the field-aware write barriers [#3765].
- Julia 1.14: a segmentation fault in `Enzyme.Compiler.enzyme_code_llvm` [#4097].
- Julia 1.14: the lookup of the CHOLMOD struct types of SparseArrays [#4075].
- Julia 1.14: differentiation of code that makes a `Task` with the builtin `Core._task` (`jl_f__task`) [#4121].
- Julia 1.14: the rules for the `BigFloat` constructor did not apply, because the annotation of a type argument is `Const{Core.TypeEgal{T}}`. The rules now have `::Const{EnzymeCore.TypeEgal{BigFloat}}` arguments [#4126].
- Julia 1.14: `===` on a type gave `false` in a custom rule, when one type came from the differentiated code and the rule named the other [#4125].
- LLVM 21 and later: the error `Unknown attribute kind: nocapture` [#4076].
- LLVM 21 and later: an assertion failure when Enzyme imports a cached autodiff thunk [#4079].
- Julia 1.12 and later: `UndefVarError: vaEltypes not defined` when Enzyme is loaded without a package image, for example under `--compiled-modules=no` [#4151].
- LLVM 22: the new form of the lifetime intrinsics [#4077].
- `@sync` blocks (for example with `Threads.@spawn` or `@async`) took very long to compile or hung in type analysis. `Base.sync_end(::Channel{Any})` now has custom rules [#4218].
- Julia 1.12 and later: `EnzymeRules.inactive_kwarg` did not stop derivatives from flowing through keyword arguments that hold GC-tracked values next to plain bits, for example `(; vec::Vector{Float64}, flag::Bool)` [#4219].
- Wrong derivatives in forward mode for a constant stored more than 512 bytes into a stack slot, for example a large tuple built by `map`. Integer loads and stores now carry the type of the bytes they access [#4142], [#4144].
- Reverse mode dropped the derivative of the data of an inline `Union` field, for example `Union{Nothing, Float64}`, that is copied with `memcpy` [#4164].
- An `AssertionError: byref == GPUCompiler.BITS_REF || byref == GPUCompiler.MUT_REF` at compile time for a `memcpy` of at most 8 bytes through a `Ptr{T}` with a non-concrete `T`, such as `Ptr{Any}` [#4156].
- Julia 1.11 and later: a `memcpy` of the memory of an `Array` described all of it as a pointer, including the size [#4157].
- An `EnzymeRuntimeActivityError` when a `@noinline` function returns an integer array (for example from `findall` or `sortperm`) next to an active argument [#4113].
- Better type information for boxed `Float64` values and for structs passed by reference, which avoids some type analysis errors [#4210], [#4212].


<!-- Links generated by Changelog.jl -->

[#3344]: https://github.com/EnzymeAD/Enzyme.jl/issues/3344
[#3517]: https://github.com/EnzymeAD/Enzyme.jl/pull/3517
[#3765]: https://github.com/EnzymeAD/Enzyme.jl/issues/3765
[#3806]: https://github.com/EnzymeAD/Enzyme.jl/issues/3806
[#4048]: https://github.com/EnzymeAD/Enzyme.jl/issues/4048
[#4050]: https://github.com/EnzymeAD/Enzyme.jl/issues/4050
[#4069]: https://github.com/EnzymeAD/Enzyme.jl/issues/4069
[#4075]: https://github.com/EnzymeAD/Enzyme.jl/issues/4075
[#4076]: https://github.com/EnzymeAD/Enzyme.jl/issues/4076
[#4077]: https://github.com/EnzymeAD/Enzyme.jl/issues/4077
[#4078]: https://github.com/EnzymeAD/Enzyme.jl/issues/4078
[#4079]: https://github.com/EnzymeAD/Enzyme.jl/issues/4079
[#4080]: https://github.com/EnzymeAD/Enzyme.jl/issues/4080
[#4081]: https://github.com/EnzymeAD/Enzyme.jl/issues/4081
[#4086]: https://github.com/EnzymeAD/Enzyme.jl/issues/4086
[#4097]: https://github.com/EnzymeAD/Enzyme.jl/issues/4097
[#4105]: https://github.com/EnzymeAD/Enzyme.jl/issues/4105
[#4113]: https://github.com/EnzymeAD/Enzyme.jl/issues/4113
[#4118]: https://github.com/EnzymeAD/Enzyme.jl/issues/4118
[#4121]: https://github.com/EnzymeAD/Enzyme.jl/issues/4121
[#4123]: https://github.com/EnzymeAD/Enzyme.jl/issues/4123
[#4125]: https://github.com/EnzymeAD/Enzyme.jl/issues/4125
[#4126]: https://github.com/EnzymeAD/Enzyme.jl/issues/4126
[#4127]: https://github.com/EnzymeAD/Enzyme.jl/issues/4127
[#4142]: https://github.com/EnzymeAD/Enzyme.jl/issues/4142
[#4144]: https://github.com/EnzymeAD/Enzyme.jl/issues/4144
[#4150]: https://github.com/EnzymeAD/Enzyme.jl/issues/4150
[#4151]: https://github.com/EnzymeAD/Enzyme.jl/issues/4151
[#4154]: https://github.com/EnzymeAD/Enzyme.jl/issues/4154
[#4156]: https://github.com/EnzymeAD/Enzyme.jl/issues/4156
[#4157]: https://github.com/EnzymeAD/Enzyme.jl/issues/4157
[#4164]: https://github.com/EnzymeAD/Enzyme.jl/issues/4164
[#4177]: https://github.com/EnzymeAD/Enzyme.jl/issues/4177
[#4178]: https://github.com/EnzymeAD/Enzyme.jl/issues/4178
[#4179]: https://github.com/EnzymeAD/Enzyme.jl/issues/4179
[#4180]: https://github.com/EnzymeAD/Enzyme.jl/issues/4180
[#4183]: https://github.com/EnzymeAD/Enzyme.jl/issues/4183
[#4190]: https://github.com/EnzymeAD/Enzyme.jl/issues/4190
[#4197]: https://github.com/EnzymeAD/Enzyme.jl/issues/4197
[#4198]: https://github.com/EnzymeAD/Enzyme.jl/issues/4198
[#4200]: https://github.com/EnzymeAD/Enzyme.jl/issues/4200
[#4201]: https://github.com/EnzymeAD/Enzyme.jl/issues/4201
[#4202]: https://github.com/EnzymeAD/Enzyme.jl/issues/4202
[#4210]: https://github.com/EnzymeAD/Enzyme.jl/issues/4210
[#4212]: https://github.com/EnzymeAD/Enzyme.jl/issues/4212
[#4218]: https://github.com/EnzymeAD/Enzyme.jl/issues/4218
[#4219]: https://github.com/EnzymeAD/Enzyme.jl/issues/4219
[#4220]: https://github.com/EnzymeAD/Enzyme.jl/issues/4220
[#4221]: https://github.com/EnzymeAD/Enzyme.jl/issues/4221
[#4225]: https://github.com/EnzymeAD/Enzyme.jl/issues/4225
[#4226]: https://github.com/EnzymeAD/Enzyme.jl/issues/4226
[#4227]: https://github.com/EnzymeAD/Enzyme.jl/issues/4227
[#4230]: https://github.com/EnzymeAD/Enzyme.jl/issues/4230
[#4231]: https://github.com/EnzymeAD/Enzyme.jl/issues/4231
[#4232]: https://github.com/EnzymeAD/Enzyme.jl/issues/4232
[#4233]: https://github.com/EnzymeAD/Enzyme.jl/issues/4233
[#4234]: https://github.com/EnzymeAD/Enzyme.jl/issues/4234
[#4244]: https://github.com/EnzymeAD/Enzyme.jl/issues/4244
[#4245]: https://github.com/EnzymeAD/Enzyme.jl/issues/4245
[#4246]: https://github.com/EnzymeAD/Enzyme.jl/issues/4246
[#4247]: https://github.com/EnzymeAD/Enzyme.jl/issues/4247
[#4257]: https://github.com/EnzymeAD/Enzyme.jl/issues/4257
[#4262]: https://github.com/EnzymeAD/Enzyme.jl/issues/4262
[#4264]: https://github.com/EnzymeAD/Enzyme.jl/issues/4264
[#4265]: https://github.com/EnzymeAD/Enzyme.jl/issues/4265
[#4266]: https://github.com/EnzymeAD/Enzyme.jl/issues/4266
[#4267]: https://github.com/EnzymeAD/Enzyme.jl/issues/4267
[#4268]: https://github.com/EnzymeAD/Enzyme.jl/issues/4268
[#4270]: https://github.com/EnzymeAD/Enzyme.jl/issues/4270
[#4280]: https://github.com/EnzymeAD/Enzyme.jl/issues/4280
[#4283]: https://github.com/EnzymeAD/Enzyme.jl/issues/4283
[#4285]: https://github.com/EnzymeAD/Enzyme.jl/issues/4285
[#4292]: https://github.com/EnzymeAD/Enzyme.jl/issues/4292
