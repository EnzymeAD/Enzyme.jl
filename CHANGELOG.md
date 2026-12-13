# Enzyme release notes

All notable changes to Enzyme.jl are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

EnzymeCore.jl and EnzymeTestUtils.jl have their own release notes: [EnzymeCore](https://github.com/EnzymeAD/Enzyme.jl/blob/main/lib/EnzymeCore/CHANGELOG.md) and [EnzymeTestUtils](https://github.com/EnzymeAD/Enzyme.jl/blob/main/lib/EnzymeTestUtils/CHANGELOG.md).

For releases up to and including v0.13.221, see the [GitHub releases](https://github.com/EnzymeAD/Enzyme.jl/releases).

## Unreleased

### Added

- Support `max_tape_fields`, `set_max_tape_fields`, and `clear_max_tape_fields` on `ReverseMode` and `ReverseModeSplit`, threading the per-AD `maxTapeFields` setting through `autodiff`, `autodiff_deferred`, `autodiff_thunk`, `autodiff_deferred_thunk`, `tape_type`, `gradient`, `gradient!`, dynamic-dispatch rules, and task rules.

### Changed

- Julia 1.14: Enzyme throws a `TypeArgumentRuleError` when the custom rule for a call has a `::Const{Type{T}}` argument for a type argument `T`. The annotation of a type argument is `Const{Core.TypeEgal{T}}`, and such a rule did not apply, without a message. In the rule, write `::Const{EnzymeCore.TypeEgal{T}}` for a fixed type `T`, and `::Const{<:Type{T}}` if `T` is a type variable [#4126].
- The minimum version of EnzymeCore is 0.8.29 [#4126].
- The minimum version of Enzyme_jll is 0.0.311 [#3765].
- The minimum version of GPUCompiler on the 2.x line is 2.23. GPUCompiler 1.x from 1.23.1 is still supported [#4105].
- The minimum version of LLVM.jl is 10.5.2 [#4077], [#4078].

### Fixed

- Fix `EnzymeTapeToLoad` handling in split reverse mode for heap-allocated tapes (`Base.eltype(::Type{EnzymeTapeToLoad{T}})`, runtime type tagging in `julia_allocator`, and passing heap-allocated tapes by pointer in `enzyme!`).
- Look up the trailing `Bool` argument of `Base.Threads.threading_run` in `threadsfor_rev`, avoiding an LLVM dominance error when the flag is computed dynamically inside a loop.
- Mark `Base.CompositeException`, `Base.push!(::Base.CompositeException, ...)`, and `Base.pushfirst!(::Base.CompositeException, ...)` as `EnzymeRules.inactive` so `Base.sync_end(::Channel{Any})` / `@sync` does not hit strict-aliasing `IllegalTypeAnalysisException` on its error path.
- Batched forward and reverse differentiation (`width > 1`, including `Enzyme.gradient(Forward, ...)` and `Enzyme.jacobian`) through `Task` creation / `Threads.@spawn` (`jl_new_task`, `Core._task`, `jl_set_task_threadpoolid`, `Base.enq_work`, `Base.wait`) [#4190].
- Julia 1.14: index `uncacheable` at `offset + 1` (the task closure operand) instead of `1` in `common_newtask_augfwd` for `Core._task`.
- Skip reverse-mode `enq_work` and `wait` shadow operations when the call or `Task` argument is constant, avoiding `schedule: Task not runnable` and missing `jl_enq_work` errors for `Const` tasks.
- A `TypeError` in `ccall` when differentiating a callable object annotated with `BatchMixedDuplicated` (`enzyme_call` checked `F_ABI <: BatchMixedDuplicated` instead of `FA <: BatchMixedDuplicated`).
- An error `LLVM.DoubleType has no property addrspace` for a reverse-mode custom rule on the constructor of a struct that Julia returns through memory. Examples are a struct with five `Float64` fields, and each struct with a `Float64` field on a 32-bit platform. Enzyme used an argument of the call as the address of the return value.
- Julia 1.14: a failure to differentiate code that starts a task (`@spawn`, `@async`, `Threads.@threads`). The inliner of Julia adds a `CodeInstance` to the `Core._task` call, which the runtime cannot invoke for a function that Enzyme made [#4118].
- Julia 1.14: an `EnzymeRuntimeActivityError` for `+` and `-` of an active `Array` and a constant `Array`. Julia 1.14 uses `map` for these operations. Enzyme now uses the broadcast implementation, as on Julia 1.13.
- Julia 1.14: the error "Attempt to use a freed reference" or a crash if the garbage collector ran between the forward pass and the reverse pass of a custom rule. The tape that the rule returned through a stack slot was not a GC root.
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


<!-- Links generated by Changelog.jl -->

[#3344]: https://github.com/EnzymeAD/Enzyme.jl/issues/3344
[#3765]: https://github.com/EnzymeAD/Enzyme.jl/issues/3765
[#4050]: https://github.com/EnzymeAD/Enzyme.jl/issues/4050
[#4069]: https://github.com/EnzymeAD/Enzyme.jl/issues/4069
[#4075]: https://github.com/EnzymeAD/Enzyme.jl/issues/4075
[#4076]: https://github.com/EnzymeAD/Enzyme.jl/issues/4076
[#4077]: https://github.com/EnzymeAD/Enzyme.jl/issues/4077
[#4078]: https://github.com/EnzymeAD/Enzyme.jl/issues/4078
[#4079]: https://github.com/EnzymeAD/Enzyme.jl/issues/4079
[#4080]: https://github.com/EnzymeAD/Enzyme.jl/issues/4080
[#4081]: https://github.com/EnzymeAD/Enzyme.jl/issues/4081
[#4097]: https://github.com/EnzymeAD/Enzyme.jl/issues/4097
[#4105]: https://github.com/EnzymeAD/Enzyme.jl/issues/4105
[#4118]: https://github.com/EnzymeAD/Enzyme.jl/issues/4118
[#4121]: https://github.com/EnzymeAD/Enzyme.jl/issues/4121
[#4125]: https://github.com/EnzymeAD/Enzyme.jl/issues/4125
[#4126]: https://github.com/EnzymeAD/Enzyme.jl/issues/4126
[#4150]: https://github.com/EnzymeAD/Enzyme.jl/issues/4150
[#4151]: https://github.com/EnzymeAD/Enzyme.jl/issues/4151
[#4190]: https://github.com/EnzymeAD/Enzyme.jl/issues/4190
