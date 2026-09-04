module JIT

using LLVM, LLVM.IR, LLVM.ORC
using Libdl
import LLVM: TargetMachine

import GPUCompiler
import ..Compiler
import ..Compiler: API, cpu_name, cpu_features

export get_trampoline

struct CompilerInstance
    jit::LLVM.JuliaOJIT
    # The JITDylib that defines the globals of Enzyme. `lookup(name)` also uses it.
    # Before Julia 1.14, this is the one JITDylib that Julia's JIT gives to its users. Enzyme
    # adds each module to it. Since Julia 1.14, this is a JITDylib that only has the globals
    # of Enzyme, and each module has its own JITDylib that resolves names in it (see `dylib`).
    jd::LLVM.JITDylib
    lctm::Union{LLVM.LazyCallThroughManager, Nothing}
    ism::Union{LLVM.IndirectStubsManager, Nothing}
end

function LLVM.dispose(ci::CompilerInstance)
    if ci.ism !== nothing
        dispose(ci.ism)
    end
    if ci.lctm !== nothing
        dispose(ci.lctm)
    end
    dispose(ci.jit)
    return nothing
end

const jit = Ref{CompilerInstance}()
const tm = Ref{TargetMachine}() # for opt pipeline

# The JIT is set up the first time the compiler is used, see
# `Compiler.ensure_compiler_init!`; every accessor of it goes through that.
function get_tm()
    Compiler.ensure_compiler_init!()
    return tm[]
end
function get_jit()
    Compiler.ensure_compiler_init!()
    return jit[].jit
end
function get_instance()
    Compiler.ensure_compiler_init!()
    return jit[]
end

const hnd_string_map = Dict{String, Ref{Ptr{Cvoid}}}()
const hnd_int_map = Dict{Int, Ref{Ptr{Cvoid}}}()

function fix_ptr_lookup(name)
    if startswith(name, "ejlstr\$") || startswith(name, "ejlptr\$")
        _, fname, arg1 = split(name, "\$")
        if startswith(name, "ejlstr\$")
            hnd_cache = get!(hnd_string_map, arg1) do
                Ref{Ptr{Cvoid}}(C_NULL)
            end
        else
            arg1 = parse(Int, arg1)
            hnd_cache = get!(hnd_int_map, arg1) do
                Ref{Ptr{Cvoid}}(C_NULL)
            end
            arg1 = reinterpret(Ptr{Cchar}, arg1)
        end
        return @ccall jl_load_and_lookup(arg1::Cstring, fname::Cstring, hnd_cache::Ptr{Cvoid})::Ptr{Cvoid}
    end
    return nothing
end

# Define `name` in the JIT as the address of the symbol with that name in the process.
function define_absolute_symbol(jd, lljit, name::String)
    ptr = LLVM.find_symbol(name)
    if ptr !== C_NULL
        define!(jd, absolute_symbols(mangle(lljit, name) => ptr))
        return true
    end
    return false
end

# Define `name` in `jd` as the address that the name has in Julia's own JITDylib. This is for
# a name that Julia defines there only, which the JITDylibs of Enzyme thus do not resolve.
function define_julia_jit_symbol(jd, lljit, name::String)
    julia_jd = something(LLVM.lookup_dylib(lljit.execution_session, "JuliaOJIT"))
    addr = try
        LLVM.lookup(lljit, julia_jd, name, true)
    catch err
        err isa LLVM.LLVMException || rethrow()
        return false
    end
    define!(jd, absolute_symbols(mangle(lljit, name) => pointer(addr)))
    return true
end

function setup_globals()
    opt_level = Base.JLOptions().opt_level
    if opt_level < 2
        optlevel = LLVM.CodeGenOptLevel.None
    elseif opt_level == 2
        optlevel = LLVM.CodeGenOptLevel.Default
    else
        optlevel = LLVM.CodeGenOptLevel.Aggressive
    end

    lljit = JuliaOJIT()

    tempTM = LLVM.JITTargetMachine(;
        triple = lljit.triple, cpu = cpu_name(), features = cpu_features(), opt_level = optlevel
    )
    LLVM.asm_verbosity!(tempTM, true)
    tm[] = tempTM

    es = lljit.execution_session

    # `jd_globals` is the JITDylib that defines the globals of Enzyme for each module.
    @static if VERSION >= v"1.14.0-DEV.2171"
        # Each JITDylib that Julia's JIT creates resolves the names of Julia and the symbols
        # of the process (JuliaLang/julia#60988), but not the names in a JITDylib of a
        # different user. `dylib` adds this JITDylib to the link order of each JITDylib that
        # Enzyme creates.
        jd_globals = JITDylib(lljit, "enzyme.globals")
        # Julia compiles the thunks of the `InlineABI` in its own JITDylib, and these thunks
        # refer to the globals of Enzyme. Julia's JITDylib resolves a name in the JITDylibs
        # of its link order in sequence, so it uses `jd_globals` only for a name that Julia
        # does not define.
        LLVM.add_to_link_order!(something(LLVM.lookup_dylib(es, "JuliaOJIT")), jd_globals)
    else
        # Julia's JIT has one JITDylib for all its users.
        jd_globals = lljit.external_dylib
        LLVM.add!(jd_globals, DynamicLibrarySearchGenerator(lljit))
    end

    try
        lctm = LLVM.LocalLazyCallThroughManager(lljit.triple, es)
        ism = LLVM.LocalIndirectStubsManager(lljit.triple)
        jit[] = CompilerInstance(lljit, jd_globals, lctm, ism)
    catch err
        @warn "OrcV2 initialization failed with" err
        jit[] = CompilerInstance(lljit, jd_globals, nothing, nothing)
    end

    return jd_globals, lljit
end

# Whether each module gets a JITDylib of its own (see `dylib`).
const HAS_MODULE_DYLIBS = VERSION >= v"1.14.0-DEV.2171"

# Return the JITDylib to add one module to.
#
# Since Julia 1.14 (JuliaLang/julia#60988), each call creates a new JITDylib. The new JITDylib
# resolves the names that Julia and the process define, and the globals of Enzyme, because
# the JITDylib of `setup_globals` is in its link order. No other JITDylib
# resolves the names that the module defines. Thus two modules can define the same name. Each
# module must define all other names that it refers to. Julia's codegen gives names that are
# unique only in one module (JuliaLang/julia#60031).
#
# Before Julia 1.14, Julia's JIT has one JITDylib for all its users. There, Julia's codegen
# gives names that are unique in the session.
function dylib()
    compiler = get_instance()
    @static if HAS_MODULE_DYLIBS
        jd = JITDylib(compiler.jit, "enzyme")
        LLVM.add_to_link_order!(jd, compiler.jd)
        return jd
    else
        return compiler.jd
    end
end

function init!()
    jd_globals, lljit = setup_globals()

    if Sys.iswindows() && Int === Int64
        # TODO can we check isGNU?
        define_absolute_symbol(jd_globals, lljit, "___chkstk_ms")
    end

    @static if VERSION >= v"1.14.0-DEV.2171"
        # `LowerPTLS` calls `jl_get_pgcstack_resolved` to get the pgcstack on a platform
        # where it cannot read the thread pointer inline (Windows, x86_64 macOS). The
        # process does not export this name: Julia defines it as the getter that it picked
        # at startup, and only in its own JITDylib.
        define_julia_jit_symbol(jd_globals, lljit, "jl_get_pgcstack_resolved")
    end

    # The well-known Julia values, defined in one go.
    hnd = unsafe_load(cglobal(:jl_libjulia_handle, Ptr{Cvoid}))
    pairs = Pair{LLVMSymbol, Ptr{Cvoid}}[]
    for k in keys(Compiler.JuliaGlobalNameMap)
        ptr = unsafe_load(Base.reinterpret(Ptr{Ptr{Cvoid}}, Libdl.dlsym(hnd, k)))
        push!(pairs, mangle(lljit, "ejl_" * k) => ptr)
    end
    for (k, v) in Compiler.JuliaEnzymeNameMap
        ptr = Compiler.unsafe_to_ptr(Compiler.unbind(v))
        push!(pairs, mangle(lljit, "ejl_" * k) => ptr)
    end
    define!(jd_globals, absolute_symbols(pairs))

    # A process that generates output runs its `atexit` hooks before it compiles that output
    # (`jl_atexit_hook`), and the generated functions of Enzyme compile then: the target
    # machine must outlive the hooks there.
    if !Compiler.generating_output()
        atexit() do
            dispose(tm[])
        end
    end
    return nothing
end

function move_to_threadsafe(ir)
    LLVM.verify(ir) # try to catch broken modules

    # So 1. serialize the module, and 2. deserialize and wrap by a ThreadSafeModule
    return @dispose buf = convert(MemoryBuffer, ir) ctx = ThreadSafeContext() begin
        mod = parse(LLVM.Module, buf)
        ThreadSafeModule(mod)
    end
end

function add_trampoline!(jd, (lljit, lctm, ism), entry, target)
    flags = SymbolFlags(callable = true, exported = true)
    mu = lazy_reexports(lctm, ism, jd, [mangle(lljit, entry) => (mangle(lljit, target), flags)])
    define!(jd, mu)

    return LLVM.lookup(lljit, jd, entry)
end

function prepare!(mod)
    Compiler.modern_write_barriers!(mod)
    # If Julia compiles this module (the `llvmcall` ABIs), the LateLowerGCFrame pass of
    # Julia runs on it and the Enzyme pipeline does not. Mark the return roots and
    # preserve safepoint memory effects here also.
    Compiler.preserve_safepoint_effects!(mod)
    Compiler.decay_tracked_geps!(mod)
    if Compiler.RETURN_ROOTS_ATTRIBUTE
        for f in mod.functions
            Compiler.mark_return_roots!(f)
        end
    end
    # On Windows, LLVM's GlobalOpt demotes internal functions to `private` linkage,
    # which emits no object symbol. Julia's per-symbol Win64 JIT unwind registrar
    # (create_PRUNTIME_FUNCTION) then skips those functions, so their frames get no
    # RUNTIME_FUNCTION and a fault (e.g. a GC safepoint) landing on one defeats
    # Windows exception dispatch. Promote them back to `internal` here -- the last
    # step before JIT emission, after all optimization -- so they keep a local
    # symbol and get registered. See EnzymeAD/Enzyme.jl#3374.
    if Sys.iswindows()
        for f in mod.functions
            if !LLVM.isdeclaration(f) && f.linkage == LLVM.Linkage.Private
                f.linkage = LLVM.Linkage.Internal
            end
        end
    end
    for f in collect(mod.functions)
        ptr = fix_ptr_lookup(f.name)
        if ptr === nothing
            continue
        end
        ptr = reinterpret(UInt, ptr)
        ptr = LLVM.ConstantInt(ptr)
        ptr = LLVM.const_inttoptr(ptr, LLVM.PointerType(f.function_type))
        replace_uses!(f, ptr)
        Compiler.eraseInst(mod, f)
    end
    return
end

function get_trampoline(job)
    compiler = get_instance()
    lljit = compiler.jit
    lctm = compiler.lctm
    ism = compiler.ism

    if lctm === nothing || ism === nothing
        error("Delayed compilation not available.")
    end

    mode = job.config.params.mode
    use_primal = mode == API.DEM_ReverseModePrimal

    jd = dylib()

    sym = String(gensym(:func))
    _sym = String(gensym(:func))
    addr = add_trampoline!(jd, (lljit, lctm, ism), _sym, sym)

    # 3. add MU that will call back into the compiler
    function materialize(mr)
        # Rename adjointf to match target_sym
        # Really we should do:
        # Create a re-export for a unique name, and a custom materialization unit that makes the deferred decision. E.g. add "foo" -> "my_deferred_decision_sym.1". Then define a CustomMU whose materialization method looks like:
        # 1. Make the runtime decision about what symbol should implement "foo". Let's call this "foo.rt.impl".
        # 2 Add a module defining "foo.rt.impl" to the JITDylib.
        # 2. Call MR.replace(symbolAliases({"my_deferred_decision_sym.1" -> "foo.rt.impl"})).
        GPUCompiler.JuliaContext() do ctx
            mod, edges, adjoint_name, primal_name = Compiler._thunk(job)
            func_name = use_primal ? primal_name : adjoint_name
            other_name = !use_primal ? primal_name : adjoint_name

            func = mod.functions[func_name]
            func.name = sym

            if other_name !== nothing
                # Otherwise MR will complain -- we could claim responsibility,
                # but it would be nicer if _thunk just codegen'd the half
                # we need.
                other_func = mod.functions[other_name]
                Compiler.eraseInst(mod, other_func)
            end

            prepare!(mod)
            tsm = move_to_threadsafe(mod)
            dispose(mod)

            emit!(lljit.ir_compile_layer, mr, tsm)
        end
        return nothing
    end

    function discard(jd, sym) end

    flags = SymbolFlags(callable = true, exported = true)
    symbols = [mangle(lljit, sym) => flags]

    mu = CustomMaterializationUnit(sym, symbols, materialize, discard)
    define!(jd, mu)
    return addr
end

function add!(mod)
    prepare!(mod)
    lljit = get_jit()
    jd = dylib()
    tsm = move_to_threadsafe(mod)
    LLVM.add!(lljit, jd, tsm)
    return jd
end

function lookup(name)
    compiler = get_instance()
    return LLVM.lookup(compiler.jit, compiler.jd, name)
end

# The address of `name` if the JIT already defines it, else `C_NULL`. `LLVM.lookup` raises
# on an undefined symbol, so probe through the C API and clear the error.
function lookup_or_null(name)::Ptr{Cvoid}
    lljit = get_jit()
    addr = Ref{LLVM.API.LLVMOrcJITTargetAddress}()
    err = LLVM.API.JLJITLookup(lljit, addr, name, true)
    if err != C_NULL
        LLVM.API.LLVMConsumeError(err)
        return C_NULL
    end
    return reinterpret(Ptr{Cvoid}, addr[] % UInt)
end

function lookup(jd::JITDylib, name)
    return LLVM.lookup(get_jit(), jd, name)
end

end # module
