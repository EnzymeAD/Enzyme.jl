struct BuiltinWrapper{F}
    f::F
end

@generated function (w::BuiltinWrapper{F})(args::Vararg{Any, N}) where {F, N}
    cargs = Expr[]
    for i in 1:N
        push!(cargs, :(args[$i]))
    end
    cexp = Expr(:call, F.instance, cargs...)
    if F === typeof(Core.apply_type)
        cexp = :($cexp::Union{Type, Core.TypeofVararg, TypeVar})
    end
    return quote
        Base.@_inline_meta
        $cexp
    end
end

@generated function create_activity_wrapper(::Val{Width}, ::Val{atup}, ::Val{aref}, primarg::PT, shadowarg) where {Width, atup, aref, PT}
    if atup && aref != AnyState
        @assert PT !== DataType
        if aref == ActiveState
            return quote
                Base.@_inline_meta
                Active(primarg)
            end
        elseif aref == MixedState
            if Width == 1
                return quote
                    Base.@_inline_meta
                    MixedDuplicated(primarg, shadowarg)
                end
            else
                return quote
                    Base.@_inline_meta
                    BatchMixedDuplicated(primarg, shadowarg)
                end
            end
        else
            if Width == 1
                return quote
                    Base.@_inline_meta
                    Duplicated(primarg, shadowarg)
                end
            else
                return quote
                    Base.@_inline_meta
                    BatchDuplicated(primarg, shadowarg)
                end
            end
        end
    else
        return quote
            Base.@_inline_meta
            Const(primarg)
        end
    end
end

function setup_macro_wraps(
        forwardMode::Bool,
        N::Int,
        Width::Int,
        base = nothing,
        iterate = false;
        func = true,
        mixed_or_active = false,
        reverse = false,
    )
    primargs = Union{Symbol, Expr}[]
    shadowargs = Union{Symbol, Expr}[]
    batchshadowargs = Vector{Union{Symbol, Expr}}[]
    primtypes = Union{Symbol, Expr}[]
    allargs = Expr[]
    typeargs = Symbol[]
    dfns = Union{Symbol, Expr}[:df]
    base_idx = 1
    if func
        for w in 2:Width
            if base === nothing
                shad = Symbol("df_$w")
                t = Symbol("DF__$w*")
                e = :($shad::$t)
                push!(allargs, e)
                push!(typeargs, t)
            else
                shad = :($base[$base_idx])
                base_idx += 1
            end
            push!(dfns, shad)
        end
    end
    for i in 1:N
        if base === nothing
            prim = Symbol("primal_$i")
            t = Symbol("PT_$i")
            e = :($prim::$t)
            push!(allargs, e)
            push!(typeargs, t)
        else
            prim = :($base[$base_idx])
            base_idx += 1
        end
        t = :(Core.Typeof($prim))
        push!(primargs, prim)
        push!(primtypes, t)
        shadows = Union{Symbol, Expr}[]
        for w in 1:Width
            if base === nothing
                shad = Symbol("shadow_$(i)_$w")
                t = Symbol("ST_$(i)_$w")
                e = :($shad::$t)
                push!(allargs, e)
                push!(typeargs, t)
            else
                shad = :($base[$base_idx])
                base_idx += 1
            end
            push!(shadows, shad)
        end
        push!(batchshadowargs, shadows)
        if Width == 1
            push!(shadowargs, shadows[1])
        else
            push!(shadowargs, :(($(shadows...),)))
        end
    end
    @assert length(primargs) == N
    @assert length(primtypes) == N
    wrapped = Expr[]
    modbetween = Expr[:(MB[1])]
    active_refs = Expr[]
    for i in 1:N
        mprim = iterate ? Symbol("mprim_$i") : primargs[i]
        mshad = iterate ? Symbol("mshad_$i") : shadowargs[i]
        maref = iterate ? Symbol("maref_$i") : Symbol("active_ref_$i")
        mactive = Symbol("mactive_$i")
        if iterate
            push!(modbetween, :(ntuple(Returns(MB[$(i + 1)]), Val(length($mprim)))))
        end
        aref = Symbol("active_ref_$i")
        push!(active_refs, Expr(:(=), aref, Expr(:call, active_reg_nothrow, primtypes[i])))
        expr = if iterate
            if forwardMode
                dupexpr = if Width == 1
                    quote
                        iterate_unwrap_fwd_dup($mprim, $mshad)
                    end
                else
                    quote
                        iterate_unwrap_fwd_batchdup(
                            Val($Width),
                            $mprim,
                            $mshad,
                        )
                    end
                end
                :(
                    if $mactive
                        @assert Core.Typeof($mprim) !== DataType
                        $dupexpr
                    else
                        map(Const, $mprim)
                    end
                )
            else
                mixexpr = if Width == 1
                    quote
                        iterate_unwrap_augfwd_mix(
                            Val($reverse),
                            refs,
                            $mprim,
                            $mshad,
                        )
                    end
                else
                    quote
                        iterate_unwrap_augfwd_batchmix(
                            Val($reverse),
                            refs,
                            Val($Width),
                            $mprim,
                            $mshad,
                        )
                    end
                end
                dupexpr = if Width == 1
                    quote
                        iterate_unwrap_augfwd_dup(
                            Val($reverse),
                            refs,
                            $mprim,
                            $mshad,
                        )
                    end
                else
                    quote
                        iterate_unwrap_augfwd_batchdup(
                            Val($reverse),
                            refs,
                            Val($Width),
                            $mprim,
                            $mshad,
                        )
                    end
                end
                :(
                    if $mactive
                        @assert Core.Typeof($mprim) !== DataType
                        if $maref == ActiveState
                            iterate_unwrap_augfwd_act($mprim...)
                        elseif $maref == MixedState
                            $mixexpr
                        else
                            $dupexpr
                        end
                    else
                        map(Const, $mprim)
                    end
                )
            end
        else
            if forwardMode
                quote
                    if ActivityTup[$i + 1] && !guaranteed_const($(primtypes[i]))
                        $((Width == 1) ? :Duplicated : :BatchDuplicated)(
                            $(primargs[i]),
                            $(shadowargs[i]),
                        )
                    else
                        Const($(primargs[i]))
                    end
                end
            else
                Expr(:call, create_activity_wrapper, Val(Width), :(Val(ActivityTup[$i + 1])), :(Val($aref)), primargs[i], shadowargs[i])
            end
        end
        push!(wrapped, expr)
    end

    any_mixed = nothing
    for i in 1:N
        aref = Symbol("active_ref_$i")
        if mixed_or_active
            if any_mixed isa Nothing
                any_mixed = :($aref == MixedState || $aref == ActiveState)
            else
                any_mixed = :($any_mixed || $aref == MixedState || $aref == ActiveState)
            end
        else
            if any_mixed isa Nothing
                any_mixed = :($aref == MixedState)
            else
                any_mixed = :($any_mixed || $aref == MixedState)
            end
        end
    end
    if any_mixed isa Nothing
        any_mixed = false
    end
    push!(active_refs, Expr(:(=), :any_mixed, any_mixed))
    return primargs,
        shadowargs,
        primtypes,
        allargs,
        typeargs,
        wrapped,
        batchshadowargs,
        modbetween,
        active_refs,
        dfns
end

function body_runtime_generic_fwd(N, Width, wrapped, primtypes, dfns)
    nnothing = Vector{Nothing}(undef, Width + 1)
    nres = Vector{Expr}(undef, Width + 1)
    fill!(nnothing, nothing)
    fill!(nres, :(res[1]))
    ModifiedBetween = Vector{Bool}(undef, N + 1)
    fill!(ModifiedBetween, false)
    ElTypes = Vector{Expr}(undef, N)
    Types = Vector{Expr}(undef, N)
    for i in 1:N
        @inbounds ElTypes[i] = :(eltype(Core.Typeof(args[$i])))
        @inbounds Types[i] = :(Core.Typeof(args[$i]))
    end

    retres = if Width == 1
        :(return ReturnType((res[2], res[1])))
    else
        :(return ReturnType((res[2], res[1]...)))
    end
    dup = if Width == 1
        :(Duplicated(f, df))
    else
        :(BatchDuplicated(f, ($(dfns...),)))
    end
    dupty = if Width == 1
        :(Duplicated{FT})
    else
        :(BatchDuplicated{FT, $Width})
    end

    return quote
        f = if f isa Core.Builtin
            BuiltinWrapper(f)
        else
            f
        end
        args = ($(wrapped...),)

        # TODO: Annotation of return value
        # tt0 = Tuple{$(primtypes...)}
        tt = Tuple{$(ElTypes...)}
        tt′ = Tuple{$(Types...)}
        FT = Core.Typeof(f)
        rt = Compiler.primal_return_type(Forward, FT, tt)
        annotation = guess_activity(rt, API.DEM_ForwardMode)

        if annotation <: DuplicatedNoNeed
            annotation = Duplicated{rt}
        end
        if $Width != 1
            if annotation <: Duplicated
                annotation = BatchDuplicated{rt, $Width}
            end
        end

        dupClosure = ActivityTup[1]
        if dupClosure && guaranteed_const(FT)
            dupClosure = false
        end

        forward = thunk(
            Val(0),
            dupClosure ? $dupty : Const{FT},
            annotation,
            tt′,
            Val(API.DEM_ForwardMode),
            width,
            Val(($(ModifiedBetween...),)),
            Val(true),
            Val(false),
            FFIABI,
            Val(false),
            runtimeActivity,
            strongZero
        ) #=erriffuncwritten=#

        res = forward(dupClosure ? $dup : Const(f), args...)

        if length(res) == 0
            return ReturnType(($(nnothing...),))
        end
        if annotation <: Const
            return ReturnType(($(nres...),))
        end

        $retres
    end
end

function func_runtime_generic_fwd(N, Width)
    _, _, primtypes, allargs, typeargs, wrapped, _, _, _, dfns = setup_macro_wraps(true, N, Width)
    body = body_runtime_generic_fwd(N, Width, wrapped, primtypes, dfns)

    return quote
        function runtime_generic_fwd(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                RT::Val{ReturnType},
                f::F,
                df::DF,
                $(allargs...),
            ) where {ActivityTup, RuntimeActivity, StrongZero, ReturnType, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_generic_fwd(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        RT::Val{ReturnType},
        f::F,
        df::DF,
        allargs...,
    ) where {ActivityTup, RuntimeActivity, StrongZero, Width, ReturnType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    _, _, primtypes, _, _, wrapped, _, _, _, dfns = setup_macro_wraps(true, N, Width, :allargs)
    return body_runtime_generic_fwd(N, Width, wrapped, primtypes, dfns)
end

function body_runtime_generic_augfwd(N, Width, wrapped, primttypes, active_refs, dfns)
    nres = Vector{Symbol}(undef, Width + 1)
    fill!(nres, :origRet)
    nzeros = Vector{Expr}(undef, Width)
    fill!(nzeros, :(Ref(make_zero(origRet))))

    ElTypes = Vector{Expr}(undef, N)
    MakeTypes = Vector{Expr}(undef, N)
    Types = Vector{Symbol}(undef, N)
    MixedTypes = Vector{Expr}(undef, N)
    for i in 1:N
        @inbounds ElTypes[i] = :(eltype($(Symbol("type_$i"))))
        @inbounds MakeTypes[i] = :($(Symbol("type_$i")) = Core.Typeof(args[$i]))
        @inbounds Types[i] = Symbol("type_$i")
        @inbounds MixedTypes[i] = :(
            $(Symbol("active_ref_$i") == MixedState) ? Ref($(Symbol("type_$i"))) :
                $(Symbol("type_$i"))
        )
    end

    ending = if Width == 1
        quote
            if annotation <: MixedDuplicated
                shadow_return = initShadow
                tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                    internal_tape,
                    shadow_return,
                )
                return ReturnType((origRet, shadow_return, tape))
            else
                shadow_return = nothing
                tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                    internal_tape,
                    shadow_return,
                )
                return ReturnType((origRet, initShadow, tape))
            end
        end
    else
        quote
            if annotation <: BatchMixedDuplicated
                shadow_return = (initShadow...,)
                tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                    internal_tape,
                    shadow_return,
                )
                return ReturnType((origRet, initShadow..., tape))
            else
                shadow_return = nothing
                tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                    internal_tape,
                    shadow_return,
                )
                return ReturnType((origRet, initShadow..., tape))
            end
        end
    end

    shadowretinit = if Width == 1
        :(Ref(make_zero(origRet)))
    else
        :(($(nzeros...),))
    end

    shadowretret = if Width == 1
        :(return ReturnType((origRet, shadow_return, tape)))
    else
        :(return ReturnType((origRet, shadow_return..., tape)))
    end

    dup = if Width == 1
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                MixedDuplicated(f, df)
            else
                Duplicated(f, df)
            end
        end
    else
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                BatchMixedDuplicated(f, ($(dfns...),))
            else
                BatchDuplicated(f, ($(dfns...),))
            end
        end
    end
    dupty = if Width == 1
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                MixedDuplicated{FT}
            else
                Duplicated{FT}
            end
        end
    else
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                BatchMixedDuplicated{FT, $Width}
            else
                BatchDuplicated{FT, $Width}
            end
        end
    end

    return quote
        f_unwrapped = f
        f = if f isa Core.Builtin
            BuiltinWrapper(f)
        else
            f
        end
        $(active_refs...)
        args = ($(wrapped...),)
        $(MakeTypes...)

        FT = Core.Typeof(f)
        dupClosure0 = if ActivityTup[1]
            !guaranteed_const(FT)
        else
            false
        end


        internal_tape, origRet, initShadow, annotation = if f_unwrapped isa typeof(Core.getglobal)
            gv = Core.getglobal(args[1].val, args[2].val)
            @assert sizeof(gv) == 0
            (nothing, gv, nothing, Const)
        else

            tt = Tuple{$(ElTypes...)}

            rt = Compiler.primal_return_type(Reverse, FT, tt)
            annotation0 = guess_activity(rt, API.DEM_ReverseModePrimal)

            annotationA = if $Width != 1 && annotation0 <: Duplicated
                BatchDuplicated{rt, $Width}
            elseif $Width != 1 && annotation0 <: MixedDuplicated
                BatchMixedDuplicated{rt, $Width}
            else
                annotation0
            end
            forward, adjoint = thunk(
                Val(0),
                dupClosure0 ? $dupty : Const{FT},
                annotationA,
                Tuple{$(Types...)},
                Val(API.DEM_ReverseModePrimal),
                width,
                ModifiedBetween,
                Val(true),
                Val(false),
                FFIABI,
                Val(false),
                runtimeActivity,
                strongZero,
            ) #=erriffuncwritten=#

            (forward(dupClosure0 ? $dup : Const(f), args...)..., annotationA)
        end

        resT = typeof(origRet)
        if annotation <: Const
            shadow_return = nothing
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            return ReturnType(($(nres...), tape))
        elseif annotation <: Active
            shadow_return = if Base.isconcretetype(rt)
                $shadowretinit
            else
                initShadow
            end
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            $shadowretret
        end

        $ending
    end
end

function func_runtime_generic_augfwd(N, Width)
    _, _, primtypes, allargs, typeargs, wrapped, _, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width)
    body = body_runtime_generic_augfwd(N, Width, wrapped, primtypes, active_refs, dfns)

    return quote
        function runtime_generic_augfwd(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                ModifiedBetween::Val{MB},
                RT::Val{ReturnType},
                f::F,
                df::DF,
                $(allargs...),
            )::ReturnType where {ActivityTup, MB, ReturnType, RuntimeActivity, StrongZero, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_generic_augfwd(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        RT::Val{ReturnType},
        f::F,
        df::DF,
        allargs...,
    )::ReturnType where {ActivityTup, MB, RuntimeActivity, StrongZero, Width, ReturnType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    _, _, primtypes, _, _, wrapped, _, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs)
    return body_runtime_generic_augfwd(N, Width, wrapped, primtypes, active_refs, dfns)
end

function nonzero_active_data(x::T) where {T <: AbstractFloat}
    return x != zero(T)
end

nonzero_active_data(::T) where {T <: Base.RefValue} = false
nonzero_active_data(::T) where {T <: Array} = false
nonzero_active_data(::T) where {T <: Ptr} = false

function nonzero_active_data(x::T) where {T}
    if guaranteed_const(T)
        return false
    end
    if ismutable(x)
        return false
    end

    for f in fieldnames(T)
        xi = getfield(x, f)
        if nonzero_active_data(xi)
            return true
        end
    end
    return false
end

function body_runtime_generic_rev(
        N,
        Width,
        Atomic,
        wrapped,
        primttypes,
        shadowargs,
        active_refs,
        dfns,
    )
    outs = Vector{Expr}(undef, N * Width)
    for i in 1:N
        for w in 1:Width
            expr = if Width == 1
                :(tup[$i])
            else
                :(tup[$i][$w])
            end
            shad = shadowargs[i][w]
            out = quote
                if tup[$i] === nothing
                elseif $shad isa Base.RefValue
                    if $Atomic
                        Compiler.recursive_accumulate($shad, Base.RefValue($expr), Val(true))
                    else
                        $shad[] = recursive_add($shad[], $expr)
                    end
                else
                    throw(
                        EnzymeNonScalarReturnException(
                            $shad, " tup[i]=" *
                                string(tup[$i]) *
                                " i=" *
                                string($i) *
                                " w=" *
                                string($w) *
                                " tup=" *
                                string(tup),
                        )
                    )
                end
            end
            @inbounds outs[(i - 1) * Width + w] = out
        end
    end
    shadow_ret = nothing
    if Width == 1
        shadowret = :(tape.shadow_return[])
    else
        shadowret = Vector{Expr}(undef, Width)
        for w in 1:Width
            @inbounds shadowret[w] = :(tape.shadow_return[$w][])
        end
        shadowret = :(($(shadowret...),))
    end

    ElTypes = Vector{Expr}(undef, N)
    MakeTypes = Vector{Expr}(undef, N)
    Types = Vector{Symbol}(undef, N)
    for i in 1:N
        @inbounds ElTypes[i] = :(eltype($(Symbol("type_$i"))))
        @inbounds MakeTypes[i] = :($(Symbol("type_$i")) = Core.Typeof(args[$i]))
        @inbounds Types[i] = Symbol("type_$i")
    end

    dup = if Width == 1
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                MixedDuplicated(f, df)
            else
                Duplicated(f, df)
            end
        end
    else
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                BatchMixedDuplicated(f, ($(dfns...),))
            else
                BatchDuplicated(f, ($(dfns...),))
            end
        end
    end
    dupty = if Width == 1
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                MixedDuplicated{FT}
            else
                Duplicated{FT}
            end
        end
    else
        quote
            if df isa Base.RefValue && !(f isa Base.RefValue)
                BatchMixedDuplicated{FT, $Width}
            else
                BatchDuplicated{FT, $Width}
            end
        end
    end

    return quote
        f_unwrapped = f
        f = if f isa Core.Builtin
            BuiltinWrapper(f)
        else
            f
        end
        if f_unwrapped isa typeof(Core.getglobal)
        else
            $(active_refs...)
            args = ($(wrapped...),)
            $(MakeTypes...)

            FT = Core.Typeof(f)
            dupClosure0 = if ActivityTup[1]
                !guaranteed_const(FT)
            else
                false
            end
            tt = Tuple{$(ElTypes...)}
            rt = Compiler.primal_return_type(Reverse, FT, tt)
            annotation0 = guess_activity(rt, API.DEM_ReverseModePrimal)

            annotation = if $Width != 1 && annotation0 <: Duplicated
                BatchDuplicated{rt, $Width}
            elseif $Width != 1 && annotation0 <: MixedDuplicated
                BatchMixedDuplicated{rt, $Width}
            else
                annotation0
            end

            _, adjoint = thunk(
                Val(0),
                dupClosure0 ? $dupty : Const{FT},
                annotation,
                Tuple{$(Types...)},
                Val(API.DEM_ReverseModePrimal),
                width,
                ModifiedBetween,
                Val(true),
                Val(false),
                FFIABI,
                Val(false),
                runtimeActivity,
                strongZero
            ) #=erriffuncwritten=#

            tup =
            if annotation0 <: Active ||
                    annotation0 <: MixedDuplicated ||
                    annotation0 <: BatchMixedDuplicated
                adjoint(
                    dupClosure0 ? $dup : Const(f),
                    args...,
                    $shadowret,
                    tape.internal_tape,
                )[1]
            else
                adjoint(dupClosure0 ? $dup : Const(f), args..., tape.internal_tape)[1]
            end

            $(outs...)
        end

        return nothing
    end
end

function func_runtime_generic_rev(N, Width, Atomic)
    _, _, primtypes, allargs, typeargs, wrapped, batchshadowargs, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width)
    body =
        body_runtime_generic_rev(
        N,
        Width,
        Atomic,
        wrapped,
        primtypes,
        batchshadowargs,
        active_refs,
        dfns,
    )

    return quote
        function runtime_generic_rev(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                ModifiedBetween::Val{MB},
                atomic::Val{$Atomic},
                tape::TapeType,
                f::F,
                df::DF,
                $(allargs...),
            ) where {ActivityTup, RuntimeActivity, StrongZero, MB, TapeType, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_generic_rev(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        atomic::Val{Atomic},
        tape::TapeType,
        f::F,
        df::DF,
        allargs...,
    ) where {ActivityTup, MB, RuntimeActivity, StrongZero, Width, Atomic, TapeType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    _, _, primtypes, _, _, wrapped, batchshadowargs, _, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs)
    return body_runtime_generic_rev(
        N,
        Width,
        Atomic,
        wrapped,
        primtypes,
        batchshadowargs,
        active_refs,
        dfns,
    )
end

@inline concat() = ()
@inline concat(a) = a
@inline concat(a, b) = (a..., b...)
@inline concat(a, b, c...) = concat(concat(a, b), c...)

@inline iterate_unwrap_inner_fwd(x::Const) = (map(Const, x.val)...,)
@inline iterate_unwrap_inner_fwd(x::Duplicated) = (map(Duplicated, x.val, x.dval)...,)
@inline batch_dup_tuple(x, vals...) = BatchDuplicated(x, (vals...,))
@inline iterate_unwrap_inner_fwd(x::BatchDuplicated) =
    (map(batch_dup_tuple, x.val, x.dval...)...,)

@inline function iterate_unwrap_fwd(args...)
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        iterate_unwrap_inner_fwd(args[i])
    end
end

@inline function iterate_unwrap_augfwd_act(args...)
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        if guaranteed_const(Core.Typeof(arg))
            Const(arg)
        else
            Active(arg)
        end
    end
end

@inline function iterate_unwrap_fwd_dup(args, dargs)
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        ty = Core.Typeof(arg)
        if guaranteed_const(ty)
            Const(arg)
        else
            Duplicated(arg, dargs[i])
        end
    end
end


@inline function iterate_unwrap_fwd_batchdup(::Val{Width}, args, dargs) where {Width}
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        ty = Core.Typeof(arg)
        if guaranteed_const(ty)
            Const(arg)
        else
            BatchDuplicated(
                arg, ntuple(Val(Width)) do j
                    Base.@_inline_meta
                    dargs[j][i]
                end
            )
        end
    end
end

function push_if_not_ref(::Val{reverse}, vals, darg, ::Type{T2}) where {reverse, T2}
    if reverse
        return popfirst!(vals)
    else
        tmp = Base.RefValue{T2}(darg)
        push!(vals, tmp)
        return tmp
    end
end

function push_if_not_ref(
        ::Val{reverse},
        vals,
        darg::Base.RefValue{T2},
        ::Type{T2},
    ) where {reverse, T2}
    return darg
end

struct PushInnerStruct{reverse, Vals}
    vals::Vals
end

@inline function (v::PushInnerStruct{reverse})(@nospecialize(arg), @nospecialize(darg)) where {reverse}
    ty = Core.Typeof(arg)
    actreg = active_reg_nothrow(ty)
    return if actreg == AnyState
        Const(arg)
    elseif actreg == ActiveState
        Active(arg)
    elseif actreg == MixedState
        darg = Base.inferencebarrier(darg)
        MixedDuplicated(
            arg,
            push_if_not_ref(Val(reverse), v.vals, darg, ty)::Base.RefValue{ty},
        )
    else
        Duplicated(arg, darg)
    end
end

@inline function iterate_unwrap_augfwd_dup(
        ::Val{reverse},
        vals,
        args,
        dargs,
    ) where {reverse}
    return map(PushInnerStruct{reverse, typeof(vals)}(vals), args, dargs)
end

@inline function iterate_unwrap_augfwd_batchdup(
        ::Val{reverse},
        vals,
        ::Val{Width},
        args,
        dargs,
    ) where {reverse, Width}
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        ty = Core.Typeof(arg)
        actreg = active_reg_nothrow(ty)
        if actreg == AnyState
            Const(arg)
        elseif actreg == ActiveState
            Active(arg)
        elseif actreg == MixedState
            BatchMixedDuplicated(
                arg,
                ntuple(Val(Width)) do j
                    Base.@_inline_meta
                    darg = Base.inferencebarrier(dargs[j][i])
                    push_if_not_ref(Val(reverse), vals, darg, ty)::Base.RefValue{ty}
                end,
            )
        else
            BatchDuplicated(
                arg, ntuple(Val(Width)) do j
                    Base.@_inline_meta
                    dargs[j][i]
                end
            )
        end
    end
end

@inline function iterate_unwrap_augfwd_mix(
        ::Val{reverse},
        vals,
        args,
        dargs0,
    ) where {reverse}
    dargs = dargs0[]
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        ty = Core.Typeof(arg)
        actreg = active_reg_nothrow(ty)
        if actreg == AnyState
            Const(arg)
        elseif actreg == ActiveState
            Active(arg)
        elseif actreg == MixedState
            darg = Base.inferencebarrier(dargs[i])
            MixedDuplicated(
                arg,
                push_if_not_ref(Val(reverse), vals, darg, ty)::Base.RefValue{ty},
            )
        else
            Duplicated(arg, dargs[i])
        end
    end
end

@inline function iterate_unwrap_augfwd_batchmix(
        ::Val{reverse},
        vals,
        ::Val{Width},
        args,
        dargs,
    ) where {reverse, Width}
    return ntuple(Val(length(args))) do i
        Base.@_inline_meta
        arg = args[i]
        ty = Core.Typeof(arg)
        actreg = active_reg_nothrow(ty)
        if actreg == AnyState
            Const(arg)
        elseif actreg == ActiveState
            Active(arg)
        elseif actreg == MixedState
            BatchMixedDuplicated(
                arg,
                ntuple(Val(Width)) do j
                    Base.@_inline_meta
                    darg = Base.inferencebarrier(dargs[j][][i])
                    push_if_not_ref(Val(reverse), vals, darg, ty)::Base.RefValue{ty}
                end,
            )
        else
            BatchDuplicated(
                arg, ntuple(Val(Width)) do j
                    Base.@_inline_meta
                    dargs[j][][i]
                end
            )
        end
    end
end

@inline function allFirst(::Val{Width}, res) where {Width}
    return ntuple(Returns(res[1]), Val(Width))
end

@inline function allSame(::Val{Width}, res) where {Width}
    return ntuple(Returns(res), Val(Width))
end

@inline function allZero(::Val{Width}, res) where {Width}
    return ntuple(Val(Width)) do i
        Base.@_inline_meta
        Ref(make_zero(res))
    end
end

# This is explicitly escaped here to be what is apply generic in total [and thus all the insides are stable]
function fwddiff_with_return(
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        ::Val{width},
        ::Val{dupClosure0},
        ::Type{ReturnType},
        ::Type{FT},
        ::Type{tt′},
        f::FT,
        df::DF,
        args::Vararg{Annotation, Nargs},
    )::ReturnType where {RuntimeActivity, StrongZero, width, dupClosure0, ReturnType, FT, tt′, DF, Nargs}
    ReturnPrimal = Val(true)
    ModifiedBetween = Val(Enzyme.falses_from_args(Nargs + 1))

    dupClosure = dupClosure0 && !guaranteed_const(FT)
    FA = dupClosure ? Duplicated{FT} : Const{FT}

    tt = Enzyme.vaEltypes(tt′)

    rt = Compiler.primal_return_type(Forward, FT, tt)
    annotation0 = guess_activity(rt, API.DEM_ForwardMode)

    annotation = if width != 1
        if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
            BatchDuplicated{rt, width}
        else
            Const{rt}
        end
    else
        if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
            Duplicated{rt}
        else
            Const{rt}
        end
    end

    fa = if dupClosure
        if width == 1
            Duplicated(f, df)
        else
            BatchDuplicated(f, df)
        end
    else
        Const(f)
    end
    res = thunk(
        Val(0),
        FA,
        annotation,
        tt′,
        Val(API.DEM_ForwardMode),
        Val(width), #=Mode=#
        ModifiedBetween,
        ReturnPrimal,
        Val(false),
        FFIABI,
        Val(false),
        runtimeActivity,
        strongZero
    )(
        fa,
        args...,
    ) #=erriffuncwritten=#
    return if annotation <: Const
        ReturnType(allFirst(Val(width + 1), res))
    else
        if width == 1
            ReturnType((res[2], res[1]))
        else
            ReturnType((res[2], res[1]...))
        end
    end
end

# Julia 1.12 and later accept a `Method` as the target of `invoke`. SparseArrays on
# Julia 1.14 uses this in `hcat`, `vcat` and `hvcat` for numbers. In the runtime iterate
# path, the target is a value of the abstract type `Method`. Thus the thunk for
# `BuiltinWrapper(invoke)` keeps a dynamic `jl_f_invoke` call, and Enzyme cannot
# differentiate it. This function replaces the `Method` with its signature type. A type
# target has a singleton type, thus inference resolves the `invoke` statically.
# The replacement occurs only if the lookup for the signature type gives the same
# `Method`. If not (for example, an overlay method), the `Method` stays.
@inline invoke_target_as_type(@nospecialize(f), args::Vararg{Any, N}) where {N} = args

@static if VERSION >= v"1.12.0-"
    @inline function invoke_target_as_type(
            ::BuiltinWrapper{typeof(Core.invoke)},
            fa::Annotation,
            target::Annotation{Method},
            rest::Vararg{Any, N},
        ) where {N}
        m = target.val
        sig = Base.signature_type(fa.val, Base.tuple_type_tail(m.sig))
        found = ccall(:jl_gf_invoke_lookup, Any, (Any, Any, UInt), sig, nothing, Base.tls_world_age())
        if found === m
            return (fa, Const(Base.tuple_type_tail(m.sig)), rest...)
        end
        return (fa, target, rest...)
    end
end

# Iterables whose elements are already stored directly at indices `1:length(x)`
# with matching shadows in `dx` (no differentiable computation in `Base.iterate`).
# Any other iterable (e.g. `Base.Generator`, `Iterators.Filter`, custom iterators)
# must be materialized under AD before splatting so iteration itself is differentiated
# and non-indexable / unknown-length iterables work in both forward and reverse mode.
@inline function _is_passive_iterable(@nospecialize(x))::Bool
    return x isa Tuple ||
        x isa NamedTuple ||
        x isa Array ||
        x isa Core.SimpleVector ||
        (@static isdefined(Base, :Memory) ? x isa Memory : false)
end

function _is_passive_iterable_type(@nospecialize(T))::Bool
    T !== Union{} || return false
    return T <: Tuple ||
        T <: NamedTuple ||
        T <: Array ||
        T === Core.SimpleVector ||
        (@static isdefined(Base, :Memory) ? T <: Memory : false)
end

function _all_passive_iterables(origops, start::Int, enzyme_ctx::EnzymeContext)::Bool
    for i in start:length(origops)
        legal, ty, _ = abs_typeof(origops[i], enzyme_ctx)
        if !(legal && _is_passive_iterable_type(ty))
            return false
        end
    end
    return true
end

function _materialize_iterable(x)
    res = Any[]
    for e in x
        push!(res, e)
    end
    return res
end

function _materialize_iter_fwd(
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        ::Val{Width},
        prim::PT,
        shad,
    ) where {RuntimeActivity, StrongZero, Width, PT}
    arg = if Width == 1
        Duplicated(prim, shad)
    else
        BatchDuplicated(prim, shad)
    end
    RT = Width == 1 ? Duplicated{Vector{Any}} : BatchDuplicated{Vector{Any}, Width}
    fwd_thunk = thunk(
        Val(0),
        Const{typeof(_materialize_iterable)},
        RT,
        Tuple{Core.Typeof(arg)},
        Val(API.DEM_ForwardMode),
        Val(Width),
        Val((false, false)),
        Val(true),
        Val(false),
        FFIABI,
        Val(false),
        runtimeActivity,
        strongZero,
    )
    res = fwd_thunk(Const(_materialize_iterable), arg)
    # ForwardMode with ReturnPrimal=true returns `(shadow, primal)`.
    return (res[2], res[1])
end

function _materialize_iter_augfwd(
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        ::Val{Width},
        ::Val{aref},
        prim::PT,
        shad,
    ) where {RuntimeActivity, StrongZero, Width, aref, PT}
    arg = create_activity_wrapper(Val(Width), Val(true), Val(aref), prim, shad)
    RT = Width == 1 ? Duplicated{Vector{Any}} : BatchDuplicated{Vector{Any}, Width}
    # Conservatively mark the iterable argument as potentially modified between
    # augmented forward and reverse because the splatted callee runs in between.
    forward, adjoint = thunk(
        Val(0),
        Const{typeof(_materialize_iterable)},
        RT,
        Tuple{Core.Typeof(arg)},
        Val(API.DEM_ReverseModePrimal),
        Val(Width),
        Val((false, true)),
        Val(true),
        Val(false),
        FFIABI,
        Val(false),
        runtimeActivity,
        strongZero,
    )
    mat_tape, res, dres = forward(Const(_materialize_iterable), arg)
    return (res, dres, (adjoint, mat_tape, res, dres))
end

function _materialize_iter_rev(
        ::Val{Width},
        ::Val{aref},
        adjoint,
        mat_tape,
        prim::PT,
        batchshad,
    ) where {Width, aref, PT}
    shad = Width == 1 ? batchshad[1] : batchshad
    arg = create_activity_wrapper(Val(Width), Val(true), Val(aref), prim, shad)
    tup = adjoint(Const(_materialize_iterable), arg, mat_tape)[1]
    darg = tup[1]
    if darg !== nothing
        for w in 1:Width
            expr = Width == 1 ? darg : darg[w]
            shad_w = batchshad[w]
            if shad_w isa Base.RefValue
                shad_w[] = recursive_add(shad_w[], expr)
            else
                throw(
                    EnzymeNonScalarReturnException(
                        shad_w,
                        " darg=" * string(darg) * " w=" * string(w),
                    ),
                )
            end
        end
    end
    return nothing
end

function body_runtime_iterate_fwd(N, Width, wrapped, primargs, shadowargs, primtypes, active_refs)
    mat_setup = Vector{Expr}(undef, N)
    wrappedexexpand = Vector{Expr}(undef, N)
    for i in 1:N
        mprim = Symbol("mprim_$i")
        mshad = Symbol("mshad_$i")
        mactive = Symbol("mactive_$i")
        @inbounds mat_setup[i] = quote
            $mactive = ActivityTup[$i + 1] && !guaranteed_const($(primtypes[i]))
            ($mprim, $mshad) = if _is_passive_iterable($(primargs[i]))
                ($(primargs[i]), $(shadowargs[i]))
            elseif $mactive
                _materialize_iter_fwd(
                    runtimeActivity,
                    strongZero,
                    Val($Width),
                    $(primargs[i]),
                    $(shadowargs[i]),
                )
            else
                (_materialize_iterable($(primargs[i])), $(shadowargs[i]))
            end
        end
        @inbounds wrappedexexpand[i] = :($(wrapped[i])...)
    end
    return quote
        f = if f isa Core.Builtin
            BuiltinWrapper(f)
        else
            f
        end
        $(active_refs...)
        $(mat_setup...)
        args = invoke_target_as_type(f, $(wrappedexexpand...))
        tt′ = Enzyme.vaTypeof(args...)
        FT = Core.Typeof(f)
        fwddiff_with_return(
            runtimeActivity,
            strongZero,
            Val($Width),
            Val(ActivityTup[1]),
            ReturnType,
            FT,
            tt′,
            f,
            df,
            args...,
        )::ReturnType
    end
end

function func_runtime_iterate_fwd(N, Width)
    primargs, shadowargs, primtypes, allargs, typeargs, wrapped, _, _, active_refs, dfns =
        setup_macro_wraps(true, N, Width, nothing, true) #=iterate=#
    body = body_runtime_iterate_fwd(N, Width, wrapped, primargs, shadowargs, primtypes, active_refs)

    return quote
        function runtime_iterate_fwd(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                RT::Val{ReturnType},
                f::F,
                df::DF,
                $(allargs...),
            ) where {ActivityTup, RuntimeActivity, StrongZero, ReturnType, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_iterate_fwd(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        RT::Val{ReturnType},
        f::F,
        df::DF,
        allargs...,
    ) where {ActivityTup, RuntimeActivity, StrongZero, Width, ReturnType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    primargs, shadowargs, primtypes, _, _, wrapped, _, _, active_refs, dfns =
        setup_macro_wraps(true, N, Width, :allargs, true) #=iterate=#
    return body_runtime_iterate_fwd(N, Width, wrapped, primargs, shadowargs, primtypes, active_refs)
end

@generated function primal_tuple(args::Vararg{Annotation, Nargs}) where {Nargs}
    expr = Vector{Expr}(undef, Nargs)
    for i in 1:Nargs
        @inbounds expr[i] = :(args[$i].val)
    end
    return quote
        Base.@_inline_meta
        ($(expr...),)
    end
end

@generated function shadow_tuple(
        ::Type{Ann},
        ::Val{1},
        args::Vararg{Annotation, Nargs},
    ) where {Ann, Nargs}
    expr = Vector{Expr}(undef, Nargs)
    for i in 1:Nargs
        @inbounds expr[i] = if args[i] <: Const
            :(args[$i].val)
        elseif args[i] <: Active
            :(Enzyme.make_zero(args[$i].val))
        elseif args[i] <: MixedDuplicated
            :(args[$i].dval[])
        else
            :(args[$i].dval)
        end
    end
    rval = :(($(expr...),))
    if Ann <: MixedDuplicated
        rval = :(Ref($rval))
    end
    return quote
        Base.@_inline_meta
        $rval
    end
end

@generated function shadow_tuple(
        ::Type{Ann},
        ::Val{width},
        args::Vararg{Annotation, Nargs},
    ) where {Ann, width, Nargs}
    wexpr = Vector{Expr}(undef, width)
    for w in 1:width
        expr = Vector{Expr}(undef, Nargs)
        for i in 1:Nargs
            @inbounds expr[i] = if args[i] <: Const
                :(args[$i].val)
            elseif args[i] <: Active
                :(Enzyme.make_zero(args[$i].val))
            elseif args[i] <: BatchMixedDuplicated
                :(args[$i].dval[$w][])
            else
                :(args[$i].dval[$w])
            end
        end
        rval = :(($(expr...),))
        if Ann <: BatchMixedDuplicated || Ann <: MixedDuplicated
            rval = :(Ref($rval))
        end
        @inbounds wexpr[w] = rval
    end

    return quote
        Base.@_inline_meta
        ($(wexpr...),)
    end
end

# This is explicitly escaped here to be what is apply generic in total [and thus all the insides are stable]
function augfwd_with_return(
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        ::Val{width},
        ::Val{dupClosure0},
        ::Type{ReturnType},
        ::Val{ModifiedBetween0},
        ::Type{FT},
        ::Type{tt′},
        f::FT,
        df::DF,
        args::Vararg{Annotation, Nargs},
    )::ReturnType where {
        RuntimeActivity,
        StrongZero,
        width,
        dupClosure0,
        ReturnType,
        ModifiedBetween0,
        FT,
        tt′,
        DF,
        Nargs,
    }
    ReturnPrimal = Val(true)
    ModifiedBetween = Val(ModifiedBetween0)

    tt = Enzyme.vaEltypes(tt′)

    internal_tape, origRet, initShadow = if f != Base.tuple
        rt = Compiler.primal_return_type(Reverse, FT, tt)
        annotation0 = guess_activity(rt, API.DEM_ReverseModePrimal)

        annotation = if width != 1
            if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
                BatchDuplicated{rt, width}
            elseif annotation0 <: MixedDuplicated
                BatchMixedDuplicated{rt, width}
            elseif annotation0 <: Active
                Active{rt}
            else
                Const{rt}
            end
        else
            if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
                Duplicated{rt}
            elseif annotation0 <: MixedDuplicated
                MixedDuplicated{rt}
            elseif annotation0 <: Active
                Active{rt}
            else
                Const{rt}
            end
        end

        dupClosure = dupClosure0 && !guaranteed_const(FT)
        FA = dupClosure ? Duplicated{FT} : Const{FT}

        fa = if dupClosure
            if width == 1
                Duplicated(f, df)
            else
                BatchDuplicated(f, df)
            end
        else
            Const(f)
        end
        forward, adjoint = thunk(
            Val(0),
            FA,
            annotation,
            tt′,
            Val(API.DEM_ReverseModePrimal),
            Val(width),
            ModifiedBetween,
            Val(true),
            Val(false),
            FFIABI,
            Val(false),
            runtimeActivity,
            strongZero
        ) #=erriffuncwritten=#
        forward(fa, args...)
    else
        annotation0 = guess_activity(tt, API.DEM_ReverseModePrimal)
        nothing,
            primal_tuple(args...),
            annotation0 <: Active ? nothing : shadow_tuple(annotation0, Val(width), args...)
    end

    resT = typeof(origRet)

    if annotation0 <: Const
        shadow_return = nothing
        tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
            internal_tape,
            shadow_return,
        )
        return ReturnType((allSame(Val(width + 1), origRet)..., tape))
    elseif annotation0 <: Active
        shadow_return = if width == 1
            Ref(make_zero(origRet))
        else
            allZero(Val(width), origRet)
        end
        tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
            internal_tape,
            shadow_return,
        )
        if width == 1
            return ReturnType((origRet, shadow_return, tape))
        else
            return ReturnType((origRet, shadow_return..., tape))
        end
    end

    return if width == 1
        if annotation0 <: MixedDuplicated
            shadow_return = initShadow
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            return ReturnType((origRet, initShadow, tape))
        else
            shadow_return = nothing
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            return ReturnType((origRet, initShadow, tape))
        end
    else
        if annotation0 <: MixedDuplicated
            shadow_return = initShadow
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            return ReturnType((origRet, initShadow..., tape))
        else
            shadow_return = nothing
            tape = Tape{typeof(internal_tape), typeof(shadow_return), resT}(
                internal_tape,
                shadow_return,
            )
            return ReturnType((origRet, initShadow..., tape))
        end
    end
end

function body_runtime_iterate_augfwd(N, Width, modbetween, wrapped, primargs, shadowargs, primtypes, active_refs)
    mat_setup = Vector{Expr}(undef, N)
    mstate_syms = Vector{Symbol}(undef, N)
    wrappedexexpand = Vector{Expr}(undef, N)
    for i in 1:N
        mprim = Symbol("mprim_$i")
        mshad = Symbol("mshad_$i")
        mstate = Symbol("mstate_$i")
        maref = Symbol("maref_$i")
        mactive = Symbol("mactive_$i")
        aref = Symbol("active_ref_$i")
        @inbounds mstate_syms[i] = mstate
        @inbounds mat_setup[i] = quote
            $mactive = ActivityTup[$i + 1] && !guaranteed_const($(primtypes[i]))
            if _is_passive_iterable($(primargs[i]))
                $mprim = $(primargs[i])
                $mshad = $(shadowargs[i])
                $mstate = nothing
                $maref = $aref
            elseif $mactive
                ($mprim, $mshad, $mstate) = _materialize_iter_augfwd(
                    runtimeActivity,
                    strongZero,
                    Val($Width),
                    Val($aref),
                    $(primargs[i]),
                    $(shadowargs[i]),
                )
                $maref = DupState
            else
                $mprim = _materialize_iterable($(primargs[i]))
                $mshad = $(shadowargs[i])
                $mstate = $mprim
                $maref = AnyState
            end
        end
        @inbounds wrappedexexpand[i] = :($(wrapped[i])...)
    end
    results = Vector{Expr}(undef, Width + 1)
    for i in 1:(Width + 1)
        results[i] = :(tmpvals[$i])
    end
    return quote
        f = if f isa Core.Builtin
            BuiltinWrapper(f)
        else
            f
        end
        refs = Base.RefValue[]
        $(active_refs...)
        $(mat_setup...)
        args = invoke_target_as_type(f, $(wrappedexexpand...))
        tt′ = Enzyme.vaTypeof(args...)
        FT = Core.Typeof(f)
        tmpvals = augfwd_with_return(
            runtimeActivity,
            strongZero,
            Val($Width),
            Val(ActivityTup[1]),
            ReturnType,
            Val($(Expr(:call, concat, modbetween...))),
            FT,
            tt′,
            f,
            df,
            args...,
        )::ReturnType
        ReturnType(($(results...), (tmpvals[$(Width + 2)], refs, ($(mstate_syms...),))))
    end
end

function func_runtime_iterate_augfwd(N, Width)
    primargs, shadowargs, primtypes, allargs, typeargs, wrapped, _, modbetween, active_refs, dfns =
        setup_macro_wraps(false, N, Width, nothing, true) #=iterate=#
    body =
        body_runtime_iterate_augfwd(N, Width, modbetween, wrapped, primargs, shadowargs, primtypes, active_refs)

    return quote
        function runtime_iterate_augfwd(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                ModifiedBetween::Val{MB},
                RT::Val{ReturnType},
                f::F,
                df::DF,
                $(allargs...),
            ) where {ActivityTup, RuntimeActivity, StrongZero, MB, ReturnType, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_iterate_augfwd(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        RT::Val{ReturnType},
        f::F,
        df::DF,
        allargs...,
    ) where {ActivityTup, RuntimeActivity, StrongZero, MB, Width, ReturnType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    primargs, shadowargs, primtypes, _, _, wrapped, _, modbetween, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs, true) #=iterate=#
    return body_runtime_iterate_augfwd(
        N,
        Width,
        modbetween,
        wrapped,
        primargs,
        shadowargs,
        primtypes,
        active_refs,
    )
end

function add_into_vec!(val::Base.RefValue, expr, vec, idx_in_vec)
    val[] = recursive_add(val[], expr, identity, guaranteed_nonactive)
    return nothing
end

function add_into_vec!(val::T, expr, vec, idx_in_vec) where {T}
    if ismutable(vec)
        @inbounds vec[idx_in_vec] = recursive_add(val, expr, identity, guaranteed_nonactive)
    else
        error(
            "Enzyme Mutability Error: Cannot in place to immutable value vec[$idx_in_vec] = $val, vec=$vec",
        )
    end
    return nothing
end

# This is explicitly escaped here to be what is apply generic in total [and thus all the insides are stable]
@generated function rev_with_return(
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        ::Val{width},
        ::Val{dupClosure0},
        ::Val{ModifiedBetween0},
        ::Val{lengths},
        ::Type{FT},
        ::Type{ttp},
        f::FT,
        df::DF,
        tape,
        shadowargs,
        args::Vararg{Annotation, Nargs},
    )::Nothing where {
        RuntimeActivity,
        StrongZero,
        width,
        dupClosure0,
        ModifiedBetween0,
        lengths,
        FT,
        ttp,
        DF,
        Nargs,
    }

    nontupexprs = Vector{Union{Symbol, Expr}}(undef, Nargs)
    for i in 1:Nargs
        @inbounds nontupexprs[i] = if args[i] <: Active || args[i] <: MixedDuplicated || args[i] <: BatchMixedDuplicated
            if width == 1
                :(tape.shadow_return[][$i])
            else
                mexprs = Vector{Expr}(undef, width)
                for w in 1:width
                    @inbounds mexprs[w] = :(tape.shadow_return[$w][][$i])
                end
                quote
                    ($(mexprs...),)
                end
            end
        else
            :nothing
        end
    end

    endexprs = Matrix{Expr}(undef, Nargs, width)
    for i in 1:Nargs
        for w in 1:width
            @inbounds endexprs[i, w] = if args[i] <: Active || args[i] <: MixedDuplicated || args[i] <: BatchMixedDuplicated
                expr = if args[i] <: Active || f <: typeof(Base.tuple)
                    if width == 1
                        :(tup[$i])
                    else
                        :(tup[$i][$w])
                    end
                elseif args[i] <: MixedDuplicated
                    :(args[$i].dval[])
                else  # args[i] <: BatchMixedDuplicated
                    :(args[$i].dval[$w][])
                end

                quote
                    idx_of_vec, idx_in_vec = $(lengths[i])
                    vec = @inbounds shadowargs[idx_of_vec][$w]
                    if vec isa Base.RefValue
                        vecld = vec[]
                        T = Core.Typeof(vecld)
                        @assert !(vecld isa Base.RefValue)
                        vec[] = recursive_index_add(T, vecld, Val(idx_in_vec), $expr)
                    elseif $(args[i] <: Active)
                        val = @inbounds vec[idx_in_vec]
                        add_into_vec!(Base.inferencebarrier(val), $expr, vec, idx_in_vec)
                    else  # args[i] <: MixedDuplicated || args[i] <: BatchMixedDuplicated
                        cur = @inbounds vec[idx_in_vec]
                        if cur isa Base.RefValue
                            cur[] = $expr
                        else
                            @inbounds vec[idx_in_vec] = $expr
                        end
                    end
                end
            else
                quote
                end
            end
        end
    end

    tgen = if FT == typeof(Base.tuple)
        :(tup = ($(nontupexprs...),))
    else
        annotation = if width != 1
            quote
                if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
                    BatchDuplicated{rt, $width}
                elseif annotation0 <: MixedDuplicated
                    BatchMixedDuplicated{rt, $width}
                elseif annotation0 <: Active
                    Active{rt}
                else
                    Const{rt}
                end
            end
        else
            quote
                if annotation0 <: DuplicatedNoNeed || annotation0 <: Duplicated
                    Duplicated{rt}
                elseif annotation0 <: MixedDuplicated
                    MixedDuplicated{rt}
                elseif annotation0 <: Active
                    Active{rt}
                else
                    Const{rt}
                end
            end
        end

        shadadj = if width == 1
            :(adjoint(fa, args..., tape.shadow_return[], tape.internal_tape)[1])
        else
            margs = Vector{Expr}(undef, width)
            for w in 1:width
                @inbounds margs[w] = :(tape.shadow_return[$w][])
            end
            :(adjoint(fa, args..., ($(margs...),), tape.internal_tape)[1])
        end

        tt = Enzyme.vaEltypes(ttp)

        quote
            ReturnPrimal = Val(true)
            ModifiedBetween = Val($ModifiedBetween0)

            dupClosure = $dupClosure0 && !guaranteed_const($FT)
            FA = dupClosure ? Duplicated{$FT} : Const{$FT}

            tt = $tt

            rt = Compiler.primal_return_type(Reverse, FT, tt)
            annotation0 = guess_activity(rt, API.DEM_ReverseModePrimal)
            annotation = $annotation

            fa = if dupClosure
                $(width == 1 ? :Duplicated : :BatchDuplicated)(f, df)
            else
                Const(f)
            end
            forward, adjoint = thunk(
                Val(0),
                FA,
                annotation,
                $ttp,
                Val(API.DEM_ReverseModePrimal),
                Val($width),
                ModifiedBetween,
                Val(true),
                Val(false),
                FFIABI,
                Val(false),
                runtimeActivity,
                strongZero
            ) #=erriffuncwritten=#

            tup = if tape.shadow_return !== nothing
                $shadadj
            else
                adjoint(fa, args..., tape.internal_tape)[1]
            end
        end
    end

    return quote
        $tgen
        $(endexprs...)
        nothing
    end
end

@generated function ntuple_pair(::Val{Len}, ::Val{i}) where {Len, i}
    mexprs = Vector{Expr}(undef, Len)
    for j in 1:Len
        @inbounds mexprs[j] = quote
            ($i, $j)
        end
    end
    return quote
        Base.@_inline_meta
        ($(mexprs...),)
    end
end

function body_runtime_iterate_rev(
        N,
        Width,
        modbetween,
        wrapped,
        primargs,
        shadowargs,
        primtypes,
        active_refs,
    )
    mat_setup = Vector{Expr}(undef, N)
    mat_rev = Vector{Expr}(undef, N)
    wrappedexexpand = Vector{Expr}(undef, N)
    lengths = Vector{Expr}(undef, N)
    shadowsplat = Vector{Symbol}(undef, N)
    for i in 1:N
        mprim = Symbol("mprim_$i")
        mshad = Symbol("mshad_$i")
        mbatchshad = Symbol("mbatchshad_$i")
        mstate = Symbol("mstate_$i")
        maref = Symbol("maref_$i")
        mactive = Symbol("mactive_$i")
        aref = Symbol("active_ref_$i")
        bs = :(($(shadowargs[i]...),))
        single_shad = Width == 1 ? shadowargs[i][1] : bs
        dres_batch = Width == 1 ? :(($mstate[4],)) : :($mstate[4])
        @inbounds mat_setup[i] = quote
            $mstate = mstates[$i]
            if $mstate === nothing
                $mprim = $(primargs[i])
                $mshad = $single_shad
                $mbatchshad = $bs
                $maref = $aref
                $mactive = ActivityTup[$i + 1] && !guaranteed_const($(primtypes[i]))
            elseif $mstate isa Tuple
                $mprim = $mstate[3]
                $mshad = $mstate[4]
                $mbatchshad = $dres_batch
                $maref = DupState
                $mactive = true
            else
                $mprim = $mstate
                $mshad = $single_shad
                $mbatchshad = $bs
                $maref = AnyState
                $mactive = false
            end
        end
        @inbounds mat_rev[N - i + 1] = quote
            if $mstate isa Tuple
                _materialize_iter_rev(
                    Val($Width),
                    Val($aref),
                    $mstate[1],
                    $mstate[2],
                    $(primargs[i]),
                    $bs,
                )
            end
        end
        @inbounds wrappedexexpand[i] = :($(wrapped[i])...)
        @inbounds lengths[i] = quote
            ntuple_pair(Val(length($mprim)), Val($i))
        end
        @inbounds shadowsplat[i] = mbatchshad
    end
    return quote
        f = if f isa Core.Builtin
            BuiltinWrapper(f)
        else
            f
        end
        (tape0, refs, mstates) = tape
        $(active_refs...)
        $(mat_setup...)
        args = invoke_target_as_type(f, $(wrappedexexpand...))
        tt′ = Enzyme.vaTypeof(args...)
        FT = Core.Typeof(f)
        rev_with_return(
            runtimeActivity,
            strongZero,
            Val($Width),
            Val(ActivityTup[1]),
            Val($(Expr(:call, concat, modbetween...))),
            Val($(Expr(:call, concat, lengths...))),
            FT,
            tt′,
            f,
            df,
            tape0,
            ($(shadowsplat...),),
            args...,
        )
        $(mat_rev...)
        return nothing
    end
end

function func_runtime_iterate_rev(N, Width)
    primargs,
        _,
        primtypes,
        allargs,
        typeargs,
        wrapped,
        batchshadowargs,
        modbetween,
        active_refs, dfns = setup_macro_wraps(false, N, Width, nothing, true; reverse = true) #=iterate=#
    body = body_runtime_iterate_rev(
        N,
        Width,
        modbetween,
        wrapped,
        primargs,
        batchshadowargs,
        primtypes,
        active_refs,
    )

    return quote
        function runtime_iterate_rev(
                activity::Type{Val{ActivityTup}},
                runtimeActivity::Val{RuntimeActivity},
                strongZero::Val{StrongZero},
                width::Val{$Width},
                ModifiedBetween::Val{MB},
                tape::TapeType,
                f::F,
                df::DF,
                $(allargs...),
            ) where {ActivityTup, RuntimeActivity, StrongZero, MB, TapeType, F, DF, $(typeargs...)}
            $body
        end
    end
end

@generated function runtime_iterate_rev(
        activity::Type{Val{ActivityTup}},
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        width::Val{Width},
        ModifiedBetween::Val{MB},
        tape::TapeType,
        f::F,
        df::DF,
        allargs...,
    ) where {ActivityTup, RuntimeActivity, StrongZero, MB, Width, TapeType, F, DF}
    N = div(length(allargs) + 2, Width + 1) - 1
    primargs, _, primtypes, _, _, wrapped, batchshadowargs, modbetween, active_refs, dfns =
        setup_macro_wraps(false, N, Width, :allargs, true; reverse = true) #=iterate=#
    return body_runtime_iterate_rev(
        N,
        Width,
        modbetween,
        wrapped,
        primargs,
        batchshadowargs,
        primtypes,
        active_refs,
    )
end

# Create specializations
if !(isdefined(Core, :GlobalMethods) || isdefined(Core, :methodtable)) # pre https://github.com/JuliaLang/julia/pull/58131
    set_fn_max_args(f) = setfield!(typeof(f).name.mt, :max_args, fieldtype(Core.MethodTable, :max_args)(512), :monotonic)
else
    set_fn_max_args(f) = setfield!(typeof(f).name, :max_args, fieldtype(Core.TypeName, :max_args)(512), :monotonic)
end
set_fn_max_args(runtime_generic_fwd)
set_fn_max_args(runtime_generic_augfwd)
set_fn_max_args(runtime_generic_rev)
set_fn_max_args(runtime_iterate_fwd)
set_fn_max_args(runtime_iterate_augfwd)
set_fn_max_args(runtime_iterate_rev)
# for (N, Width) in Iterators.product(0:30, 1:10)
#     eval(func_runtime_generic_fwd(N, Width))
#     eval(func_runtime_generic_augfwd(N, Width))
#     eval(func_runtime_generic_rev(N, Width))
#     eval(func_runtime_iterate_fwd(N, Width))
#     eval(func_runtime_iterate_augfwd(N, Width))
#     eval(func_runtime_iterate_rev(N, Width))
# end

function generic_setup(
        orig,
        func,
        ReturnType,
        gutils,
        start,
        B::LLVM.IRBuilder,
        lookup,
        enzyme_ctx::EnzymeContext;
        sret = nothing,
        tape = nothing,
        firstconst = false,
        endcast = true,
        firstconst_after_tape = true,
        runtime_activity = true,
        strong_zero = true,
        # The value of a constant function to call, in place of an argument of `orig`.
        callee = nothing,
        # The index of the last argument of `orig` to pass.
        stop = lastindex(orig.arguments),
    )
    width = get_width(gutils)
    mode = get_mode(gutils)
    ops = @view orig.arguments[(start + firstconst):stop]
    ops_count = length(ops)

    T_int8 = LLVM.Int8Type()
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    ActivityList = LLVM.Value[]

    @assert ops_count != 0
    fill_val = unsafe_to_llvm(B, nothing)

    vals = LLVM.Value[]

    T_jlvalue = LLVM.StructType(LLVM.LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    if firstconst && !firstconst_after_tape
        val = new_from_original(gutils, orig.operands[start])
        if lookup
            val = lookup_value(gutils, val, B)
        end
        push!(vals, val)
    end

    if callee !== nothing
        push!(ActivityList, unsafe_to_llvm(B, false))
        push!(vals, callee)
        for _ in 1:width
            push!(vals, fill_val)
        end
    end

    for (i, op) in enumerate(ops)
        val = new_from_original(gutils, op)
        if lookup
            val = lookup_value(gutils, val, B)
        end

        push!(vals, val)

        inverted = nothing
        active = !is_constant_value(gutils, op)

        if !active
            push!(ActivityList, unsafe_to_llvm(B, false))
        else
            inverted = invert_pointer(gutils, op, B)
            if lookup
                inverted = lookup_value(gutils, inverted, B)
            end
            if get_runtime_activity(gutils)
                inv_0 = if width == 1
                    inverted
                else
                    extract_value!(B, inverted, 0)
                end
                push!(
                    ActivityList,
                    select!(
                        B,
                        icmp!(B, LLVM.IntPredicate.NE, val, inv_0),
                        unsafe_to_llvm(B, true),
                        unsafe_to_llvm(B, false),
                    ),
                )
            else
                push!(ActivityList, unsafe_to_llvm(B, true))
            end
        end

        for w in 1:width
            ev = fill_val
            if inverted !== nothing
                if width == 1
                    ev = inverted
                else
                    ev = extract_value!(B, inverted, w - 1)
                end
            end

            push!(vals, ev)
        end
    end
    @assert length(ActivityList) == ops_count + (callee !== nothing)

    if tape !== nothing
        if tape isa Vector
            for t in reverse(tape)
                pushfirst!(vals, t)
            end
        else
            pushfirst!(vals, tape)
        end
    else
        pushfirst!(vals, unsafe_to_llvm(B, Val(ReturnType)))
    end

    if firstconst && firstconst_after_tape
        val = new_from_original(gutils, orig.operands[start])
        if lookup
            val = lookup_value(gutils, val, B)
        end
        pushfirst!(vals, val)
    end

    if mode != API.DEM_ForwardMode
        uncacheable = get_uncacheable(gutils, orig)
        sret = false
        returnRoots = false

        ModifiedBetween = Bool[]
        if callee !== nothing
            push!(ModifiedBetween, false)
        end

        for idx in 1:(ops_count + firstconst)
            push!(ModifiedBetween, uncacheable[(start - 1) + idx] != 0)
        end
        if func == runtime_generic_rev
            pushfirst!(vals, unsafe_to_llvm(B, Val(get_atomic_add(gutils))))
        end
        pushfirst!(vals, unsafe_to_llvm(B, Val((ModifiedBetween...,))))
    end

    pushfirst!(vals, unsafe_to_llvm(B, Val(Int(width))))
    if strong_zero
        pushfirst!(vals, unsafe_to_llvm(B, Val(get_strong_zero(gutils))))
    end
    if runtime_activity
        pushfirst!(vals, unsafe_to_llvm(B, Val(get_runtime_activity(gutils))))
    end
    etup0 = emit_tuple!(B, ActivityList, enzyme_ctx)
    etup = emit_apply_type!(B, Base.Val, LLVM.Value[etup0], enzyme_ctx)
    if isa(etup, LLVM.Instruction)
        @assert length(collect(etup0.uses)) == 1
    end
    pushfirst!(vals, etup)

    pushfirst!(vals, unsafe_to_llvm(B, func))

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    for v in vals
        if v.value_type != T_prjlvalue
            if v.value_type isa LLVM.PointerType && v.value_type.addrspace == Tracked
                continue
            end
            throw(AssertionError("Illegal generic_setup, expected all arguments to by jlvaluet, found $(string(v)), within $(vals), orig=$(string(orig))"))
        end
    end

    cal = emit_apply_generic!(B, vals)

    debug_from_orig!(gutils, cal, orig)

    if tape === nothing && endcast
        llty = convert(LLVMType, ReturnType)
        cal = LLVM.addrspacecast!(B, cal, LLVM.PointerType(T_jlvalue, Derived))
        cal = LLVM.pointercast!(B, cal, LLVM.PointerType(llty, Derived))
    end

    return cal
end

function common_generic_fwd(offset, B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    shadow =
        (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) : nothing

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    width = get_width(gutils)

    sret = generic_setup(
        orig,
        runtime_generic_fwd,
        AnyArray(1 + Int(width)),
        gutils,
        offset,
        B,
        false,
        enzyme_ctx,
    ) #=start=#
    AT = LLVM.ArrayType(T_prjlvalue, 1 + Int(width))
    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    if unsafe_load(normalR) != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end
    return false
end

@register_fwd function generic_fwd(B, orig, gutils, normalR, shadowR)
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20
    @assert conv == 37
    common_generic_fwd(1, B, orig, gutils, normalR, shadowR)
end

function common_generic_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    shadow =
        (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) : nothing

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    width = get_width(gutils)
    sret = generic_setup(
        orig,
        runtime_generic_augfwd,
        AnyArray(2 + Int(width)),
        gutils,
        offset,
        B,
        false,
        enzyme_ctx,
    ) #=start=#
    AT = LLVM.ArrayType(T_prjlvalue, 2 + Int(width))

    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    tape = LLVM.load!(
        B,
        T_prjlvalue,
        LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1 + width)]),
    )
    unsafe_store!(tapeR, tape.ref)

    if normalR != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end
    return false
end

@register_aug function generic_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20

    if conv != 37
        emit_error(B, orig, "Unexpected calling conv, got $conv, for $(string(orig))")

        if !is_constant_value(gutils, orig)
            width = get_width(gutils)
            unsafe_store!(
                shadowR,
                UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))).ref,
            )
        end
        return false
    end

    common_generic_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

function common_generic_rev(offset, B, orig, gutils, tape)::Cvoid
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return nothing
    end

    @assert tape !== C_NULL
    width = get_width(gutils)
    generic_setup(orig, runtime_generic_rev, Nothing, gutils, offset, B, true, enzyme_ctx; tape) #=start=#
    return nothing
end

@register_rev function generic_rev(B, orig, gutils, tape)::Cvoid
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20

    if conv != 37
        emit_error(B, orig, "Unexpected calling conv, got $conv, for $(string(orig))")
        return nothing
    end

    common_generic_rev(1, B, orig, gutils, tape)
    return nothing
end

function common_apply_latest_fwd(offset, B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end
    mod = orig.parent.parent.parent

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    width = get_width(gutils)
    AT = LLVM.ArrayType(T_prjlvalue, 1 + Int(width))
    sret = generic_setup(
        orig,
        runtime_generic_fwd,
        AnyArray(1 + Int(width)),
        gutils,
        offset + 1,
        B,
        false,
        enzyme_ctx,
    ) #=start=#

    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    if unsafe_load(normalR) != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end

    return false
end

function common_apply_latest_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    width = get_width(gutils)
    AT = LLVM.ArrayType(T_prjlvalue, 2 + Int(width))
    # sret = generic_setup(orig, runtime_apply_latest_augfwd, AnyArray(2+Int(width)), gutils, #=start=#offset+1, ctx, B, false)
    sret = generic_setup(
        orig,
        runtime_generic_augfwd,
        AnyArray(2 + Int(width)),
        gutils,
        offset + 1,
        B,
        false,
        enzyme_ctx,
    ) #=start=#

    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    tape = LLVM.load!(
        B,
        T_prjlvalue,
        LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1 + width)]),
    )
    unsafe_store!(tapeR, tape.ref)

    if unsafe_load(normalR) != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end
    return false
end

function common_apply_latest_rev(offset, B, orig, gutils, tape)::Cvoid
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return nothing
    end
    if !is_constant_value(gutils, orig) || !is_constant_inst(gutils, orig)
        width = get_width(gutils)
        generic_setup(orig, runtime_generic_rev, Nothing, gutils, offset + 1, B, true, enzyme_ctx; tape) #=start=#
    end

    return nothing
end

@register_fwd function apply_latest_fwd(B, orig, gutils, normalR, shadowR)
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20
    @assert conv == 37

    common_apply_latest_fwd(1, B, orig, gutils, normalR, shadowR)
end

@register_aug function apply_latest_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20
    @assert conv == 37

    common_apply_latest_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function apply_latest_rev(B, orig, gutils, tape)
    conv = orig.callconv
    # https://github.com/JuliaLang/julia/blob/5162023b9b67265ddb0bbbc0f4bd6b225c429aa0/src/codegen_shared.h#L20
    @assert conv == 37

    common_apply_latest_rev(1, B, orig, gutils, tape)
    return nothing
end

# `invoke_in_world(world, f, args...)` (`_call_in_world` before Julia 1.12) is
# `_call_latest` with the world in front; the runtime-generic path calls `f`
# in the current world, as it does for `_call_latest`.
@register_fwd function invoke_in_world_fwd(B, orig, gutils, normalR, shadowR)
    @assert orig.callconv == 37
    return common_apply_latest_fwd(2, B, orig, gutils, normalR, shadowR)
end

@register_aug function invoke_in_world_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    @assert orig.callconv == 37
    return common_apply_latest_augfwd(2, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function invoke_in_world_rev(B, orig, gutils, tape)
    @assert orig.callconv == 37
    common_apply_latest_rev(2, B, orig, gutils, tape)
    return nothing
end

function common_apply_iterate_fwd(offset, B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    v, isiter = absint(orig.operands[offset + 1], enzyme_ctx)
    isiter = unbind(isiter)
    v2, istup = absint(orig.operands[offset + 2], enzyme_ctx)
    istup = unbind(istup)

    width = get_width(gutils)

    if v &&
            v2 &&
            isiter == Base.iterate &&
            istup == Base.tuple &&
            length(orig.operands) >= offset + 4 &&
            _all_passive_iterables(orig.arguments, offset + 3, enzyme_ctx)
        origops = orig.arguments
        shadowins =
            [invert_pointer(gutils, origops[i], B) for i in (offset + 3):length(origops)]
        shadowres = if width == 1
            newops = LLVM.Value[]
            newvals = API.CValueType[]
            for (i, v) in enumerate(origops)
                if i >= offset + 3
                    shadowin2 = shadowins[i - offset - 3 + 1]
                    push!(newops, shadowin2)
                    push!(newvals, API.VT_Shadow)
                else
                    push!(newops, new_from_original(gutils, v))
                    push!(newvals, API.VT_Primal)
                end
            end
            cal = call_samefunc_with_inverted_bundles!(
                B,
                gutils,
                orig,
                newops,
                newvals,
                false,
            ) #=lookup=#
            cal.callconv = orig.callconv
            cal
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for j in 1:width
                newops = LLVM.Value[]
                newvals = API.CValueType[]
                for (i, v) in enumerate(origops)
                    if i >= offset + 3
                        shadowin2 = extract_value!(B, shadowins[i - offset - 3 + 1], j - 1)
                        push!(newops, shadowin2)
                        push!(newvals, API.VT_Shadow)
                    else
                        push!(newops, new_from_original(gutils, v))
                        push!(newvals, API.VT_Primal)
                    end
                end
                cal = call_samefunc_with_inverted_bundles!(
                    B,
                    gutils,
                    orig,
                    newops,
                    newvals,
                    false,
                ) #=lookup=#
                cal.callconv = orig.callconv
                shadow = insert_value!(B, shadow, cal, j - 1)
            end
            shadow
        end

        unsafe_store!(shadowR, shadowres.ref)
        return false
    end

    if v && isiter == Base.iterate
        T_jlvalue = LLVM.StructType(LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

        sret = generic_setup(
            orig,
            runtime_iterate_fwd,
            AnyArray(1 + Int(width)),
            gutils,
            offset + 2,
            B,
            false,
            enzyme_ctx,
        ) #=start=#
        AT = LLVM.ArrayType(T_prjlvalue, 1 + Int(width))
        if unsafe_load(shadowR) != C_NULL
            if width == 1
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(1)],
                )
                shadow = LLVM.load!(B, T_prjlvalue, gep)
            else
                ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
                shadow = LLVM.UndefValue(ST)
                for i in 1:width
                    gep = LLVM.inbounds_gep!(
                        B,
                        AT,
                        sret,
                        [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                    )
                    ld = LLVM.load!(B, T_prjlvalue, gep)
                    shadow = insert_value!(B, shadow, ld, i - 1)
                end
            end
            unsafe_store!(shadowR, shadow.ref)
        end

        if unsafe_load(normalR) != C_NULL
            normal = LLVM.load!(
                B,
                T_prjlvalue,
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
            )
            unsafe_store!(normalR, normal.ref)
        else
            # Delete the primal code
            ni = new_from_original(gutils, orig)
            erase_with_placeholder(gutils, ni, orig)
        end
        return false
    end

    emit_error(
        B,
        orig,
        "Enzyme: Not yet implemented augmented forward for jl_f__apply_iterate " *
            string((v, v2, isiter, istup, length(orig.operands), offset + 4)),
    )

    return false
end

function common_apply_iterate_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    v, isiter = absint(orig.operands[offset + 1], enzyme_ctx)
    v2, istup = absint(orig.operands[offset + 2], enzyme_ctx)
    isiter = unbind(isiter)
    istup = unbind(istup)

    width = get_width(gutils)

    if v && isiter == Base.iterate
        T_jlvalue = LLVM.StructType(LLVMType[])
        T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

        sret = generic_setup(
            orig,
            runtime_iterate_augfwd,
            AnyArray(2 + Int(width)),
            gutils,
            offset + 2,
            B,
            false,
            enzyme_ctx,
        ) #=start=#
        AT = LLVM.ArrayType(T_prjlvalue, 2 + Int(width))

        if unsafe_load(shadowR) != C_NULL
            if width == 1
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(1)],
                )
                shadow = LLVM.load!(B, T_prjlvalue, gep)
            else
                ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
                shadow = LLVM.UndefValue(ST)
                for i in 1:width
                    gep = LLVM.inbounds_gep!(
                        B,
                        AT,
                        sret,
                        [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                    )
                    ld = LLVM.load!(B, T_prjlvalue, gep)
                    shadow = insert_value!(B, shadow, ld, i - 1)
                end
            end
            unsafe_store!(shadowR, shadow.ref)
        end

        tape = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(
                B,
                AT,
                sret,
                [LLVM.ConstantInt(0), LLVM.ConstantInt(1 + width)],
            ),
        )
        unsafe_store!(tapeR, tape.ref)

        if normalR != C_NULL
            normal = LLVM.load!(
                B,
                T_prjlvalue,
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
            )
            unsafe_store!(normalR, normal.ref)
        else
            # Delete the primal code
            ni = new_from_original(gutils, orig)
            erase_with_placeholder(gutils, ni, orig)
        end
        return false
        return false
    end

    emit_error(
        B,
        orig,
        "Enzyme: Not yet implemented augmented forward for jl_f__apply_iterate " *
            string((v, v2, isiter, istup, length(orig.operands), offset + 4)),
    )

    unsafe_store!(
        shadowR,
        UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))).ref,
    )
    return false
end

function common_apply_iterate_rev(offset, B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return nothing
    end

    @assert tape !== C_NULL
    width = get_width(gutils)
    generic_setup(orig, runtime_iterate_rev, Nothing, gutils, offset + 2, B, true, enzyme_ctx; tape) #=start=#
    return nothing
end

@register_fwd function apply_iterate_fwd(B, orig, gutils, normalR, shadowR)
    common_apply_iterate_fwd(1, B, orig, gutils, normalR, shadowR)
end

@register_aug function apply_iterate_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    common_apply_iterate_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function apply_iterate_rev(B, orig, gutils, tape)
    common_apply_iterate_rev(1, B, orig, gutils, tape)
    return nothing
end

function common_invoke_fwd(offset, B, orig, gutils, normalR, shadowR)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    width = get_width(gutils)
    sret = generic_setup(
        orig,
        runtime_generic_fwd,
        AnyArray(1 + Int(width)),
        gutils,
        offset + 1,
        B,
        false,
        enzyme_ctx,
    ) #=start=#
    AT = LLVM.ArrayType(T_prjlvalue, 1 + Int(width))

    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    if unsafe_load(normalR) != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end

    return false
end

function common_invoke_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        get_mode(gutils),
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return true
    end
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    shadow =
        (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) : nothing

    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)

    conv = orig.callconv

    width = get_width(gutils)
    sret = generic_setup(
        orig,
        runtime_generic_augfwd,
        AnyArray(2 + Int(width)),
        gutils,
        offset + 1,
        B,
        false,
        enzyme_ctx,
    ) #=start=#
    AT = LLVM.ArrayType(T_prjlvalue, 2 + Int(width))

    if unsafe_load(shadowR) != C_NULL
        if width == 1
            gep =
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1)])
            shadow = LLVM.load!(B, T_prjlvalue, gep)
        else
            ST = LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type))
            shadow = LLVM.UndefValue(ST)
            for i in 1:width
                gep = LLVM.inbounds_gep!(
                    B,
                    AT,
                    sret,
                    [LLVM.ConstantInt(0), LLVM.ConstantInt(i)],
                )
                ld = LLVM.load!(B, T_prjlvalue, gep)
                shadow = insert_value!(B, shadow, ld, i - 1)
            end
        end
        unsafe_store!(shadowR, shadow.ref)
    end

    tape = LLVM.load!(
        B,
        T_prjlvalue,
        LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1 + width)]),
    )
    unsafe_store!(tapeR, tape.ref)

    if unsafe_load(normalR) != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    else
        # Delete the primal code
        ni = new_from_original(gutils, orig)
        erase_with_placeholder(gutils, ni, orig)
    end

    return false
end

function common_invoke_rev(offset, B, orig, gutils, tape)
    enzyme_ctx = enzyme_context()
    needsShadowP = Ref{UInt8}(0)
    needsPrimalP = Ref{UInt8}(0)
    activep = API.EnzymeGradientUtilsGetReturnDiffeType(
        gutils,
        orig,
        needsPrimalP,
        needsShadowP,
        API.DEM_ReverseModePrimal,
    )

    if (is_constant_value(gutils, orig) || needsShadowP[] == 0) &&
            is_constant_inst(gutils, orig)
        return nothing
    end

    width = get_width(gutils)
    generic_setup(orig, runtime_generic_rev, Nothing, gutils, offset + 1, B, true, enzyme_ctx; tape) #=start=#

    return nothing
end

@register_fwd function invoke_fwd(B, orig, gutils, normalR, shadowR)
    common_invoke_fwd(1, B, orig, gutils, normalR, shadowR)
end

@register_aug function invoke_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    common_invoke_augfwd(1, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function invoke_rev(B, orig, gutils, tape)
    common_invoke_rev(1, B, orig, gutils, tape)
    return nothing
end
