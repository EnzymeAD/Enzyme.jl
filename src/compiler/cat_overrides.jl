# Type-stable head-tail tuple-recursive overrides for Base's heterogeneous-tuple
# concatenation routines (`_typed_vcat!`, `_typed_vcat`, `_typed_hcat`, `_typed_hvncat*`,
# `hvncat_fill!`). Base iterates these tuples with a runtime index `A[k]`, which produces
# a boxed `Union` element and triggers flow-insensitive type-analysis conflicts whenever
# the concatenated array types (e.g. `SubArray` and `Array`) have differing field layouts.
#
# Each redirect target in `abstract_call_known` must be an `@inline` forwarding shim so
# Julia's inliner replaces the caller's `Expr(:call, Base._typed_..., ...)` rather than
# emitting an invalid `Expr(:invoke, mi_override, Base._typed_..., ...)`. Unpacking
# tuples into varargs at the shim boundary also keeps active and constant arguments in
# separate SSA arguments instead of a shared tuple alloca.

function is_heterogeneous_concrete_tuple(@nospecialize(T))::Bool
    T isa DataType || return false
    T <: Tuple || return false
    Base.isconcretetype(T) || return false
    params = T.parameters
    n = length(params)
    n >= 2 || return false
    p1 = params[1]
    for i in 2:n
        if params[i] !== p1
            return true
        end
    end
    return false
end

function tuple_params_all_subtype(params::Core.SimpleVector, @nospecialize(S::Type))::Bool
    for i in 1:length(params)
        params[i] <: S || return false
    end
    return true
end

function tuple_params_any_subtype(params::Core.SimpleVector, @nospecialize(S::Type))::Bool
    for i in 1:length(params)
        params[i] <: S && return true
    end
    return false
end

function is_heterogeneous_concrete_varargs(argtypes::Vector{Any}, start_idx::Int)::Bool
    n = length(argtypes)
    n >= start_idx + 1 || return false
    first_t = nothing
    heterogeneous = false
    for i in start_idx:n
        at = argtypes[i]
        Core.Compiler.isvarargtype(at) && return false
        T = widenconst(at)
        (T isa DataType && Base.isconcretetype(T)) || return false
        if first_t === nothing
            first_t = T
        elseif T !== first_t
            heterogeneous = true
        end
    end
    return heterogeneous
end

function varargs_all_subtype(argtypes::Vector{Any}, start_idx::Int, @nospecialize(S::Type))::Bool
    for i in start_idx:length(argtypes)
        widenconst(argtypes[i]) <: S || return false
    end
    return true
end

function _override_typed_vcat_loop!(a::AbstractVector, pos::Int)
    return a
end
function _override_typed_vcat_loop!(a::AbstractVector, pos::Int, Vk, rest...)
    p1 = pos + Int(length(Vk))::Int - 1
    a[pos:p1] = Vk
    return _override_typed_vcat_loop!(a, p1 + 1, rest...)
end
@inline override_typed_vcat!(a::AbstractVector, V::Tuple) = _override_typed_vcat_loop!(a, 1, V...)

@inline _tuple_sum_size1() = 0
@inline _tuple_sum_size1(A, rest...) = Int(size(A, 1))::Int + _tuple_sum_size1(rest...)

@inline _tuple_check_size2(ncols::Int) = true
@inline _tuple_check_size2(ncols::Int, A, rest...) =
    (size(A, 2) == ncols) && _tuple_check_size2(ncols, rest...)

function _override_typed_vcat_mat_loop!(B, pos::Int)
    return B
end
function _override_typed_vcat_mat_loop!(B, pos::Int, Ak, rest...)
    p1 = pos + Int(size(Ak, 1))::Int - 1
    B[pos:p1, :] = Ak
    return _override_typed_vcat_mat_loop!(B, p1 + 1, rest...)
end

@inline override_typed_vcat(::Type{T}, A::Tuple) where {T} = _override_typed_vcat_impl(T, A...)

function _override_typed_vcat_impl(::Type{T}, A1, rest...) where {T}
    nrows = _tuple_sum_size1(A1, rest...)
    ncols = size(A1, 2)
    if !_tuple_check_size2(ncols, rest...)
        throw(DimensionMismatch("number of columns of each array must match (got $(map(x -> size(x, 2), (A1, rest...))))"))
    end
    B = similar(A1, T, nrows, ncols)
    return _override_typed_vcat_mat_loop!(B, 1, A1, rest...)
end

@inline _tuple_check_size1(nrows::Int) = true
@inline _tuple_check_size1(nrows::Int, A, rest...) =
    (size(A, 1) == nrows) && _tuple_check_size1(nrows, rest...)

@inline _tuple_sum_hcat_cols() = 0
@inline function _tuple_sum_hcat_cols(Aj, rest...)
    c = ndims(Aj) == 2 ? size(Aj, 2) : 1
    return c + _tuple_sum_hcat_cols(rest...)
end

@inline _tuple_all_arrays() = true
@inline _tuple_all_arrays(A, rest...) = (A isa Array) && _tuple_all_arrays(rest...)

function _override_typed_hcat_dense!(B, pos::Int)
    return B
end
function _override_typed_hcat_dense!(B, pos::Int, Ak, rest...)
    n = length(Ak)
    copyto!(B, pos, Ak, 1, n)
    return _override_typed_hcat_dense!(B, pos + n, rest...)
end

function _override_typed_hcat_loop!(B, pos::Int)
    return B
end
function _override_typed_hcat_loop!(B, pos::Int, Ak, rest...)
    p1 = pos + (Ak isa AbstractMatrix ? size(Ak, 2) : 1) - 1
    B[:, pos:p1] = Ak
    return _override_typed_hcat_loop!(B, p1 + 1, rest...)
end

@inline override_typed_hcat(::Type{T}, A::Tuple) where {T} = _override_typed_hcat_impl(T, A...)

function _override_typed_hcat_impl(::Type{T}, A1, rest...) where {T}
    nrows = size(A1, 1)
    if !_tuple_check_size1(nrows, rest...)
        throw(DimensionMismatch("number of rows of each array must match (got $(map(x -> size(x, 1), (A1, rest...))))"))
    end
    ncols = _tuple_sum_hcat_cols(A1, rest...)
    B = similar(A1, T, nrows, ncols)
    if _tuple_all_arrays(A1, rest...)
        return _override_typed_hcat_dense!(B, 1, A1, rest...)
    else
        return _override_typed_hcat_loop!(B, 1, A1, rest...)
    end
end

@inline _tuple_cat_sizes(::Val{N}) where {N} = ()
@inline _tuple_cat_sizes(::Val{N}, a, rest...) where {N} =
    (ntuple(d -> Base.cat_size(a, d), Val(N)), _tuple_cat_sizes(Val(N), rest...)...)

@inline _tuple_cat_lengths() = ()
@inline _tuple_cat_lengths(a, rest...) =
    (Base.cat_length(a), _tuple_cat_lengths(rest...)...)

@inline _tuple_max_cat_ndims() = 0
@inline _tuple_max_cat_ndims(a, rest...) =
    max(Base.cat_ndims(a), _tuple_max_cat_ndims(rest...))

@inline _tuple_all_abstract_arrays() = true
@inline _tuple_all_abstract_arrays(a, rest...) =
    (a isa AbstractArray) && _tuple_all_abstract_arrays(rest...)

function _override_hvncat_fill_loop!(
        A::AbstractArray{T, N},
        offsets::Vector{Int},
        inneroffsets::Vector{Int},
        outdimsprod::NTuple{N, Int},
        d1::Int,
        d2::Int,
    ) where {T, N}
    return nothing
end

function _override_hvncat_fill_loop!(
        A::AbstractArray{T, N},
        offsets::Vector{Int},
        inneroffsets::Vector{Int},
        outdimsprod::NTuple{N, Int},
        d1::Int,
        d2::Int,
        a,
        rest...,
    ) where {T, N}
    startindex = CartesianIndex(ntuple(i -> offsets[i] + 1, Val(N)))
    if isa(a, AbstractArray)
        if !isempty(a)
            if length(a) > 4
                endindex = CartesianIndex(ntuple(i -> offsets[i] + Base.cat_size(a, i), Val(N)))
                @inbounds A[startindex:endindex] = a
            else
                for ai in a
                    @inbounds Ai = Base.hvncat_calcindex(offsets, inneroffsets, outdimsprod, N)
                    @inbounds A[Ai] = ai
                    @inbounds for j in 1:N
                        inneroffsets[j] += 1
                        inneroffsets[j] < Base.cat_size(a, j) && break
                        inneroffsets[j] = 0
                    end
                end
            end
        end
    else
        @inbounds A[startindex] = a
    end

    @inbounds for k in 1:N
        i = k == 1 ? d1 : (k == 2 ? d2 : k)
        offsets[i] += Base.cat_size(a, i)
        offsets[i] < Base.cat_size(A, i) && break
        offsets[i] = 0
    end
    return _override_hvncat_fill_loop!(A, offsets, inneroffsets, outdimsprod, d1, d2, rest...)
end

@inline override_hvncat_fill!(
    A::AbstractArray{T, N},
    scratch1::Vector{Int},
    scratch2::Vector{Int},
    d1::Int,
    d2::Int,
    as::Tuple,
) where {T, N} = _override_hvncat_fill_impl!(A, scratch1, scratch2, d1, d2, as...)

function _override_hvncat_fill_impl!(
        A::AbstractArray{T, N},
        scratch1::Vector{Int},
        scratch2::Vector{Int},
        d1::Int,
        d2::Int,
        as...,
    ) where {T, N}
    N > 1 || throw(ArgumentError("dimensions of the destination array must be at least 2"))
    length(scratch1) == length(scratch2) == N ||
        throw(ArgumentError("scratch vectors must have as many elements as the destination array has dimensions"))
    0 < d1 < 3 && 0 < d2 < 3 && d1 != d2 ||
        throw(ArgumentError("d1 and d2 must be either 1 or 2, exclusive."))
    outdimsprod = cumprod(size(A))
    return _override_hvncat_fill_loop!(A, scratch1, scratch2, outdimsprod, d1, d2, as...)
end

@inline override_typed_hvncat_dims(::Type{T}, dims::NTuple{N, Int}, row_first::Bool, as::Tuple) where {T, N} =
    _override_typed_hvncat_dims_impl(T, dims, row_first, as...)

function _override_typed_hvncat_dims_impl(::Type{T}, dims::NTuple{N, Int}, row_first::Bool, a1, rest...) where {T, N}
    all(>(0), dims) ||
        throw(ArgumentError("`dims` argument must contain positive integers"))

    d1 = row_first ? 2 : 1
    d2 = row_first ? 1 : 2

    sizes = _tuple_cat_sizes(Val(N), a1, rest...)
    lens = _tuple_cat_lengths(a1, rest...)
    outdims = zeros(Int, N)

    d = findfirst(>(1), dims)
    if d !== nothing
        if row_first && d < 3
            d = d == 1 ? 2 : 1
        end
        nblocks = length(sizes) ÷ dims[d]
        for b in 1:nblocks
            offset = (b - 1) * dims[d]
            startelementi = offset + 1
            for i in offset .+ (2:dims[d])
                for dd in 1:N
                    dd == d && continue
                    if sizes[startelementi][dd] != sizes[i][dd]
                        throw(DimensionMismatch("incompatible shape in element $i"))
                    end
                end
            end
        end
    end

    for i in 1:dims[d1]
        outdims[d1] += sizes[i][d1]
    end

    first_dim_zero = outdims[d1] == 0
    if first_dim_zero
        outdims[d1] = dims[d1]
    end

    currentdims = zeros(Int, N)
    blockcount = 0
    elementcount = 0
    for i in eachindex(sizes)
        elementcount += lens[i]
        currentdims[d1] += first_dim_zero ? 1 : sizes[i][d1]
        if currentdims[d1] == outdims[d1]
            currentdims[d1] = 0
            for k in 2:N
                dd = k == 2 ? d2 : k
                currentdims[dd] += sizes[i][dd]
                if outdims[dd] == 0
                    blockcount += 1
                    if blockcount == dims[dd]
                        outdims[dd] = currentdims[dd]
                        currentdims[dd] = 0
                        blockcount = 0
                    else
                        break
                    end
                else
                    if currentdims[dd] == outdims[dd]
                        currentdims[dd] = 0
                    elseif currentdims[dd] < outdims[dd]
                        break
                    else
                        throw(DimensionMismatch("argument $i has too many elements along axis $dd"))
                    end
                end
            end
        elseif currentdims[d1] > outdims[d1]
            throw(DimensionMismatch("argument $i has too many elements along axis $d1"))
        end
    end
    if first_dim_zero
        outdims[d1] = 0
    end

    outlen = prod(outdims)
    elementcount == outlen ||
        throw(DimensionMismatch("mismatched number of elements; expected $(outlen), got $(elementcount)"))

    A = Base.cat_similar(a1, T, ntuple(i -> outdims[i], Val(N)))
    outdims .= 0
    _override_hvncat_fill_impl!(A, currentdims, outdims, d1, d2, a1, rest...)
    return A
end

@inline override_typed_hvncat_shape(::Type{T}, shape::NTuple{N, Tuple}, row_first, as::Tuple) where {T, N} =
    _override_typed_hvncat_shape_impl(T, shape, row_first, as...)

function _override_typed_hvncat_shape_impl(::Type{T}, shape::NTuple{N, Tuple}, row_first, a1, rest...) where {T, N}
    all(>(0), tuple((shape...)...)) ||
        throw(ArgumentError("`shape` argument must consist of positive integers"))

    d1 = row_first ? 2 : 1
    d2 = row_first ? 1 : 2

    shapev = collect(shape)
    all(!isempty, shapev) ||
        throw(ArgumentError("each level of `shape` argument must have at least one value"))
    length(shapev[end]) == 1 ||
        throw(ArgumentError("last level of shape must contain only one integer"))
    shapelength = shapev[end][1]
    sizes = _tuple_cat_sizes(Val(N), a1, rest...)
    lens = _tuple_cat_lengths(a1, rest...)
    lengthas = length(sizes)
    shapelength == lengthas ||
        throw(ArgumentError("number of elements does not match shape; expected $(shapelength), got $lengthas"))

    nd = max(N, Base.cat_ndims(a1))
    outdims = fill(-1, nd)
    currentdims = zeros(Int, nd)
    blockcounts = zeros(Int, nd)
    shapepos = ones(Int, nd)

    elementcount = 0
    for i in eachindex(sizes)
        elementcount += lens[i]
        wasstartblock = false
        for d in 1:N
            ad = (d < 3 && row_first) ? (d == 1 ? 2 : 1) : d
            dsize = sizes[i][ad]
            blockcounts[d] += 1

            if d == 1 || i == 1 || wasstartblock
                currentdims[d] += dsize
            elseif dsize != sizes[i - 1][ad]
                throw(DimensionMismatch("argument $i has a mismatched number of elements along axis $ad; expected $(sizes[i - 1][ad]), got $dsize"))
            end

            wasstartblock = blockcounts[d] == 1

            isendblock = blockcounts[d] == shapev[d][shapepos[d]]
            if isendblock
                if outdims[d] == -1
                    outdims[d] = currentdims[d]
                elseif outdims[d] != currentdims[d]
                    throw(DimensionMismatch("argument $i has a mismatched number of elements along axis $ad; expected $(abs(outdims[d] - (currentdims[d] - dsize))), got $dsize"))
                end
                currentdims[d] = 0
                blockcounts[d] = 0
                shapepos[d] += 1
                d > 1 && (
                    blockcounts[d - 1] == 0 ||
                        throw(DimensionMismatch("shape in level $d is inconsistent; level counts must nest evenly into each other"))
                )
            end
        end
    end

    outlen = prod(outdims)
    elementcount == outlen ||
        throw(ArgumentError("mismatched number of elements; expected $(outlen), got $(elementcount)"))

    if row_first
        outdims[1], outdims[2] = outdims[2], outdims[1]
    end

    A = Base.cat_similar(a1, T, ntuple(i -> outdims[i], nd))
    if !any(iszero, outdims)
        _override_hvncat_fill_impl!(A, currentdims, blockcounts, d1, d2, a1, rest...)
    end
    return A
end

@inline _tuple_hvncat_val_linear_ok(::Val{N}) where {N} = true
@inline function _tuple_hvncat_val_linear_ok(::Val{N}, a, rest...) where {N}
    ok = ndims(a) <= N || all(x -> size(a, x) == 1, (N + 1):ndims(a))
    return ok && _tuple_hvncat_val_linear_ok(Val(N), rest...)
end

function _override_hvncat_val_copy_arrays!(A, k::Int)
    return A
end
function _override_hvncat_val_copy_arrays!(A, k::Int, a, rest...)
    for i in eachindex(a)
        A[k] = a[i]
        k += 1
    end
    return _override_hvncat_val_copy_arrays!(A, k, rest...)
end

function _override_hvncat_val_copy_mixed!(A, k::Int)
    return A
end
function _override_hvncat_val_copy_mixed!(A, k::Int, a, rest...)
    if a isa AbstractArray
        lena = length(a)
        copyto!(A, k, a, 1, lena)
        k += lena
    else
        A[k] = a
        k += 1
    end
    return _override_hvncat_val_copy_mixed!(A, k, rest...)
end

@inline override_typed_hvncat(::Type{T}, dims::NTuple{N, Int}, row_first::Bool, as...) where {T, N} =
    _override_typed_hvncat_dims_entry(T, dims, row_first, as...)

function _override_typed_hvncat_dims_entry(::Type{T}, dims::NTuple{N, Int}, row_first::Bool, as...) where {T, N}
    nd = max(_tuple_max_cat_ndims(as...), N)
    return _override_typed_hvncat_dims_impl(T, (dims..., ntuple(Returns(1), nd - N)...), row_first, as...)
end

@inline override_typed_hvncat(::Type{T}, shape::NTuple{N, Tuple}, row_first::Bool, as...) where {T, N} =
    _override_typed_hvncat_shape_entry(T, shape, row_first, as...)

function _override_typed_hvncat_shape_entry(::Type{T}, shape::NTuple{N, Tuple}, row_first::Bool, as...) where {T, N}
    nd = max(_tuple_max_cat_ndims(as...), N)
    return _override_typed_hvncat_shape_impl(T, (shape..., ntuple(Returns(shape[end]), nd - N)...), row_first, as...)
end

@inline override_typed_hvncat(::Type{T}, ::Val{N}, as...) where {T, N} =
    _override_typed_hvncat_val_impl(T, Val(N), as...)

function _override_typed_hvncat_val_impl(::Type{T}, ::Val{N}, a1, rest...) where {T, N}
    N < 0 &&
        throw(ArgumentError("concatenation dimension must be non-negative"))
    if _tuple_all_abstract_arrays(a1, rest...)
        if !_tuple_hvncat_val_linear_ok(Val(N), a1, rest...)
            return _override_typed_hvncat_dims_entry(T, (ntuple(Returns(1), Val(N - 1))..., 1 + length(rest), 1), false, a1, rest...)
        end
        nd = max(N, _tuple_max_cat_ndims(a1, rest...))
        sizes = _tuple_cat_sizes(Val(N), a1, rest...)
        Ndim = 0
        for i in eachindex(sizes)
            Ndim += sizes[i][N]
            for d in 1:(N - 1)
                sizes[1][d] == sizes[i][d] ||
                    throw(DimensionMismatch("mismatched size along axis $d in element $i"))
            end
        end
        A = Base.cat_similar(a1, T, (ntuple(d -> size(a1, d), Val(N - 1))..., Ndim, ntuple(Returns(1), nd - N)...))
        return _override_hvncat_val_copy_arrays!(A, 1, a1, rest...)
    else
        nd = max(N, _tuple_max_cat_ndims(a1, rest...))
        sizes = _tuple_cat_sizes(Val(N), a1, rest...)
        Ndim = 0
        for i in eachindex(sizes)
            Ndim += sizes[i][N]
            for d in 1:(N - 1)
                sizes[i][d] == 1 ||
                    throw(DimensionMismatch("all dimensions of element $i other than $N must be of length 1"))
            end
        end
        A = Array{T, nd}(undef, ntuple(Returns(1), Val(N - 1))..., Ndim, ntuple(Returns(1), nd - N)...)
        return _override_hvncat_val_copy_mixed!(A, 1, a1, rest...)
    end
end

@static if VERSION < v"1.12-"
    function _override_typed_hvcat_fill!(
            out,
            rows::Tuple{Vararg{Int}},
            nc::Int,
            row_idx::Int,
            col_in_row::Int,
            r::Int,
            c::Int,
            szi::Int,
        )
        while row_idx <= length(rows) && rows[row_idx] == 0
            nc == 0 || throw(DimensionMismatch("block row $(row_idx) has mismatched number of columns (expected $nc, got 0)"))
            row_idx += 1
        end
        row_idx <= length(rows) && throw(BoundsError(rows, row_idx))
        return out
    end

    function _override_typed_hvcat_fill!(
            out,
            rows::Tuple{Vararg{Int}},
            nc::Int,
            row_idx::Int,
            col_in_row::Int,
            r::Int,
            c::Int,
            szi::Int,
            Aj,
            rest...,
        )
        while row_idx <= length(rows) && rows[row_idx] == 0
            nc == 0 || throw(DimensionMismatch("block row $(row_idx) has mismatched number of columns (expected $nc, got 0)"))
            row_idx += 1
        end
        row_idx > length(rows) && return out
        if col_in_row == 1
            szi = size(Aj, 1)
        elseif size(Aj, 1) != szi
            throw(DimensionMismatch("mismatched height in block row $(row_idx) (expected $szi, got $(size(Aj, 1)))"))
        end
        szj = size(Aj, 2)
        if c - 1 + szj > nc
            throw(DimensionMismatch("block row $(row_idx) has mismatched number of columns (expected $nc, got $(c - 1 + szj))"))
        end
        out[r:(r - 1 + szi), c:(c - 1 + szj)] = Aj
        c += szj
        if col_in_row == rows[row_idx]
            if c != nc + 1
                throw(DimensionMismatch("block row $(row_idx) has mismatched number of columns (expected $nc, got $(c - 1))"))
            end
            return _override_typed_hvcat_fill!(out, rows, nc, row_idx + 1, 1, r + szi, 1, 0, rest...)
        else
            return _override_typed_hvcat_fill!(out, rows, nc, row_idx, col_in_row + 1, r, c, szi, rest...)
        end
    end

    @inline override_typed_hvcat_pre112(::Type{T}, rows::Tuple{Vararg{Int}}, as...) where {T} =
        _override_typed_hvcat_pre112_impl(T, rows, as...)

    function _override_typed_hvcat_pre112_impl(::Type{T}, rows::Tuple{Vararg{Int}}, a1, rest...) where {T}
        nbr = length(rows)
        sizes = _tuple_cat_sizes(Val(2), a1, rest...)
        nc = 0
        for i in 1:rows[1]
            nc += sizes[i][2]
        end
        nr = 0
        a = 1
        for i in 1:nbr
            nr += sizes[a][1]
            a += rows[i]
        end
        out = similar(a1, T, nr, nc)
        return _override_typed_hvcat_fill!(out, rows, nc, 1, 1, 1, 1, 0, a1, rest...)
    end
end

function cat_override_kind(@nospecialize(f), argtypes::Vector{Any})::Int
    if f === Base._typed_vcat! && length(argtypes) == 3 &&
            widenconst(argtypes[2]) <: AbstractVector
        Vt = widenconst(argtypes[3])
        if is_heterogeneous_concrete_tuple(Vt) && tuple_params_all_subtype(Vt.parameters, AbstractVector)
            return 1
        end
    elseif f === Base._typed_vcat && length(argtypes) == 3 &&
            widenconst(argtypes[2]) <: Type
        At = widenconst(argtypes[3])
        if is_heterogeneous_concrete_tuple(At) &&
                tuple_params_all_subtype(At.parameters, AbstractVecOrMat) &&
                tuple_params_any_subtype(At.parameters, AbstractMatrix)
            return 2
        end
    elseif f === Base._typed_hcat && length(argtypes) == 3 &&
            widenconst(argtypes[2]) <: Type
        At = widenconst(argtypes[3])
        if is_heterogeneous_concrete_tuple(At) && tuple_params_all_subtype(At.parameters, AbstractVecOrMat)
            return 3
        end
    elseif f === Base._typed_hvncat_dims && length(argtypes) == 5 &&
            widenconst(argtypes[2]) <: Type &&
            widenconst(argtypes[4]) === Bool &&
            is_heterogeneous_concrete_tuple(widenconst(argtypes[5]))
        t3 = widenconst(argtypes[3])
        if t3 isa DataType && Base.isconcretetype(t3) && t3 <: Tuple{Vararg{Int}} &&
                length(t3.parameters) >= 2
            return 4
        end
    elseif f === Base._typed_hvncat_shape && length(argtypes) == 5 &&
            widenconst(argtypes[2]) <: Type &&
            is_heterogeneous_concrete_tuple(widenconst(argtypes[5]))
        t3 = widenconst(argtypes[3])
        if t3 isa DataType && Base.isconcretetype(t3) && t3 <: Tuple{Vararg{Tuple}} &&
                length(t3.parameters) >= 2
            return 5
        end
    elseif f === Base.hvncat_fill! && length(argtypes) == 7 &&
            widenconst(argtypes[2]) <: AbstractArray &&
            widenconst(argtypes[3]) === Vector{Int} &&
            widenconst(argtypes[4]) === Vector{Int} &&
            widenconst(argtypes[5]) === Int &&
            widenconst(argtypes[6]) === Int &&
            is_heterogeneous_concrete_tuple(widenconst(argtypes[7]))
        return 6
    elseif f === Base._typed_hvncat && length(argtypes) >= 5 && widenconst(argtypes[2]) <: Type
        t3 = widenconst(argtypes[3])
        if t3 isa DataType && Base.isconcretetype(t3)
            if t3 <: Tuple{Vararg{Int}} && length(t3.parameters) >= 2 &&
                    length(argtypes) >= 6 && widenconst(argtypes[4]) === Bool &&
                    is_heterogeneous_concrete_varargs(argtypes, 5) &&
                    !varargs_all_subtype(argtypes, 5, Number)
                return 7
            elseif t3 <: Tuple{Vararg{Tuple}} && length(t3.parameters) >= 2 &&
                    length(argtypes) >= 6 && widenconst(argtypes[4]) === Bool &&
                    is_heterogeneous_concrete_varargs(argtypes, 5)
                return 7
            elseif t3 <: Val && length(t3.parameters) == 1
                p1 = t3.parameters[1]
                if p1 isa Int && p1 > 0 &&
                        is_heterogeneous_concrete_varargs(argtypes, 4) &&
                        !varargs_all_subtype(argtypes, 4, Number)
                    return 7
                end
            end
        end
    end
    @static if VERSION < v"1.12-"
        if f === Base.typed_hvcat && length(argtypes) >= 5 && widenconst(argtypes[2]) <: Type
            t3 = widenconst(argtypes[3])
            if t3 isa DataType && Base.isconcretetype(t3) && t3 <: Tuple{Vararg{Int}} &&
                    length(t3.parameters) >= 1 &&
                    is_heterogeneous_concrete_varargs(argtypes, 4) &&
                    varargs_all_subtype(argtypes, 4, AbstractVecOrMat)
                return 8
            end
        end
    end
    return 0
end

@inline function _call_cat_override(
        interp::EnzymeInterpreter{Handler},
        fn::F,
        fexpr,
        fargs::Union{Nothing, Vector{Any}},
        argtypes::Vector{Any},
        si::StmtInfo,
        @nospecialize(vtypes),
        sv::AbsIntState,
        max_methods::Int,
    ) where {Handler, F}
    arginfo2 = ArgInfo(
        fargs isa Nothing ? nothing : [fexpr, fargs[2:end]...],
        [Core.Const(fn), argtypes[2:end]...],
    )
    return invoke_abstract_call_known(interp, fn, arginfo2, si, vtypes, sv, max_methods)
end

@inline function invoke_cat_override(
        kind::Int,
        interp::EnzymeInterpreter{Handler},
        fargs::Union{Nothing, Vector{Any}},
        argtypes::Vector{Any},
        si::StmtInfo,
        @nospecialize(vtypes),
        sv::AbsIntState,
        max_methods::Int,
    ) where {Handler}
    if kind == 1
        return _call_cat_override(interp, override_typed_vcat!, :(Enzyme.Compiler.Interpreter.override_typed_vcat!), fargs, argtypes, si, vtypes, sv, max_methods)
    elseif kind == 2
        return _call_cat_override(interp, override_typed_vcat, :(Enzyme.Compiler.Interpreter.override_typed_vcat), fargs, argtypes, si, vtypes, sv, max_methods)
    elseif kind == 3
        return _call_cat_override(interp, override_typed_hcat, :(Enzyme.Compiler.Interpreter.override_typed_hcat), fargs, argtypes, si, vtypes, sv, max_methods)
    elseif kind == 4
        return _call_cat_override(interp, override_typed_hvncat_dims, :(Enzyme.Compiler.Interpreter.override_typed_hvncat_dims), fargs, argtypes, si, vtypes, sv, max_methods)
    elseif kind == 5
        return _call_cat_override(interp, override_typed_hvncat_shape, :(Enzyme.Compiler.Interpreter.override_typed_hvncat_shape), fargs, argtypes, si, vtypes, sv, max_methods)
    elseif kind == 6
        return _call_cat_override(interp, override_hvncat_fill!, :(Enzyme.Compiler.Interpreter.override_hvncat_fill!), fargs, argtypes, si, vtypes, sv, max_methods)
    elseif kind == 7
        return _call_cat_override(interp, override_typed_hvncat, :(Enzyme.Compiler.Interpreter.override_typed_hvncat), fargs, argtypes, si, vtypes, sv, max_methods)
    else
        @static if VERSION < v"1.12-"
            return _call_cat_override(interp, override_typed_hvcat_pre112, :(Enzyme.Compiler.Interpreter.override_typed_hvcat_pre112), fargs, argtypes, si, vtypes, sv, max_methods)
        else
            return _call_cat_override(interp, override_typed_hvncat, :(Enzyme.Compiler.Interpreter.override_typed_hvncat), fargs, argtypes, si, vtypes, sv, max_methods)
        end
    end
end
