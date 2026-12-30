module EnzymeSpecialFunctionsExt

using SpecialFunctions
using Enzyme

function __init__()
    Enzyme.Compiler.known_ops[typeof(SpecialFunctions._logabsgamma)] = (:logabsgamma, 1, (:digamma, typeof(SpecialFunctions.digamma)))
    Enzyme.Compiler.known_ops[typeof(SpecialFunctions._gamma)] = (:tgamma, 1, (:digamma, typeof(SpecialFunctions.digamma)))
    Enzyme.Compiler.known_ops[typeof(SpecialFunctions._gamma_inc)] = (:gamma_inc_jl, 3, nothing)
    Enzyme.Compiler.known_fn_implementations[:digamma] = (typeof(SpecialFunctions.digamma), 1)
    Enzyme.Compiler.known_fn_implementations[:gamma_inc_da] = (typeof(_gamma_inc_dP_da), 2)
    Enzyme.Compiler.known_fn_implementations[:gamma_inc_dx] = (typeof(_gamma_inc_dP_dx), 2)
    Enzyme.Compiler.cmplx_known_ops[typeof(SpecialFunctions.bessely)] = (:cmplx_yn, 2, nothing)
    Enzyme.Compiler.cmplx_known_ops[typeof(SpecialFunctions.besseli)] = (:cmplx_in, 2, nothing)
    Enzyme.Compiler.cmplx_known_ops[typeof(SpecialFunctions.besselj)] = (:cmplx_jn, 2, nothing)
    return Enzyme.Compiler.cmplx_known_ops[typeof(SpecialFunctions.besselk)] = (:cmplx_kn, 2, nothing)
end

# Exponentially scaled Bessel functions (x/ref: https://github.com/EnzymeAD/Enzyme.jl/issues/2880)
# besselix(nu, x) = besseli(nu, x) * exp(-abs(x)) for real x, hence the extra -sign(x)*Ω term.
EnzymeRules.@easy_rule(
    SpecialFunctions.besselix(nu::Real, x::Real),
    (@Constant, (SpecialFunctions.besselix(nu - 1, x) + SpecialFunctions.besselix(nu + 1, x)) / 2 - sign(x) * Ω),
)

# besseljx(nu, x) = besselj(nu, x) * exp(-abs(imag(x))), so the scaling is constant for real x.
EnzymeRules.@easy_rule(
    SpecialFunctions.besseljx(nu::Real, x::Real),
    (@Constant, (SpecialFunctions.besseljx(nu - 1, x) - SpecialFunctions.besseljx(nu + 1, x)) / 2),
)

# besselyx(nu, x) = bessely(nu, x) * exp(-abs(imag(x))), so the scaling is constant for real x.
EnzymeRules.@easy_rule(
    SpecialFunctions.besselyx(nu::Real, x::Real),
    (@Constant, (SpecialFunctions.besselyx(nu - 1, x) - SpecialFunctions.besselyx(nu + 1, x)) / 2),
)

# besselkx(nu, x) = besselk(nu, x) * exp(x), hence the extra +Ω term.
EnzymeRules.@easy_rule(
    SpecialFunctions.besselkx(nu::Real, x::Real),
    (@Constant, Ω - (SpecialFunctions.besselkx(nu - 1, x) + SpecialFunctions.besselkx(nu + 1, x)) / 2),
)

# x/ref: https://github.com/JuliaMath/SpecialFunctions.jl/pull/506
## Incomplete beta derivatives via Boik & Robinson-Cox
#
# Reference
#   R. J. Boik and J. F. Robinson-Cox (1999).
#   "Derivatives of the incomplete beta function."
#   Journal of Statistical Software, 3(1).
#   URL: https://www.jstatsoft.org/article/view/v003i01
#
# The following implementation computes the regularized incomplete beta
# I_x(a,b) together with its partial derivatives with respect to a, b, and x
# using a continued-fraction representation of ₂F₁ and differentiating through it.
# This is an independent implementation adapted from https://github.com/arzwa/IncBetaDer.jl.

# Generic-typed helpers used by the continued-fraction evaluation of I_x(a,b)
# and its partial derivatives. These implement the scalar prefactor K(x;p,q),
# the auxiliary variable f, the continued-fraction coefficients a_n, b_n, and
# their partial derivatives w.r.t. p (≡ a) and q (≡ b). See Boik & Robinson-Cox (1999).

function _Kfun(x::T, p::T, q::T) where {T <: AbstractFloat}
    # K(x;p,q) = x^p (1-x)^{q-1} / (p * B(p,q)) computed in log-space for stability
    return exp(p * log(x) + (q - 1) * log1p(-x) - log(p) - logbeta(p, q))
end

function _ffun(x::T, p::T, q::T) where {T <: AbstractFloat}
    # f = q x / (p (1-x)) — convenience variable appearing in CF coefficients
    return q * x / (p * (1 - x))
end

function _a1fun(p::T, q::T, f::T) where {T <: AbstractFloat}
    # a₁ coefficient of the continued fraction for ₂F₁ representation
    return p * f * (q - 1) / (q * (p + 1))
end

function _anfun(p::T, q::T, f::T, n::Int) where {T <: AbstractFloat}
    # a_n coefficient (n ≥ 1) of the continued fraction for ₂F₁ in terms of p=a, q=b, f.
    # For n=1, falls back to a₁; for n≥2 uses the closed-form product from the Gauss CF.
    n == 1 && return _a1fun(p, q, f)
    return p^2 * f^2 * (n - 1) * (p + q + n - 2) * (p + n - 1) * (q - n) /
        (q^2 * (p + 2 * n - 3) * (p + 2 * n - 2)^2 * (p + 2 * n - 1))
end

function _bnfun(p::T, q::T, f::T, n::Int) where {T <: AbstractFloat}
    # b_n coefficient (n ≥ 1) of the continued fraction. Derived for the same CF.
    x = 2 * (p * f + 2 * q) * n^2 + 2 * (p * f + 2 * q) * (p - 1) * n + p * q * (p - 2 - p * f)
    y = q * (p + 2 * n - 2) * (p + 2 * n)
    return x / y
end

function _dK_dp(x::T, p::T, q::T, K::T, ψpq::T, ψp::T) where {T <: AbstractFloat}
    # ∂K/∂p using digamma identities: d/dp log B(p,q) = ψ(p) - ψ(p+q)
    return K * (log(x) - inv(p) + ψpq - ψp)
end

function _dK_dq(x::T, p::T, q::T, K::T, ψpq::T, ψq::T) where {T <: AbstractFloat}
    # ∂K/∂q using identical pattern
    return K * (log1p(-x) + ψpq - ψq)
end

function _dK_dpdq(x::T, p::T, q::T) where {T <: AbstractFloat}
    # Convenience: compute (∂K/∂p, ∂K/∂q) together with shared ψ(p+q)
    ψ = digamma(p + q)
    Kf = _Kfun(x, p, q)
    dKdp = _dK_dp(x, p, q, Kf, ψ, digamma(p))
    dKdq = _dK_dq(x, p, q, Kf, ψ, digamma(q))
    return dKdp, dKdq
end

function _da1_dp(p::T, q::T, f::T) where {T <: AbstractFloat}
    # ∂a₁/∂p from the closed form of a₁
    return - _a1fun(p, q, f) / (p + 1)
end

function _dan_dp(p::T, q::T, f::T, n::Int) where {T <: AbstractFloat}
    # ∂a_n/∂p via log-derivative: d a_n = a_n * d log a_n; for n=1, uses ∂a₁/∂p
    if n == 1
        return _da1_dp(p, q, f)
    end
    an = _anfun(p, q, f, n)
    dlog = inv(p + q + n - 2) + inv(p + n - 1) - inv(p + 2 * n - 3) - 2 * inv(p + 2 * n - 2) - inv(p + 2 * n - 1)
    return an * dlog
end

function _da1_dq(p::T, q::T, f::T) where {T <: AbstractFloat}
    # ∂a₁/∂q avoiding the removable singularity at q == 1, where a₁ vanishes
    # and the naive a₁/(q-1) is 0/0. Writing a₁ = (x/(1-x)) * (q-1)/(p+1) with
    # (x/(1-x)) = p*f/q leaves (q-1) as the only q-dependent factor.
    # x/ref: https://github.com/EnzymeAD/Enzyme.jl/issues/3581
    pfq = (p * f) / q
    return pfq / (p + 1)
end


function _dan_dq(p::T, q::T, f::T, n::Int) where {T <: AbstractFloat}
    # ∂a_n/∂q avoiding the removable singularity at q ≈ n for integer q.
    # For n=1, defer to the specific a₁ derivative.
    if n == 1
        return _da1_dq(p, q, f)
    end
    # Use the simplified closed-form of a_n that eliminates explicit q^2 via f:
    #   a_n = (x/(1-x))^2 * (n-1) * (p+n-1) * (p+q+n-2) * (q-n) / D(p,n)
    # where D(p,n) = (p+2n-3)*(p+2n-2)^2*(p+2n-1) and (x/(1-x)) = p*f/q.
    # Differentiate only the q-dependent factor G(q) = (p+q+n-2)*(q-n):
    #   dG/dq = (q-n) + (p+q+n-2) = p + 2q - 2.

    # This is equivalent to
    #   return _anfun(p,q,f,n) * (inv(p+q+n-2) + inv(q-n))
    # but more precise.

    pfq = (p * f) / q
    C = (pfq * pfq) * (n - 1) * (p + n - 1) /
        ((p + 2 * n - 3) * (p + 2 * n - 2)^2 * (p + 2 * n - 1))
    return C * (p + 2 * q - 2)
end

function _dbn_dp(p::T, q::T, f::T, n::Int) where {T <: AbstractFloat}
    # ∂b_n/∂p via quotient rule on b_n = N/D.
    # Note the internal dependence f(p,q)=q x/(p(1-x)) — terms cancel in N as per derivation.
    g = p * f + 2 * q
    A = 2 * n^2 + 2 * (p - 1) * n
    N1 = g * A
    N2 = p * q * (p - 2 - p * f)
    N = N1 + N2
    D = q * (p + 2 * n - 2) * (p + 2 * n)
    dN1_dp = 2 * n * g
    dN2_dp = q * (2 * p - 2) - p * q * f
    dN_dp = dN1_dp + dN2_dp
    dD_dp = q * (2 * p + 4 * n - 2)
    return (dN_dp * D - N * dD_dp) / (D^2)
end

function _dbn_dq(p::T, q::T, f::T, n::Int) where {T <: AbstractFloat}
    # ∂b_n/∂q similarly via quotient rule
    g = p * f + 2 * q
    A = 2 * n^2 + 2 * (p - 1) * n
    N1 = g * A
    N2 = p * q * (p - 2 - p * f)
    N = N1 + N2
    D = q * (p + 2 * n - 2) * (p + 2 * n)
    g_q = p * (f / q) + 2
    dN1_dq = g_q * A
    dN2_dq = p * (p - 2 - p * f) - p^2 * f
    dN_dq = dN1_dq + dN2_dq
    dD_dq = (p + 2 * n - 2) * (p + 2 * n)
    return (dN_dq * D - N * dD_dq) / (D^2)
end

function _nextapp(f::T, p::T, q::T, n::Int, App::T, Ap::T, Bpp::T, Bp::T) where {T <: AbstractFloat}
    # One step of the continuant recurrences:
    #   A_n = a_n A_{n-2} + b_n A_{n-1}
    #   B_n = a_n B_{n-2} + b_n B_{n-1}
    an = _anfun(p, q, f, n)
    bn = _bnfun(p, q, f, n)
    An = an * App + bn * Ap
    Bn = an * Bpp + bn * Bp
    return An, Bn, an, bn
end

function _dnextapp(an::T, bn::T, dan::T, dbn::T, Xpp::T, Xp::T, dXpp::T, dXp::T) where {T <: AbstractFloat}
    # Derivative propagation for the same recurrences (X∈{A,B})
    return dan * Xpp + an * dXpp + dbn * Xp + bn * dXp
end

function _beta_inc_grad(a, b, x; maxapp::Int = 200, minapp::Int = 3)
    T = promote_type(float(typeof(a)), float(typeof(b)), float(typeof(x)))
    err::T = eps(T) * T(1.0e4)
    a = T(a)
    b = T(b)
    x = T(x)
    # Compute I_x(a,b) and partial derivatives (∂I/∂a, ∂I/∂b, ∂I/∂x)
    # using a differentiated continued fraction with convergence control.
    oneT = one(T)
    zeroT = zero(T)

    # 1) Boundary cases for x
    x == oneT && return oneT, zeroT, zeroT, zeroT
    x == zeroT && return zeroT, zeroT, zeroT, zeroT

    # 2) Clamp iteration/tolerance parameters to robust defaults
    ϵ = min(err, T(1.0e-14))
    maxapp = max(1000, maxapp)
    minapp = max(5, minapp)

    # 3) Non-boundary path: precompute ∂I/∂x at original (a,b,x) via stable log form
    dx = exp((a - oneT) * log(x) + (b - oneT) * log1p(-x) - logbeta(a, b))

    # 4) Optional tail-swap for symmetry and improved CF convergence:
    #    if x > a/(a+b), evaluate at (p,q,x₀) = (b,a,1-x) and swap back at the end.
    p = a
    q = b
    x₀ = x
    swap = false
    if x > a / (a + b)
        x₀ = oneT - x
        p = b
        q = a
        swap = true
    end

    # 5) Initialize CF state and derivatives
    K = _Kfun(x₀, p, q)
    dK_dp_val, dK_dq_val = _dK_dpdq(x₀, p, q)
    f = _ffun(x₀, p, q)
    App = oneT
    Ap = oneT
    Bpp = zeroT
    Bp = oneT
    dApp_dp = zeroT
    dBpp_dp = zeroT
    dAp_dp = zeroT
    dBp_dp = zeroT
    dApp_dq = zeroT
    dBpp_dq = zeroT
    dAp_dq = zeroT
    dBp_dq = zeroT
    dI_dp = T(NaN)
    dI_dq = T(NaN)
    Ixpq = T(NaN)
    Ixpqn = T(NaN)
    dI_dp_prev = T(NaN)
    dI_dq_prev = T(NaN)

    # 6) Main CF loop (n from 1): update continuants, scale, form current approximant Cn=A_n/B_n
    #    and its derivatives to update I and ∂I/∂(p,q). Stop on relative convergence of all.
    for n in 1:maxapp

        # Update continuants.
        An, Bn, an, bn = _nextapp(f, p, q, n, App, Ap, Bpp, Bp)
        dan = _dan_dp(p, q, f, n)
        dbn = _dbn_dp(p, q, f, n)
        dAn_dp = _dnextapp(an, bn, dan, dbn, App, Ap, dApp_dp, dAp_dp)
        dBn_dp = _dnextapp(an, bn, dan, dbn, Bpp, Bp, dBpp_dp, dBp_dp)
        dan = _dan_dq(p, q, f, n)
        dbn = _dbn_dq(p, q, f, n)
        dAn_dq = _dnextapp(an, bn, dan, dbn, App, Ap, dApp_dq, dAp_dq)
        dBn_dq = _dnextapp(an, bn, dan, dbn, Bpp, Bp, dBpp_dq, dBp_dq)

        # Normalize states to control growth/underflow (scale-invariant transform)
        s = maximum((abs(An), abs(Bn), abs(Ap), abs(Bp), abs(App), abs(Bpp)))
        if isfinite(s) && s > zeroT
            invs = inv(s)
            An *= invs
            Bn *= invs
            Ap *= invs
            Bp *= invs
            App *= invs
            Bpp *= invs
            dAn_dp *= invs
            dBn_dp *= invs
            dAn_dq *= invs
            dBn_dq *= invs
            dAp_dp *= invs
            dBp_dp *= invs
            dApp_dp *= invs
            dBpp_dp *= invs
            dAp_dq *= invs
            dBp_dq *= invs
            dApp_dq *= invs
            dBpp_dq *= invs
        end

        # Form current approximant Cn=A_n/B_n and its derivatives.
        # Guard against tiny/zero Bn to avoid NaNs/Inf in divisions.
        tiny = sqrt(eps(T))
        absBn = abs(Bn)
        sgnBn = ifelse(Bn >= zeroT, oneT, -oneT)
        invBn = absBn > tiny && isfinite(absBn) ? inv(Bn) : inv(sgnBn * tiny)
        Cn = An * invBn
        invBn2 = invBn * invBn
        dI_dp = dK_dp_val * Cn + K * (invBn * dAn_dp - (An * invBn2) * dBn_dp)
        dI_dq = dK_dq_val * Cn + K * (invBn * dAn_dq - (An * invBn2) * dBn_dq)
        Ixpqn = K * Cn

        # Decide convergence:
        if n >= minapp
            # Relative convergence for I, ∂I/∂p, ∂I/∂q (guards against tiny denominators)
            denomI = max(abs(Ixpqn), abs(Ixpq), eps(T))
            denomp = max(abs(dI_dp), abs(dI_dp_prev), eps(T))
            denomq = max(abs(dI_dq), abs(dI_dq_prev), eps(T))
            rI = abs(Ixpqn - Ixpq) / denomI
            rp = abs(dI_dp - dI_dp_prev) / denomp
            rq = abs(dI_dq - dI_dq_prev) / denomq
            if max(rI, rp, rq) < ϵ
                break
            end
        end
        Ixpq = Ixpqn
        dI_dp_prev = dI_dp
        dI_dq_prev = dI_dq

        # Shift CF state for next iteration
        App = Ap
        Bpp = Bp
        Ap = An
        Bp = Bn
        dApp_dp = dAp_dp
        dApp_dq = dAp_dq
        dBpp_dp = dBp_dp
        dBpp_dq = dBp_dq
        dAp_dp = dAn_dp
        dAp_dq = dAn_dq
        dBp_dp = dBn_dp
        dBp_dq = dBn_dq
    end

    # 7) Undo tail-swap if applied; ∂I/∂x is the pdf at original (a,b,x)
    if swap
        return oneT - Ixpqn, -dI_dq, -dI_dp, dx
    else
        return Ixpqn, dI_dp, dI_dq, dx
    end
end

EnzymeRules.@easy_rule(
    SpecialFunctions.beta_inc(a, b, x),
    @setup(
        (_, dIa, dIb, dIx) = _beta_inc_grad(a, b, x)
    ),
    (dIa, dIb, dIx),
    (-dIa, -dIb, -dIx),
)

Enzyme.EnzymeRules.@easy_rule(
    SpecialFunctions.beta_inc(a, b, x, y),
    @setup(
        (_, dIa, dIb, dIx) = _beta_inc_grad(a, b, x)
    ),
    (dIa, dIb, dIx, -dIx),
    (-dIa, -dIb, -dIx, dIx),
)

Enzyme.EnzymeRules.@easy_rule(
    SpecialFunctions.beta_inc_inv(a, b, p),
    @setup(

        (x, y) = Ω,

        # Implicit differentiation at solved x: I_x(a,b) = p
        (_, dIa, dIb, _) = _beta_inc_grad(a, b, x),

        # ∂I/∂x at solved x via stable log-space expression
        dIx_acc = exp(muladd(a - one(a), log(x), muladd(b - one(b), log1p(-x), -logbeta(a, b)))),
        inv_dIx = inv(dIx_acc),
        dx_da = -dIa * inv_dIx,
        dx_db = -dIb * inv_dIx,
        dx_dp = inv_dIx,
    ),
    (dx_da, dx_db, dx_dp),
    (-dx_da, -dx_db, -dx_dp)
)

# Analytic partial derivatives ∂P/∂a and ∂P/∂x of the regularized incomplete gamma function P(a, x)
# (with ∂Q/∂a = -∂P/∂a, ∂Q/∂x = -∂P/∂x), injected when Enzyme differentiates `gamma_inc_jl`.
# SpecialFunctions._gamma_inc switches to `gamma_inc_fsum` (using `trunc(Int, a)` as a loop bound)
# when `2a` is an integer and `a <= x`, and `erf`/`erfc` at `a == 0.5`, which otherwise drops the
# `a`-dependence and yields a zero shape derivative (x/ref: https://github.com/EnzymeAD/Enzyme.jl/issues/3580).

# Compute x^a * exp(-x) / Γ(a) accurately across small and large `a` without cancellation.
function _gamma_inc_prefactor(a::Float64, x::Float64)::Float64
    if a < 10.0
        return exp(a * log(x) - x - loggamma(a))
    end
    # Stirling remainder: loggamma(a) - ((a - 0.5)*log(a) - a + 0.5*log(2π))
    inva = inv(a)
    inva2 = inva * inva
    stirling = inva * @evalpoly(
        inva2,
        1 / 12,
        -1 / 360,
        1 / 1260,
        -1 / 1680,
        1 / 1188,
        -691 / 360360,
        1 / 156,
    )
    u = (x - a) / a
    if abs(u) < 0.1
        # log1p(u) - u = -u^2 * (1/2 - u/3 + u^2/4 - ...)
        logr_minus_u = -(u * u) * @evalpoly(
            u,
            1 / 2, -1 / 3, 1 / 4, -1 / 5, 1 / 6, -1 / 7,
            1 / 8, -1 / 9, 1 / 10, -1 / 11, 1 / 12, -1 / 13,
        )
    else
        logr_minus_u = log(x / a) - u
    end
    return exp(a * logr_minus_u + 0.5 * log(a / (2.0 * Float64(π))) - stirling)
end

function _gamma_inc_dP_da(a::Float64, x::Float64)::Float64
    (isnan(a) || isnan(x)) && return NaN
    (a <= 0.0 || x < 0.0) && return NaN
    (isinf(a) && isinf(x)) && return NaN
    (iszero(x) || isinf(x) || isinf(a)) && return 0.0
    logx = log(x)
    maxiter = a < 1.0e12 ? max(2000, ceil(Int, 40.0 * sqrt(a) + 200)) : 2_000_000
    # Power series for x <= a + 1 (every term has the same sign when x <= a);
    # differentiated Legendre continued fraction for Q(a, x) when x > a + 1
    # (preserves full relative accuracy even deep in the upper tail).
    if x <= a + 1.0
        t = _gamma_inc_prefactor(a, x) / a
        t == 0.0 && return 0.0
        psi = digamma(a) + inv(a)
        s = t * (logx - psi)
        tol = eps(Float64)
        for n in 1:maxiter
            apn = a + n
            t *= x / apn
            psi += inv(apn)
            dt = t * (logx - psi)
            s += dt
            if n >= 4 && abs(dt) <= tol * abs(s) && x < apn
                break
            end
        end
        return s
    else
        K = _gamma_inc_prefactor(a, x)
        K == 0.0 && return 0.0
        b0 = x + 1.0 - a
        App, Bpp = 0.0, 1.0
        Ap, Bp = 1.0, b0
        dApp, dBpp = 0.0, 0.0
        dAp, dBp = 0.0, -1.0
        C_prev = NaN
        dC_prev = NaN
        C = Ap / Bp
        dC = (dAp * Bp - Ap * dBp) / (Bp * Bp)
        tol = 4.0 * eps(Float64)
        for k in 1:maxiter
            ak = -k * (k - a)
            dak = Float64(k)
            bk = x + 2.0 * k + 1.0 - a
            An = bk * Ap + ak * App
            Bn = bk * Bp + ak * Bpp
            dAn = bk * dAp - Ap + ak * dApp + dak * App
            dBn = bk * dBp - Bp + ak * dBpp + dak * Bpp
            sc = max(abs(An), abs(Bn), abs(Ap), abs(Bp))
            if isfinite(sc) && sc > 0.0
                invsc = inv(sc)
                An *= invsc
                Bn *= invsc
                Ap *= invsc
                Bp *= invsc
                dAn *= invsc
                dBn *= invsc
                dAp *= invsc
                dBp *= invsc
            end
            C = An / Bn
            dC = (dAn - C * dBn) / Bn
            if k >= 4 && isfinite(C) && isfinite(dC) &&
                    abs(C - C_prev) <= tol * max(abs(C), floatmin(Float64)) &&
                    abs(dC - dC_prev) <= tol * max(abs(dC), floatmin(Float64))
                break
            end
            C_prev = C
            dC_prev = dC
            App, Bpp = Ap, Bp
            Ap, Bp = An, Bn
            dApp, dBpp = dAp, dBp
            dAp, dBp = dAn, dBn
        end
        dQ_da = K * ((logx - digamma(a)) * C + dC)
        return -dQ_da
    end
end

function _gamma_inc_dP_dx(a::Float64, x::Float64)::Float64
    (isnan(a) || isnan(x)) && return NaN
    (a <= 0.0 || x < 0.0) && return NaN
    (isinf(a) && isinf(x)) && return NaN
    (isinf(x) || isinf(a)) && return 0.0
    if iszero(x)
        return a > 1.0 ? 0.0 : (a == 1.0 ? 1.0 : Inf)
    end
    if a < 10.0
        return exp((a - 1.0) * log(x) - x - loggamma(a))
    end
    return _gamma_inc_prefactor(a, x) / x
end

end
