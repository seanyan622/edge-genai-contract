"""Optimized one-size-fits-all baselines, evaluated under the common rule of model.py.

SC  best single (tau, R) contract, jointly optimized with its coverage
    (Wu et al. 2025 price one contract for the population; here it is the best one).
LC  posted resource pricing in the style of Liao et al. (IoT-J 2025): the ASP posts
    a unit price per resource that may rise with the requested amount,
    u_r(x) = p_r + q_r x, and each user buys (B_up, f, B_down) to minimize
    theta * tau + payment (a Stackelberg game solved by backward induction).
    q = 0 is plain linear pricing; p = 0 is Liao's quadratic-through-origin price.
    An optional access fee F0 turns it into a two-part tariff.
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar

from model import Outcome, Params, Types, coeffs, kappa, offer_single


# ---------------------------------------------------------------- SC

def best_single_contract(p: Params, T: Types, k=None):
    """Any single (tau, R) is accepted by theta <= theta_c = (V - R)/tau; for a given
    cutoff the best contract binds IR at theta_c with tau = k/sqrt(theta_c), so the
    profit is F(theta_c) (V - 2k sqrt(theta_c))."""
    k = kappa(p) if k is None else k
    prof = T.F * (p.V - 2 * k * np.sqrt(T.t))
    i = int(np.argmax(prof))
    lo, hi = T.t[max(i - 1, 0)], T.t[min(i + 1, len(T.t) - 1)]
    Fi = lambda tc: np.interp(tc, T.t, T.F)
    r = minimize_scalar(lambda tc: -Fi(tc) * (p.V - 2 * k * np.sqrt(tc)), bounds=(lo, hi),
                        method="bounded", options=dict(xatol=1e-10))
    tc = r.x if -r.fun >= prof[i] else T.t[i]
    return offer_single(p, T, k, k / np.sqrt(tc), p.V - k * np.sqrt(tc), "SC")


def average_type_contract(p: Params, T: Types, k=None):
    """Contract priced for the mean type only (not optimized; reference only)."""
    k = kappa(p) if k is None else k
    tm = T.mean(T.t)
    return offer_single(p, T, k, k / np.sqrt(tm), p.V - k * np.sqrt(tm), "SC-avg")


# ---------------------------------------------------------------- LC

def _demand(theta, w, pr, qr):
    """argmin_x theta*w/x + pr*x + qr*x^2  <=>  h(x) = 2 qr x^3 + pr x^2 - theta w = 0."""
    if qr == 0:
        return np.sqrt(theta * w / pr)
    if pr == 0:
        return np.cbrt(theta * w / (2 * qr))
    # h is convex and increasing on x > 0, so Newton from an upper bound (either
    # pure-term root) decreases monotonically to the unique root
    x = np.minimum(np.sqrt(theta * w / pr), np.cbrt(theta * w / (2 * qr)))
    for _ in range(40):
        x = x - (2 * qr * x ** 3 + pr * x ** 2 - theta * w) / (6 * qr * x ** 2 + 2 * pr * x)
    return x


def tariff_outcome(p: Params, T: Types, pf, qf, pB, qB, F0=0.0, k=None, name="LC"):
    a, b, c = coeffs(p)
    k = kappa(p) if k is None else k
    th = T.t
    f = _demand(th, b, pf, qf)
    Bu = _demand(th, a, pB, qB)
    Bd = _demand(th, c, pB, qB)
    tau = a / Bu + b / f + c / Bd
    pay = pf * f + qf * f ** 2 + pB * (Bu + Bd) + qB * (Bu ** 2 + Bd ** 2) + F0
    served = p.V - th * tau - pay >= 0
    # common rule: the purchased tau is delivered at the minimum cost k^2/tau
    # (never above the cost of the bundle the user bought, so this favors LC)
    return Outcome(name, np.where(served, tau, np.nan), np.where(served, pay, 0.0), served, T, k)


def optimize_tariff(p: Params, T: Types, form="general", fee=False, k=None):
    """Stackelberg leader problem: choose prices to maximize expected profit given
    users' best responses. form in {'linear', 'liao', 'general'}."""
    use_p = form in ("linear", "general")
    use_q = form in ("liao", "general")
    a, b, c = coeffs(p)

    def unpack(z):
        z = list(z)
        pf = np.exp(z.pop(0)) if use_p else 0.0
        pB = np.exp(z.pop(0)) if use_p else 0.0
        qf = np.exp(z.pop(0)) if use_q else 0.0
        qB = np.exp(z.pop(0)) if use_q else 0.0
        F0 = max(z.pop(0), 0.0) if fee else 0.0
        return pf, qf, pB, qB, F0

    Tc = T.regrid(401)  # optimize on a coarse grid, report on T

    def neg(z):
        return -tariff_outcome(p, Tc, *unpack(z), k=k).profit()

    # starting points: markups over unit cost, and quadratic slopes that put the
    # mean type's purchase near the cost-minimizing bundle for a CI contract
    k0 = kappa(p) if k is None else k
    tm = T.mean(T.t)
    f_ref = np.sqrt(b / p.cf) * np.sqrt(tm)
    B_ref = np.sqrt(a / p.cB) * np.sqrt(tm)
    best = None
    for m in [0.2, 1.0, 3.0, 10.0, 30.0]:
        for s in [0.3, 1.0, 3.0]:
            z0 = []
            if use_p:
                z0 += [np.log((1 + m) * p.cf), np.log((1 + m) * p.cB)]
            if use_q:
                z0 += [np.log(s * (1 + m) * p.cf / f_ref), np.log(s * (1 + m) * p.cB / B_ref)]
            if fee:
                z0 += [max(p.V - 2 * k0 * np.sqrt(T.hi), 0.0) * s / 3]
            r = minimize(neg, z0, method="Nelder-Mead",
                         options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000, maxfev=8000))
            if best is None or r.fun < best.fun:
                best = r
    best = minimize(lambda z: -tariff_outcome(p, T, *unpack(z), k=k).profit(), best.x,
                    method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
    pf, qf, pB, qB, F0 = unpack(best.x)
    name = {"linear": "LC-lin", "liao": "LC-Liao", "general": "LC"}[form] + ("+fee" if fee else "")
    o = tariff_outcome(p, T, pf, qf, pB, qB, F0, k=k, name=name)
    o.prices = dict(pf=pf, qf=qf, pB=pB, qB=qB, F0=F0)
    return o
