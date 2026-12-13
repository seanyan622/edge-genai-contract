"""Numerical checks of the closed forms against brute-force optimization.

1. Lemma 1: G(tau) = kappa^2/tau vs a direct constrained minimization.
2. Theorem 2: the closed-form WI menu satisfies IC and IR on a dense grid of
   (true type, report) pairs, and matches a brute-force menu optimization over
   discrete types (variables tau_i, R_i with all pairwise IC and IR constraints).
3. SC: best_single_contract vs a grid search over (tau, R).
4. Ironing: a bimodal type density, where psi is not monotone.
5. Corollary 1: the closed-form violation factor vs direct evaluation.
"""
import numpy as np
from scipy.optimize import minimize

from model import (Params, Types, allocation, b_linear, coeffs, delay, kappa,
                   offer_single, screening)
from baselines import best_single_contract


def check_lemma1(rng):
    worst = 0.0
    for _ in range(20):
        p = Params(xin=rng.uniform(50, 2000), xout=rng.uniform(10, 2000), xi=rng.uniform(1e-4, 1e-2),
                   beta0=rng.uniform(0, 0.1), cf=rng.uniform(0.1, 2), cB=rng.uniform(0.1, 2))
        a, b, c = coeffs(p)
        tau = rng.uniform(0.5, 20)
        r = minimize(lambda z: p.cf * np.exp(z[1]) + p.cB * (np.exp(z[0]) + np.exp(z[2])),
                     np.log(allocation(p, tau)) + rng.normal(0, 0.5, 3), method="SLSQP",
                     constraints=[dict(type="ineq",
                                       fun=lambda z: tau - delay(p, *np.exp(z)))],
                     options=dict(ftol=1e-12, maxiter=500))
        worst = max(worst, abs(r.fun - kappa(p) ** 2 / tau) / (kappa(p) ** 2 / tau))
    print(f"[Lemma 1] max relative gap, numeric vs kappa^2/tau: {worst:.2e}")


def check_ic_ir(p, T, label):
    o = screening(p, T)
    s = o.served
    tau, R, t = o.tau[s], o.R[s], T.t[s]
    U = p.V - t[:, None] * tau[None, :] - R[None, :]       # U[true, report]
    truth = np.diag(U)
    gain = (U.max(axis=1) - truth).max()
    print(f"[IC/IR {label}] max gain from misreport {gain:.2e}, min truthful utility "
          f"{truth.min():.2e}, tau non-increasing: {bool(np.all(np.diff(tau) <= 1e-12))}")


def brute_force_menu(p, n):
    """Discrete types theta_i (equal mass); maximize sum_i (R_i - k^2/tau_i) / n
    subject to IR_i and IC_ij for all i, j."""
    th = np.linspace(1, 10, n)
    k = kappa(p)
    o0 = screening(p, Types.uniform(1, 10, n=4001))
    tau0 = np.interp(th, o0.types.t, o0.tau)
    R0 = np.interp(th, o0.types.t, o0.R) - 1.0
    ii, jj = np.where(~np.eye(n, dtype=bool))
    A_ic = np.zeros((len(ii), 2 * n))
    A_ic[np.arange(len(ii)), ii] = -th[ii]          # -theta_i tau_i
    A_ic[np.arange(len(ii)), n + ii] = -1           # -R_i
    A_ic[np.arange(len(ii)), jj] += th[ii]          # +theta_i tau_j
    A_ic[np.arange(len(ii)), n + jj] += 1           # +R_j
    cons = [dict(type="ineq", fun=lambda z: A_ic @ z, jac=lambda z: A_ic),
            dict(type="ineq", fun=lambda z: p.V - th * z[:n] - z[n:],
                 jac=lambda z: np.hstack([-np.diag(th), -np.eye(n)]))]
    obj = lambda z: -np.mean(z[n:] - k ** 2 / z[:n])
    jac = lambda z: -np.concatenate([k ** 2 / z[:n] ** 2, np.ones(n)]) / n
    r = minimize(obj, np.concatenate([tau0, R0]), jac=jac, method="SLSQP", constraints=cons,
                 bounds=[(1e-3, None)] * n + [(None, None)] * n,
                 options=dict(ftol=1e-13, maxiter=2000))
    return -r.fun, r


def discrete_closed_form(p, n):
    """Theorem 2 for n equal-mass types: the discrete virtual type is
    psi_i = theta_i + i * dtheta (i types lie below type i), and payments follow from
    the binding adjacent IC constraints with IR binding at the top type."""
    th = np.linspace(1, 10, n)
    k = kappa(p)
    dth = th[1] - th[0]
    psi = th + np.arange(n) * dth           # theta_i + F(theta_{i-1}) / g_i * dtheta, equal mass
    tau = k / np.sqrt(psi)
    # binding downward-adjacent IC: R_i = R_{i+1} + theta_i (tau_{i+1} - tau_i)... from the top
    R = np.empty(n)
    R[-1] = p.V - th[-1] * tau[-1]
    for i in range(n - 2, -1, -1):
        R[i] = R[i + 1] + th[i] * (tau[i + 1] - tau[i])
    return np.mean(R - k ** 2 / tau)


def check_bruteforce(p):
    cont = screening(p, Types.uniform(1, 10)).profit()
    for n in [10, 20, 40]:
        bf, r = brute_force_menu(p, n)
        print(f"[WI brute force n={n:2d}] numeric {bf:.4f}  discrete closed form "
              f"{discrete_closed_form(p, n):.4f}  continuous closed form {cont:.4f}  ({r.message})")


def check_sc(p, T):
    o = best_single_contract(p, T)
    k = kappa(p)
    best = -np.inf
    for tau in np.linspace(0.3, 6, 400):
        for R in np.linspace(0, p.V, 400):
            best = max(best, offer_single(p, T, k, tau, R, "g").profit())
    print(f"[SC] closed-form cutoff search {o.profit():.4f} vs grid search {best:.4f}")


def check_ironing(p):
    pdf = lambda t: np.exp(-0.5 * ((t - 2.5) / 0.6) ** 2) + np.exp(-0.5 * ((t - 8) / 0.6) ** 2)
    T = Types(1, 10, pdf, name="bimodal")
    raw = T.psi()
    print(f"[ironing] raw psi monotone: {bool(np.all(np.diff(raw) >= 0))}; ironed monotone: "
          f"{bool(np.all(np.diff(T.psi_ironed()) >= -1e-12))}")
    check_ic_ir(p, T.regrid(1201), "bimodal, ironed")


def check_cor1(p):
    a, b, c = coeffs(p)
    bl = b_linear(p)
    kl = kappa(p, bl)
    tau = 1.0
    Bu, f, Bd = allocation(p, tau, b=bl)
    real = delay(p, Bu, f, Bd)
    formula = 1 + np.sqrt(bl * p.cf) / kl * (p.xout - 1) / (2 * p.xin)
    print(f"[Cor. 1] direct {real / tau:.6f} vs formula {formula:.6f} (beta0=0 case)")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    p = Params()
    T = Types.uniform(1, 10, n=1201)
    check_lemma1(rng)
    check_ic_ir(p, T, "uniform")
    check_ic_ir(p.with_(V=35), T, "uniform, V=35 (exclusion)")
    check_ironing(p)
    check_sc(p, T)
    check_sc(p.with_(V=40), T)
    check_cor1(p)
    check_bruteforce(p)
