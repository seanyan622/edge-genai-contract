"""Closed-form model of the paper (Lemma 1, Theorems 1-3) on a dense type grid.

All mechanisms are evaluated under the same participation rule: a type accepts
an offer only if its utility is non-negative, and every accepted contract is
provisioned at the minimum cost G(tau) = kappa^2 / tau of Lemma 1.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Params:
    xin: float = 200.0       # prompt tokens
    xout: float = 100.0      # generated tokens
    d: float = 0.01          # bits per token (normalized)
    gam_up: float = 10.0     # linear SNR
    gam_down: float = 10.0
    xi: float = 0.001        # per-step, per-cached-token decode coefficient
    beta0: float = 0.0       # per-step constant (weight streaming); 0 = paper's Eq. (2)
    cf: float = 0.5
    cB: float = 0.5
    V: float = 100.0

    def with_(self, **kw):
        return replace(self, **kw)


def coeffs(p: Params):
    """Aggregate payload coefficients a, b, c of Eq. (6), b extended by beta0."""
    a = p.xin * p.d / np.log2(1 + p.gam_up)
    c = p.xout * p.d / np.log2(1 + p.gam_down)
    b = p.beta0 * p.xout + p.xi * (p.xin * p.xout + p.xout * (p.xout - 1) / 2)
    return a, b, c


def b_linear(p: Params):
    """Workload under the conventional linear token-cost model (Corollary 1)."""
    return p.beta0 * p.xout + p.xi * p.xin * p.xout


def kappa(p: Params, b=None):
    a, b_, c = coeffs(p)
    b = b_ if b is None else b
    return np.sqrt(a * p.cB) + np.sqrt(b * p.cf) + np.sqrt(c * p.cB)


def phase_shares(p: Params):
    """Delay shares (up, inf, down) at any cost-minimizing allocation (Lemma 1)."""
    a, b, c = coeffs(p)
    parts = np.array([np.sqrt(a * p.cB), np.sqrt(b * p.cf), np.sqrt(c * p.cB)])
    return parts / parts.sum()


def allocation(p: Params, tau, b=None):
    """Cost-minimizing (B_up, f, B_down) achieving freshness tau (Lemma 1)."""
    a, b_, c = coeffs(p)
    b = b_ if b is None else b
    k = np.sqrt(a * p.cB) + np.sqrt(b * p.cf) + np.sqrt(c * p.cB)
    s = k / np.asarray(tau)
    return np.sqrt(a / p.cB) * s, np.sqrt(b / p.cf) * s, np.sqrt(c / p.cB) * s


def delay(p: Params, Bup, f, Bdown, b=None):
    a, b_, c = coeffs(p)
    b = b_ if b is None else b
    return a / Bup + b / f + c / Bdown


def cost(p: Params, Bup, f, Bdown):
    return p.cf * f + p.cB * (Bup + Bdown)


# ---------------------------------------------------------------- types

class Types:
    """Type distribution on [lo, hi], discretized on a dense grid.

    `w` are trapezoid weights of the density, so E[h(theta)] = sum(w * h).
    """

    def __init__(self, lo, hi, pdf, n=4001, name=""):
        self.lo, self.hi, self.name, self.pdf = lo, hi, name, pdf
        self.t = np.linspace(lo, hi, n)
        g = pdf(self.t)
        g = g / np.trapezoid(g, self.t)
        self.g = g
        dt = np.diff(self.t)
        self.F = np.concatenate([[0.0], np.cumsum((g[1:] + g[:-1]) / 2 * dt)])
        self.w = np.zeros(n)
        self.w[1:] += g[1:] * dt / 2
        self.w[:-1] += g[:-1] * dt / 2

    @classmethod
    def uniform(cls, lo=1.0, hi=10.0, **kw):
        return cls(lo, hi, lambda t: np.ones_like(t), name=f"U[{lo:g},{hi:g}]", **kw)

    @classmethod
    def beta(cls, al, be, lo=1.0, hi=10.0, **kw):
        return cls(lo, hi, lambda t: stats.beta.pdf(np.clip((t - lo) / (hi - lo), 1e-4, 1 - 1e-4), al, be) + 1e-12,
                   name=f"Beta({al:g},{be:g})", **kw)

    @classmethod
    def truncnorm(cls, mu, sd, lo=1.0, hi=10.0, **kw):
        return cls(lo, hi, lambda t: stats.norm.pdf(t, mu, sd),
                   name=f"TN({mu:g},{sd:g})", **kw)

    def regrid(self, n):
        return Types(self.lo, self.hi, self.pdf, n=n, name=self.name)

    def mean(self, h):
        return float(np.sum(self.w * h))

    def psi(self):
        """Virtual sensitivity theta + F/g."""
        return self.t + self.F / self.g

    def psi_ironed(self):
        """Ironed virtual sensitivity: slope of the convex minorant of
        H(q) = int_0^q psi(F^{-1}(s)) ds, mapped back to the type grid."""
        psi = self.psi()
        q, H = self.F, np.concatenate([[0.0], np.cumsum((psi[1:] + psi[:-1]) / 2 * np.diff(self.F))])
        hull = [0]
        for i in range(1, len(q)):
            while len(hull) >= 2:
                i0, i1 = hull[-2], hull[-1]
                if (H[i1] - H[i0]) * (q[i] - q[i0]) >= (H[i] - H[i0]) * (q[i1] - q[i0]):
                    hull.pop()
                else:
                    break
            hull.append(i)
        hull = np.array(hull)
        slopes = np.diff(H[hull]) / np.maximum(np.diff(q[hull]), 1e-300)
        seg = np.clip(np.searchsorted(q[hull], q, side="right") - 1, 0, len(slopes) - 1)
        out = slopes[seg]
        return np.maximum.accumulate(out)


# ---------------------------------------------------------------- mechanisms

@dataclass
class Outcome:
    name: str
    tau: np.ndarray        # freshness offered to each type (nan = not served)
    R: np.ndarray          # payment (0 if not served)
    served: np.ndarray     # bool
    types: Types
    k: float

    @property
    def profit_t(self):
        return np.where(self.served, self.R - self.k ** 2 / np.where(self.served, self.tau, 1.0), 0.0)

    def user_utility(self, V):
        return np.where(self.served, V - self.types.t * self.tau - self.R, 0.0)

    def profit(self):
        return self.types.mean(self.profit_t)

    def participation(self):
        return self.types.mean(self.served.astype(float))

    def summary(self, V):
        U = self.user_utility(V)
        return dict(profit=self.profit(), rent=self.types.mean(U),
                    welfare=self.profit() + self.types.mean(U),
                    participation=self.participation())


def _rent_from_tau(T: Types, tau, served):
    """U(theta) = int_theta^{theta_c} tau(s) ds with U(theta_c) = 0 (envelope, Lemma 3)."""
    x = np.where(served, tau, 0.0)
    seg = (x[1:] + x[:-1]) / 2 * np.diff(T.t)
    tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    return np.where(served, tail, 0.0)


def complete_info(p: Params, T: Types, k=None):
    k = kappa(p) if k is None else k
    served = p.V - 2 * k * np.sqrt(T.t) >= 0
    tau = np.where(served, k / np.sqrt(T.t), np.nan)
    R = np.where(served, p.V - k * np.sqrt(T.t), 0.0)
    return Outcome("CI", tau, R, served, T, k)


def screening(p: Params, T: Types, k=None, tau_kappa=None):
    """Optimal screening menu (Theorem 2), ironed and with optimal exclusion.

    `tau_kappa` lets the menu be designed with a different kappa (e.g. a linear
    workload model) while costs are charged with the true `k`.
    """
    k = kappa(p) if k is None else k
    kd = k if tau_kappa is None else tau_kappa
    psi = T.psi_ironed()
    served = p.V - 2 * kd * np.sqrt(psi) >= 0
    tau = np.where(served, kd / np.sqrt(psi), np.nan)
    U = _rent_from_tau(T, tau, served)
    R = np.where(served, p.V - T.t * np.where(served, tau, 0.0) - U, 0.0)
    return Outcome("WI", tau, R, served, T, k)


def pooling(p: Params, T: Types, k=None):
    """Distribution-free pooling contract (Theorem 3): worst-case IR at theta_bar."""
    k = kappa(p) if k is None else k
    tau0 = k / np.sqrt(T.hi)
    R0 = p.V - k * np.sqrt(T.hi)
    served = p.V - T.t * tau0 - R0 >= -1e-12
    return Outcome("SI", np.where(served, tau0, np.nan), np.where(served, R0, 0.0), served, T, k)


def offer_single(p: Params, T: Types, k, tau0, R0, name):
    served = p.V - T.t * tau0 - R0 >= -1e-12
    return Outcome(name, np.where(served, tau0, np.nan), np.where(served, R0, 0.0), served, T, k)
