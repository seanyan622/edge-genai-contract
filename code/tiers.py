"""How many menu items (tiers) are needed in practice?

Under full coverage, profit = E[V - psi tau - kappa^2/tau] for any non-increasing tau(theta)
(envelope rents). A K-tier menu is a step function; on tier k (an interval of types) the best
tau_k = kappa / sqrt(E[psi | k]), giving P_k (V - 2 kappa sqrt(E[psi | k])). K = 1 is the best
single contract, K -> infinity is WI. Cutoffs are optimized numerically.

Usage: python tiers.py   (writes data/tiers.json)
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from model import Params, Types, kappa, screening

DATA = Path(__file__).with_name("data")


def tier_profit(cuts, p, T, k):
    edges = np.concatenate([[T.lo], np.sort(np.clip(cuts, T.lo, T.hi)), [T.hi]])
    psi, tot = T.psi(), 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (T.t >= lo) & ((T.t < hi) if i < len(edges) - 2 else (T.t <= hi))   # half-open: no double counting
        P = T.w[m].sum()
        if P > 1e-12:
            tot += P * (p.V - 2 * k * np.sqrt(np.sum(T.w[m] * psi[m]) / P))
    return tot


def main():
    p, T = Params(), Types.uniform(1, 10)
    k = kappa(p)
    wi = screening(p, T).profit()
    sc = tier_profit([], p, T, k)
    out = dict(WI=wi, K1=sc)
    for K in [2, 3, 5, 10]:
        x0 = np.linspace(T.lo, T.hi, K + 1)[1:-1]
        r = minimize(lambda c: -tier_profit(c, p, T, k), x0, method="Nelder-Mead",
                     options=dict(xatol=1e-6, fatol=1e-9, maxiter=20000))
        out[f"K{K}"] = -r.fun
    out["share_of_WI_gain"] = {key: (v - sc) / (wi - sc) for key, v in out.items() if key.startswith("K")}
    (DATA / "tiers.json").write_text(json.dumps(out, indent=1))
    print({key: (round(v, 4) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items()})
           for key, v in out.items()})


if __name__ == "__main__":
    main()
