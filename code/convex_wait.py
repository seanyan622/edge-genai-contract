"""Extension: convex waiting cost theta * tau^2 instead of theta * tau.

Pointwise profit V - psi tau^2 - kappa^2/tau gives tau = (kappa^2 / (2 psi))^(1/3), still
monotone in psi, so the menu stays IC with the same virtual sensitivity; only the exponent
changes (1/2 -> 1/3). The best single contract binds IR at a cutoff theta_c:
profit F(theta_c) (V - theta_c tau^2 - kappa^2/tau) with tau = (kappa^2/(2 theta_c))^(1/3).
Compares the WI gain over SC under linear and quadratic waiting costs at the default point.

Usage: python convex_wait.py   (writes data/convex_wait.json)
"""
import json
from pathlib import Path

import numpy as np

from model import Params, Types, kappa

DATA = Path(__file__).with_name("data")


def profits(V, k, T, alpha):
    # waiting cost theta * tau^alpha; efficient tau for sensitivity s: alpha s tau^(alpha+1) = k^2
    tau = lambda s: (k ** 2 / (alpha * s)) ** (1 / (alpha + 1))
    per = lambda s: V - s * tau(s) ** alpha - k ** 2 / tau(s)
    psi = T.psi()
    ci, wi = T.mean(np.maximum(per(T.t), 0)), T.mean(np.maximum(per(psi), 0))
    sc = float(np.max(T.F * per(T.t)))
    # IC check of the WI menu on the grid: rent from the envelope U(theta) = int_theta^hi tau(psi)^alpha
    tw = tau(psi) ** alpha
    U = np.concatenate([np.cumsum(((tw[1:] + tw[:-1]) / 2 * np.diff(T.t))[::-1])[::-1], [0.0]])
    R = V - T.t * tw - U
    gain = np.max(V - T.t[:, None] * tw[None, :] - R[None, :], axis=1) - (V - T.t * tw - R)
    return dict(CI=ci, WI=wi, SC=sc, gain_vs_SC_pct=100 * (wi / sc - 1), max_misreport_gain=float(gain.max()))


def main():
    p, T = Params(), Types.uniform(1, 10)
    k = kappa(p)
    out = {f"alpha={a}": profits(p.V, k, T, a) for a in [1, 2]}
    (DATA / "convex_wait.json").write_text(json.dumps(out, indent=1))
    for key, r in out.items():
        print(key, {m: round(v, 4) for m, v in r.items()})


if __name__ == "__main__":
    main()
