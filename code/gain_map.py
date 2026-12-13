"""Where does screening pay? Gain of WI over the best single contract (SC) as a function of
the two quantities that govern it:

  h = theta_bar / theta_min    spread of delay sensitivity (types on [1, h])
  r = 2 kappa sqrt(h) / V      cost-to-value ratio of the most impatient user: the share of
                               the task value consumed by serving that user at its efficient
                               freshness (r < 1: serving everyone is efficient)

For uniform types WI = V - 2 kappa E[sqrt(psi)] and, under full coverage, SC = V - 2 kappa
sqrt(h), so the gain rises with h and with r (thin margins). Also reported: the CI upper bound
and the share of the CI - SC gap that WI captures (no IC/IR mechanism can do better than WI).
Two type distributions: uniform, and log-uniform (sensitivities spread over orders of magnitude).
At selected points the two-part tariff (LC-lin + fee) and plain posted prices (LC-lin) are
also optimized, to check that the LC conclusions hold where the gains are large.

Usage: python gain_map.py   (writes data/e2/gain_map.csv, data/e2/gain_map_lc.csv, prints tables)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import best_single_contract, optimize_tariff
from model import Params, Types, complete_info, kappa, screening

OUT = Path(__file__).with_name("data") / "e2"
BASE = Params()
K = kappa(BASE)
HS = [2, 5, 10, 20, 50, 100]
RS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2, 1.5]


def dist(name, h, n=4001):
    if name == "uniform":
        return Types.uniform(1, h, n=n)
    return Types(1, h, lambda t: 1 / t, n=n, name=f"logU[1,{h:g}]")


def point(dname, h, r):
    T = dist(dname, h)
    p = BASE.with_(V=2 * K * np.sqrt(h) / r)
    ci, wi, sc = complete_info(p, T), screening(p, T), best_single_contract(p, T)
    return p, T, dict(dist=dname, h=h, r=r, V=p.V, CI=ci.profit(), WI=wi.profit(), SC=sc.profit(),
                      gain_vs_SC_pct=100 * (wi.profit() / sc.profit() - 1),
                      WI_capture_of_CI_SC_gap=(wi.profit() - sc.profit()) / (ci.profit() - sc.profit()),
                      part_WI=wi.participation(), part_SC=sc.participation())


def main():
    rows = [point(d, h, r)[2] for d in ["uniform", "loguniform"] for h in HS for r in RS]
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "gain_map.csv", index=False)
    for d in ["uniform", "loguniform"]:
        print(f"\n== gain of WI over best single contract, %  ({d}; rows h, cols r)")
        print(df[df.dist == d].pivot(index="h", columns="r", values="gain_vs_SC_pct").round(1).to_string())
        print(f"-- share of the CI-SC gap captured by WI ({d})")
        print(df[df.dist == d].pivot(index="h", columns="r", values="WI_capture_of_CI_SC_gap").round(2).to_string())
        print(f"-- SC participation ({d})")
        print(df[df.dist == d].pivot(index="h", columns="r", values="part_SC").round(2).to_string())
    lc = []
    for d, h, r in [("uniform", 10, 0.3), ("uniform", 10, 0.9), ("uniform", 50, 0.7),
                    ("loguniform", 100, 0.7), ("loguniform", 100, 1.0)]:
        p, T, base = point(d, h, r)
        Tc = T.regrid(1201)
        for form, fee in [("linear", False), ("linear", True)]:
            o = optimize_tariff(p, Tc, form, fee)
            base[o.name] = o.profit()
        base["gain_vs_LC-lin_%"] = 100 * (base["WI"] / base["LC-lin"] - 1)
        base["gain_vs_LC-lin+fee_%"] = 100 * (base["WI"] / base["LC-lin+fee"] - 1)
        lc.append(base)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in base.items()}, flush=True)
    pd.DataFrame(lc).to_csv(OUT / "gain_map_lc.csv", index=False)


if __name__ == "__main__":
    main()
