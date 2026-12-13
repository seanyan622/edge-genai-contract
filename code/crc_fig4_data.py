"""Camera-ready Fig. 4 data: profit and participation vs theta_bar, and WI's gain
over the best single contract vs output length.

One parameter set throughout: the model.Params() defaults (d=0.01, xi=0.001, c_f=c_B=0.5, V=100, x_in=200, x_out=100, 10 dB).
Types U[1, theta_bar]. Mechanisms, all under the common participation/cost rule:
  WI      optimal screening (Theorem 2)
  SC      best single contract (optimized; includes SI pooling)
  SC-avg  Wu et al.'s single contract priced for the mean type (the paper's "SC")
  LC-lin  Liao et al.'s linear per-unit prices, optimized (the paper's "LC")

Usage: python -I crc_fig4_data.py   -> data/crc_fig4.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from baselines import average_type_contract, best_single_contract, optimize_tariff  # noqa: E402
from experiments import shape_params  # noqa: E402
from model import Params, Types, kappa, screening  # noqa: E402

N = 4001
THBAR = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
XOUT = [50, 100, 150, 200, 300, 336, 400, 503, 600, 800, 1000, 1200, 1600, 2400, 3200]
SHAPES = {"Eq. (2)": 0.0, "Qwen3-1.7B (measured)": 4587}  # batched c1/c2 from E3, as in gain_vs_length.py


def mech(p, T):
    out = {}
    for o in (screening(p, T), best_single_contract(p, T), average_type_contract(p, T),
              optimize_tariff(p, T, "linear", False)):
        out[o.name] = dict(profit=float(o.profit()), served=float(o.participation()))
    return out


def main():
    t0 = time.time()
    p = Params()
    res = {"params": p.__dict__, "kappa": float(kappa(p)), "vs_thbar": [], "vs_xout": {}}
    for hi in THBAR:
        row = dict(thbar=hi, **mech(p, Types.uniform(1, hi, n=N)))
        res["vs_thbar"].append(row)
        print(f"thbar {hi:2d}  " + "  ".join(f"{k} {v['profit']:6.2f} ({100 * v['served']:3.0f}%)"
                                             for k, v in row.items() if k != "thbar"), flush=True)
    T = Types.uniform(1, 10, n=N)
    for name, ratio in SHAPES.items():
        rows = []
        for xo in XOUT:
            q = shape_params(ratio).with_(xin=200, xout=xo, V=100.0)
            wi, sc = screening(q, T), best_single_contract(q, T)
            rows.append(dict(xout=xo, r=float(2 * kappa(q) * np.sqrt(10) / q.V),
                             gain_pct=float(100 * (wi.profit() / sc.profit() - 1)) if sc.profit() > 1e-9 else None,
                             served_SC=float(sc.participation())))
        res["vs_xout"][name] = rows
        print(name, [(r["xout"], round(r["r"], 2), None if r["gain_pct"] is None else round(r["gain_pct"], 2))
                     for r in rows])
    out = Path(__file__).with_name("data") / "crc_fig4.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"-> {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
