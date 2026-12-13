"""Value of screening along output length, for every measured batched shape and the paper's Eq. (2).

WI's gain over the best single contract (SC) and participation at V = 100, x_in = 200, types U[1, 10].
r = 2 kappa sqrt(theta_bar) / V is the cost of serving the most impatient type relative to V; the gain
is a function of r (the shapes differ only in how fast r grows with x_out).

Usage: python gain_vs_length.py   (writes data/gain_vs_length.json)
"""
import json
from pathlib import Path

import numpy as np

from baselines import best_single_contract
from experiments import shape_params
from model import Types, kappa, screening

SHAPES = {"Qwen3-0.6B": 3426, "Qwen3-1.7B": 4587, "Llama-3.2-3B": 5444, "paper Eq. (2)": 0.0}  # batched c1/c2 (E3)
XOUT = [50, 100, 200, 336, 503, 800, 859, 976, 1200, 1600, 3200]


def main():
    T = Types.uniform(1, 10)
    out = {}
    for name, ratio in SHAPES.items():
        rows = []
        for xo in XOUT:
            p = shape_params(ratio).with_(xin=200, xout=xo, V=100.0)
            wi, sc = screening(p, T), best_single_contract(p, T)
            rows.append(dict(xout=xo, r=float(2 * kappa(p) * np.sqrt(10) / 100), WI=wi.profit(), SC=sc.profit(),
                             gain_pct=100 * (wi.profit() / sc.profit() - 1) if sc.profit() > 1e-9 else None,
                             served_WI=wi.participation(), served_SC=sc.participation()))
        out[name] = rows
        print(f"== {name}")
        for r in rows:
            g = "  n/a" if r["gain_pct"] is None else f"{r['gain_pct']:5.2f}%"
            print(f"   x_out {r['xout']:5d}  r {r['r']:.2f}  gain {g}  served WI {100 * r['served_WI']:3.0f}% "
                  f"SC {100 * r['served_SC']:3.0f}%")
    Path(__file__).with_name("data").joinpath("gain_vs_length.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
