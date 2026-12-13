"""Extended-version figure: optimal K-tier menus.

A K-tier menu is a non-increasing step function tau(theta) with envelope payments, hence IC and IR
(Lemma 2-3); cutoffs are optimized numerically (tiers.tier_profit). K = 1 is the best single contract.
Default parameters (model.Params()), types U[1, 10].

Usage: python -I crc_fig_tiers.py <out.pdf>   -> data/crc_tiers.json, <out>.pdf/.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from model import Params, Types, kappa, screening  # noqa: E402
from tiers import tier_profit  # noqa: E402

KS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]


def best_k(K, p, T, k):
    if K == 1:
        return tier_profit([], p, T, k)
    best = -np.inf
    x0s = [np.linspace(T.lo, T.hi, K + 1)[1:-1],
           T.lo + (T.hi - T.lo) * np.linspace(0, 1, K + 1)[1:-1] ** 1.3]
    for x0 in x0s:
        r = minimize(lambda c: -tier_profit(c, p, T, k), x0, method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-10, maxiter=40000 * K, adaptive=True))
        best = max(best, -r.fun)
    return best


def main():
    p, T = Params(), Types.uniform(1, 10)
    k = kappa(p)
    wi = screening(p, T).profit()
    rows = []
    for K in KS:
        v = best_k(K, p, T, k)
        rows.append(dict(K=K, profit=v))
    sc = rows[0]["profit"]
    for r in rows:
        r["share_of_gain"] = (r["profit"] - sc) / (wi - sc)
        r["share_of_profit"] = r["profit"] / wi
    prev = -1
    for r in rows:  # more tiers can never do worse: check the optimizer
        assert r["profit"] >= prev - 1e-6, rows
        prev = r["profit"]
    out = dict(WI=wi, rows=rows)
    (Path(__file__).with_name("data") / "crc_tiers.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"K={r['K']:2d}  profit {r['profit']:.4f}  share of WI gain {100 * r['share_of_gain']:5.1f}%  "
              f"of WI profit {100 * r['share_of_profit']:.3f}%")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.linewidth": 0.6, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(2.3, 1.7))
    ax.plot([r["K"] for r in rows], [100 * r["share_of_gain"] for r in rows], "-o", color="#257de0", lw=1.4,
            ms=3.2)
    for r in rows:
        if r["K"] in (3, 5, 10):
            ax.annotate(f"{100 * r['share_of_gain']:.0f}%", (r["K"], 100 * r["share_of_gain"]),
                        xytext=(3, -9), textcoords="offset points", fontsize=7, color="#1a1a1a")
    ax.set_xlabel("Number of tiers $K$")
    ax.set_ylabel("Share of WI gain (%)")
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 105)
    ax.grid(True, axis="y")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.2)
    o = Path(sys.argv[1])
    fig.savefig(o, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(o.with_suffix(".png"), dpi=250, bbox_inches="tight", pad_inches=0.01)


if __name__ == "__main__":
    main()
