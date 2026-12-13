"""E5 analysis, exactly as pre-registered in data/e5_prereg.md.

Usage: python e5_analyze.py [e5|e5b]   (reads data/<name>.jsonl, writes data/<name>_results.json, prints tables)
E5b (data/e5b_prereg.md) also excludes drift-flagged batches and reports error by x_out band.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from baselines import best_single_contract
from model import Params, Types, coeffs, kappa, screening

DATA = Path(__file__).with_name("data")
GUARD, CREDITS, RS = 1.1, [0.10, 0.25, 1.00], [0.7, 0.28]
BASE = Params()


NAME = sys.argv[1] if len(sys.argv) > 1 else "e5"
BANDS = [256, 1024, 4096, 8193]


def load():
    calib, test, dropped = [], [], 0
    for rec in map(json.loads, (DATA / f"{NAME}.jsonl").open(encoding="utf-8")):
        if not rec["batched"] or rec["requests"] is None or rec.get("drift"):
            dropped += 1
            continue
        for r in rec["requests"]:
            row = (r["prompt_eval_count"], r["eval_count"], r["last"] - r["first"])
            (calib if rec["set"] == "calib" else test).append(row)
    return np.array(calib, float), np.array(test, float), dropped


def feats(X, aware):
    xi, xo = X[:, 0], X[:, 1]
    return np.c_[xo, xi * xo + xo * (xo - 1) / 2] if aware else np.c_[xo, xi * xo]


def fit(C, aware):
    coef, _ = nnls(feats(C, aware), C[:, 2])
    return coef


def predict(X, coef, aware):
    return feats(X, aware) @ coef


def economics(test, ca, cb, r):
    """Per-request menus on theta ~ U[1, 10]; profits summed over the test workload."""
    T = Types.uniform(1, 10, n=801)
    b_paper = coeffs(BASE)[1]
    scale = b_paper / predict(np.array([[200.0, 100.0, 0]]), ca, True)[0]   # b(200,100) = paper default
    acc = {m: dict(rev=0.0, cost=0.0, late_rev=0.0, late_n=0) for m in ["WI", "WI-blind", "SC"]}
    for xi, xo, t in test:
        p = BASE.with_(xin=xi, xout=xo)
        ta = predict(np.array([[xi, xo, 0]]), ca, True)[0]
        tb = predict(np.array([[xi, xo, 0]]), cb, False)[0]
        ka, kb = kappa(p, ta * scale), kappa(p, tb * scale)
        p = p.with_(V=2 * ka * np.sqrt(T.hi) / r)
        for name, o, k_prov, late in [("WI", screening(p, T, k=ka), ka, t / ta > GUARD),
                                      ("WI-blind", screening(p, T, k=kb, tau_kappa=kb), kb, t / tb > GUARD),
                                      ("SC", best_single_contract(p, T, k=ka), ka, t / ta > GUARD)]:
            served = o.served
            rev = T.mean(np.where(served, o.R, 0.0))
            cost = T.mean(np.where(served, GUARD * k_prov ** 2 / np.where(served, o.tau, 1.0), 0.0))
            a = acc[name]
            a["rev"] += rev
            a["cost"] += cost
            a["late_rev"] += rev * late
            a["late_n"] += int(late)
    out = {}
    for m, a in acc.items():
        out[m] = dict(profit_on_time=a["rev"] - a["cost"], late_share=a["late_n"] / len(test),
                      **{f"profit_credit_{int(100 * c)}": a["rev"] - a["cost"] - c * a["late_rev"] for c in CREDITS})
    return out


def main():
    C, X, dropped = load()
    ca, cb = fit(C, True), fit(C, False)
    ra, rb = X[:, 2] / predict(X, ca, True), X[:, 2] / predict(X, cb, False)
    res = dict(n_calib=len(C), n_test=len(X), batches_dropped=dropped,
               fit_aware=dict(alpha=ca[0], xi=ca[1], mape_calib=float(np.mean(np.abs(C[:, 2] / predict(C, ca, True) - 1)))),
               fit_blind=dict(alpha=cb[0], xi=cb[1], mape_calib=float(np.mean(np.abs(C[:, 2] / predict(C, cb, False) - 1)))),
               hit_aware=float(np.mean(ra <= GUARD)), hit_blind=float(np.mean(rb <= GUARD)),
               ratio_aware=np.percentile(ra, [5, 50, 95]).tolist(), ratio_blind=np.percentile(rb, [5, 50, 95]).tolist())
    cuts = np.percentile(X[:, 1], [100 / 3, 200 / 3])
    groups = np.digitize(X[:, 1], cuts)
    res["by_xout_tercile"] = [dict(xout_range=[float(X[groups == g, 1].min()), float(X[groups == g, 1].max())],
                                   hit_aware=float(np.mean(ra[groups == g] <= GUARD)),
                                   hit_blind=float(np.mean(rb[groups == g] <= GUARD)),
                                   median_late_blind_pct=float(100 * (np.median(rb[groups == g]) - 1)))
                              for g in range(3)]
    xin_bins = np.digitize(X[:, 0], [384, 768, 1536, 3072])          # the 5 targets 256 ... 4096
    res["by_xin"] = [dict(xin_median=float(np.median(X[xin_bins == g, 0])),
                          hit_aware=float(np.mean(ra[xin_bins == g] <= GUARD)),
                          hit_blind=float(np.mean(rb[xin_bins == g] <= GUARD))) for g in range(5)]
    band = np.digitize(X[:, 1], BANDS[1:-1])
    res["by_xout_band"] = [dict(xout=[BANDS[g], BANDS[g + 1]], n=int(np.sum(band == g)),
                                median_ratio_aware=float(np.median(ra[band == g])),
                                median_ratio_blind=float(np.median(rb[band == g])),
                                hit_aware=float(np.mean(ra[band == g] <= GUARD)),
                                hit_blind=float(np.mean(rb[band == g] <= GUARD))) for g in range(3) if np.any(band == g)]
    res["economics"] = {str(r): economics(X, ca, cb, r) for r in RS}
    (DATA / f"{NAME}_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "economics"}, indent=1))
    for r, e in res["economics"].items():
        print(f"\n== r = {r}")
        for m, v in e.items():
            print(f"  {m:9s} late {100 * v['late_share']:5.1f}%  on-time {v['profit_on_time']:9.1f}  " +
                  "  ".join(f"credit {c}%: {v[f'profit_credit_{c}']:9.1f}" for c in [10, 25, 100]))
        wi, sc, bl = e["WI"], e["SC"], e["WI-blind"]
        for c in [10, 25, 100]:
            k = f"profit_credit_{c}"
            print(f"  credit {c:3d}%: WI vs SC {100 * (wi[k] / sc[k] - 1):5.1f}%   WI vs WI-blind "
                  f"{100 * (wi[k] / bl[k] - 1) if bl[k] > 0 else float('inf'):6.1f}%")


if __name__ == "__main__":
    main()
