"""E3 refit without the runs Ollama did not batch.

In about 1 in 6 runs with n = 2 or 4 (every E3 file, every model), the step time is ~2x that of the
other runs in the same (n, context) cell: the server alternated the requests instead of batching
them. Rule, applied identically to every file: drop a run whose step time is more than 1.5x away
from the median of its cell (n, context rounded to 500 tokens). Then refit t = c0 + n (c1 + c2 L),
bootstrap, and recompute the Cor. 1 violation (full kappa) at the points of uncertainty.py.

Usage: python e3_robust.py   (writes data/e3_robust.json)
"""
import json
from collections import defaultdict

import numpy as np

from uncertainty import DATA, POINTS, ci, e3_fit, e3_rows, violation_full

FILES = ["e3", "e3_f16", "e3_w8", "e3_llama"]
B = 2000
RNG = np.random.default_rng(7)


def clean(rows):
    cell = defaultdict(list)
    for r in rows:
        cell[(r["n"], round(r["L"] / 500))].append(r["step"])
    med = {k: np.median(v) for k, v in cell.items()}
    keep = [r for r in rows if abs(np.log(r["step"] / med[(r["n"], round(r["L"] / 500))])) <= np.log(1.5)]
    return keep, len(rows) - len(keep)


def summarize(rows):
    coef, resid, r2, n, L = e3_fit(rows)
    d = np.array([e3_fit([rows[i] for i in RNG.integers(0, len(rows), len(rows))])[0] for _ in range(B)])
    ratios = d[:, 1] / d[:, 2]
    per_n = {int(k): float(resid[n == k].mean() / np.mean(np.array([r["step"] for r in rows])[n == k]))
             for k in sorted(set(n))}
    return dict(runs=len(rows), r2=float(r2), c1_ms=1e3 * float(coef[1]), c2_us=1e6 * float(coef[2]),
                crossover=float(coef[1] / coef[2]), crossover_ci=ci(ratios), resid_rel_by_n=per_n,
                violation_pct_cor1={f"{xi}x{xo}": [float(100 * violation_full([coef[1] / coef[2]], xi, xo)[0]),
                                                   ci(100 * violation_full(ratios[:400], xi, xo))]
                                    for xi, xo in POINTS})


def main():
    out = {}
    for stem in FILES:
        p = DATA / f"{stem}.jsonl"
        if not p.exists():
            continue
        for model, rows in e3_rows(p).items():
            keep, dropped = clean(rows)
            res = out[f"{stem}/{model}"] = dict(dropped=dropped, all=summarize(rows), clean=summarize(keep))
            print(f"== {stem} {model}: dropped {dropped}/{len(rows)} unbatched runs")
            for name in ["all", "clean"]:
                s = res[name]
                v = "  ".join(f"{k}: {s['violation_pct_cor1'][k][0]:.1f}%" for k in s["violation_pct_cor1"])
                print(f"   {name:5s} R2 {s['r2']:.3f}  c1 {s['c1_ms']:.3f} ms  c2 {s['c2_us']:.3f} us  "
                      f"c1/c2 {s['crossover']:.0f} [{s['crossover_ci']['lo']:.0f}, {s['crossover_ci']['hi']:.0f}]  "
                      f"resid by n {', '.join(f'{k}:{100 * v:+.0f}%' for k, v in s['resid_rel_by_n'].items())}")
                print(f"         violation {v}")
    (DATA / "e3_robust.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
