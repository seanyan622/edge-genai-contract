"""Warm-up check and steady-state refit of the E1 step-time profile.

Short requests on the 8B model run at ~17 ms/step while long ones from the same
context run at ~11.5 ms/step, and step times fall within a request: the GPU
clocks ramp up during the first seconds of decode.  This biases xi toward zero
(short contexts look slow), so beta0/xi is inflated.

Steady-state fit: keep only steps after the first WARM seconds of decode, drop
requests with fewer than MIN_STEPS steps left, and regress the per-request
median step time on the mean context of those steps.  Bootstrap over requests.

Usage: python steady_state.py  ->  prints both fits per (file, model), writes data/steady_state.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FILES = {"e1": "q4_0", "e1_8b": "q4_0", "e1_f16": "f16", "e1_llama": "q4_0"}
WARM = 2.0          # seconds of decode discarded
MIN_STEPS = 200
B = 2000


def per_request(r):
    t = np.asarray(r["stamps"])
    s = np.diff(t)[1:]
    pos = r["prompt_eval_count"] + 1 + np.arange(len(s))
    keep = (t[2:] - t[1]) > WARM
    return s, pos, keep


def fit(rows, steady):
    m, L = [], []
    for r in rows:
        s, pos, keep = per_request(r)
        if steady:
            if keep.sum() < MIN_STEPS:
                continue
            s, pos = s[keep], pos[keep]
        m.append(np.median(s)), L.append(pos.mean())
    m, L = np.array(m), np.array(L)
    X = np.c_[np.ones_like(L), L]
    coef = np.linalg.lstsq(X, m, rcond=None)[0]
    pred = X @ coef
    r2 = 1 - np.sum((m - pred) ** 2) / np.sum((m - m.mean()) ** 2)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(m), len(m))
        bs.append(np.linalg.lstsq(X[i], m[i], rcond=None)[0])
    bs = np.array(bs)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(n=len(m), beta0=float(coef[0]), xi=float(coef[1]), r2=float(r2), L_star=float(coef[0] / coef[1]),
                beta0_ci=ci(bs[:, 0]), xi_ci=ci(bs[:, 1]), L_star_ci=ci(bs[:, 0] / bs[:, 1]))


def warmup_gap(rows):
    """Median step time of short (<=256) vs long (>=1024) outputs at the same prompt length <= 1024."""
    g = defaultdict(list)
    for r in rows:
        if r["xin_target"] <= 1024:
            g["short" if r["eval_count"] <= 256 else "long"].append(np.median(np.diff(r["stamps"])[1:]))
    return {k: float(np.median(v)) for k, v in g.items()}


def main():
    out = {}
    for stem, kv in FILES.items():
        p = Path("data") / f"{stem}.jsonl"
        if not p.exists():
            continue
        rows = defaultdict(list)
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("eval_count", 0) >= 8 and not r.get("error"):
                rows[r["model"]].append(r)
        for model, rs in rows.items():
            a, b, w = fit(rs, False), fit(rs, True), warmup_gap(rs)
            out[f"{stem}/{model}"] = dict(kv=kv, all_steps=a, steady=b, warmup=w)
            print(f"{stem:7s} {model:11s} {kv:5s} | short vs long outputs: "
                  f"{1e3 * w.get('short', np.nan):.2f} vs {1e3 * w.get('long', np.nan):.2f} ms/step")
            for name, f in [("all steps", a), ("steady", b)]:
                print(f"   {name:9s} n={f['n']:3d} beta0 {1e3 * f['beta0']:.2f} ms "
                      f"[{1e3 * f['beta0_ci'][0]:.2f}, {1e3 * f['beta0_ci'][1]:.2f}]  "
                      f"xi {1e6 * f['xi']:.3f} us [{1e6 * f['xi_ci'][0]:.3f}, {1e6 * f['xi_ci'][1]:.3f}]  "
                      f"R2 {f['r2']:.3f}  L* {f['L_star']:.0f} [{f['L_star_ci'][0]:.0f}, {f['L_star_ci'][1]:.0f}]")
    Path("data/steady_state.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
