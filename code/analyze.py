"""Analysis of E3 (concurrency) and E4 (realized output length).

E3  In the window where all n concurrent requests are decoding, every request
    advances one token per batched step, so the per-request step time is the
    batch step time. Fit over runs (homogeneous context L per run):
        t(n, L) = c0 + c1 n + c2 n L
    c0 is shared by the batch (weight streaming, launch overhead); c1 + c2 L is
    the marginal step cost one more request adds. The marginal crossover
    L_m = c1 / c2 is the context beyond which a request's own KV-cache cost
    exceeds its context-independent marginal cost.
E4  Distribution of realized output length under a max_tokens cap, and the cost
    of provisioning a freshness target for the cap, the (1 - eps)-quantile, or the mean.

Usage: python analyze.py e3 data/e3.jsonl | python analyze.py e4 data/e4.jsonl [profile.json ...]
Results go to data/<input stem>_fit.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def e3_run_stats(rec):
    reqs = rec["requests"]
    lo = max(r["stamps"][0] for r in reqs)
    hi = min(r["stamps"][-1] for r in reqs)
    steps, ctx = [], []
    for r in reqs:
        s = np.asarray(r["stamps"])
        k = np.where((s[1:] > lo) & (s[1:] <= hi))[0]          # steps ending inside the window
        if len(k) < 20:
            continue
        steps.append(np.median(np.diff(s)[k]))
        ctx.append(r["prompt_eval_count"] + np.mean(k) + 1)
    if not steps:
        return None
    return dict(n=rec["n"], L=float(np.mean(ctx)), step=float(np.mean(steps)),
                overlap=hi - lo, used=len(steps))


def e3(path):
    by_model = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        if any(r is None for r in rec["requests"]):         # incomplete run (failed request)
            continue
        st = e3_run_stats(rec)
        if st:
            by_model[rec["model"]].append(st)
    res = {}
    for model, rows in by_model.items():
        n = np.array([r["n"] for r in rows], float)
        L = np.array([r["L"] for r in rows])
        t = np.array([r["step"] for r in rows])
        X = np.c_[np.ones_like(n), n, n * L]
        coef, *_ = np.linalg.lstsq(X, t, rcond=None)
        pred = X @ coef
        r2 = 1 - np.sum((t - pred) ** 2) / np.sum((t - t.mean()) ** 2)
        c0, c1, c2 = coef
        table = defaultdict(dict)
        for r in rows:
            table[r["n"]].setdefault(round(r["L"], -2), []).append(r["step"])
        res[model] = dict(c0=c0, c1=c1, c2=c2, r2=r2, runs=len(rows),
                          marginal_crossover_L=c1 / c2 if c2 > 0 else None,
                          mean_overlap_s=float(np.mean([r["overlap"] for r in rows])),
                          step_ms={str(k): {str(l): 1e3 * float(np.mean(v)) for l, v in sorted(d.items())}
                                   for k, d in sorted(table.items())})
        print(f"\n== E3 {model}: {len(rows)} runs, R^2 = {r2:.3f}, mean overlap {res[model]['mean_overlap_s']:.1f}s")
        print(f"shared per-step c0 = {1e3 * c0:.3f} ms; marginal per request c1 = {1e3 * c1:.4f} ms "
              f"+ c2 L with c2 = {1e6 * c2:.4f} us/token")
        if c2 > 0:
            print(f"marginal crossover L_m = c1/c2 = {c1 / c2:.0f} tokens "
                  f"(single-request crossover is beta0/xi from E1)")
        for k in sorted(table):
            print(f"  n={k}: " + ", ".join(f"L~{l:.0f}: {1e3 * np.mean(v):.2f} ms" for l, v in sorted(table[k].items())))
    Path(path).with_name(f"{Path(path).stem}_fit.json").write_text(json.dumps(res, indent=1))
    return res


def e4(path, *profile_paths):
    by_model = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("eval_count"):
            by_model[r["model"]].append(r)
    prof = {}
    for pp in profile_paths:                                   # merged profiles; later files win
        if Path(pp).exists():
            prof.update(json.loads(Path(pp).read_text()))
    res = {}
    for model, rs in by_model.items():
        x = np.array([r["eval_count"] for r in rs], float)
        xin = float(np.median([r["prompt_eval_count"] for r in rs]))
        cap = rs[0]["cap"]
        q = {f"p{int(100 * a)}": float(np.quantile(x, a)) for a in [0.5, 0.9, 0.95, 0.99]}
        out = dict(n=len(x), cap=cap, xin_median=xin, mean=float(x.mean()), max=float(x.max()),
                   hit_cap=float(np.mean(x >= cap)), **q)
        # inference workload b(x_out) with the measured profile of this model (if any)
        pf = prof.get(model)
        if pf:
            b0, xi = pf["beta0"], pf["xi"]
            b = lambda xo: b0 * xo + xi * (xin * xo + xo * (xo - 1) / 2)
            # provisioning cost of a fixed freshness target scales with b when the
            # inference phase dominates (kappa ~ sqrt(b c_f), cost ~ kappa^2)
            out["cost_ratio_vs_cap"] = {k: b(out[k]) / b(cap) for k in ["p95", "p99", "mean"]}
            ok = {k: float(np.mean(x <= out[k])) for k in ["p95", "p99"]}
            out["on_time_rate"] = ok
        res[model] = out
        print(f"\n== E4 {model}: {len(x)} prompts, cap {cap}, median x_in {xin:.0f}")
        print(f"mean {x.mean():.0f}, p50 {q['p50']:.0f}, p90 {q['p90']:.0f}, p95 {q['p95']:.0f}, "
              f"p99 {q['p99']:.0f}, max {x.max():.0f}, hit cap {100 * out['hit_cap']:.1f}%")
        if pf:
            print("inference cost relative to provisioning for the cap: " +
                  ", ".join(f"{k} {100 * v:.1f}%" for k, v in out["cost_ratio_vs_cap"].items()))
    Path(path).with_name(f"{Path(path).stem}_fit.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    {"e3": e3, "e4": e4}[sys.argv[1]](*sys.argv[2:])
