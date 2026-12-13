"""Bootstrap confidence intervals for the measured cost profile, and E3 residual checks.

E1  resample requests (per model) and refit t(L) = beta0 + xi L (fit A of fit_profile.py).
E3  resample runs (per model) and refit t(n, L) = c0 + c1 n + c2 n L (analyze.py).
    Residual checks: mean residual per batch size n, and two alternative models,
    (i) an extra shared context term c3 L, (ii) c2 allowed to differ for n = 1.
Also reports the batched-shape freshness violation of Corollary 1 at the bootstrap
draws, so every number derived from E3 carries an interval.

Usage: python uncertainty.py   (writes data/uncertainty.json)
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze import e3_run_stats
from fit_profile import load, ols

B = 2000
RNG = np.random.default_rng(2027)
DATA = Path(__file__).with_name("data")


def ci(v):
    v = np.asarray(v)
    return dict(est=float(np.median(v)), lo=float(np.quantile(v, 0.025)), hi=float(np.quantile(v, 0.975)))


def e1_fit(rs):
    xin = np.array([r["prompt_eval_count"] for r in rs], float)
    xout = np.array([r["eval_count"] for r in rs], float)
    m = np.array([r["eval_duration"] for r in rs], float) / 1e9 / xout
    (b0, xi), _, _ = ols(np.c_[np.ones_like(m), xin + (xout - 1) / 2], m, w=xout)
    return b0, xi


def e1_boot(path):
    res = {}
    for model, rs in load(path).items():
        b0, xi = e1_fit(rs)
        draws = []
        for _ in range(B):
            idx = RNG.integers(0, len(rs), len(rs))
            draws.append(e1_fit([rs[i] for i in idx]))
        d = np.array(draws)
        res[model] = dict(n=len(rs), beta0_ms=ci(1e3 * d[:, 0]), xi_us=ci(1e6 * d[:, 1]),
                          crossover=ci(d[:, 0] / d[:, 1]), point=dict(beta0=b0, xi=xi))
    return res


def e3_rows(path):
    by_model = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        if any(r is None for r in rec["requests"]):
            continue
        st = e3_run_stats(rec)
        if st:
            by_model[rec["model"]].append(st)
    return by_model


def e3_fit(rows, extra=None):
    n = np.array([r["n"] for r in rows], float)
    L = np.array([r["L"] for r in rows])
    t = np.array([r["step"] for r in rows])
    cols = [np.ones_like(n), n, n * L]
    if extra == "shared_L":
        cols.append(L)
    if extra == "n1":
        cols.append((n == 1) * L)
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    pred = X @ coef
    r2 = 1 - np.sum((t - pred) ** 2) / np.sum((t - t.mean()) ** 2)
    return coef, t - pred, r2, n, L


def violation(c1, c2, xin, xout):
    """Freshness violation of a menu sized without the x_out^2 term, inference phase only
    (upper bound of Corollary 1's ratio, reached when inference dominates kappa)."""
    full = c1 * xout + c2 * (xin * xout + xout * (xout - 1) / 2)
    lin = c1 * xout + c2 * xin * xout
    return full / lin - 1


POINTS = [(200, 100), (200, 1600), (4096, 4096), (16384, 16384)]


def violation_full(ratios, xin, xout):
    """Corollary 1 violation with the full kappa (communication phases included), for the
    batched shape of experiments.py at each bootstrap draw of c1/c2."""
    from experiments import shape_params
    from model import allocation, b_linear, delay
    v = []
    for r in ratios:
        p = shape_params(r).with_(xin=xin, xout=xout)
        Bu, f, Bd = allocation(p, 1.0, b=b_linear(p))
        v.append(float(delay(p, Bu, f, Bd) - 1))
    return np.array(v)


def e3_boot(path):
    res = {}
    for model, rows in e3_rows(path).items():
        coef, resid, r2, n, L = e3_fit(rows)
        per_n = {int(k): dict(mean_resid_ms=1e3 * float(resid[n == k].mean()),
                              rel=float(resid[n == k].mean() / np.mean([r["step"] for r, kk in zip(rows, n) if kk == k])))
                 for k in sorted(set(n))}
        alt = {}
        for name in ["shared_L", "n1"]:
            c, _, r2a, _, _ = e3_fit(rows, name)
            alt[name] = dict(coef=[float(x) for x in c], r2=r2a)
        draws = []
        for _ in range(B):
            idx = RNG.integers(0, len(rows), len(rows))
            c, *_ = e3_fit([rows[i] for i in idx])
            draws.append(c)
        d = np.array(draws)
        viol = {f"{xi}x{xo}": ci(100 * violation(d[:, 1], d[:, 2], xi, xo)) for xi, xo in POINTS}
        ratios = (d[:, 1] / d[:, 2])[:400]                     # 400 draws suffice for the percentiles
        viol_full = {f"{xi}x{xo}": ci(100 * violation_full(ratios, xi, xo)) for xi, xo in POINTS}
        res[model] = dict(runs=len(rows), r2=r2, c0_ms=ci(1e3 * d[:, 0]), c1_ms=ci(1e3 * d[:, 1]),
                          c2_us=ci(1e6 * d[:, 2]), crossover=ci(d[:, 1] / d[:, 2]),
                          resid_by_n=per_n, alternatives=alt, violation_pct_inference_only=viol,
                          violation_pct_cor1=viol_full)
    return res


E1_FILES = ["e1", "e1_gemma", "e1_8b", "e1_f16", "e1_llama"]           # q4_0 KV unless the name says f16
E3_FILES = ["e3", "e3_f16", "e3_w8", "e3_wprec", "e3_llama"]   # e3_w8/e3_wprec: 8B weight-precision runs (batch 3)


def main():
    out = dict(B=B)
    out.update({k: e1_boot(DATA / f"{k}.jsonl") for k in E1_FILES if (DATA / f"{k}.jsonl").exists()})
    out.update({k: e3_boot(DATA / f"{k}.jsonl") for k in E3_FILES if (DATA / f"{k}.jsonl").exists()})
    (DATA / "uncertainty.json").write_text(json.dumps(out, indent=1))
    for k in [k for k in E1_FILES if k in out]:
        for m, r in out[k].items():
            print(f"{k} {m}: beta0 {r['beta0_ms']['est']:.2f} [{r['beta0_ms']['lo']:.2f}, {r['beta0_ms']['hi']:.2f}] ms, "
                  f"xi {r['xi_us']['est']:.3f} [{r['xi_us']['lo']:.3f}, {r['xi_us']['hi']:.3f}] us, "
                  f"L* {r['crossover']['est']:.0f} [{r['crossover']['lo']:.0f}, {r['crossover']['hi']:.0f}]")
    for k, m, r in [(k, m, r) for k in E3_FILES if k in out for m, r in out[k].items()]:
        print(f"{k} {m}: R2 {r['r2']:.3f}; c0 {r['c0_ms']['est']:.2f} [{r['c0_ms']['lo']:.2f}, {r['c0_ms']['hi']:.2f}] ms; "
              f"c1 {r['c1_ms']['est']:.3f} [{r['c1_ms']['lo']:.3f}, {r['c1_ms']['hi']:.3f}] ms; "
              f"c2 {r['c2_us']['est']:.3f} [{r['c2_us']['lo']:.3f}, {r['c2_us']['hi']:.3f}] us; "
              f"c1/c2 {r['crossover']['est']:.0f} [{r['crossover']['lo']:.0f}, {r['crossover']['hi']:.0f}]")
        print("   residual by n (ms, rel): " + ", ".join(f"n={k}: {v['mean_resid_ms']:+.3f} ({100 * v['rel']:+.1f}%)"
                                                     for k, v in r["resid_by_n"].items()))
        for name, a in r["alternatives"].items():
            print(f"   alt {name}: R2 {a['r2']:.3f}, coef {['%.3g' % c for c in a['coef']]}")
        print("   violation (inference-only bound) %: " + ", ".join(
            f"{k}: {v['est']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}]" for k, v in r["violation_pct_inference_only"].items()))
        print("   violation (Cor. 1, full kappa) %: " + ", ".join(
            f"{k}: {v['est']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}]" for k, v in r["violation_pct_cor1"].items()))


if __name__ == "__main__":
    main()
