"""Fit the decode-latency model to the E1 measurements.

Per decode step at context length L:  t(L) = beta0 + xi * L.
Summed over x_out steps from context x_in:
    T_dec = beta0 * x_out + xi * (x_in * x_out + x_out (x_out - 1) / 2)       (full)
The conventional linear token-cost model drops the last term:
    T_dec = beta0 * x_out + xi * x_in * x_out                                 (linear)

Usage: python fit_profile.py data/e1.jsonl  ->  prints the fits, writes data/e1_profile.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path):
    recs = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("eval_count", 0) >= 8:
            recs[r["model"]].append(r)
    return recs


def ols(X, y, w=None):
    w = np.ones_like(y) if w is None else w
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    pred = X @ coef
    r2 = 1 - np.sum(w * (y - pred) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2)
    return coef, pred, r2


def fit_model(rs):
    xin = np.array([r["prompt_eval_count"] for r in rs], float)
    xout = np.array([r["eval_count"] for r in rs], float)
    T = np.array([r["eval_duration"] for r in rs], float) / 1e9
    pre = np.array([r["prompt_eval_duration"] for r in rs], float) / 1e9
    tri = xout * (xout - 1) / 2
    out = dict(n_requests=len(rs))

    # (A) mean step time vs mean context: robust estimate of beta0, xi
    m = T / xout
    (b0, xi), _, r2 = ols(np.c_[np.ones_like(m), xin + (xout - 1) / 2], m, w=xout)
    out.update(beta0=b0, xi=xi, r2_step=r2, crossover_L=b0 / xi)

    # (B) total decode time: full vs linear vs constant-only model (relative error)
    for name, X in [("full", np.c_[xout, xin * xout + tri]),
                    ("linear", np.c_[xout, xin * xout]),
                    ("const", np.c_[xout])]:
        coef, pred, r2 = ols(X, T, w=1 / T ** 2)          # weights -> relative errors
        out[f"T_{name}"] = dict(coef=coef.tolist(), r2=1 - np.sum((T - pred) ** 2) / np.sum((T - T.mean()) ** 2),
                                mape=float(np.mean(np.abs(pred / T - 1))))
    # (B') with the single (beta0, xi) of (A), no refit
    pred = b0 * xout + xi * (xin * xout + tri)
    out["T_full_fromA_mape"] = float(np.mean(np.abs(pred / T - 1)))

    # (C) per-token stream timestamps: median step time per context bin
    L, dt = [], []
    for r in rs:
        s = np.diff(np.asarray(r["stamps"]))[1:]          # drop the first-token step
        L.append(r["prompt_eval_count"] + 1 + np.arange(len(s)))
        dt.append(s)
    L, dt = np.concatenate(L), np.concatenate(dt)
    edges = np.unique(np.quantile(L, np.linspace(0, 1, 41)))
    idx = np.digitize(L, edges[1:-1])
    Lb = np.array([np.median(L[idx == i]) for i in range(len(edges) - 1)])
    tb = np.array([np.median(dt[idx == i]) for i in range(len(edges) - 1)])
    (c0, c1), _, r2c = ols(np.c_[np.ones_like(Lb), Lb], tb)
    out.update(stream_beta0=c0, stream_xi=c1, stream_r2=r2c,
               stream_bins=dict(L=Lb.tolist(), step=tb.tolist()))

    # (D) prefill: p0 + p1 x_in + p2 x_in^2
    coef, _, r2p = ols(np.c_[np.ones_like(xin), xin, xin ** 2], pre)
    out.update(prefill=coef.tolist(), prefill_r2=r2p)
    return out


def main(path):
    recs = load(path)
    res = {}
    for model, rs in recs.items():
        f = fit_model(rs)
        res[model] = f
        print(f"\n== {model}  ({f['n_requests']} requests)")
        print(f"step time  beta0 = {1e3 * f['beta0']:.3f} ms, xi = {1e6 * f['xi']:.4f} us/token, "
              f"R^2 = {f['r2_step']:.3f};  crossover L* = beta0/xi = {f['crossover_L']:.0f} tokens")
        print(f"stream     beta0 = {1e3 * f['stream_beta0']:.3f} ms, xi = {1e6 * f['stream_xi']:.4f} us/token, "
              f"R^2 = {f['stream_r2']:.3f}")
        for name in ["full", "linear", "const"]:
            t = f[f"T_{name}"]
            print(f"T_dec {name:6s} R^2 = {t['r2']:.4f}  MAPE = {100 * t['mape']:.2f}%  coef = {t['coef']}")
        print(f"T_dec full with (A) parameters, MAPE = {100 * f['T_full_fromA_mape']:.2f}%")
        print(f"prefill    coef = {f['prefill']}, R^2 = {f['prefill_r2']:.3f}")
    Path(path).with_name(Path(path).stem + "_profile.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/e1.jsonl")
