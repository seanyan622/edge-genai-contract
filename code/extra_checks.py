"""Additional checks (no new measurements; reuses E1/E4 data).

P  prefill: share of request time spent in prefill, from E1.
G  guard band: cross-validated prediction error of the fitted decode-time model on real
   requests, the margin that makes 95% of them meet a provisioned target, and its profit
   cost at the default point.
L  length prediction: provisioning at a per-request-type quantile instead of a global one
   (a request type is a stand-in for an output-length predictor); 2-fold cross-validation
   over topics, so quantiles are never evaluated on the prompts they were estimated from.
X  value of screening vs output length at fixed task value, with the measured batched
   workload shape (connects the gain to generation length).

Usage: python extra_checks.py   (writes data/extra_checks.json)
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from baselines import best_single_contract
from experiments import shape_params
from fit_profile import load, ols
from measure_ollama import TASKS, TOPICS
from model import Params, Types, kappa, screening

DATA = Path(__file__).with_name("data")
RNG = np.random.default_rng(2027)


def prefill(recs):
    out = {}
    for model, rs in recs.items():
        rows = defaultdict(list)
        for r in rs:
            pre, dec = r["prompt_eval_duration"] / 1e9, r["eval_duration"] / 1e9
            rows[(r["xin_target"], r["xout_cap"])].append(pre / (pre + dec))
        out[model] = {f"{xi}x{xo}": float(np.mean(v)) for (xi, xo), v in sorted(rows.items())}
    return out


def guard_band(recs, folds=5):
    out = {}
    for model, rs in recs.items():
        rs = [r for r in rs if r["eval_count"] >= 32]
        idx = RNG.permutation(len(rs))
        ratio = np.empty(len(rs))
        for k in range(folds):
            test = idx[k::folds]
            train = np.setdiff1d(idx, test)
            tr = [rs[i] for i in train]
            xin = np.array([r["prompt_eval_count"] for r in tr], float)
            xo = np.array([r["eval_count"] for r in tr], float)
            m = np.array([r["eval_duration"] for r in tr], float) / 1e9 / xo
            (b0, xi), _, _ = ols(np.c_[np.ones_like(m), xin + (xo - 1) / 2], m, w=xo)
            for i in test:
                r = rs[i]
                n, L0 = r["eval_count"], r["prompt_eval_count"]
                pred = b0 * n + xi * (L0 * n + n * (n - 1) / 2)
                ratio[i] = (r["eval_duration"] / 1e9) / pred
        q95 = float(np.quantile(ratio, 0.95))
        out[model] = dict(n=len(rs), mape=float(np.mean(np.abs(ratio - 1))), ratio_p50=float(np.median(ratio)),
                          ratio_p95=q95, ratio_p99=float(np.quantile(ratio, 0.99)),
                          on_time_without_band=float(np.mean(ratio <= 1)))
    # profit cost of provisioning the inference phase for (1 + delta) b at the default point
    p, T = Params(), Types.uniform(1, 10)
    wi = screening(p, T).profit()
    for model, r in out.items():
        delta = max(r["ratio_p95"] - 1, 0)
        p2 = p.with_(xi=p.xi * (1 + delta))
        r["guard_band"] = delta
        r["profit_loss_pct"] = 100 * (1 - screening(p2, T).profit() / wi)
    return out


def length_prediction(path, profile):
    prof = json.loads(Path(profile).read_text())
    rs = [json.loads(l) for l in open(path, encoding="utf-8")]
    out = {}
    for model in sorted({r["model"] for r in rs}):
        if model not in prof:
            continue
        b0, xi = prof[model]["beta0"], prof[model]["xi"]
        rr = [r for r in rs if r["model"] == model and r.get("eval_count")]
        cap = rr[0]["cap"]
        xin = float(np.median([r["prompt_eval_count"] for r in rr]))
        b = lambda x: b0 * x + xi * (xin * x + x * (x - 1) / 2)
        task = np.array([next(i for i, t in enumerate(TASKS) if r["prompt"].startswith(t.split("{t}")[0]))
                         for r in rr])
        topic = np.array([r["prompt"] for r in rr])
        x = np.array([r["eval_count"] for r in rr], float)
        res = {}
        for eps in [0.05, 0.10]:
            q = 1 - eps
            cost_g, cost_c, ok_g, ok_c = [], [], [], []
            # 2-fold split over topics: quantiles estimated on one half, applied to the other
            tid = np.array([topic_id(r["prompt"]) for r in rr])
            for fold in range(2):
                test, train = tid % 2 == fold, tid % 2 != fold
                g = np.quantile(x[train], q)
                for i in np.where(test)[0]:
                    c = np.quantile(x[train & (task == task[i])], q)
                    cost_g.append(b(g) / b(cap)); ok_g.append(x[i] <= g)
                    cost_c.append(b(c) / b(cap)); ok_c.append(x[i] <= c)
            res[f"eps={eps}"] = dict(global_cost=float(np.mean(cost_g)), global_on_time=float(np.mean(ok_g)),
                                     per_type_cost=float(np.mean(cost_c)), per_type_on_time=float(np.mean(ok_c)))
        res["mean_cost"] = float(np.mean([b(v) for v in x]) / b(cap))
        out[model] = res
    return out


def topic_id(prompt):
    return next(i for i, t in enumerate(TOPICS) if t in prompt)


def screening_vs_length(shape_ratio, xin=200, V=100.0):
    rows = []
    T = Types.uniform(1, 10)
    for xo in [50, 100, 200, 400, 800, 1600, 3200]:
        p = shape_params(shape_ratio).with_(xin=xin, xout=xo, V=V)
        wi, sc = screening(p, T), best_single_contract(p, T)
        rows.append(dict(xout=xo, kappa=kappa(p), r=2 * kappa(p) * np.sqrt(10) / V,
                         WI=wi.profit(), SC=sc.profit(), gain_pct=100 * (wi.profit() / sc.profit() - 1),
                         part_WI=wi.participation(), part_SC=sc.participation()))
    return rows


def main():
    recs = load(DATA / "e1.jsonl")
    out = dict(prefill=prefill(recs), guard=guard_band(recs),
               length_prediction=length_prediction(DATA / "e4.jsonl", DATA / "e1_profile.json"))
    e3 = json.loads((DATA / "e3_fit.json").read_text())
    out["screening_vs_length"] = {m: screening_vs_length(f["marginal_crossover_L"]) for m, f in e3.items()}
    out["screening_vs_length_paper_shape"] = screening_vs_length(0.0)
    (DATA / "extra_checks.json").write_text(json.dumps(out, indent=1))
    print("== prefill share of request time (E1)")
    for m, d in out["prefill"].items():
        print(m, {k: round(100 * v, 1) for k, v in d.items() if k.split("x")[1] in ("256", "2048")})
    print("== guard band (cross-validated actual/predicted decode time)")
    for m, d in out["guard"].items():
        print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    print("== provisioning: global vs per-type quantile (cost relative to the cap)")
    for m, d in out["length_prediction"].items():
        print(m, json.dumps(d))
    print("== value of screening vs x_out (V=100, x_in=200)")
    for m, rows in list(out["screening_vs_length"].items()) + [("paper shape", out["screening_vs_length_paper_shape"])]:
        print(m)
        for r in rows:
            print("   " + ", ".join(f"{k}={v:.3g}" for k, v in r.items()))


if __name__ == "__main__":
    main()
