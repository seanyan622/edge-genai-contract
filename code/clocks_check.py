"""Align an nvidia-smi clock log (100 ms) with E1 decode steps, per model.

For each request: wall-clock start = ts - last stamp (ts is written right after the stream ends).
Each decode step gets the SM/memory clock and power of the nearest log sample. Reports
  * clocks per 256-step chunk (does the memory clock drop at short contexts?)
  * the steady-state fit (as steady_state.py) and a clock-controlled fit: the SM clock boosts after a
    long (compute-heavy) prefill and decays during decode, so long contexts decode at higher clocks;
    step = a + xi L + b (ref/SM) on chunks at the modal memory clock, after the first 256 steps.
Usage: python clocks_check.py [data/e1_clocks.jsonl data/clocks3.csv]   (writes data/<e1 stem>_clockfit.json)
"""
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

# nvidia-smi logs local wall-clock time without a zone; the measurement machine ran on UTC-7 (PDT)
# on 2026-10-25. Fixing the zone makes the alignment independent of the zone of the machine rerunning it.
LOG_TZ = timezone(timedelta(hours=-7))
from pathlib import Path

import numpy as np

WARM = 2.0


def load_clocks(path):
    t, sm, mem, pw = [], [], [], []
    with open(path, encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row or not row[0][:1].isdigit():
                continue                                       # header lines
            row = [c.strip() for c in row]
            t.append(datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=LOG_TZ).timestamp())
            sm.append(float(row[2])), mem.append(float(row[3]))
            pw.append(float(row[4]) if row[4].replace(".", "").isdigit() else np.nan)
    return np.array(t), np.array(sm), np.array(mem), np.array(pw)


def fit_model(rows, t, sm, mem, pw):
    chunks, per_req = [], []
    for r in rows:
        st = np.asarray(r["stamps"])
        start = r["ts"] - st[-1]
        step = np.diff(st)[1:]
        i = np.clip(np.searchsorted(t, start + st[2:]), 0, len(t) - 1)
        for k in range(0, len(step), 256):
            sl = slice(k, k + 256)
            chunks.append(dict(xin=r["xin_target"], xout=r["eval_count"], chunk=k // 256,
                               L=float(r["prompt_eval_count"] + k + min(256, len(step) - k) / 2),
                               step_ms=1e3 * float(np.median(step[sl])), sm=float(np.median(sm[i[sl]])),
                               mem=float(np.median(mem[i[sl]])), power=float(np.nanmedian(pw[i[sl]]))))
        keep = (st[2:] - st[1]) > WARM
        if keep.sum() >= 200:
            pos = r["prompt_eval_count"] + 1 + np.arange(len(step))
            per_req.append((np.median(step[keep]), pos[keep].mean()))
    # the memory clock the decode mostly ran at (9251 MHz on 8B; 5001 MHz on the small models, whose
    # load leaves the GPU in a lower power state); fit only chunks at that clock
    mems = np.array([x["mem"] for x in chunks if x["chunk"] >= 1])
    vals, counts = np.unique(mems, return_counts=True)
    top_mem = float(vals[np.argmax(counts)])
    out = dict(chunks=chunks, top_mem=top_mem, mem_share=float(counts.max() / counts.sum()))
    m, L = map(np.array, zip(*per_req))
    k = np.polyfit(L, m, 1)
    out["steady"] = dict(n=len(per_req), beta0_ms=1e3 * k[1], xi_us=1e6 * k[0], L_star=k[1] / k[0])
    c = [x for x in chunks if x["mem"] == top_mem and x["chunk"] >= 1]
    L = np.array([x["L"] for x in c])
    y = np.array([x["step_ms"] for x in c])
    ref = float(np.median([x["sm"] for x in c]))
    X = np.c_[np.ones_like(L), L, ref / np.array([x["sm"] for x in c])]
    k = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(0)
    bs = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0]
                   for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))])
    b0 = bs[:, 0] + bs[:, 2]
    out["clock_controlled"] = dict(n_chunks=len(c), ref_sm=ref, beta0_ms=float(k[0] + k[2]), xi_us=1e3 * float(k[1]),
                                   xi_ci_us=(1e3 * np.percentile(bs[:, 1], [2.5, 97.5])).tolist(),
                                   L_star=float((k[0] + k[2]) / k[1]),
                                   L_star_ci=np.percentile(b0 / bs[:, 1], [2.5, 97.5]).tolist(),
                                   r2=float(1 - np.var(y - X @ k) / np.var(y)))
    return out


def main(e1_path="data/e1_clocks.jsonl", clocks_path="data/clocks3.csv"):
    t, sm, mem, pw = load_clocks(clocks_path)
    rows = defaultdict(list)
    for line in open(e1_path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("eval_count", 0) >= 8:
            rows[r["model"]].append(r)
    res = {}
    for model, rs in rows.items():
        f = res[model] = fit_model(rs, t, sm, mem, pw)
        print(f"== {model}: modal memory clock {f['top_mem']:.0f} MHz ({100 * f['mem_share']:.0f}% of chunks)")
        print("   xin  xout chunk  step_ms    SM   mem  power")
        for c in f["chunks"]:
            if c["chunk"] in (0, 1, 7):
                print(f"  {c['xin']:5d} {c['xout']:5d} {c['chunk']:3d}  {c['step_ms']:7.2f} {c['sm']:5.0f} "
                      f"{c['mem']:5.0f} {c['power']:6.1f}")
        s, cc = f["steady"], f["clock_controlled"]
        print(f"   steady: n={s['n']} beta0 {s['beta0_ms']:.2f} ms, xi {s['xi_us']:.3f} us, L* {s['L_star']:.0f}")
        print(f"   clock-controlled (SM at {cc['ref_sm']:.0f} MHz): beta0 {cc['beta0_ms']:.2f} ms, xi {cc['xi_us']:.3f} us "
              f"[{cc['xi_ci_us'][0]:.3f}, {cc['xi_ci_us'][1]:.3f}], L* {cc['L_star']:.0f} "
              f"[{cc['L_star_ci'][0]:.0f}, {cc['L_star_ci'][1]:.0f}], R2 {cc['r2']:.3f}")
    Path(e1_path).with_name(Path(e1_path).stem + "_clockfit.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
