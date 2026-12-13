"""E5: decode times of reasoning-length requests on batched serving, for the deployment test of
data/e5_prereg.md (calibration grid + test workload drawn from measured reasoning-mode lengths).

Own `ollama serve` (q4_0 KV cache, 4 parallel slots); the tray app is restored afterwards.
Each batch is n = 4 concurrent requests of one shape, as in E3 (measure_ollama.e3).

Usage: python e5_deploy.py   ->  data/e5.jsonl, data/e5.log
"""
import json
import random
import threading
import time

import requests

import measure_ollama as mo
import overnight as o
import overnight2 as o2

o.LOG = o.DATA / "e5.log"
o2.SERVE_LOG = o.DATA / "ollama_serve_e5.log"
OUT = o.DATA / "e5.jsonl"
MODEL, N, NUM_CTX = "qwen3:1.7b", 4, 8192


def workload():
    lens = [r["eval_count"] for r in map(json.loads, (o.DATA / "e4_think.jsonl").open(encoding="utf-8"))
            if r["model"] == MODEL and not r.get("error") and r.get("eval_count")]
    rng = random.Random(7)
    calib = [("calib", xi, xo, rep) for rep in range(2) for xi in [256, 1024, 2048, 4096] for xo in [128, 512, 1024]]
    test = [("test", rng.choice([256, 512, 1024, 2048, 4096]), rng.choice(lens), i) for i in range(150)]
    jobs = calib + test
    random.Random(11).shuffle(jobs)                    # no drift aligned with the design
    return jobs


def batch(xi, xo, ipt, rng, seed):
    prompts = [mo.prompt_for(max(1, int((xi - 8) * ipt)), rng) for _ in range(N)]
    res, errs = [None] * N, []
    bar = threading.Barrier(N + 1)
    t0 = [0.0]

    def worker(i):
        bar.wait()
        try:
            res[i] = mo.run(MODEL, prompts[i], xo, NUM_CTX, seed=seed, t0=t0[0])
        except (RuntimeError, requests.RequestException) as e:
            errs.append(repr(e))

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
    for th in ths:
        th.start()
    t0[0] = time.perf_counter()
    bar.wait()
    for th in ths:
        th.join()
    return res, errs


def overlap_ok(res):
    lo = max(r["stamps"][0] for r in res)
    hi = min(r["stamps"][-1] for r in res)
    shortest = min(r["stamps"][-1] - r["stamps"][0] for r in res)
    return (hi - lo) >= 0.9 * shortest, hi - lo


def main():
    rng = random.Random(3)
    done = set()
    if OUT.exists():
        done = {(r["set"], r["xin_target"], r["xout_cap"], r["idx"]) for r in map(json.loads, OUT.open(encoding="utf-8"))}
    jobs = workload()
    o.log(f"E5: {len(jobs)} batches of {N}, {len(done)} already done")
    try:
        with o2.Server(OLLAMA_KV_CACHE_TYPE="q4_0", OLLAMA_NUM_PARALLEL=str(N)):
            o2.preload(MODEL, NUM_CTX)
            ipt = mo.items_per_token(MODEL, NUM_CTX, rng)
            t_end = time.time() + 90                    # warm-up, discarded
            while time.time() < t_end:
                batch(1024, 256, ipt, rng, 0)
            for j, (s, xi, xo, idx) in enumerate(jobs):
                if (s, xi, xo, idx) in done:
                    continue
                for attempt in range(2):
                    res, errs = batch(xi, xo, ipt, rng, idx)
                    ok, ov = (False, 0.0) if errs else overlap_ok(res)
                    if ok:
                        break
                    o.log(f"[{j + 1}/{len(jobs)}] {s} xin={xi} xout={xo} attempt {attempt + 1}: "
                          f"{'error ' + errs[0] if errs else f'not batched (overlap {ov:.1f}s)'}")
                rec = dict(exp="E5", set=s, model=MODEL, n=N, xin_target=xi, xout_cap=xo, idx=idx, batched=ok,
                           ts=time.time(), requests=None if errs else
                           [{k: v for k, v in r.items() if k != "stamps"} | dict(first=r["stamps"][0], last=r["stamps"][-1],
                                                                              n_stamps=len(r["stamps"])) for r in res])
                with OUT.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                if not errs:
                    dt = sum(r["stamps"][-1] - r["stamps"][0] for r in res) / N
                    o.log(f"[{j + 1}/{len(jobs)}] {s} xin={res[0]['prompt_eval_count']} xout={res[0]['eval_count']}/{xo} "
                          f"decode {dt:.1f}s overlap {ov:.1f}s batched={ok}")
            o2.residency("end of E5")
    finally:
        o2.restore_tray()


if __name__ == "__main__":
    main()
