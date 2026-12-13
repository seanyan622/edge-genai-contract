"""E5b: as E5, with long reasoning outputs (x_out up to 8192) and a GPU drift probe (data/e5b_prereg.md).

Usage: python e5b_deploy.py   ->  data/e5b.jsonl, data/e5b.log
"""
import json
import math
import random
import statistics
import time

import e5_deploy as e5
import measure_ollama as mo
import overnight as o
import overnight2 as o2

o.LOG = o.DATA / "e5b.log"
o2.SERVE_LOG = o.DATA / "ollama_serve_e5b.log"
OUT = o.DATA / "e5b.jsonl"
e5.NUM_CTX = 16384
PROBE, SLOW, TRIES = (256, 128), 1.10, 3


def workload():
    rng = random.Random(7)
    calib = [("calib", xi, xo, rep) for rep in range(2) for xi in [256, 512, 1024] for xo in [256, 1024, 4096, 8192]]
    test = [("test", rng.choice([256, 512, 1024]), round(math.exp(rng.uniform(math.log(256), math.log(8192)))), i)
            for i in range(100)]
    jobs = calib + test
    random.Random(11).shuffle(jobs)
    return jobs


def ms_per_token(res):
    return 1000 * statistics.mean((r["stamps"][-1] - r["stamps"][0]) / max(r["eval_count"] - 1, 1) for r in res)


def probe(ipt, rng):
    res, errs = e5.batch(*PROBE, ipt, rng, 0)
    return float("inf") if errs else ms_per_token(res)


def main():
    rng = random.Random(3)
    done = set()
    if OUT.exists():
        done = {(r["set"], r["xin_target"], r["xout_cap"], r["idx"]) for r in map(json.loads, OUT.open(encoding="utf-8"))}
    jobs = workload()
    o.log(f"E5b: {len(jobs)} batches of {e5.N}, {len(done)} already done")
    try:
        with o2.Server(OLLAMA_KV_CACHE_TYPE="q4_0", OLLAMA_NUM_PARALLEL=str(e5.N)):
            o2.preload(e5.MODEL, e5.NUM_CTX)
            ipt = mo.items_per_token(e5.MODEL, e5.NUM_CTX, rng)
            t_end = time.time() + 90                     # warm-up, discarded
            while time.time() < t_end:
                e5.batch(1024, 256, ipt, rng, 0)
            ref = statistics.median(probe(ipt, rng) for _ in range(5))
            o.log(f"reference probe {ref:.2f} ms/token")
            for j, (s, xi, xo, idx) in enumerate(jobs):
                if (s, xi, xo, idx) in done:
                    continue
                for attempt in range(TRIES):
                    for b_try in range(2):
                        res, errs = e5.batch(xi, xo, ipt, rng, idx)
                        ok, ov = (False, 0.0) if errs else e5.overlap_ok(res)
                        if ok:
                            break
                    pr = probe(ipt, rng)
                    drift = pr > SLOW * ref
                    if not drift:
                        break
                    o.log(f"[{j + 1}/{len(jobs)}] probe {pr:.2f} ms/token vs ref {ref:.2f}: drift, waiting 60 s")
                    time.sleep(60)
                rec = dict(exp="E5b", set=s, model=e5.MODEL, n=e5.N, xin_target=xi, xout_cap=xo, idx=idx, batched=ok,
                           drift=drift, probe_ms=pr, ref_ms=ref, ts=time.time(), requests=None if errs else
                           [{k: v for k, v in r.items() if k != "stamps"} | dict(first=r["stamps"][0], last=r["stamps"][-1],
                                                                              n_stamps=len(r["stamps"])) for r in res])
                with OUT.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                if not errs:
                    o.log(f"[{j + 1}/{len(jobs)}] {s} xin={res[0]['prompt_eval_count']} xout={res[0]['eval_count']}/{xo} "
                          f"{ms_per_token(res):.2f} ms/tok probe {pr:.2f} batched={ok} drift={drift}")
            o2.residency("end of E5b")
    finally:
        o2.restore_tray()


if __name__ == "__main__":
    main()
