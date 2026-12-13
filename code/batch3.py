"""Third batch (2026-10-25). Two open questions from the earlier batches, then the tray app is restored and the results analyzed.

(c) Why does qwen3:8b with an f16 cache show xi below the bandwidth bound?
  1  E1 subset on qwen3:8b, f16 cache, one slot, with nvidia-smi logging clocks every 100 ms
                                                                 -> data/e1_clocks.jsonl, data/clocks3.csv
(a) Is the large per-request batched cost on 8B (c1 = 5 ms) caused by quantized weights?
  2  E3 on qwen3:8b-q8_0, same grid as the Q4_K_M run (f16 cache, 8 slots)   -> data/e3_w8.jsonl
  3  E3 on a reduced grid that fits fp16 weights (4 slots, n <= 4, contexts <= 1536), for
     qwen3:8b-fp16, qwen3:8b-q8_0 and qwen3:8b (Q4_K_M) on the same server -> data/e3_wprec.jsonl
  4  analysis: E3 fits, bootstrap intervals, clock alignment          -> data/analysis3.txt
Log: data/batch3.log, status: data/batch3_status.json.
"""
import ctypes
import json
import subprocess
import time

import overnight as o
import overnight2 as o2

o.LOG = o.DATA / "batch3.log"
o2.STATUS_FILE = o.DATA / "batch3_status.json"
o2.SERVE_LOG = o.DATA / "ollama_serve_batch3.log"
M8, W8, W16 = "qwen3:8b", "qwen3:8b-q8_0", "qwen3:8b-fp16"
CLOCKS = o.DATA / "clocks3.csv"


def clocks_e1():
    if not o2.preload(M8, 18432):
        raise RuntimeError("qwen3:8b not fully in VRAM")
    q = "timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu"
    fh = CLOCKS.open("w", encoding="utf-8")     # stdout, not -f: -f output is lost when the logger is killed
    logger = subprocess.Popen(["nvidia-smi", f"--query-gpu={q}", "--format=csv,nounits", "-lms", "100"],
                              stdout=fh)
    try:
        o.sh(["measure_ollama.py", "e1", "--models", M8, "--xin", 128, 4096, 8192, 16384,
              "--xout", 256, 2048, "--reps", 2, "--num-ctx", 18432, "--out", "data/e1_clocks.jsonl"],
             3600, "e1_clocks_run.txt")
    finally:
        logger.kill()
        fh.close()
    o2.residency("after e1_clocks")


def e3_w8():
    o2.unload_all()
    xin, ctx = [512, 2048, 4096, 6144], 7680
    if not o2.preload(W8, ctx):
        o2.unload_all()
        xin, ctx = [512, 1536, 2560, 3584], 4608
        if not o2.preload(W8, ctx):
            raise RuntimeError(f"{W8} with 8 slots does not fit in VRAM")
    o.sh(["measure_ollama.py", "e3", "--models", W8, "--n", 1, 2, 4, 8, "--xin", *xin, "--xout", 1024,
          "--reps", 3, "--num-ctx", ctx, "--out", "data/e3_w8.jsonl"], 3 * 3600, "e3_w8_run.txt")
    if not o2.residency("after e3_w8"):
        raise RuntimeError(f"{W8} was not fully in VRAM during E3")


def e3_wprec():
    ctx = 2688
    for m in [W16, W8, M8]:                    # largest first: if fp16 does not fit, the rest still run
        o2.unload_all()
        if not o2.preload(m, ctx):
            o.log(f"{m} with 4 slots at num_ctx={ctx} not fully in VRAM; skipped")
            continue
        o.sh(["measure_ollama.py", "e3", "--models", m, "--n", 1, 2, 4, "--xin", 512, 1024, 1536,
              "--xout", 1024, "--reps", 3, "--num-ctx", ctx, "--out", "data/e3_wprec.jsonl"],
             2 * 3600, "e3_wprec_run.txt")
        o2.residency(f"after e3_wprec {m}")


def analysis():
    for args in (["analyze.py", "e3", "data/e3_w8.jsonl"], ["analyze.py", "e3", "data/e3_wprec.jsonl"],
                 ["uncertainty.py"], ["clocks_check.py"]):
        if any(str(a).endswith(".jsonl") and not (o.HERE / a).exists() for a in args):
            continue
        o.sh(args, 3600, "analysis3.txt")


def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    o.log("batch 3 started")
    try:
        with o2.Server(OLLAMA_KV_CACHE_TYPE="f16", OLLAMA_NUM_PARALLEL="1"):
            o2.step("1_clocks_e1", clocks_e1)
        with o2.Server(OLLAMA_KV_CACHE_TYPE="f16", OLLAMA_NUM_PARALLEL="8"):
            o2.step("2_e3_w8", e3_w8)
        with o2.Server(OLLAMA_KV_CACHE_TYPE="f16", OLLAMA_NUM_PARALLEL="4"):
            o2.step("3_e3_wprec", e3_wprec)
    except Exception as e:
        o.log(f"server phase aborted: {e!r}")
    finally:
        o2.restore_tray()
    o2.step("4_analysis", analysis)
    o.log("batch 3 finished: " + json.dumps({k: v["ok"] for k, v in o.STATUS.items()}))


if __name__ == "__main__":
    main()
