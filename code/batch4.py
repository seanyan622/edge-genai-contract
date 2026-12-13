"""Fourth batch (2026-10-25): a second model family, Llama-3.2, to test whether the Qwen3 results
depend on the family. Predictions were fixed before the run.
Waits for batch 3 to finish, downloads the two models on the tray app, then:

  0  pilot: raw counting continuation must reach num_predict on both models (no early EOS)
  1  E1 on llama3.2:3b and llama3.2:1b, 4-bit cache (as the user's tray app), one slot,
     same grid as qwen3:8b, nvidia-smi clocks logged      -> data/e1_llama.jsonl, data/clocks4_e1.csv
  2  E3 on llama3.2:3b, 16-bit cache, 8 slots, same grid as qwen3:1.7b in e3_f16
                                                           -> data/e3_llama.jsonl, data/clocks4_e3.csv
  3  analysis                                              -> data/analysis4.txt
Log: data/batch4.log, status: data/batch4_status.json. The tray app is restored at the end.
"""
import ctypes
import json
import subprocess
import time
from contextlib import contextmanager

import overnight as o
import overnight2 as o2
from measure_ollama import prompt_for, run

o.LOG = o.DATA / "batch4.log"
o2.STATUS_FILE = o.DATA / "batch4_status.json"
o2.SERVE_LOG = o.DATA / "ollama_serve_batch4.log"
L3, L1 = "llama3.2:3b", "llama3.2:1b"


@contextmanager
def clock_log(path):
    q = "timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu"
    fh = path.open("w", encoding="utf-8")     # stdout, not -f: -f output is lost when the logger is killed
    p = subprocess.Popen(["nvidia-smi", f"--query-gpu={q}", "--format=csv,nounits", "-lms", "100"], stdout=fh)
    try:
        yield
    finally:
        p.kill()
        fh.close()


def wait_batch3(limit_h=4):
    t0 = time.time()
    while time.time() - t0 < limit_h * 3600:
        st = json.loads((o.DATA / "batch3_status.json").read_text()) if (o.DATA / "batch3_status.json").exists() else {}
        if "4_analysis" in st:
            return
        time.sleep(30)
    raise RuntimeError("batch 3 did not finish in time")


def pull():
    """Download on the tray app, after batch 3: a pull during a measurement shares the server process
    (a pull during batch 3's e3_w8 may have added noise there)."""
    if not o.server_up(120):
        raise RuntimeError("tray app not responding")
    for m in [L3, L1]:
        r = subprocess.run([str(o.OLLAMA_DIR / "ollama.exe"), "pull", m], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=3600)
        o.log(f"pull {m}: exit {r.returncode}")
        if r.returncode != 0:
            raise RuntimeError(f"pull {m} failed: {r.stdout[-300:]} {r.stderr[-300:]}")


def pilot():
    import random
    rng = random.Random(1)
    for m in [L3, L1]:
        run(m, prompt_for(50, rng), 16, 4096)
        r = run(m, prompt_for(1500, rng), 512, 4096)
        o.log(f"pilot {m}: prompt {r['prompt_eval_count']} tokens, generated {r['eval_count']}/512 ({r['done_reason']})")
        if r["eval_count"] < 500:
            raise RuntimeError(f"{m} stops early on counting prompts; E1/E3 would be too short")


def e1_llama():
    with clock_log(o.DATA / "clocks4_e1.csv"):               # one log for both models
        for m in [L3, L1]:
            o2.unload_all()
            if not o2.preload(m, 36864):
                raise RuntimeError(f"{m} not fully in VRAM")
            o.sh(["measure_ollama.py", "e1", "--models", m,
                  "--xin", 128, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768,
                  "--xout", 64, 256, 1024, 2048, "--reps", 3, "--num-ctx", 36864, "--out", "data/e1_llama.jsonl"],
                 3 * 3600, "e1_llama_run.txt")
            if not o2.residency(f"after e1 {m}"):
                raise RuntimeError(f"{m} was not fully in VRAM during E1")


def e3_llama():
    o2.unload_all()
    if not o2.preload(L3, 10240):
        raise RuntimeError(f"{L3} with 8 slots not fully in VRAM")
    with clock_log(o.DATA / "clocks4_e3.csv"):
        o.sh(["measure_ollama.py", "e3", "--models", L3, "--n", 2, "--xin", 512, "--xout", 256, "--reps", 1,
              "--num-ctx", 10240, "--out", "data/e3_llama_sanity.jsonl"], 900, "e3_llama_run.txt")
        rec = json.loads(open(o.DATA / "e3_llama_sanity.jsonl", encoding="utf-8").read().splitlines()[-1])
        ov = min(r["stamps"][-1] for r in rec["requests"]) - max(r["stamps"][0] for r in rec["requests"])
        o.log(f"sanity: decode overlap of 2 concurrent requests = {ov:.2f}s")
        if ov <= 0.2:
            raise RuntimeError("requests did not run concurrently; E3 skipped")
        o.sh(["measure_ollama.py", "e3", "--models", L3, "--n", 1, 2, 4, 8, "--xin", 512, 2048, 4096, 8192,
              "--xout", 1536, "--reps", 3, "--num-ctx", 10240, "--out", "data/e3_llama.jsonl"],
             3 * 3600, "e3_llama_run.txt")
    if not o2.residency("after e3_llama"):
        raise RuntimeError(f"{L3} was not fully in VRAM during E3")


def analysis():
    errs = []
    runs = [["fit_profile.py", "data/e1_llama.jsonl"], ["steady_state.py"],
            ["analyze.py", "e3", "data/e3_llama.jsonl"], ["uncertainty.py"], ["roofline.py"]]
    runs += [["clocks_check.py", "data/e1_llama.jsonl", "data/clocks4_e1.csv"]]
    for args in runs:
        if any(str(a).endswith((".jsonl", ".csv")) and not (o.HERE / a).exists() for a in args):
            continue
        try:
            o.sh(args, 3600, "analysis4.txt")
        except Exception as e:
            errs.append(f"{args}: {e}")
    if errs:
        raise RuntimeError("; ".join(errs))


def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    o.log("batch 4 waiting for batch 3")
    wait_batch3()
    o.log("batch 4 started")
    o2.step("pull", pull)
    if not o.STATUS["pull"]["ok"]:
        o.log("batch 4 stopped: models not available")
        return
    try:
        with o2.Server(OLLAMA_KV_CACHE_TYPE="q4_0", OLLAMA_NUM_PARALLEL="1"):
            o2.step("0_pilot", pilot)
            if o.STATUS["0_pilot"]["ok"]:
                o2.step("1_e1_llama", e1_llama)
        with o2.Server(OLLAMA_KV_CACHE_TYPE="f16", OLLAMA_NUM_PARALLEL="8"):
            if o.STATUS["0_pilot"]["ok"]:
                o2.step("2_e3_llama", e3_llama)
    except Exception as e:
        o.log(f"server phase aborted: {e!r}")
    finally:
        o2.restore_tray()
    o2.step("3_analysis", analysis)
    o.log("batch 4 finished: " + json.dumps({k: v["ok"] for k, v in o.STATUS.items()}))


if __name__ == "__main__":
    main()
