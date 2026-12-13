"""Unattended overnight batch (2026-10-24). Steps run in sequence; a failed
step is logged and the batch moves on. Log: data/overnight.log, status: data/overnight_status.json.

0  wait for the running E1 grid; resume it once if it ended incomplete
1  E4 output lengths (qwen3 1.7B and 0.6B)
2  E1 subset on gemma4:26b-a4b-it-qat (larger model, same structure)
3  E3 concurrency: restart Ollama with OLLAMA_NUM_PARALLEL=8 (same environment
   otherwise), run, then always restore the tray app
4  fits and analyses   5  checks.py   6  experiments.py (full)
"""
import ctypes
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import psutil
import requests

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
LOG = DATA / "overnight.log"
STATUS = {}
PY = sys.executable
OLLAMA_DIR = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Ollama"
API = "http://localhost:11434/api"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sh(args, timeout, out_name):
    """Run a step script; its stdout/stderr go to data/<out_name>."""
    with (DATA / out_name).open("a", encoding="utf-8") as fh:
        fh.write(f"\n# {time.strftime('%H:%M:%S')} {' '.join(map(str, args))}\n")
        fh.flush()
        r = subprocess.run([PY, "-u", *map(str, args)], cwd=HERE, stdout=fh, stderr=subprocess.STDOUT,
                           timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"exit code {r.returncode} (see data/{out_name})")


def step(name, fn):
    t0 = time.time()
    log(f"START {name}")
    try:
        fn()
        STATUS[name] = dict(ok=True, minutes=round((time.time() - t0) / 60, 1))
        log(f"DONE  {name} ({STATUS[name]['minutes']} min)")
    except Exception as e:
        STATUS[name] = dict(ok=False, error=repr(e), minutes=round((time.time() - t0) / 60, 1))
        log(f"FAIL  {name}: {e!r}\n{traceback.format_exc()}")
    (DATA / "overnight_status.json").write_text(json.dumps(STATUS, indent=1))


def server_up(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(f"{API}/version", timeout=5).ok:
                return True
        except requests.RequestException:
            pass
        time.sleep(2)
    return False


def lines(path):
    return sum(1 for _ in open(path, encoding="utf-8")) if Path(path).exists() else 0


# ---------------------------------------------------------------- steps

E1_ARGS = ["measure_ollama.py", "e1", "--models", "qwen3:0.6b", "qwen3:1.7b",
           "--xin", 128, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768,
           "--xout", 64, 256, 1024, 2048, "--reps", 3, "--num-ctx", 36864, "--out", "data/e1.jsonl"]


def wait_e1():
    def running():
        for p in psutil.process_iter(["cmdline"]):
            cl = " ".join(p.info["cmdline"] or [])
            if "measure_ollama.py" in cl and " e1 " in f"{cl} " and "e1.jsonl" in cl:
                return True
        return False
    while running():
        time.sleep(60)
    n = lines(DATA / "e1.jsonl")
    log(f"E1 finished with {n}/216 records")
    if n < 216:
        sh(E1_ARGS, 3 * 3600, "e1_resume.txt")
        log(f"E1 after resume: {lines(DATA / 'e1.jsonl')}/216 records")


def e4():
    sh(["measure_ollama.py", "e4", "--models", "qwen3:1.7b", "qwen3:0.6b", "--cap", 2048,
        "--out", "data/e4.jsonl"], 2 * 3600, "e4_run.txt")


def gemma():
    model = "gemma4:26b-a4b-it-qat"
    sh(["measure_ollama.py", "e1", "--models", model, "--xin", 128, 1024, 4096, 8192, 16384,
        "--xout", 256, 1024, 2048, "--reps", 2, "--num-ctx", 18432, "--out", "data/e1_gemma.jsonl"],
       2 * 3600, "e1_gemma_run.txt")
    ps = requests.get(f"{API}/ps", timeout=10).json()
    for m in ps.get("models", []):
        log(f"loaded {m['name']}: size {m['size'] / 2**30:.1f} GiB, in VRAM {m['size_vram'] / 2**30:.1f} GiB")


def kill_ollama():
    for name in ["ollama app.exe", "ollama.exe"]:
        for p in psutil.process_iter(["name"]):
            if (p.info["name"] or "").lower() == name:
                try:
                    p.kill()
                except psutil.Error:
                    pass
        time.sleep(3)


def e3():
    serve = None
    try:
        kill_ollama()
        env = dict(os.environ, OLLAMA_NUM_PARALLEL="8")
        log("starting ollama serve with OLLAMA_NUM_PARALLEL=8 (KV cache, flash attention as in user env: "
            f"{env.get('OLLAMA_KV_CACHE_TYPE')}, {env.get('OLLAMA_FLASH_ATTENTION')})")
        serve = subprocess.Popen([str(OLLAMA_DIR / "ollama.exe"), "serve"], env=env,
                                 stdout=(DATA / "ollama_serve_e3.log").open("a"), stderr=subprocess.STDOUT)
        if not server_up():
            raise RuntimeError("custom ollama serve did not come up")
        # sanity: two concurrent requests must overlap in decode, else parallelism is off
        sh(["measure_ollama.py", "e3", "--models", "qwen3:0.6b", "--n", 2, "--xin", 512, "--xout", 256,
            "--reps", 1, "--num-ctx", 10240, "--out", "data/e3_sanity.jsonl"], 900, "e3_run.txt")
        rec = json.loads(open(DATA / "e3_sanity.jsonl", encoding="utf-8").read().splitlines()[-1])
        ov = min(r["stamps"][-1] for r in rec["requests"]) - max(r["stamps"][0] for r in rec["requests"])
        log(f"sanity: decode overlap of 2 concurrent requests = {ov:.2f}s")
        if ov <= 0.2:
            raise RuntimeError("requests did not run concurrently; E3 skipped")
        sh(["measure_ollama.py", "e3", "--models", "qwen3:0.6b", "qwen3:1.7b", "--n", 1, 2, 4, 8,
            "--xin", 512, 2048, 4096, 8192, "--xout", 1536, "--reps", 3, "--num-ctx", 10240,
            "--out", "data/e3.jsonl"], 3 * 3600, "e3_run.txt")
    finally:
        if serve is not None:
            serve.kill()
        kill_ollama()
        subprocess.Popen([str(OLLAMA_DIR / "ollama app.exe")], cwd=OLLAMA_DIR,
                         creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
        log(f"restored the Ollama tray app; server responding: {server_up(120)}")


def analysis():
    errs = []
    for args in (["fit_profile.py", "data/e1.jsonl"], ["fit_profile.py", "data/e1_gemma.jsonl"],
                 ["analyze.py", "e3", "data/e3.jsonl"],
                 ["analyze.py", "e4", "data/e4.jsonl", "data/e1_profile.json"]):
        try:
            sh(args, 1800, "analysis.txt")
        except Exception as e:
            errs.append(f"{args}: {e}")
    if errs:
        raise RuntimeError("; ".join(errs))


def main():
    DATA.mkdir(exist_ok=True)
    # keep the machine awake while this process runs (reverts when it exits)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    log("overnight batch started")
    step("0_wait_e1", wait_e1)
    step("1_e4", e4)
    step("2_gemma_e1", gemma)
    step("3_e3", e3)
    step("4_analysis", analysis)
    step("5_checks", lambda: sh(["checks.py"], 3600, "checks.txt"))
    step("6_experiments", lambda: sh(["experiments.py"], 4 * 3600, "e2_log.txt"))
    log("overnight batch finished: " + json.dumps({k: v["ok"] for k, v in STATUS.items()}))


if __name__ == "__main__":
    main()
