"""Second unattended batch (2026-10-25: download qwen3:8b; restart Ollama, then restore
the tray app). Steps run in sequence; a failed step is logged and the batch moves on.
Log: data/overnight2.log, status: data/overnight2_status.json.

Phase 1, tray app as the user runs it (q4_0 KV cache):
  1  E1 full grid on qwen3:8b                                        -> data/e1_8b.jsonl
Phase 2, own server with an f16 KV cache, one request at a time (Ollama's default cache):
  2  E1 subset on qwen3:1.7b and qwen3:8b                            -> data/e1_f16.jsonl
  3  E4 output lengths, qwen3:8b, reasoning off                      -> data/e4_8b.jsonl
  4  E4 output lengths with reasoning on (1.7B: 200 prompts, 8B: 100) -> data/e4_think.jsonl
Phase 3, own server with an f16 KV cache and 8 parallel slots:
  5  E3 concurrency, qwen3:1.7b (same design as the q4_0 run) and qwen3:8b -> data/e3_f16.jsonl
The tray app is always restored at the end (finally), then:
  6  fits, bootstrap intervals, hardware check
Every step that loads a model logs how much of it sits in VRAM; a model not fully in VRAM
would make the timings invalid, and E3 on 8B falls back to shorter contexts if it does not fit.
"""
import ctypes
import json
import os
import subprocess
import time
import traceback

import requests

import overnight as o

o.LOG = o.DATA / "overnight2.log"
STATUS_FILE = o.DATA / "overnight2_status.json"
SERVE_LOG = o.DATA / "ollama_serve_overnight2.log"
M8, M17 = "qwen3:8b", "qwen3:1.7b"


def step(name, fn):
    t0 = time.time()
    o.log(f"START {name}")
    try:
        fn()
        o.STATUS[name] = dict(ok=True, minutes=round((time.time() - t0) / 60, 1))
        o.log(f"DONE  {name} ({o.STATUS[name]['minutes']} min)")
    except Exception as e:
        o.STATUS[name] = dict(ok=False, error=repr(e), minutes=round((time.time() - t0) / 60, 1))
        o.log(f"FAIL  {name}: {e!r}\n{traceback.format_exc()}")
    STATUS_FILE.write_text(json.dumps(o.STATUS, indent=1))


def unload_all():
    try:
        for m in requests.get(f"{o.API}/ps", timeout=10).json().get("models", []):
            requests.post(f"{o.API}/generate", json=dict(model=m["name"], keep_alive=0), timeout=60)
    except requests.RequestException:
        pass


def residency(tag):
    """Log size and VRAM share of every loaded model; return True if all are fully in VRAM."""
    ok = True
    for m in requests.get(f"{o.API}/ps", timeout=10).json().get("models", []):
        share = m["size_vram"] / m["size"] if m["size"] else 0
        ok &= share > 0.999
        o.log(f"[{tag}] loaded {m['name']}: {m['size'] / 2**30:.1f} GiB, {100 * share:.0f}% in VRAM")
    return ok


def preload(model, num_ctx):
    requests.post(f"{o.API}/generate", json=dict(model=model, prompt="1 2 3", raw=True, stream=False,
                                                keep_alive="30m", options=dict(num_predict=4, num_ctx=num_ctx)),
                  timeout=600)
    return residency(f"preload {model} num_ctx={num_ctx}")


class Server:
    """Own `ollama serve` with the user's environment plus overrides; the tray app is stopped first."""

    def __init__(self, **env):
        self.env, self.proc = env, None

    def __enter__(self):
        o.kill_ollama()
        env = dict(os.environ, **self.env)
        o.log("starting ollama serve with " + ", ".join(f"{k}={v}" for k, v in self.env.items())
              + f" (flash attention {env.get('OLLAMA_FLASH_ATTENTION')})")
        self.proc = subprocess.Popen([str(o.OLLAMA_DIR / "ollama.exe"), "serve"], env=env,
                                     stdout=SERVE_LOG.open("a"), stderr=subprocess.STDOUT)
        if not o.server_up():
            raise RuntimeError("own ollama serve did not come up")
        return self

    def __exit__(self, *exc):
        self.proc.kill()
        o.kill_ollama()


def restore_tray():
    o.kill_ollama()
    subprocess.Popen([str(o.OLLAMA_DIR / "ollama app.exe")], cwd=o.OLLAMA_DIR,
                     creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    o.log(f"restored the Ollama tray app; server responding: {o.server_up(120)}")


# ---------------------------------------------------------------- steps

def e1_8b():
    unload_all()
    o.sh(["measure_ollama.py", "e1", "--models", M8,
          "--xin", 128, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768,
          "--xout", 64, 256, 1024, 2048, "--reps", 3, "--num-ctx", 36864, "--out", "data/e1_8b.jsonl"],
         3 * 3600, "e1_8b_run.txt")
    if not residency("after e1_8b"):
        raise RuntimeError("qwen3:8b was not fully in VRAM during E1 (timings invalid)")


def e1_f16():
    o.sh(["measure_ollama.py", "e1", "--models", M17, M8, "--xin", 128, 1024, 4096, 8192, 16384,
          "--xout", 256, 1024, 2048, "--reps", 2, "--num-ctx", 18432, "--out", "data/e1_f16.jsonl"],
         2 * 3600, "e1_f16_run.txt")
    residency("after e1_f16")


def e4_8b():
    o.sh(["measure_ollama.py", "e4", "--models", M8, "--cap", 2048, "--num-ctx", 4096,
          "--out", "data/e4_8b.jsonl"], 2 * 3600, "e4_8b_run.txt")


def e4_think():
    o.sh(["measure_ollama.py", "e4", "--think", "--models", M17, "--cap", 12288, "--num-ctx", 12800,
          "--out", "data/e4_think.jsonl"], 3 * 3600, "e4_think_run.txt")
    o.sh(["measure_ollama.py", "e4", "--think", "--models", M8, "--cap", 12288, "--num-ctx", 12800,
          "--limit", 100, "--out", "data/e4_think.jsonl"], 3 * 3600, "e4_think_run.txt")
    residency("after e4_think")


def e3_f16():
    # sanity: two concurrent requests must overlap in decode, else parallelism is off
    o.sh(["measure_ollama.py", "e3", "--models", M17, "--n", 2, "--xin", 512, "--xout", 256, "--reps", 1,
          "--num-ctx", 10240, "--out", "data/e3_f16_sanity.jsonl"], 900, "e3_f16_run.txt")
    rec = json.loads(open(o.DATA / "e3_f16_sanity.jsonl", encoding="utf-8").read().splitlines()[-1])
    ov = min(r["stamps"][-1] for r in rec["requests"]) - max(r["stamps"][0] for r in rec["requests"])
    o.log(f"sanity: decode overlap of 2 concurrent requests = {ov:.2f}s")
    if ov <= 0.2:
        raise RuntimeError("requests did not run concurrently; E3 skipped")
    o.sh(["measure_ollama.py", "e3", "--models", M17, "--n", 1, 2, 4, 8, "--xin", 512, 2048, 4096, 8192,
          "--xout", 1536, "--reps", 3, "--num-ctx", 10240, "--out", "data/e3_f16.jsonl"],
         3 * 3600, "e3_f16_run.txt")
    residency("after e3_f16 1.7B")
    unload_all()
    xin, ctx = [512, 2048, 4096, 6144], 7680
    if not preload(M8, ctx):                                   # does not fit with 8 slots: shorter contexts
        unload_all()
        xin, ctx = [512, 1536, 2560, 3584], 4608
        if not preload(M8, ctx):
            raise RuntimeError("qwen3:8b with 8 slots does not fit in VRAM; E3 on 8B skipped")
    o.sh(["measure_ollama.py", "e3", "--models", M8, "--n", 1, 2, 4, 8, "--xin", *xin, "--xout", 1024,
          "--reps", 3, "--num-ctx", ctx, "--out", "data/e3_f16.jsonl"], 4 * 3600, "e3_f16_run.txt")
    residency("after e3_f16 8B")


def analysis():
    errs = []
    profiles = ["data/e1_profile.json", "data/e1_8b_profile.json", "data/e1_f16_profile.json"]
    for args in (["fit_profile.py", "data/e1_8b.jsonl"], ["fit_profile.py", "data/e1_f16.jsonl"],
                 ["analyze.py", "e3", "data/e3_f16.jsonl"],
                 ["analyze.py", "e4", "data/e4_8b.jsonl", *profiles],
                 ["analyze.py", "e4", "data/e4_think.jsonl", *profiles],
                 ["uncertainty.py"], ["roofline.py"]):
        if any(str(a).endswith(".jsonl") and not (o.HERE / a).exists() for a in args):
            continue
        try:
            o.sh(args, 3600, "analysis2.txt")
        except Exception as e:
            errs.append(f"{args}: {e}")
    if errs:
        raise RuntimeError("; ".join(errs))


def main():
    o.DATA.mkdir(exist_ok=True)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # stay awake while running
    o.log("batch 2 started")
    step("1_e1_8b_q4", e1_8b)
    try:
        with Server(OLLAMA_KV_CACHE_TYPE="f16", OLLAMA_NUM_PARALLEL="1"):
            step("2_e1_f16", e1_f16)
            step("3_e4_8b", e4_8b)
            step("4_e4_think", e4_think)
        with Server(OLLAMA_KV_CACHE_TYPE="f16", OLLAMA_NUM_PARALLEL="8"):
            step("5_e3_f16", e3_f16)
    except Exception as e:
        o.log(f"server phase aborted: {e!r}")
    finally:
        restore_tray()
    step("6_analysis", analysis)
    o.log("batch 2 finished: " + json.dumps({k: v["ok"] for k, v in o.STATUS.items()}))


if __name__ == "__main__":
    main()
