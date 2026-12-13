"""Decode-latency measurements on a local Ollama server (experiments E1, E3, E4).

E1  grid over prompt length x_in and output cap x_out; each request streams its
    tokens so that the latency of every decode step can be related to the
    context length at that step. One JSON line per request goes to the output file.
E3  n concurrent requests of equal context (server started with
    OLLAMA_NUM_PARALLEL >= max n). In the window where all n are decoding, the
    batched step time t(n, L) = beta0 + n (beta1 + xi L) separates the shared
    per-step constant from each request's context-dependent cost.
E4  realized output length of chat requests under a max_tokens cap, over a
    synthetic set of diverse tasks (chat template; reasoning off, or on with --think,
    in which case the output includes the reasoning trace).

Pitfalls handled:
  * num_ctx is fixed above the largest x_in + x_out, so prompts are never truncated
    and the model is loaded once per model;
  * every prompt starts with a random tag, so no KV-cache prefix is reused;
  * raw mode, no chat template and no reasoning phase; the prompt is a counting
    sequence the model continues, so outputs reach the cap at every context length;
  * fits use the realized eval_count, never the requested cap;
  * a warm-up request per model is discarded.

Usage: python measure_ollama.py e1 --models qwen3:0.6b qwen3:1.7b --out data/e1.jsonl
"""
import argparse
import json
import random
import string
import time
from pathlib import Path

import numpy as np
import requests
URL = "http://localhost:11434/api/generate"


def prompt_for(n_items, rng):
    """Raw continuation prompt: a random tag, then a counting sequence from a random
    offset. Base-style continuation keeps counting until num_predict, at any context
    length (instruction prompts are ignored by small models at long contexts).
    Decode cost depends on the context length, not on the text."""
    tag = "".join(rng.choices(string.ascii_lowercase + string.digits, k=12))
    start = rng.randint(10_000, 60_000)
    return f"[{tag}] " + " ".join(str(start + i) for i in range(n_items)) + " "


def run(model, prompt, num_predict, num_ctx, seed=0, timeout=900, t0=None):
    body = dict(model=model, prompt=prompt, raw=True, stream=True, keep_alive="30m",
                options=dict(num_predict=num_predict, num_ctx=num_ctx, temperature=0.0,
                             seed=seed))
    t0 = time.perf_counter() if t0 is None else t0
    stamps, last = [], None
    with requests.post(URL, json=body, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line)
            if "error" in msg:
                raise RuntimeError(f"server error: {msg['error']}")
            if msg.get("response"):
                stamps.append(time.perf_counter() - t0)
            if msg.get("done"):
                last = msg
    if last is None:
        raise RuntimeError(f"stream ended without a final message after {len(stamps)} tokens")
    keys =["prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration",
            "load_duration", "total_duration", "done_reason"]
    return {k: last.get(k) for k in keys} | dict(stamps=stamps)


def items_per_token(model, num_ctx, rng):
    n = 2000
    r = run(model, prompt_for(n, rng), 1, num_ctx)
    return n / r["prompt_eval_count"]


def e1(args):
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    x_ins = [int(v) for v in args.xin]
    x_outs = [int(v) for v in args.xout]
    num_ctx = args.num_ctx
    for model in args.models:
        run(model, prompt_for(50, rng), 16, num_ctx)            # load + warm-up, discarded
        ipt = items_per_token(model, num_ctx, rng)
        print(f"{model}: {ipt:.3f} sequence items/token", flush=True)
        jobs = [(xi, xo, rep) for rep in range(args.reps) for xi in x_ins for xo in x_outs]
        rng.shuffle(jobs)                                      # no drift aligned with the grid
        done = set()
        if out.exists():                                       # resume: skip finished cells
            for line in out.open(encoding="utf-8"):
                r = json.loads(line)
                done.add((r["model"], r["xin_target"], r["xout_cap"], r["rep"]))
        for n, (xi, xo, rep) in enumerate(jobs):
            if (model, xi, xo, rep) in done:
                continue
            res = None
            for attempt in range(3):
                try:
                    res = run(model, prompt_for(max(1, int((xi - 8) * ipt)), rng), xo, num_ctx,
                              seed=rep)
                    break
                except (RuntimeError, requests.RequestException) as e:
                    print(f"[{n + 1}/{len(jobs)}] {model} xin={xi} xout={xo} attempt {attempt + 1} "
                          f"failed: {e}", flush=True)
                    time.sleep(10)
            if res is None:
                continue
            rec =dict(exp="E1", model=model, xin_target=xi, xout_cap=xo, rep=rep,
                       num_ctx=num_ctx, ts=time.time()) | res
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            rate = res["eval_count"] / (res["eval_duration"] / 1e9)
            print(f"[{n + 1}/{len(jobs)}] {model} xin={res['prompt_eval_count']} "
                  f"xout={res['eval_count']}/{xo} ({res['done_reason']}) {rate:.1f} tok/s",
                  flush=True)


def e3(args):
    import threading
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    num_ctx = args.num_ctx
    for model in args.models:
        run(model, prompt_for(50, rng), 16, num_ctx)            # load + warm-up, discarded
        ipt = items_per_token(model, num_ctx, rng)
        jobs = [(n, int(xi), rep) for rep in range(args.reps) for n in args.n for xi in args.xin]
        rng.shuffle(jobs)
        done = set()
        if out.exists():                                       # resume: skip complete runs
            for line in out.open(encoding="utf-8"):
                r = json.loads(line)
                if all(q is not None for q in r["requests"]):
                    done.add((r["model"], r["n"], r["xin_target"], r["rep"]))
        for j, (n, xi, rep) in enumerate(jobs):
            if (model, n, xi, rep) in done:
                continue
            # the n requests must run together, so a failed request repeats the whole run
            # with fresh prompts (e.g. the server aborts a looping continuation)
            for attempt in range(3):
                prompts = [prompt_for(max(1, int((xi - 8) * ipt)), rng) for _ in range(n)]
                res = [None] * n
                errs = []
                bar = threading.Barrier(n + 1)
                t0 = [0.0]

                def worker(i):
                    bar.wait()
                    try:
                        res[i] = run(model, prompts[i], args.xout, num_ctx, seed=rep, t0=t0[0])
                    except (RuntimeError, requests.RequestException) as e:
                        errs.append(repr(e))

                ths = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
                for th in ths:
                    th.start()
                t0[0] = time.perf_counter()
                bar.wait()
                for th in ths:
                    th.join()
                if not errs:
                    break
                print(f"[{j + 1}/{len(jobs)}] {model} n={n} xin={xi} attempt {attempt + 1} failed: {errs[0]}",
                      flush=True)
                time.sleep(5)
            if errs:
                continue
            rec =dict(exp="E3", model=model, n=n, xin_target=xi, xout_cap=args.xout, rep=rep,
                       num_ctx=num_ctx, ts=time.time(), requests=res)
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            lo = max(r["stamps"][0] for r in res)
            hi = min(r["stamps"][-1] for r in res)
            print(f"[{j + 1}/{len(jobs)}] {model} n={n} xin={xi} overlap {hi - lo:.1f}s "
                  f"per-request {np.mean([r['eval_count'] / (r['eval_duration'] / 1e9) for r in res]):.1f} tok/s",
                  flush=True)


TASKS = ["Explain {t} to a high-school student.", "Write a short poem about {t}.",
         "List three practical tips related to {t}.", "Summarize the history of {t} in one paragraph.",
         "Write a detailed technical report on {t}, with sections and examples.",
         "Answer in one sentence: what is {t}?", "Write a short story involving {t}.",
         "Compare the pros and cons of {t} in a table.", "Give a step-by-step tutorial on {t}.",
         "Write a product description for a gadget inspired by {t}."]
TOPICS = ["solar panels", "the French Revolution", "sourdough baking", "black holes", "chess openings",
          "electric cars", "photosynthesis", "jazz music", "cloud computing", "honeybees",
          "the Roman Empire", "machine translation", "volcanoes", "public transport", "origami",
          "quantum computing", "marathon training", "coral reefs", "3D printing", "the stock market"]


def e4(args):
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prompts = [t.format(t=o) for t in TASKS for o in TOPICS]
    if args.limit:                                             # spread a subset over all task types
        prompts = prompts[::max(1, len(prompts) // args.limit)][:args.limit]
    # sampling settings recommended for Qwen3 in each mode (thinking mode loops at low temperature)
    sampling = (dict(temperature=0.6, top_p=0.95, top_k=20) if args.think
                else dict(temperature=0.7, top_p=0.8, top_k=20))
    done = set()
    if out.exists():                                           # resume
        for line in out.open(encoding="utf-8"):
            r = json.loads(line)
            done.add((r["model"], r["prompt"]))
    for model in args.models:
        for j, q in enumerate(prompts):
            if (model, q) in done:
                continue
            body = dict(model=model, stream=False, think=args.think, keep_alive="30m",
                        messages=[dict(role="user", content=q)],
                        options=dict(num_predict=args.cap, num_ctx=args.num_ctx, seed=rng.randint(0, 2 ** 31),
                                     **sampling))
            try:
                r = requests.post(URL.replace("generate", "chat"), json=body, timeout=1800).json()
            except requests.RequestException as e:
                print(f"[{j + 1}/{len(prompts)}] {model} failed: {e}", flush=True)
                continue
            msg = r.get("message") or {}
            rec = dict(exp="E4", model=model, prompt=q, cap=args.cap, think=args.think,
                       thinking_chars=len(msg.get("thinking") or ""), content_chars=len(msg.get("content") or ""),
                       **{k: r.get(k) for k in ["prompt_eval_count", "eval_count", "eval_duration",
                                                "done_reason", "error"]})
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + chr(10))
            print(f"[{j + 1}/{len(prompts)}] {model} out={r.get('eval_count')} ({r.get('done_reason')})",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("e1")
    a.add_argument("--models", nargs="+", default=["qwen3:0.6b", "qwen3:1.7b"])
    a.add_argument("--xin", nargs="+", default=[128, 512, 1024, 2048, 4096, 8192, 12288, 16384])
    a.add_argument("--xout", nargs="+", default=[64, 256, 1024, 2048])
    a.add_argument("--reps", type=int, default=3)
    a.add_argument("--num-ctx", type=int, default=20480)
    a.add_argument("--seed", type=int, default=2027)
    a.add_argument("--out", default="data/e1.jsonl")
    a = sub.add_parser("e3")
    a.add_argument("--models", nargs="+", default=["qwen3:0.6b", "qwen3:1.7b"])
    a.add_argument("--n", nargs="+", type=int, default=[1, 2, 4, 8])
    a.add_argument("--xin", nargs="+", default=[512, 2048, 4096, 8192])
    a.add_argument("--xout", type=int, default=512)
    a.add_argument("--reps", type=int, default=3)
    a.add_argument("--num-ctx", type=int, default=9216)
    a.add_argument("--seed", type=int, default=2028)
    a.add_argument("--out", default="data/e3.jsonl")
    a = sub.add_parser("e4")
    a.add_argument("--models", nargs="+", default=["qwen3:1.7b"])
    a.add_argument("--cap", type=int, default=2048)
    a.add_argument("--num-ctx", type=int, default=4096)
    a.add_argument("--think", action="store_true", help="reasoning mode (output includes the reasoning trace)")
    a.add_argument("--limit", type=int, default=None)
    a.add_argument("--seed", type=int, default=2029)
    a.add_argument("--out", default="data/e4.jsonl")
    args = ap.parse_args()
    {"e1": e1, "e3": e3, "e4": e4}[args.cmd](args)


if __name__ == "__main__":
    main()
