"""Hardware cross-check: predict the per-step decode costs from model size and memory bandwidth.

A decode step reads every weight once (shared by the batch) and each request's KV cache once.
If memory traffic were the only cost:
    beta0_roof = weight bytes / BW,      xi_roof = KV bytes per cached token / BW.
Model shapes are from `ollama show --verbose`; weight bytes are the GGUF sizes reported by
the Ollama API (/api/tags). RTX 3080 20 GB: 320-bit GDDR6X at 19 Gbps (nvidia-smi max memory
clock 9501 MHz) = 760 GB/s. Measured values come from every available fit:
    E1 (single request): data/e1_profile.json, e1_8b_profile.json (q4_0 KV), e1_f16_profile.json (f16 KV)
    E3 (batched marginal): data/e3_fit.json (q4_0 KV), e3_f16_fit.json (f16 KV)

Usage: python roofline.py   (writes data/roofline.json)
"""
import json
from pathlib import Path

import requests

DATA = Path(__file__).with_name("data")
BW = 320 / 8 * 19.0e9                     # bytes/s
BYTES_PER_ELEM = {"q4_0": 18 / 32, "q8_0": 34 / 32, "f16": 2.0}   # GGML block formats

SHAPES = {  # layers, KV heads, head dim (ollama show --verbose)
    "qwen3:0.6b": dict(layers=28, kv_heads=8, head_dim=128),
    "qwen3:1.7b": dict(layers=28, kv_heads=8, head_dim=128),
    "qwen3:8b": dict(layers=36, kv_heads=8, head_dim=128),
    "qwen3:8b-q8_0": dict(layers=36, kv_heads=8, head_dim=128),
    "qwen3:8b-fp16": dict(layers=36, kv_heads=8, head_dim=128),
    "llama3.2:1b": dict(layers=16, kv_heads=8, head_dim=64),
    "llama3.2:3b": dict(layers=28, kv_heads=8, head_dim=128),
}
E1 = {"q4_0": ["e1_profile.json", "e1_8b_profile.json", "e1_llama_profile.json"], "f16": ["e1_f16_profile.json"]}
# later files win for a model in several: the full-grid runs come last
E3 = {"q4_0": ["e3_fit.json"], "f16": ["e3_wprec_fit.json", "e3_w8_fit.json", "e3_f16_fit.json", "e3_llama_fit.json"]}


def merged(names):
    out = {}
    for n in names:
        if (DATA / n).exists():
            out.update(json.loads((DATA / n).read_text()))
    return out


def main():
    try:
        sizes = {m["name"]: m["size"] for m in requests.get("http://localhost:11434/api/tags", timeout=10).json()["models"]}
    except requests.RequestException:
        sizes = {"qwen3:0.6b": 522e6, "qwen3:1.7b": 1.4e9}
    out = {}
    for m, s in SHAPES.items():
        if m not in sizes:
            continue
        elems = 2 * s["layers"] * s["kv_heads"] * s["head_dim"]      # K and V per token
        r = dict(kv_elems_per_token=elems, weight_bytes=sizes[m], beta0_roof_ms=1e3 * sizes[m] / BW)
        for fmt, bpe in BYTES_PER_ELEM.items():
            r[f"xi_roof_us_{fmt}"] = 1e6 * elems * bpe / BW
        for kv in ["q4_0", "f16"]:
            e1, e3 = merged(E1[kv]).get(m), merged(E3[kv]).get(m)
            if e1:
                r[f"{kv}_beta0_meas_ms"] = 1e3 * e1["beta0"]
                r[f"{kv}_xi_meas_us"] = 1e6 * e1["xi"]
                r[f"{kv}_crossover_single"] = e1["beta0"] / e1["xi"]
                r[f"{kv}_beta0_overhead_factor"] = r[f"{kv}_beta0_meas_ms"] / r["beta0_roof_ms"]
                r[f"{kv}_xi_factor_vs_roof"] = r[f"{kv}_xi_meas_us"] / r[f"xi_roof_us_{kv}"]
            if e3:
                r[f"{kv}_c2_meas_us"] = 1e6 * e3["c2"]
                r[f"{kv}_crossover_batched"] = e3.get("marginal_crossover_L")
        # crossover a purely bandwidth-bound stack would show for one request with an f16 cache
        r["crossover_roof_f16_single"] = r["beta0_roof_ms"] / 1e3 / (r["xi_roof_us_f16"] / 1e6)
        out[m] = r
        print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    (DATA / "roofline.json").write_text(json.dumps(dict(bandwidth_Bps=BW, models=out), indent=1))


if __name__ == "__main__":
    main()
