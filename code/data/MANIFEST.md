# Measurement data (RTX 3080-class edge GPU, Ollama, 2026-10-24/26)

`SHA256SUMS.txt` fingerprints every file in this folder. `measure_ollama.py` appends when resuming, so keep the raw `.jsonl` files read-only if you rerun a measurement.

Check: `sha256sum -c SHA256SUMS.txt` (run in this folder).

## Environment

- **GPU.** NVIDIA GeForce RTX 3080, 20 GB (20480 MiB), 320-bit GDDR6X, max memory clock 9501 MHz (≈760 GB/s), driver 617.42, VBIOS 94.02.27.00.14. Windows 10 Pro 19045, default NVIDIA power management (clocks not locked).
- **Ollama.** 0.40.6. User environment: `OLLAMA_KV_CACHE_TYPE=q4_0`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_CONTEXT_LENGTH=65536`, `OLLAMA_NUM_PARALLEL` unset.
  - Batches 1–4 ran their own `ollama serve` with overrides (listed per file below) and restored the tray app afterwards.
- **Python.** 3.12.7, numpy 2.2.4, scipy 1.16.2, requests 2.32.3.

## Models (Ollama tag → digest)

| Tag | Digest | Weights |
|---|---|---|
| qwen3:0.6b | 7df6b6e09427 | Q4_K_M, 522 MB |
| qwen3:1.7b | 8f68893c685c | Q4_K_M, 1.4 GB |
| qwen3:8b | 500a1f067a9f | Q4_K_M, 5.2 GB |
| qwen3:8b-q8_0 | e56358ca25dd | Q8_0, 8.9 GB |
| qwen3:8b-fp16 | 0b358e6e9d8c | F16, 16 GB |
| llama3.2:3b | a80c4f17acd5 | Q4_K_M, 2.0 GB |
| llama3.2:1b | baf6a787fdff | Q8_0, 1.3 GB |
| gemma4:26b-a4b-it-qat | 2dd70431afed | QAT, 15 GB |

## Prompts

Latency prompts (E1/E3) are raw-mode counting continuations with a random tag (`measure_ollama.prompt_for`), temperature 0. E4 uses the 200 real prompts built into `measure_ollama.py` (`TASKS` × `TOPICS`).

## Raw data

All runs used flash attention. "Cache" is the KV-cache precision, "slots" is `OLLAMA_NUM_PARALLEL`.

| File | Experiment | Models (records) | Server, cache, slots, num_ctx | When (local time) | Made by |
|---|---|---|---|---|---|
| e1.jsonl | E1 single-request decode, x_in 128–32768 × x_out 64–2048 × 3 reps | qwen3:0.6b (108), qwen3:1.7b (108) | tray app, q4_0, 1, 36864 | 10-24 12:54–13:33 | measure_ollama.py e1 |
| e1_gemma.jsonl | E1 subset | gemma4:26b-a4b-it-qat (30) | tray app, q4_0, 1, 18432 | 10-24 14:34–14:45 | overnight.py |
| e3.jsonl | E3 batched decode, n = 1/2/4/8 | qwen3:0.6b (49), qwen3:1.7b (48) | own serve, q4_0, 8, 10240 | 10-24 14:46–15:47 | overnight.py, rerun_e3.py |
| e4.jsonl | E4 output lengths, 200 real prompts, cap 2048, thinking off | qwen3:0.6b (200), qwen3:1.7b (200) | tray app, q4_0 | 10-24 | measure_ollama.py e4 |
| e1_8b.jsonl | E1 full grid | qwen3:8b (108) | tray app, q4_0, 1, 36864 | 10-25 00:28–01:01 | overnight2.py step 1 |
| e1_f16.jsonl | E1 subset, x_in 128–16384 × x_out 256–2048 × 2 reps | qwen3:1.7b (30), qwen3:8b (30) | own serve, f16, 1, 18432 | 10-25 01:02–01:17 | overnight2.py step 2 |
| e4_8b.jsonl | E4, cap 2048, thinking off | qwen3:8b (200) | own serve, f16, 1, 4096 | 10-25 01:18–01:51 | overnight2.py step 3 |
| e4_think.jsonl | E4, cap 12288, thinking on | qwen3:1.7b (200), qwen3:8b (100) | own serve, f16, 1, 12800 | 10-25 01:51–02:48 | overnight2.py step 4 |
| e3_f16.jsonl (+ _sanity) | E3 | qwen3:1.7b (48, ctx 10240), qwen3:8b (48, ctx 7680) | own serve, f16, 8 | 10-25 02:49–03:42 | overnight2.py step 5 |
| e1_clocks.jsonl + clocks3.csv | E1 subset with nvidia-smi clocks every 100 ms | qwen3:8b (16) | own serve, f16, 1, 18432 | 10-25 05:43–05:48 | batch3.py step 1 |
| e3_w8.jsonl | E3, same grid as 8B in e3_f16 | qwen3:8b-q8_0 (48) | own serve, f16, 8, 7680 | 10-25 05:49–06:20 | batch3.py step 2 |
| e3_wprec.jsonl | E3 reduced grid (n ≤ 4, prompt 1346 tokens) | qwen3:8b-fp16, qwen3:8b-q8_0, qwen3:8b (27 each) | own serve, f16, 4, 2688 | 10-25 06:22–07:00 | batch3.py step 3 |
| e1_llama.jsonl + clocks4_e1.csv | E1 full grid, clocks logged | llama3.2:3b (108), llama3.2:1b (108) | own serve, q4_0, 1, 36864 | 10-25 07:32–08:14 | batch4.py step 1 |
| e3_llama.jsonl (+ _sanity) + clocks4_e3.csv | E3, same grid as 1.7B in e3_f16 | llama3.2:3b (48) | own serve, f16, 8, 10240 | 10-25 08:15–08:43 | batch4.py step 2 |
| e5.jsonl | E5 deployment test, batches of 4 concurrent requests; plan fixed in e5_prereg.md before the run | qwen3:1.7b | own serve, 4 slots | 10-25 | e5_deploy.py |
| e5b.jsonl | E5b deployment test with long reasoning outputs (x_out up to 8192) and a GPU drift probe; plan fixed in e5b_prereg.md before the run (the paper reports E5b) | qwen3:1.7b | own serve, 4 slots, 16384 | 10-25/26 | e5b_deploy.py |

**Record fields.**
- *E1:* `prompt_eval_count/duration`, `eval_count/duration` (Ollama, ns), `stamps` (client-side arrival time of each streamed token, s from request start), `ts` (wall clock at the end).
- *E3:* one record per run, with `requests` holding n such results.

## Derived outputs (regenerate with the script named)

| File | Script | Content |
|---|---|---|
| e1_profile.json, e1_8b_profile.json, e1_f16_profile.json, e1_gemma_profile.json, e1_llama_profile.json | fit_profile.py | all-steps fits of t(L) = β₀ + ξL, total-time models, prefill |
| steady_state.json | steady_state.py | steady-state fits (decode after the first 2 s), bootstrap CIs |
| e1_clocks_clockfit.json, e1_llama_clockfit.json | clocks_check.py `<e1> <clocks>` | clock-aligned chunks; fit with SM clock held fixed, at the modal memory clock |
| e3_fit.json, e3_f16_fit.json, e3_w8_fit.json, e3_wprec_fit.json, e3_llama_fit.json | analyze.py e3 | t = c₀ + n(c₁ + c₂L), step times by (n, L) |
| e3_robust.json | e3_robust.py | E3 refit without unbatched runs, bootstrap, Cor. 1 violation |
| e4_fit.json, e4_8b_fit.json, e4_think_fit.json | analyze.py e4 | length distribution, provisioning cost vs the cap |
| uncertainty.json | uncertainty.py | bootstrap CIs (E1, E3), residuals by n, Cor. 1 violation |
| roofline.json | roofline.py | bandwidth bounds vs measured β₀, ξ, c₂ |
| extra_checks.json | extra_checks.py | prefill share, guard band, per-type quantiles, gain vs output length |
| e5_results.json, e5b_results.json | e5_analyze.py e5 / e5b | pre-registered analysis of the deployment tests |
| convex_wait.json, tiers.json, gain_vs_length.json, e2/*.csv | convex_wait.py, tiers.py, gain_vs_length.py, experiments.py / gain_map.py | economic experiments (no GPU) |
| crc_fig4.json, crc_tiers.json | crc_fig4_data.py, crc_fig_tiers.py | data of Fig. 4 and of the K-tier figure |

Not included: run logs, batch status files and Ollama server logs (they hold local paths and no measurements), and download progress logs.

## Known issues

1. **GPU warm-up.** Clocks ramp up during the first ~2 s of decode, so short requests look slow. Handled by `steady_state.py`.
2. **SM-clock boost after long prefills.** Long contexts decode faster than they should, which biases ξ down. Handled by `clocks_check.py` where clocks were logged (e1_clocks, e1_llama). Earlier E1 files have no clock log.
3. **Power state.** The small models run mostly at 5001 MHz memory / 780 MHz SM (Llama E3: 95% of samples), while 8B runs at 9251 MHz. All coefficients are specific to this platform.
4. **Unbatched runs.** About 1 in 6 E3 runs with n = 2/4 were not batched by Ollama (step time ≈2× its cell). Handled by `e3_robust.py`.
5. **E3 prompt-length labels.** `xin_target` is wrong: prompts came out ≈2.3× longer than requested, and those above num_ctx/2 were truncated. Fits use the measured `prompt_eval_count`, confirmed by prefill times.
6. **e3_w8.jsonl overlaps a model download** through the same server process, which may add noise. e3_wprec.jsonl is clean.
7. **e3.jsonl has 49 records for qwen3:0.6b.** One run (n = 8, x_in 8192, rep 2) had an aborted request. `rerun_e3.py` repeated it, and the analyses skip the incomplete record.

## Rerunning the analyses

Every analysis script rewrites its output file in this folder; rerun from a copy to compare (arguments as in each script's Usage line; `analyze.py e4` takes the cost profile measured with the same KV cache: `python analyze.py e4 data/e4.jsonl data/e1_profile.json`, and `data/e1_f16_profile.json` for `e4_8b.jsonl` and `e4_think.jsonl`). The analyses were rerun from a clean copy of this repository; the derived files came out byte for byte identical, with two expected exceptions:
- `e5_results.json` was written before the `by_xout_band` summary was added to `e5_analyze.py`; a rerun adds that field and leaves every other value identical.
- `roofline.py` reads exact weight sizes from a running local Ollama (`/api/tags`); without it, it falls back to nominal sizes and its bounds shift slightly.
