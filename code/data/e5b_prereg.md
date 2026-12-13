# E5b pre-registration: long reasoning outputs, with a GPU drift probe (written 2026-10-25, before any E5b run)

Why E5b. In E5 (data/e5_prereg.md), from minute ~35 the GPU decoded ~1.45x slower at every shape, in calibration
and test batches alike (another GPU load; see data/e5.log). Also, with x_out <= 2.5k the x_out^2 term of Eq. (2)
is small on this GPU, so E5 cannot separate the two cost models. E5 stays reported as run.
E5b covers the length range of reasoning-model traces and guards against drift.

## Measurement (e5b_deploy.py)
- Server, model, batching (4 concurrent requests of one shape), warm-up: as in E5. num_ctx = 16384.
- Calibration: x_in targets {256, 512, 1024} x x_out in {256, 1024, 4096, 8192}, 2 reps (24 batches).
- Test: 100 batches. x_out log-uniform on [256, 8192] (seed 7), x_in target uniform on {256, 512, 1024}.
  Realized lengths (prompt_eval_count, eval_count) are used everywhere.
- Drift probe: after the warm-up, 5 probe batches (x_in 256, x_out 128) give the reference ms/token.
  After every batch, one probe. If the probe is > 10% slower than the reference, wait 60 s and re-run the batch
  and its probe, up to 3 times. A batch whose probe is still > 10% slow is recorded with drift = true
  and excluded; the number is reported.
- Exclusion as in E5 (not batched -> re-run once, else dropped).

## Analysis (e5_analyze.py on data/e5b.jsonl)
- Fits, deadline rule (10% guard band), economics and menus exactly as in E5.
- Primary outcome: median measured / predicted time, by x_out band [256, 1024), [1024, 4096), [4096, 8192],
  for both cost models; and the deadline-hit rate per band.
- Also reported: overall hit rates, profit of WI, WI-blind and the best single contract at r = 0.7 and 0.28,
  before and after service credits of 10%, 25% and 100%.
