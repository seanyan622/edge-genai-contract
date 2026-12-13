# E5 pre-registration: menus deployed on real batched LLM serving (written 2026-10-25, before any E5 run)

Question: on real GPU serving, do contracts sized with the AR-aware workload model keep their promised
inference times, while contracts sized with the conventional linear token cost (Cor. 1) do not, and what does
that cost in profit once late deliveries earn a service credit? Also: does WI's gain over the best single
contract survive with measured costs?

## Measurement (e5_deploy.py)
- Server: own `ollama serve`, OLLAMA_KV_CACHE_TYPE=q4_0, flash attention as in the user env, OLLAMA_NUM_PARALLEL=4.
- Model: qwen3:1.7b. Every batch is 4 concurrent requests of one shape (x_in, x_out), started together.
- Warm-up: 90 s of discarded requests, so the GPU clock is out of its idle state.
- Calibration set: x_in in {256, 1024, 2048, 4096} x x_out in {128, 512, 1024}, 2 reps (24 batches).
- Test set: 150 batches (600 requests). x_out is drawn (seed 7, with replacement) from the realized
  reasoning-mode output lengths of qwen3:1.7b in data/e4_think.jsonl. x_in is drawn uniformly from
  {256, 512, 1024, 2048, 4096} (multi-turn and retrieval contexts).
- Measured quantity: each request's decode time, from its first to its last streamed token, and its realized eval_count.
- Exclusion: a batch whose 4 decode windows overlap for less than 90% of the shortest window was not batched by the server.
  It is re-run once and otherwise dropped. The number dropped is reported.

## Analysis (e5_analyze.py)
- Both cost models are fitted by least squares on the calibration set only:
  - AR-aware: T = alpha x_out + xi (x_in x_out + x_out (x_out - 1) / 2), i.e. Eq. (2) plus a per-step constant;
  - AR-blind (linear token cost): T = alpha' x_out + xi' x_in x_out.
- Deadline: each provider provisions so that its predicted inference time is the promised one divided by 1.1
  (the same 10% guard band for both). A request is late iff measured / predicted > 1.1.
- Economics:
  - types theta ~ U[1, 10];
  - links as in the paper (Lemma 1);
  - b of each request = predicted decode time, scaled so that b(200, 100) equals the paper's default;
  - V per request set by r = 2 kappa sqrt(theta_bar) / V with kappa from the AR-aware fit;
  - r = 0.7 is about a 50% gross margin, typical of AI products; r = 0.28 is the paper's default point.
- Menus: WI designed with the AR-aware model; WI designed with the AR-blind model; the best single contract (AR-aware).
- Resource cost is charged at what each provider provisions. A late request earns a service credit of c of its payment;
  c in {10%, 25%, 100%} is reported in full.
- Reported: deadline-hit rate (overall, and by x_out tercile), measured/predicted ratio, profit per mechanism before and after credits.
