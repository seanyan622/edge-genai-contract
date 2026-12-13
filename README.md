# Optimal Contract Design for Edge-Assisted Generative AI with Autoregressive Inference

Wanyu Qiu, Wencan Li, Xiao Yang, Ruiheng Li. *AAAI Conference on Artificial Intelligence (AAAI-27).*

- **Extended version** (main text and technical appendix): [`paper/extended.pdf`](paper/extended.pdf)
- **Archived code and data** (Zenodo; this DOI always resolves to the latest version): [10.5281/zenodo.25157859](https://doi.org/10.5281/zenodo.25157859)
- Proceedings version: link to follow once the AAAI-27 proceedings are online.

This repository holds the code and data behind the paper: the closed-form contracts (complete
information, optimal screening, distribution-free pooling) and the baselines, the scripts for every
numerical figure, and the edge-GPU measurements used to test the autoregressive cost model.

## Layout

| Path | Contents |
|---|---|
| `paper/extended.pdf` | Extended version of the paper |
| `code/` | Python scripts (one folder, so the scripts import each other directly) |
| `code/data/` | Measurement records, fitted results, model sweeps; see [`code/data/MANIFEST.md`](code/data/MANIFEST.md) |
| `figures/` | The numerical figures as they appear in the paper |

## Setup

Python 3.12 (tested with 3.12.7):

```
pip install -r requirements.txt
cd code
```

Run every command below from `code/`. Each script's docstring has a `Usage:` line.

## Reproducing the figures and numbers

| Paper | Script | Output |
|---|---|---|
| Closed-form contracts (Lemma 1, Theorems 1-3) | `model.py` (library) | - |
| Baselines (best single contract, average-type single contract, linear pricing) | `baselines.py` (library) | - |
| Check of the closed forms against brute-force optimization | `python checks.py` | printed |
| Figs. 2 and 3 | `python crc_fig23_plot.py ../figures` | `fig2_crc.pdf`, `fig3_crc.pdf` |
| Fig. 4 | `python crc_fig4_data.py`, then `python crc_fig4_plot.py ../figures/fig4_crc.pdf` | `data/crc_fig4.json`, `fig4_crc.pdf` |
| Gain over the best single contract vs output length and cost of serving | `python gain_vs_length.py`, `python gain_map.py` | `data/gain_vs_length.json`, `data/e2/gain_map*.csv` |
| Model sweeps and type-distribution robustness (extended version) | `python experiments.py` (about 10 min) | `data/e2/t*.csv` |
| K-tier menus (extended version) | `python crc_fig_tiers.py ../figures/fig_tiers_crc.pdf`, `python tiers.py` | `fig_tiers_crc.pdf`, `data/crc_tiers.json`, `data/tiers.json` |
| Convex waiting cost (extended version) | `python convex_wait.py` | `data/convex_wait.json` |

### Edge-GPU measurements

Decode times were measured with Ollama 0.40.6 on an RTX 3080-class GPU (20 GB) for six open models
from three families; hardware, settings, model digests and every file are listed in
[`code/data/MANIFEST.md`](code/data/MANIFEST.md).

| Step | Script | Output |
|---|---|---|
| Measurement harness (E1 single request, E3 batched, E4 output lengths) | `measure_ollama.py` | `data/e1*.jsonl`, `data/e3*.jsonl`, `data/e4*.jsonl` |
| Per-step cost fit, steady state, clock-controlled fit | `fit_profile.py`, `steady_state.py`, `clocks_check.py` | `data/e1*_profile.json`, `data/steady_state.json`, `data/*_clockfit.json` |
| Batched cost fit, robustness, bootstrap intervals | `analyze.py e3 ...`, `e3_robust.py`, `uncertainty.py` | `data/e3*_fit.json`, `data/e3_robust.json`, `data/uncertainty.json` |
| Output-length distributions | `analyze.py e4 ...` | `data/e4*_fit.json` |
| Bandwidth bounds | `roofline.py` | `data/roofline.json` |
| Prefill share, guard band, per-type quantiles | `extra_checks.py` | `data/extra_checks.json` |
| Deployment test with a pre-registered analysis plan | `e5b_deploy.py` (run), `python e5_analyze.py e5b` (analysis); plan in `data/e5b_prereg.md` | `data/e5b.jsonl`, `data/e5b_results.json` |

The analyses run on the shipped data without a GPU. Rerunning a measurement needs Ollama and the
models listed in the manifest; the unattended batch drivers (`overnight*.py`, `batch3.py`,
`batch4.py`, `rerun_e3.py`, `e5_deploy.py`, `e5b_deploy.py`) were written for Windows. Measured
coefficients are specific to this GPU and serving stack.

`code/data/SHA256SUMS.txt` fingerprints every data file (`cd code/data && sha256sum -c SHA256SUMS.txt`).

## License

Code: MIT (see `LICENSE`). Data in `code/data/`: CC BY 4.0.
`paper/extended.pdf`: copyright the authors; posted as the authors' version of the paper.

## Citation

```bibtex
@inproceedings{qiu2027optimal,
  title     = {Optimal Contract Design for Edge-Assisted Generative {AI} with Autoregressive Inference},
  author    = {Qiu, Wanyu and Li, Wencan and Yang, Xiao and Li, Ruiheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
