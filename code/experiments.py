"""E2: exploratory evaluation of WI against optimized baselines (tables only).

Workload shapes (all scaled so that b at the default (x_in, x_out) = (200, 100)
equals the MATLAB value, so kappa at the default point is unchanged):
  paper     b = xi (x_in x_out + x_out (x_out - 1)/2)                       (Eq. 2)
  measured  b = beta0 x_out + xi (...), beta0/xi = single-request crossover from E1
  batched   same, with the marginal crossover c1/c2 from E3 (shared server)

Usage: python experiments.py [--quick]   ->  data/e2/*.csv and data/e2_summary.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from model import (Params, Types, allocation, b_linear, coeffs, delay, kappa, offer_single,
                   complete_info, pooling, screening)
from baselines import average_type_contract, best_single_contract, optimize_tariff

QUICK = "--quick" in sys.argv
N = 801 if QUICK else 4001
DATA = Path(__file__).with_name("data")
OUT = DATA / "e2"
BASE = Params()
LOG = []


def md(df, title, note=""):
    cols = list(df.columns)
    fmt = lambda v: f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)
    lines = [f"\n### {title}\n", note + "\n" if note else "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    LOG.append("\n".join(lines))


def save(df, name, title, note=""):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    md(df, title, note)
    print(f"[{time.strftime('%H:%M:%S')}] {name}: {len(df)} rows", flush=True)


# ---------------------------------------------------------------- shapes

def shape_params(ratio, base=BASE):
    """beta0 = ratio * xi, with xi chosen so that b(200, 100) matches `base`."""
    _, b_ref, _ = coeffs(base)
    xi = b_ref / (ratio * base.xout + base.xin * base.xout + base.xout * (base.xout - 1) / 2)
    return base.with_(xi=xi, beta0=ratio * xi)


def load_shapes():
    shapes = {"paper": BASE}
    prof = DATA / "e1_profile.json"
    if prof.exists():
        for model, f in json.loads(prof.read_text()).items():
            if f["crossover_L"] > 0:
                shapes[f"measured {model}"] = shape_params(f["crossover_L"])
    e3 = DATA / "e3_fit.json"
    if e3.exists():
        for model, f in json.loads(e3.read_text()).items():
            if f.get("marginal_crossover_L") and f["marginal_crossover_L"] > 0:
                shapes[f"batched {model}"] = shape_params(f["marginal_crossover_L"])
    return shapes


# ---------------------------------------------------------------- mechanisms

def evaluate(p, T, lc_forms=(("linear", False), ("liao", False), ("linear", True))):
    rows = {}
    for o in [complete_info(p, T), screening(p, T), pooling(p, T), best_single_contract(p, T),
              average_type_contract(p, T)]:
        rows[o.name] = o.summary(p.V)
    for form, fee in lc_forms:
        o = optimize_tariff(p, T, form, fee)
        rows[o.name] = o.summary(p.V)
    return rows


def flat(rows, **key):
    out = []
    for name, s in rows.items():
        out.append(dict(**key, mechanism=name, **s))
    return out


def gain(rows, ref):
    return 100 * (rows["WI"]["profit"] / rows[ref]["profit"] - 1) if rows[ref]["profit"] > 0 else np.inf


# ---------------------------------------------------------------- experiments

def t1_default():
    recs = []
    for hi in [10, 20]:
        T = Types.uniform(1, hi, n=N)
        forms = (("linear", False), ("liao", False), ("general", False),
                 ("linear", True), ("liao", True)) + (() if QUICK else (("general", True),))
        rows = evaluate(BASE, T, forms)
        for r in flat(rows, theta_bar=hi):
            r["WI_gain_%"] = 100 * (rows["WI"]["profit"] / r["profit"] - 1) if r["profit"] > 0 else np.inf
            recs.append(r)
    save(pd.DataFrame(recs), "t1_default", "T1. All mechanisms at the default point (MATLAB parameters)",
         "LC = Liao-style posted resource prices (lin: constant unit price; Liao: unit price rising with "
         "quantity; general: both); +fee adds an optimized access fee (two-part tariff).")


def t2_sweep(name, title, grid, make):
    recs = []
    for v in grid:
        p, T = make(v)
        rows = evaluate(p, T)
        recs.append(dict(value=v, kappa=kappa(p), **{f"{m}": rows[m]["profit"] for m in rows},
                         part_SC=rows["SC"]["participation"], part_LC=rows["LC-lin"]["participation"],
                         **{f"gain_vs_{m}_%": gain(rows, m) for m in ["SC", "LC-lin", "LC-Liao", "LC-lin+fee"]},
                         WI_share_of_CI_SI_gap=(rows["WI"]["profit"] - rows["SI"]["profit"]) /
                         max(rows["CI"]["profit"] - rows["SI"]["profit"], 1e-12)))
    save(pd.DataFrame(recs), name, title)


def t3_shapes(shapes):
    recs = []
    for sname, ps in shapes.items():
        for xin, xouts in [(200, [50, 100, 200, 400, 800, 1600]), (4096, [256, 1024, 4096]),
                           (16384, [1024, 4096, 16384])]:
            for xo in xouts:
                p = ps.with_(xin=xin, xout=xo)
                a, b, c = coeffs(p)
                bl = b_linear(p)
                quad = p.xi * xo * (xo - 1) / 2
                Bu, f, Bd = allocation(p, 1.0, b=bl)
                recs.append(dict(shape=sname, xin=xin, xout=xo, kappa=kappa(p),
                                 inference_share=float(np.sqrt(b * p.cf) / kappa(p)),
                                 quad_share_of_b=quad / b,
                                 ctx_share_of_b=(b - p.beta0 * xo) / b,
                                 linear_model_violation_=float(delay(p, Bu, f, Bd) - 1)))
    save(pd.DataFrame(recs), "t3_shapes",
         "T3. Workload shape vs length: inference share of delay, share of b from the quadratic term, "
         "freshness violation of a linear-workload menu (Cor. 1, 0.19 = 19%)")


def t4_ablation(shapes):
    recs = []
    for sname, ps in shapes.items():
        for xin, xo in [(200, 100), (200, 400), (200, 1600), (4096, 1024), (4096, 4096), (16384, 4096)]:
            p = ps.with_(xin=xin, xout=xo)
            k, kl = kappa(p), kappa(p, b_linear(p))
            T = Types.uniform(1, 10, n=N)
            # V scaled with kappa so that full coverage stays optimal (Assumption 1(ii) with slack)
            p = p.with_(V=max(p.V, 2.5 * k * np.sqrt(19)))
            wi = screening(p, T).profit()
            wi_ag = screening(p, T, k=k, tau_kappa=kl).profit()
            sc = best_single_contract(p, T).profit()
            sc_l = best_single_contract(p, T, k=kl)
            sc_ag = offer_single(p, T, k, np.nanmax(sc_l.tau), np.max(sc_l.R), "SC-ag").profit()
            Bu, f, Bd = allocation(p, 1.0, b=b_linear(p))
            recs.append(dict(shape=sname, xin=xin, xout=xo, V=p.V, WI_aware=wi, WI_agnostic=wi_ag,
                             SC_aware=sc, SC_agnostic=sc_ag,
                             screening_gain_pct=100 * (wi / sc - 1),
                             AR_awareness_gain_pct=100 * (wi / wi_ag - 1),
                             violation_if_provisioned_linear_pct=100 * float(delay(p, Bu, f, Bd) - 1)))
    save(pd.DataFrame(recs), "t4_ablation",
         "T4. 2x2 ablation: screening (WI vs best single contract) x AR-awareness (true b vs linear b_lin)",
         "Agnostic menus honor the promised tau at the true cost (profit loss), or provision for b_lin "
         "(freshness violation, last column).")


def t5_distributions():
    dists = [Types.uniform(1, 10, n=N), Types.beta(2, 5, n=N), Types.beta(5, 2, n=N),
             Types.beta(2, 2, n=N), Types.beta(0.5, 0.5, n=N), Types.truncnorm(5.5, 2, n=N),
             Types(1, 10, lambda t: np.exp(-0.5 * ((t - 2.5) / 0.6) ** 2) + np.exp(-0.5 * ((t - 8) / 0.6) ** 2),
                   n=N, name="bimodal")]
    recs = []
    for T in dists:
        rows = evaluate(BASE, T)
        regular = bool(np.all(np.diff(T.psi()) >= -1e-9))
        recs.append(dict(dist=T.name, regular=regular, **{m: rows[m]["profit"] for m in rows},
                         **{f"gain_vs_{m}_%": gain(rows, m) for m in ["SC", "LC-lin", "LC-lin+fee"]}))
    save(pd.DataFrame(recs), "t5_distributions", "T5. Non-uniform type distributions (ironed WI where irregular)")
    # E5: menu designed for the uniform prior, used under the true distribution
    U = dists[0]
    o_u = screening(BASE, U)
    recs = []
    for T in dists[1:]:
        opt = screening(BASE, T).profit()
        mis = T.mean(o_u.profit_t)
        sc_true = best_single_contract(BASE, T).profit()
        recs.append(dict(true_dist=T.name, WI_optimal=opt, WI_designed_for_uniform=mis,
                         loss_pct=100 * (1 - mis / opt), SC_true=sc_true,
                         misspecified_WI_vs_SC_pct=100 * (mis / sc_true - 1),
                         min_user_utility=float(o_u.user_utility(BASE.V).min())))
    save(pd.DataFrame(recs), "t6_misspecified",
         "T6 (E5). Menu designed for U[1,10] but facing another distribution: IC and IR still hold "
         "(they are pointwise); profit loss vs the correctly specified menu")


def main():
    t0 = time.time()
    shapes = load_shapes()
    print("shapes:", {k: (round(v.beta0 / v.xi) if v.xi else 0) for k, v in shapes.items()}, flush=True)
    t1_default()
    t2_sweep("t2_theta_bar", "T2a. Heterogeneity sweep (theta_bar, uniform on [1, theta_bar])",
             [2, 4, 6, 8, 10, 15, 20, 30] if not QUICK else [4, 10],
             lambda v: (BASE, Types.uniform(1, v, n=N)))
    t2_sweep("t2_V", "T2b. Task value sweep (theta_bar = 10)",
             [30, 40, 50, 60, 80, 100, 150, 200] if not QUICK else [40, 100],
             lambda v: (BASE.with_(V=v), Types.uniform(1, 10, n=N)))
    t2_sweep("t2_xout", "T2c. Output length sweep (theta_bar = 10, V = 100, paper shape)",
             [25, 50, 100, 200, 400] if not QUICK else [50, 200],
             lambda v: (BASE.with_(xout=v), Types.uniform(1, 10, n=N)))
    t2_sweep("t2_cf", "T2d. Compute unit cost sweep (c_f)", [0.1, 0.25, 0.5, 1.0, 2.0] if not QUICK else [0.5],
             lambda v: (BASE.with_(cf=v), Types.uniform(1, 10, n=N)))
    t3_shapes(shapes)
    t4_ablation(shapes)
    t5_distributions()
    (DATA / ("e2_summary_quick.md" if QUICK else "e2_summary.md")).write_text(
        "# E2 exploratory results\n\nGenerated by experiments.py" + (" --quick" if QUICK else "")
        + f" in {time.time() - t0:.0f}s. Profits are expected ASP utility per request.\n"
        + "\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
