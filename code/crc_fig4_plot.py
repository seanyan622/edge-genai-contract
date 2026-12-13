"""Plot camera-ready Fig. 4 (three panels, full text width) from data/crc_fig4.json.

Drawn at its exact print size (\\textwidth = 7.0 in) and saved without tight cropping, so LaTeX
includes it at scale 1.0 and FS is the printed font size. FS = 8 pt.

Usage: python -I crc_fig4_plot.py <out.pdf>     (also writes <out>.png for preview)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = json.loads((Path(__file__).with_name("data") / "crc_fig4.json").read_text())

FS = 8
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": FS, "axes.labelsize": FS, "legend.fontsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.linewidth": 0.6,
    "axes.edgecolor": "#6b6b6b", "xtick.color": "#333333", "ytick.color": "#333333",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "axes.axisbelow": True,
    "grid.color": "#e4e4e4", "grid.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})
INK, INK2 = "#1a1a1a", "#555555"
# fixed categorical order (validated: dataviz validate_palette.js, light mode)
MECH = [  # key, label, color, marker, linestyle
    ("WI", "WI (proposed)", "#257de0", "o", "-"),
    ("SC", "Best single contract", "#f47230", "s", "--"),
    ("SC-avg", "SC (Wu et al.)", "#00b894", "^", "-."),
    ("LC-lin", "LC (Liao et al.)", "#f2a600", "D", ":"),
]

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1.15, 0.85, 1.15]))

# (a) expected profit vs theta_bar
ax = axes[0]
rows = D["vs_thbar"]
th = [r["thbar"] for r in rows]
for key, lab, col, mk, ls in MECH:
    ax.plot(th, [r[key]["profit"] for r in rows], ls, color=col, lw=1.4, marker=mk, ms=3.8, mec="white", mew=0.5,
            markevery=2, label=lab, clip_on=False)
r10 = next(r for r in rows if r["thbar"] == 10)
ax.axvline(10, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
wi = r10["WI"]["profit"]
ax.text(10.3, wi + 2.0, f"{wi:.1f}", color=INK, fontsize=FS, va="bottom")
sc, lc = r10["SC-avg"]["profit"], r10["LC-lin"]["profit"]
# labels sit in the empty bands above SC and below LC, clear of every curve; percentages as in the text
ax.text(10.3, sc + 2.0, f"{sc:.1f} (WI +{100 * (wi / sc - 1):.1f}%)", color=INK, fontsize=FS, va="bottom")
ax.text(10.3, lc - 10.0, f"{lc:.1f} (WI +{100 * (wi / lc - 1):.0f}%)", color=INK, fontsize=FS, va="top")
ax.set_xlabel(r"Max. delay sensitivity $\bar{\theta}$")
ax.set_ylabel(r"ASP expected profit $E[\Pi]$")
ax.set_xlim(4, 20)
ax.set_ylim(0, 90)
ax.grid(True, axis="y")

# (b) participation (identical for every theta_bar in [4, 20])
ax = axes[1]
parts = {k: {round(100 * r[k]["served"], 1) for r in rows} for k, *_ in MECH}
assert all(len(v) == 1 for v in parts.values()), parts  # flat across theta_bar
vals = [parts[k].pop() for k, *_ in MECH]
xs = range(len(MECH))
bars = ax.bar(xs, vals, width=0.62, color=[m[2] for m in MECH], edgecolor="white", linewidth=1.0)
for x, v in zip(xs, vals):
    ax.text(x, v + 2, f"{v:.0f}", ha="center", va="bottom", color=INK, fontsize=FS)
ax.set_xticks(list(xs), ["WI", "Best\nSC", "SC\n(Wu)", "LC\n(Liao)"])
ax.set_ylabel("Users served (%)")
ax.set_ylim(0, 122)
ax.set_yticks([0, 25, 50, 75, 100])
ax.grid(True, axis="y")
ax.set_axisbelow(True)
ax.text(0.5, 1.02, r"same for every $\bar{\theta}\in[4,20]$", transform=ax.transAxes, ha="center",
        va="bottom", color=INK2, fontsize=FS)

# (c) WI's gain over the best single contract vs output length
ax = axes[2]
styles = {"Eq. (2)": ("-", "o", INK, "Eq. (2) model"),
          "Qwen3-1.7B (measured)": ("--", "s", INK2, "Measured (Qwen3-1.7B)")}
for name, rws in D["vs_xout"].items():
    ls, mk, col, lab = styles[name]
    pts = [(r["xout"], r["gain_pct"]) for r in rws if r["gain_pct"] is not None and r["xout"] <= 2400]
    ax.plot(*zip(*pts), ls, color=col, lw=1.3, marker=mk, ms=2.8, label=lab)
ax.text(1650, 4.3, "Eq. (2) model", color=INK, fontsize=FS, ha="left", va="bottom")
ax.text(1450, 8.5, "Measured cost\n(Qwen3-1.7B)", color=INK2, fontsize=FS, ha="left", va="bottom")
ax.axvline(100, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)  # 100-token default (named in the caption)
ax.axvspan(336, 503, color="#e9e9e9", zorder=0, lw=0) # measured median/mean (named in the caption)
ax.axvspan(859, 976, color="#e9e9e9", zorder=0, lw=0) # reasoning-mode medians (named in the caption)
ax.set_xlabel(r"Output length $x^{\mathrm{out}}$ (tokens)")
ax.set_ylabel("WI gain over best SC (%)")
ax.set_xlim(0, 2400)
ax.set_ylim(0, 11)
ax.grid(True, axis="y")

for a in axes:
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.6)
fig.tight_layout(rect=(0, 0.06, 1, 0.91), pad=0.15, w_pad=1.6)
for a, lab in zip(axes, "abc"):
    bb = a.get_position()
    fig.text((bb.x0 + bb.x1) / 2, 0.004, f"({lab})", ha="center", va="bottom", fontsize=FS)

out = Path(sys.argv[1])
fig.savefig(out)  # no tight bbox: the page is exactly 7.0 x 2.35 in
fig.savefig(out.with_suffix(".png"), dpi=300)
print("->", out)
