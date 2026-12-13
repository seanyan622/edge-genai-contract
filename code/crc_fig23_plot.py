"""Camera-ready Figs. 2 and 3 (one full-width strip: two figures side by side, two panels each).

Default parameters of model.py (Params()).

Size: each figure is drawn at its exact print size (a 0.485\\textwidth minipage = 3.395 in) and saved
without tight cropping, so LaTeX includes it at scale 1.0 and FS below is the printed font size.
FS = 8 pt.

Fig. 2(a) U(theta, report) for theta = 2.5, 5, 7.5; Fig. 2(b) WI menu tau*(theta), R*(theta);
Fig. 3(a) phase-wise delay of the WI contract for type theta = 5; Fig. 3(b) profit and rent, CI/WI/SI.

Usage: python -I crc_fig23_plot.py <out dir>   -> fig2_crc.pdf, fig3_crc.pdf (+ .png previews)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from model import Params, Types, complete_info, kappa, phase_shares, pooling, screening  # noqa: E402

FS = 8
INK, INK2, GRID = "#1a1a1a", "#595959", "#e4e4e4"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": FS, "axes.labelsize": FS, "legend.fontsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.linewidth": 0.6,
    "axes.edgecolor": "#6b6b6b", "xtick.color": "#333333", "ytick.color": "#333333",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "legend.handletextpad": 0.35, "legend.columnspacing": 0.8, "legend.borderaxespad": 0.0,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"  # same palette as Fig. 4
BLUE_T, ORANGE_T = "#1f5fae", "#b8461a"  # darker shades for text (WCAG contrast >= 4.5:1 on white)
W, H = 3.395, 1.67  # exact print size in inches (H = height of the previous strip, so the page layout holds)

p = Params()
k = kappa(p)
lo, hi = 1.0, 10.0
psi_hi = 2 * hi - lo


def tau(s):  # WI target, Theorem 2, uniform types: psi = 2 theta - 1
    return k / np.sqrt(2 * s - lo)


def pay(s):  # envelope payment, Eq. (16): R = V - s tau(s) - int_s^hi tau
    return p.V - s * tau(s) - k * (np.sqrt(psi_hi) - np.sqrt(2 * s - lo))


def util(th, rep):  # U(theta, report) = V - theta tau(rep) - R(rep)
    return p.V - th * tau(rep) - pay(rep)


def finish(fig, axes, out, w_pad=0.8):
    for a in axes:
        a.spines["top"].set_visible(False)
        if a.get_label() != "twin":
            a.spines["right"].set_visible(False)
    fig.tight_layout(rect=(0, 0.075, 1, 0.995), pad=0.15, w_pad=w_pad)
    for a, lab in zip(axes, "ab"):
        bb = a.get_position()
        fig.text((bb.x0 + bb.x1) / 2, 0.004, f"({lab})", ha="center", va="bottom", fontsize=FS)
    fig.savefig(out)  # no tight bbox: the page is exactly W x H inches
    fig.savefig(out.with_suffix(".png"), dpi=300)


outdir = Path(sys.argv[1])

# ---------------- Fig. 2 ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw=dict(width_ratios=[1, 1.08]))
rep = np.linspace(1.0, 10.0, 400)
a1.axhspan(-16, 0, color="#f4f4f4", lw=0, zorder=0)  # U < 0: the user would decline (IR)
a1.axhline(0, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
for th, col, ls, mk in ((2.5, BLUE, "-", "o"), (5.0, ORANGE, "--", "s"), (7.5, GREEN, "-.", "^")):
    i = int(np.argmin(np.abs(rep - th)))
    a1.plot(rep, util(th, rep), ls, color=col, lw=1.4, zorder=3, label=rf"$\theta = {th:g}$")
    a1.plot([rep[i]], [util(th, rep[i])], mk, color=col, ms=4.6, mec="white", mew=0.7, zorder=4)
a1.text(2.3, -14.6, "$U<0$", color=INK2, ha="left", va="bottom", fontsize=FS)
# legend sits inside the empty U < 0 band, below every curve
a1.legend(loc="lower right", ncol=1, frameon=False, bbox_to_anchor=(1.0, 0.03), handlelength=1.8,
          labelspacing=0.1)
a1.set_xlabel(r"Reported type $\hat{\theta}$")
a1.set_ylabel(r"Utility $U(\theta,\hat{\theta})$")
a1.set_xlim(1, 10)
a1.set_ylim(-16, 13)
a1.set_xticks([1, 4, 7, 10])
a1.set_yticks([-10, 0, 10])
a1.grid(True, axis="x")

th = np.linspace(1.0, 10.0, 400)
TK = [1, 4, 7, 10]
a2.grid(True, axis="x")
a2.plot(th, tau(th), "-", color=BLUE, lw=1.5, zorder=3)
a2.plot(TK, tau(np.array(TK, float)), "o", color=BLUE, ms=3.6, mec="white", mew=0.6, zorder=4)
a2.set_xlabel(r"Type $\theta$")
a2.set_ylabel(r"Freshness $\tau^*$", color=BLUE_T)
a2.tick_params(axis="y", colors=BLUE_T)
a2.set_xlim(1, 10)
a2.set_ylim(0.8, 4.8)
a2.set_xticks(TK)
a2.set_yticks([1, 2, 3, 4])
a2b = a2.twinx()
a2b.set_label("twin")
a2b.plot(th, pay(th), "--", color=ORANGE, lw=1.5, zorder=3)
a2b.plot(TK, pay(np.array(TK, float)), "s", color=ORANGE, ms=3.4, mec="white", mew=0.6, zorder=4)
a2b.set_ylabel(r"Payment $R^*$", color=ORANGE_T)
a2b.tick_params(axis="y", colors=ORANGE_T)
a2b.set_ylim(79, 91)
a2b.set_yticks([80, 85, 90])
a2.spines["right"].set_visible(False)
a2b.spines["left"].set_visible(False)
a2b.spines["top"].set_visible(False)
finish(fig, [a1, a2], outdir / "fig2_crc.pdf")
print("Fig2: U at truth", [round(float(util(t, t)), 2) for t in (2.5, 5, 7.5)],
      "tau", round(float(tau(1.0)), 3), round(float(tau(10.0)), 3),
      "R", round(float(pay(1.0)), 2), round(float(pay(10.0)), 2))

# ---------------- Fig. 3 ----------------
fig, (b1, b2) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw=dict(width_ratios=[1.12, 1]))
TH = 5.0
X = np.arange(20, 301, 10)
parts = np.array([kappa(p.with_(xout=float(x))) / np.sqrt(2 * TH - lo) * phase_shares(p.with_(xout=float(x)))
                  for x in X]).T
b1.stackplot(X, parts, colors=[BLUE, ORANGE, GREEN], edgecolor="white", linewidth=0.7,
             labels=["Uplink", "Inference", "Downlink"], zorder=2)
XL = 200
sh = phase_shares(p.with_(xout=float(XL)))
b1.axvline(XL, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=3)
b1.text(XL - 6, 0.95, f"{100 * sh[1]:.1f}%", color=INK, ha="right", va="center", fontsize=FS, zorder=4)
h, l = b1.get_legend_handles_labels()
b1.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.42, 1.0), handlelength=0.9,
          handleheight=0.9, columnspacing=0.6)
b1.set_xlabel(r"Output length $x^{\mathrm{out}}$")
b1.set_ylabel(r"Delay $\tau^*_{\mathrm{WI}}$")
b1.set_xlim(20, 300)
b1.set_ylim(0, 3.0)
b1.set_xticks([100, 200, 300])
b1.set_yticks([0, 1, 2, 3])
b1.grid(True, axis="y")

T = Types.uniform(lo, hi)
res = [(n, o.summary(p.V)) for n, o in (("CI", complete_info(p, T)), ("WI", screening(p, T)), ("SI", pooling(p, T)))]
DARK = "#1f5fae"  # white text on it meets WCAG 4.5:1
xs = np.arange(3)
prof = [r["profit"] for _, r in res]
rent = [r["rent"] for _, r in res]
b2.bar(xs, prof, width=0.62, color=DARK, edgecolor="white", linewidth=0.7, label="Profit", zorder=2)
b2.bar(xs, rent, width=0.62, bottom=prof, color=YELLOW, edgecolor="white", linewidth=0.7, label="Rent", zorder=2)
for x, pr, rn in zip(xs, prof, rent):
    b2.text(x, pr / 2, f"{pr:.1f}", color="white", ha="center", va="center", fontsize=FS)
    if rn > 0.05:
        b2.text(x, pr + rn + 1.2, f"+{rn:.1f}", color=INK, ha="center", va="bottom", fontsize=FS)
b2.set_xticks(xs, [n for n, _ in res])
b2.tick_params(axis="x", length=0)
b2.set_ylabel("Expected surplus")
b2.set_ylim(0, 100)
b2.set_yticks([0, 50, 100])
b2.grid(True, axis="y")
b2.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=0.9,
          handleheight=0.9)
finish(fig, [b1, b2], outdir / "fig3_crc.pdf")
print("Fig3: shares at", XL, [round(100 * s, 1) for s in sh], "| profit", [round(v, 2) for v in prof],
      "rent", [round(v, 2) for v in rent])
