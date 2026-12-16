"""Figures for the dk02 SUMMARY, drawn only from the saved parity outputs (no model runs).

    uv run --project ../dk01_india_cohort_smc_slice python figures.py      # needs numpy + matplotlib only

figures/parity.png      |dlogL| against the reference, per draw: eq mode and lsoda (exact-reproduction) mode
figures/eq_shift.png    where eq mode differs from the 60-year run, and why (slowest mode of the adult composition)
figures/speed.png       time per likelihood evaluation: reference, lsoda mode, eq mode
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT, FIG = HERE / "outputs", HERE / "figures"
FIG.mkdir(exist_ok=True)

# default palette, light mode, slots 1-3 (validated all-pairs); text in text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})
FLOOR = 1e-9            # |dlogL| below this is drawn at the floor (log axis)
SUS_R2, SUS_R3 = 2, 3   # columns of x (exp180 parameter order)


def feas(v):
    return np.isfinite(v) & (v > -1e5)


def load(tag):
    d = np.load(OUT / f"parity_{tag}.npz")
    L = np.load(OUT / f"parity_{tag}_lsoda.npy")
    return dict(x=d["x"], ref=d["ref"][:, 0], eq=d["fast"][:, 0], lsoda=L[:, 0],
                t_ref=d["t_ref"], t_eq=d["t_fast"], t_lsoda=L[:, 1])


post, prior = load("post_180_600"), load("2026_1200")
sets = [("exp180 posterior (600)", post, BLUE), ("uniform prior (1,200)", prior, ORANGE)]

# 1. parity ---------------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
for ax, mode, title in zip(axes, ("eq", "lsoda"),
                           ("eq mode: direct equilibrium + closed-form cohort",
                            "lsoda mode: 60-year run reproduced + closed-form cohort")):
    for label, s, col in sets:
        both = feas(s["ref"]) & feas(s[mode])
        flips = int(np.sum(feas(s["ref"]) != feas(s[mode])))
        dl = np.maximum(np.abs(s[mode][both] - s["ref"][both]), FLOOR)
        ax.scatter(-s["ref"][both], dl, s=9, color=col, alpha=0.55, linewidths=0,
                   label=f"{label}: feasibility flips {flips}")
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("-logL, reference (posterior near 275)")
    ax.axhline(0.01, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(ax.get_xlim()[1], 0.013, "0.01 ", color=INK2, fontsize=8, va="bottom", ha="right")
    ax.legend(loc="upper left", fontsize=7.5, markerscale=1.6, handletextpad=0.2)
axes[0].set_ylabel(f"|logL difference| (floor {FLOOR:g})")
fig.tight_layout()
fig.savefig(FIG / "parity.png")
plt.close(fig)

# 2. where and why eq mode differs ----------------------------------------------------------------------------
sm = np.load(OUT / "parity_2026_1200_slowmode.npy")          # rows: draw index, Re(slowest) x 60 y, period (y)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
both = feas(post["ref"]) & feas(post["eq"])
d = post["eq"][both] - post["ref"][both]
for ax, col_i, name in ((axes[0], SUS_R2, "sus_r2"), (axes[1], SUS_R3, "sus_r3")):
    ax.scatter(post["x"][both, col_i], d, s=9, color=BLUE, alpha=0.6, linewidths=0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel(f"{name} (exp180 posterior draw)")
    ax.set_title(f"eq minus 60-year run, against {name}", fontsize=9, color=INK, loc="left")
axes[0].set_ylabel("logL difference (eq - reference)")
idx = sm[:, 0].astype(int)
b2 = feas(prior["ref"][idx]) & feas(prior["eq"][idx])
dl2 = np.maximum(np.abs(prior["eq"][idx] - prior["ref"][idx]), FLOOR)
damp = -sm[:, 1]                                              # residual shrinks by e^-damp over 60 years
k = b2 & (damp > 0)
axes[2].scatter(damp[k], dl2[k], s=9, color=ORANGE, alpha=0.55, linewidths=0)
axes[2].set_xscale("log")
axes[2].set_yscale("log")
axes[2].set_xlabel("slowest mode's decay over 60 y, -Re x 60 y\n(larger = more settled)")
axes[2].set_ylabel("|logL difference|")
axes[2].set_title("uniform prior: unsettled draws differ most", fontsize=9, color=INK, loc="left")
fig.tight_layout()
fig.savefig(FIG / "eq_shift.png")
plt.close(fig)

# 3. speed ----------------------------------------------------------------------------------------------------
t = {k: np.r_[post[k], prior[k]] for k in ("t_ref", "t_lsoda", "t_eq")}
fig, ax = plt.subplots(figsize=(7, 3.2))
bins = np.logspace(np.log10(2e-3), np.log10(5), 70)
for key, label, col in (("t_eq", "eq mode", AQUA), ("t_lsoda", "lsoda mode", ORANGE), ("t_ref", "reference", BLUE)):
    v = t[key]
    ax.hist(v, bins=bins, color=col, alpha=0.75, label=f"{label}: median {np.median(v) * 1e3:.1f} ms")
ax.set_xscale("log")
ax.set_xlabel("seconds per likelihood evaluation (one core, 1,800 parity draws)")
ax.set_ylabel("draws")
ax.legend(loc="upper center", fontsize=8)
ax.set_title(f"eq mode is {np.median(t['t_ref']) / np.median(t['t_eq']):.0f}x faster than the reference "
             f"(lsoda mode {np.median(t['t_ref']) / np.median(t['t_lsoda']):.0f}x)", fontsize=9, color=INK, loc="left")
fig.tight_layout()
fig.savefig(FIG / "speed.png")
plt.close(fig)
print("wrote", *sorted(p.name for p in FIG.glob("*.png")))
