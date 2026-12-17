"""dk03 outputs and figures, from the collected fits (outputs/dk03-n20k/) and exp180's saved samples.

    uv run --project ../dk01_india_cohort_smc_slice python figures.py

outputs/posterior_thinned.npz   1,000 equally weighted draws per replicate (model units), for downstream use
outputs/ppc_draws.npz           posterior predictive quantities at 1,000 pooled draws (eq-mode model)
figures/replicate_agreement.png 5/50/95% per parameter: dk03's four replicates, exp180's four ensembles
figures/marginals.png           pooled dk03 against pooled exp180 (different targets: shapes, not pooling)
figures/ridge.png               the strongest posterior dependencies
figures/ppc.png                 posterior predictive check against every likelihood term
figures/tempering.png           tempering schedule and model runs per stage, by replicate
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE / "outputs" / "dk03-n20k"
FIG = HERE / "figures"
EXP180 = HERE.parents[1] / "experiments" / "180_india_cohort_mcmc" / "outputs" / "posterior_samples_flat.npy"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # default palette, light, slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})

# ---- load ------------------------------------------------------------------------------------------------------
units = sorted(p for p in RUN.iterdir() if p.is_dir())
res = [json.loads((u / "result.json").read_text()) for u in units]
X = [np.load(u / "result.npz")["x"] for u in units]
names, lo, hi = res[0]["names"], np.array(res[0]["lo"]), np.array(res[0]["hi"])
D = len(names)
E = np.load(EXP180)
E = np.array_split(E, 4)                                      # ensemble-major: four ensembles
unit = lambda v, k: (v - lo[k]) / (hi[k] - lo[k])

rng = np.random.default_rng(20261216)
thin = np.stack([x[rng.choice(len(x), 1000, replace=False)] for x in X])
np.savez(HERE / "outputs" / "posterior_thinned.npz", x=thin, names=np.array(names), lo=lo, hi=hi,
         note="1,000 draws per replicate without replacement from each fit's 20,000 equally weighted particles")

# ---- 1. replicate agreement ----------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 6.2))
for k, name in enumerate(names):
    y0 = D - 1 - k
    for j, x in enumerate(X):
        q = np.quantile(unit(x[:, k], k), [.05, .5, .95])
        y = y0 + 0.30 - j * 0.07
        ax.plot(q[[0, 2]], [y, y], color=BLUE, lw=1.6, solid_capstyle="round")
        ax.plot(q[1], y, "o", color=BLUE, ms=3.5)
    for j, e in enumerate(E):
        q = np.quantile(unit(e[:, k], k), [.05, .5, .95])
        y = y0 - 0.08 - j * 0.07
        ax.plot(q[[0, 2]], [y, y], color=ORANGE, lw=1.6, solid_capstyle="round")
        ax.plot(q[1], y, "o", color=ORANGE, ms=3.5)
ax.set_yticks(range(D))
ax.set_yticklabels(names[::-1])
ax.set_xlim(0, 1)
ax.set_xlabel("position within the parameter's bounds (0 = lower bound, 1 = upper)")
ax.plot([], [], color=BLUE, lw=1.6, marker="o", ms=3.5, label="dk03 replicates r00-r03 (upper four bars)")
ax.plot([], [], color=ORANGE, lw=1.6, marker="o", ms=3.5, label="exp180 ensembles 1-4 (lower four bars)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=8)
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIG / "replicate_agreement.png")
plt.close(fig)

# ---- 2. marginals --------------------------------------------------------------------------------------------
P, Q = np.vstack(X), np.vstack(E)
fig, axes = plt.subplots(4, 4, figsize=(10, 8))
for k, ax in enumerate(axes.flat):
    if k >= D:
        ax.axis("off")
        continue
    bins = np.linspace(lo[k], hi[k], 41)
    ax.hist(P[:, k], bins=bins, density=True, histtype="step", color=BLUE, lw=1.6, label="dk03 (pooled)")
    ax.hist(Q[:, k], bins=bins, density=True, histtype="step", color=ORANGE, lw=1.6, label="exp180 (pooled)")
    ax.set_title(names[k], fontsize=8.5, color=INK, loc="left")
    ax.set_yticks([])
    ax.set_xlim(lo[k], hi[k])
axes.flat[D].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", fontsize=9)
fig.supxlabel("x-axis spans each parameter's bounds", fontsize=8.5, color=INK2)
fig.tight_layout()
fig.savefig(FIG / "marginals.png")
plt.close(fig)

# ---- 3. ridge ------------------------------------------------------------------------------------------------
pairs = [("log_base_beta", "sus_r2"), ("course_take", "p_symp_order1"), ("course_take", "p_symp_order2"),
         ("sus_r3", "p_symp_order3plus")]
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
for ax, (a, b) in zip(axes, pairs):
    i, j = names.index(a), names.index(b)
    ax.hexbin(P[:, i], P[:, j], gridsize=40, cmap="Blues", mincnt=1, linewidths=0,
              extent=(lo[i], hi[i], lo[j], hi[j]))
    r = np.corrcoef(P[:, i], P[:, j])[0, 1]
    ax.set_xlabel(a)
    ax.set_ylabel(b)
    ax.set_title(f"corr {r:+.2f}", fontsize=8.5, color=INK, loc="left")
    ax.grid(False)
fig.tight_layout()
fig.savefig(FIG / "ridge.png")
plt.close(fig)

# ---- 4. posterior predictive check ---------------------------------------------------------------------------
sys.path.insert(0, str(HERE.parent / "dk02_india_cohort_fast_likelihood"))
import fast as F  # noqa: E402
from ref import B  # noqa: E402

ppc_path = HERE / "outputs" / "ppc_draws.npz"
draws = thin.reshape(-1, D)[rng.choice(thin.shape[0] * thin.shape[1], 1000, replace=False)]
if not ppc_path.exists():
    IR, REP, VE, CUM = [], [], [], []
    ages = np.linspace(0, 36, 145)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for x in draws:
            out, parts = F.composite_logL(x, "eq", return_parts=True)
            p, pso, foi, ir, Y = F.model_predict_fast(x[:-1], "eq")
            prop = F._Prop(F.cohort_generator(foi, p.sigma, p.rate_M, pso, False),
                           F.cohort_generator(foi, p.sigma, p.rate_M, pso, True))
            t, Yc = F.simulate_cohort_fast(prop, 40, 600)
            p0 = Yc[F._P0_IDX].sum(axis=0)
            IR.append([parts["ir"][F._IR_LABEL[bn]] for bn in B.IR_BINS])
            REP.append(parts["repeat_frac"])
            VE.append(out[2])
            CUM.append(1 - np.interp(ages, t / 30.4375, p0))
    np.savez(ppc_path, x=draws, ir=np.array(IR), repeat=np.array(REP), ve=np.array(VE), cum_first=np.array(CUM),
             ages=ages, ir_bins=np.array(B.IR_BINS))
pp = np.load(ppc_path)

fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3), gridspec_kw=dict(width_ratios=[1.3, 0.8, 0.8, 1.4]))
ax = axes[0]
obs = np.array([B.IR_DATA[bn][0] / B.IR_DATA[bn][1] * 100 for bn in B.IR_BINS])
for k, bn in enumerate(B.IR_BINS):
    q = np.quantile(pp["ir"][:, k], [.05, .25, .5, .75, .95])
    ax.plot([k, k], q[[0, 4]], color=BLUE, lw=1.4)
    ax.plot([k, k], q[[1, 3]], color=BLUE, lw=5, alpha=0.5, solid_capstyle="butt")
    c, pt = B.IR_DATA[bn]
    lo_ci, hi_ci = np.array([max(c - 1.96 * np.sqrt(c), 0), c + 1.96 * np.sqrt(c)]) / pt * 100
    ax.errorbar(k + 0.18, obs[k], yerr=[[obs[k] - lo_ci], [hi_ci - obs[k]]], fmt="s", color=ORANGE, ms=4, lw=1.2)
ax.set_xticks(range(3))
ax.set_xticklabels(B.IR_BINS)
ax.set_ylabel("symptomatic incidence per 100 person-months")
ax.set_title("incidence by age (stale targets: see Corrections)", fontsize=8.5, color=INK, loc="left")
ax.set_xlim(-0.5, 2.6)

ax = axes[1]
ax.hist(pp["repeat"], bins=30, color=BLUE, alpha=0.75, orientation="horizontal")
f = B.REPEAT_OBS / B.REPEAT_N
se = np.sqrt(f * (1 - f) / B.REPEAT_N)
ax.axhline(f, color=ORANGE, lw=1.6)
ax.axhspan(f - 1.96 * se, f + 1.96 * se, color=ORANGE, alpha=0.15, lw=0)
ax.set_ylabel("share of infected children with a repeat")
ax.set_xticks([])
ax.set_title(f"repeat infection ({B.REPEAT_OBS}/{B.REPEAT_N})", fontsize=8.5, color=INK, loc="left")

ax = axes[2]
ax.hist(pp["ve"], bins=30, color=BLUE, alpha=0.75, orientation="horizontal")
ax.axhline(B.VE_TARGET_TN, color=ORANGE, lw=1.6)
ax.axhspan(B.VE_TARGET_TN - 1.96 * B.VE_SIGMA_TN, B.VE_TARGET_TN + 1.96 * B.VE_SIGMA_TN, color=ORANGE, alpha=0.15, lw=0)
ax.set_ylabel("VE against RVGE, 6-24 months")
ax.set_xticks([])
ax.set_title("Tamil Nadu VE anchor", fontsize=8.5, color=INK, loc="left")

ax = axes[3]
# Observed side shown only at a few ages (Kaplan-Meier with a Greenwood 95% interval), not as a per-event step curve:
# participant-level MAL-ED data stay out of the figure until their publication status is agreed with Alicia.
CUTS = (6, 12, 18, 24)
fi = np.asarray(B.FIRSTINF, float)
t_all, e_all = fi[:, 0], fi[:, 1]


def km_at(a):
    s, gw = 1.0, 0.0
    for tt in np.unique(t_all[(e_all == 1) & (t_all <= a)]):
        n = np.sum(t_all >= tt)
        d = np.sum((t_all == tt) & (e_all == 1))
        s *= 1 - d / n
        gw += d / (n * (n - d))
    return 1 - s, s * np.sqrt(gw)


for k, a in enumerate(CUTS):
    m = np.quantile(pp["cum_first"][:, np.searchsorted(pp["ages"], a)], [.05, .5, .95])
    ax.plot([k - 0.09, k - 0.09], m[[0, 2]], color=BLUE, lw=5, alpha=0.5, solid_capstyle="butt",
            label="model, median and 90%" if k == 0 else None)
    ax.plot(k - 0.09, m[1], "o", color=BLUE, ms=4)
    c, se = km_at(a)
    ax.errorbar(k + 0.09, c, yerr=1.96 * se, fmt="s", color=ORANGE, ms=4, lw=1.2,
                label="observed (Kaplan-Meier, 95%)" if k == 0 else None)
ax.set_xticks(range(len(CUTS)))
ax.set_xticklabels([f"by {a} m" for a in CUTS])
ax.set_xlim(-0.5, len(CUTS) - 0.5)
ax.set_ylim(0, None)
ax.set_ylabel("share with a first infection")
ax.set_title("age at first infection", fontsize=8.5, color=INK, loc="left")
ax.legend(loc="upper left", fontsize=7.5)
fig.tight_layout()
fig.savefig(FIG / "ppc.png")
plt.close(fig)

# ---- 5. tempering --------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.1))
for r, u in zip(res, units):
    st = r["stages"]
    axes[0].plot(range(1, len(st) + 1), [s["phi"] for s in st], color=BLUE, lw=1.2, marker="o", ms=3, alpha=0.7)
    axes[1].plot(range(1, len(st) + 1), [s["evals"] / 1e6 for s in st], color=BLUE, lw=1.2, marker="o", ms=3, alpha=0.7)
axes[0].set_yscale("log")
axes[0].set_ylabel("tempering exponent phi")
axes[1].set_ylabel("model runs in the stage (millions)")
for ax in axes:
    ax.set_xlabel("stage")
axes[0].set_title("four replicates (lines overlap)", fontsize=8.5, color=INK, loc="left")
fig.tight_layout()
fig.savefig(FIG / "tempering.png")
plt.close(fig)
print("wrote", *sorted(p.name for p in FIG.glob("*.png")))
