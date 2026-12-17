"""Track-level comparison of dk04-dk07 (same data, prior family and sampler), from each experiment's committed outputs.

    uv run --project dk04_india_cohort_corrected_targets python compare_models.py

figures/model_structures.png   what each model says about P(symptomatic | infection) by age and infection order
                               (posterior median and 90% interval, from each experiment's outputs/posterior_thinned.npz)
figures/model_comparison.png   log evidence relative to dk04, and posterior predictive incidence by age against the data
outputs/model_comparison.json  the numbers behind both
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
EXPS = [("dk04", "dk04_india_cohort_corrected_targets", "infection order only"),
        ("dk05", "dk05_maternal_attenuates_symptoms", "+ maternal antibody softens disease"),
        ("dk06", "dk06_age_multiplier_lt6", "+ symptom multiplier under 6 m"),
        ("dk07", "dk07_age_binned_symptoms", "symptoms by age band (Alicia's)")]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # default palette slots 1-3, light (validated)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
(HERE / "figures").mkdir(exist_ok=True); (HERE / "outputs").mkdir(exist_ok=True)


def post(folder):
    z = np.load(HERE / folder / "outputs" / "posterior_thinned.npz")
    names = [str(s) for s in z["names"]]
    x = z["x"].reshape(-1, len(names))
    return {n: x[:, i] for i, n in enumerate(names)}


q = lambda v: np.quantile(v, [.05, .5, .95])

# ---- 1. model structures ------------------------------------------------------------------------------------------
P = {tag: post(folder) for tag, folder, _ in EXPS}
ORDER_COLS = [(BLUE, "1st infection"), (ORANGE, "2nd"), (AQUA, "3rd and later")]
ORDER_KEYS = ["p_symp_order1", "p_symp_order2", "p_symp_order3plus"]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)


def band(ax, x0, x1, vals, col, label=None, ls="-", slot=None, fill=False):
    """Median as a line over [x0, x1]; the 90% interval as a thin bar inside the segment (offset by slot so that
    several orders stay legible), or as a filled band for a single series (fill=True)."""
    lo, md, hi = q(vals)
    if fill:
        ax.fill_between([x0, x1], lo, hi, color=col, alpha=0.15, lw=0)
    else:
        xb = x0 + (x1 - x0) * (0.3 + 0.2 * (slot or 0))
        ax.plot([xb, xb], [lo, hi], color=col, lw=1.6, alpha=0.8, solid_capstyle="butt")
    ax.plot([x0, x1], [md, md], color=col, lw=2, ls=ls, label=label)


# dk04: by order, flat in age
ax = axes[0]
for i, ((col, lab), k) in enumerate(zip(ORDER_COLS, ORDER_KEYS)):
    band(ax, 0, 24, P["dk04"][k], col, lab, slot=i)
ax.set_title("dk04: by infection order only", fontsize=9, color=INK, loc="left")
ax.legend(loc="upper right", fontsize=7, frameon=False)
# dk05: by order, plus reduced symptoms for infections during maternal protection
ax = axes[1]
md_days = np.exp(P["dk05"]["log_maternal_mean_days"]); mm = np.median(md_days) / 30.4375
for i, ((col, lab), k) in enumerate(zip(ORDER_COLS, ORDER_KEYS)):
    band(ax, mm, 24, P["dk05"][k], col, slot=i)
    if i:                                                  # 2nd and later orders: unchanged while maternal
        ax.plot([0, mm], [np.median(P["dk05"][k])] * 2, color=col, lw=2)
band(ax, 0, mm, P["dk05"]["p_symp_order1"] * (1 - P["dk05"]["mat_symp_reduce"]), BLUE, "1st, while maternally protected", ls="--", slot=0)
ax.axvline(mm, color=INK2, lw=0.8, ls=":")
ax.text(mm + 0.3, 0.93, f"median maternal\nprotection {np.median(md_days):.0f} d", fontsize=7, color=INK2, va="top")
ax.set_title("dk05: + maternal antibody softens disease", fontsize=9, color=INK, loc="left")
ax.legend(loc="upper right", fontsize=7, frameon=False)
# dk06: by order, times a multiplier under 6 months
ax = axes[2]
for i, ((col, lab), k) in enumerate(zip(ORDER_COLS, ORDER_KEYS)):
    band(ax, 0, 6, np.minimum(1, P["dk06"][k] * P["dk06"]["symp_mult_lt6"]), col, slot=i)
    band(ax, 6, 24, P["dk06"][k], col, slot=i)
ax.axvline(6, color=INK2, lw=0.8, ls=":")
ax.text(0.3, 0.97, f"orders x {np.median(P['dk06']['symp_mult_lt6']):.2f}\nunder 6 m", fontsize=7, color=INK2, va="top")
ax.set_title("dk06: + symptom multiplier under 6 m", fontsize=9, color=INK, loc="left")
# dk07: by age band, the same for every order
ax = axes[3]
for (x0, x1, k) in ((0, 6, "p_symp_lt6"), (6, 12, "p_symp_6_11"), (12, 24, "p_symp_12plus")):
    band(ax, x0, x1, P["dk07"][k], INK, "every infection order" if k == "p_symp_lt6" else None, fill=True)
ax.set_title("dk07: by age band, any order (Alicia's)", fontsize=9, color=INK, loc="left")
ax.legend(loc="upper right", fontsize=7, frameon=False)
for ax in axes:
    ax.set_xlim(0, 24); ax.set_ylim(0, 1); ax.set_xticks([0, 6, 12, 18, 24]); ax.set_xlabel("age at infection (months)")
axes[0].set_ylabel("P(symptomatic | infection)\nmedian (line), 90% (bar or band)")
fig.tight_layout(); fig.savefig(HERE / "figures" / "model_structures.png"); plt.close(fig)

# ---- 2. evidence and predictive fit -------------------------------------------------------------------------------
rows = []
for tag, folder, label in EXPS:
    s = json.loads((HERE / folder / "outputs" / "ppc_summary.json").read_text())
    ir = np.load(HERE / folder / "outputs" / "ppc_draws.npz")["ir"]
    rows.append(dict(tag=tag, label=label, logz=s["log_evidence"], ir=ir, summ=s))
base = np.mean(rows[0]["logz"])
out = {r["tag"]: dict(label=r["label"], log_evidence_mean=float(np.mean(r["logz"])),
                      log_evidence_range=[float(min(r["logz"])), float(max(r["logz"]))],
                      delta_vs_dk04=float(np.mean(r["logz"]) - base), ppc_p_chisq_3bins=r["summ"]["ppc_p_chisq_3bins"],
                      ir_model_median=r["summ"]["ir_model_median"]) for r in rows}
out["ir_observed"] = rows[0]["summ"]["ir_observed"]
out["p_symp_by_model"] = {tag: {k: [float(v) for v in q(P[tag][k])] for k in P[tag] if k.startswith("p_symp") or k in ("symp_mult_lt6", "mat_symp_reduce", "mat_inf_protect")} for tag in P}
(HERE / "outputs" / "model_comparison.json").write_text(json.dumps(out, indent=1))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1, 1.5]))
ax = axes[0]
for i, r in enumerate(rows):
    d = np.array(r["logz"]) - base
    ax.plot(d, [i] * len(d), "o", color=BLUE, ms=5, alpha=0.8)
    ax.text(d.max() + 0.25, i, "0" if abs(d.mean()) < 0.05 else f"{d.mean():+.1f}", va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{r['tag']}  {r['label']}" for r in rows]); ax.invert_yaxis()
ax.set_xlabel("log evidence relative to dk04 (each dot a replicate)"); ax.set_xlim(-0.8, 9)
ax.axvline(0, color=INK2, lw=0.8); ax.grid(axis="y", visible=False)
ax.set_title("model evidence (higher is better)", fontsize=8.5, color=INK, loc="left")
ax = axes[1]
obs = np.array(out["ir_observed"]); xs = np.arange(3); w = 0.16
for i, r in enumerate(rows):
    qq = np.quantile(r["ir"], [.05, .5, .95], axis=0)
    xx = xs + (i - 1.5) * w
    ax.vlines(xx, qq[0], qq[2], color=BLUE, lw=1.4, alpha=0.35 + 0.65 * (i == 3))
    ax.plot(xx, qq[1], "o", color=BLUE, ms=4, alpha=0.35 + 0.65 * (i == 3))
    for x_, y_ in zip(xx, qq[2]):
        ax.text(x_, y_ + 0.04, r["tag"][2:], ha="center", fontsize=6.5, color=INK2)
pt = np.array([1264.0, 1348.0, 2629.0]); c = np.array([5, 23, 16])
ax.errorbar(xs + 0.45, obs, yerr=[np.minimum(1.96 * np.sqrt(c) / pt * 100, obs), 1.96 * np.sqrt(c) / pt * 100],
            fmt="s", color=ORANGE, ms=5, lw=1.3, label="data (5 / 23 / 16 cases), 95%")
ax.set_xticks(xs); ax.set_xticklabels(["<6 m", "6-11 m", "12-23 m"]); ax.set_ylabel("symptomatic incidence per 100 person-months")
ax.set_title("predictive incidence by age: dk04-07 left to right (dk07 solid)", fontsize=8.5, color=INK, loc="left")
ax.legend(loc="upper right", fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "figures" / "model_comparison.png"); plt.close(fig)
print(json.dumps({k: v for k, v in out.items() if k != "p_symp_by_model"}, indent=1))
