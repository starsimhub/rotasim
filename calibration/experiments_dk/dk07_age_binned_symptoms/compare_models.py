"""Compare dk04-dk07 (same data, prior family and sampler): log evidence and the incidence-by-age posterior
predictive check, from each experiment's committed outputs.

    uv run python compare_models.py        -> figures/model_comparison.png, outputs/model_comparison.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TRACK = HERE.parent
EXPS = [("dk04", "dk04_india_cohort_corrected_targets", "infection order only"),
        ("dk05", "dk05_maternal_attenuates_symptoms", "+ maternal antibody softens disease"),
        ("dk06", "dk06_age_multiplier_lt6", "+ symptom multiplier under 6 m"),
        ("dk07", "dk07_age_binned_symptoms", "symptoms by age band (Alicia's)")]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})

rows = []
for tag, folder, label in EXPS:
    s = json.loads((TRACK / folder / "outputs" / "ppc_summary.json").read_text())
    ir = np.load(TRACK / folder / "outputs" / "ppc_draws.npz")["ir"]
    rows.append(dict(tag=tag, label=label, logz=s["log_evidence"], ir=ir, summ=s))
base = np.mean(rows[0]["logz"])
out = {r["tag"]: dict(label=r["label"], log_evidence_mean=float(np.mean(r["logz"])),
                      log_evidence_range=[float(min(r["logz"])), float(max(r["logz"]))],
                      delta_vs_dk04=float(np.mean(r["logz"]) - base), ppc_p_chisq_3bins=r["summ"]["ppc_p_chisq_3bins"],
                      ir_model_median=r["summ"]["ir_model_median"]) for r in rows}
out["ir_observed"] = rows[0]["summ"]["ir_observed"]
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
    q = np.quantile(r["ir"], [.05, .5, .95], axis=0)
    xx = xs + (i - 1.5) * w
    ax.vlines(xx, q[0], q[2], color=BLUE, lw=1.4, alpha=0.35 + 0.65 * (i == 3))
    ax.plot(xx, q[1], "o", color=BLUE, ms=4, alpha=0.35 + 0.65 * (i == 3))
    for x_, y_ in zip(xx, q[2]):
        ax.text(x_, y_ + 0.04, r["tag"][2:], ha="center", fontsize=6.5, color=INK2)
pt = np.array([1264.0, 1348.0, 2629.0]); c = np.array([5, 23, 16])
ax.errorbar(xs + 0.45, obs, yerr=[np.minimum(1.96 * np.sqrt(c) / pt * 100, obs), 1.96 * np.sqrt(c) / pt * 100],
            fmt="s", color=ORANGE, ms=5, lw=1.3, label="data (5 / 23 / 16 cases), 95%")
ax.set_xticks(xs); ax.set_xticklabels(["<6 m", "6-11 m", "12-23 m"]); ax.set_ylabel("symptomatic incidence per 100 person-months")
ax.set_title("predictive incidence by age: dk04-07 left to right (dk07 solid)", fontsize=8.5, color=INK, loc="left")
ax.legend(loc="upper right", fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "figures" / "model_comparison.png"); plt.close(fig)
print(json.dumps(out, indent=1))
