"""Regenerates exp61's ve_constrained_ridge.png (left: direct VE per seed vs.
Nair target band; right: sus_r2 vs sus_r3 scatter, unconstrained vs.
VE-constrained) on the CORRECTED natural-history ridge -- exp74 (unconstrained)
vs. exp77 (VE-constrained, same take=0.74/VE_TARGET=0.59/VE_SIGMA=0.054 as
exp61, just re-fit against exp74's corrected visit-binned survival
likelihood). exp61's own figure-generation script wasn't saved to the repo
(only referenced in its SUMMARY.md); this reproduces it from exp74/77's
already-computed seed_runs.jsonl, no new fitting.
"""
import pathlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[1]
EXP74 = CALIB / 'experiments/74_india_visit_binned_survival'
EXP77 = CALIB / 'experiments/77_india_ve_constrained_binned'
FIG_DIR = HERE / 'figures'; FIG_DIR.mkdir(exist_ok=True)

VE_TARGET, VE_SIGMA = 0.59, 0.054
# Nair et al. 95% CI (47-68%), same band convention as exp61's original figure
CI_LO, CI_HI = 0.47, 0.68

unconstrained = [json.loads(l) for l in open(EXP74 / 'outputs' / 'seed_runs.jsonl')]
constrained = [json.loads(l) for l in open(EXP77 / 'outputs' / 'seed_runs.jsonl')]

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# ---- left: direct VE per seed under the joint (VE-constrained) fit ----
ax = axes[0]
seeds = list(range(1, len(constrained) + 1))
ve_vals = [r['ve_model'] * 100 for r in constrained]
ax.axhspan(CI_LO * 100, CI_HI * 100, color='lightgray', alpha=0.6,
           label=f'Nair et al. target ({CI_LO*100:.0f}-{CI_HI*100:.0f}%)')
ax.plot(seeds, ve_vals, 'o-', color='tab:blue', label='exp77 joint-fit (6 seeds)')
ax.set_xlabel('seed'); ax.set_ylabel('Direct VE, 6-11m (%)')
ax.set_title('VE lands on target under the joint fit\n(corrected ridge)')
ax.legend(loc='best', fontsize=9)

# ---- right: sus_r2 vs sus_r3 scatter, unconstrained vs VE-constrained ----
ax = axes[1]
r2_u = [r['best_params']['sus_r2'] for r in unconstrained]
r3_u = [r['best_params']['sus_r3'] for r in unconstrained]
r2_c = [r['best_params']['sus_r2'] for r in constrained]
r3_c = [r['best_params']['sus_r3'] for r in constrained]
ax.scatter(r2_u, r3_u, color='gray', s=80, label='exp74 unconstrained', zorder=2)
ax.scatter(r2_c, r3_c, color='firebrick', marker='s', s=80, label='exp77 VE-constrained', zorder=3)
ax.set_xlabel('sus_r2'); ax.set_ylabel('sus_r3')
ax.set_title(f'sus_r2 narrows under VE constraint (span {max(r2_u)-min(r2_u):.3f}->{max(r2_c)-min(r2_c):.3f});\n'
             f'sus_r3 does not (span {max(r3_u)-min(r3_u):.3f} vs {max(r3_c)-min(r3_c):.3f})')
ax.legend(loc='best', fontsize=9)

plt.suptitle('Corrected-ridge update of exp61\'s Figure (exp74 unconstrained + exp77 VE-constrained)', y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / 've_constrained_ridge_corrected.png', dpi=140, bbox_inches='tight')
print("Saved figures/ve_constrained_ridge_corrected.png")
print(f"sus_r2: unconstrained [{min(r2_u):.3f}, {max(r2_u):.3f}] span={max(r2_u)-min(r2_u):.3f}  "
      f"vs constrained [{min(r2_c):.3f}, {max(r2_c):.3f}] span={max(r2_c)-min(r2_c):.3f}")
print(f"sus_r3: unconstrained [{min(r3_u):.3f}, {max(r3_u):.3f}] span={max(r3_u)-min(r3_u):.3f}  "
      f"vs constrained [{min(r3_c):.3f}, {max(r3_c):.3f}] span={max(r3_c)-min(r3_c):.3f}")
