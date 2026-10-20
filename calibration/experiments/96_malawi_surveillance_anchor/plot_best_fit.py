"""Fit-quality figure for exp96: best seed per model (age_binned, infnum)
vs. the real Malawi pre-vaccine positive-case age-distribution (shape
only -- the target this experiment actually fits). No repeat_frac/
survival-curve panels (no birth-cohort data exists for Malawi).
"""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[1]
FIG_DIR = HERE / 'figures'
FIG_DIR.mkdir(exist_ok=True)

tgt = pd.read_csv(CALIB / 'maled_data' / 'malawi_prevax_case_age_dist.csv')
real_prop = tgt['positives'].values / tgt['positives'].values.sum()
bin_mid = (tgt['age_lo_m'] + tgt['age_hi_m']) / 2
bin_width = tgt['age_hi_m'] - tgt['age_lo_m']
# normalize to a density (proportion per month) so wide bins (24-36, 36-60) are comparable to monthly ones
real_density = real_prop / bin_width

colors = {'age_binned': 'tab:blue', 'infnum': 'tab:orange'}
fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(bin_mid, real_density, 'ks-', label='Malawi real data (pre-vaccine)', markersize=5, zorder=5)

for model, c in colors.items():
    rows = [json.loads(l) for l in open(HERE / 'outputs' / f'seed_runs_{model}.jsonl')]
    best = max(rows, key=lambda r: r['best_logL'])
    p_model = np.array(best['p_model'])
    model_density = p_model / bin_width
    ax.plot(bin_mid, model_density, '--', color=c, marker='o', markersize=3,
             label=f'{model} (seed {best["seed"]}, logL={best["best_logL"]:.1f})')

ax.set_xlabel('Age (months)')
ax.set_ylabel('Proportion of positive cases per month of age (density)')
ax.set_title('Exp 96 — Malawi pre-vaccine case-age shape: model vs. real data\n'
             '(shape-only multinomial fit, both models shown, best seed each)')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fit_vs_data_both_models.png', dpi=150, bbox_inches='tight')
print(f"Saved {FIG_DIR / 'fit_vs_data_both_models.png'}")
