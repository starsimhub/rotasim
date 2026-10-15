"""<2y (pop-weighted) version of exp90's ve_grid_coverage_foi.png: ONLY
FOI scale=1.0 and ONLY the age_binned model (adopted as Bangladesh's
primary model, 2026-10-15). Computes the <2y pop-weighted VE aggregate
(<6m + 6-11m + 12-23m, population-weighted, same method as India's
exp63 analyze_by_age.py) from the raw unvax/vax jsonl -- exp90's
original run_impact.py only saved per-age-bin + population-wide, not
this rollup. One panel PER COVERAGE LEVEL (3: 0.40/0.664/0.85), each
showing the median (solid line + points) and min/max range (shading)
across the 6 ridge seeds, vs take. Dashed vertical line at take=0.6,
the current best-estimate Bangladesh take pin (exp94). No re-simulation
-- reads exp90's already-committed raw jsonl.
"""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
FIG_DIR = HERE / 'figures'

TARGET_VE = 0.75
BEST_ESTIMATE_TAKE = 0.6
COVERAGE_LEVELS = [0.40, 0.664, 0.85]
FOI_REF = 1.0
TWO_Y_IDX = [0, 1, 2]   # <6m, 6-11m, 12-23m

unvax = {}
for line in open(HERE / 'outputs' / 'unvax_raw_age_binned.jsonl'):
    d = json.loads(line)
    unvax[(d['seed'], d['foi_scale'])] = (d['ir'], d['pct'])

rows = []
for line in open(HERE / 'outputs' / 'vax_raw_age_binned.jsonl'):
    d = json.loads(line)
    if d['foi_scale'] != FOI_REF:
        continue
    ir_unvax, pct_unvax = unvax[(d['seed'], d['foi_scale'])]
    ir_vax, pct_vax = d['ir'], d['pct']
    w = np.array([pct_vax[i] for i in TWO_Y_IDX]); w = w / w.sum()
    unvax_2y = float(np.dot(w, [ir_unvax[i] for i in TWO_Y_IDX]))
    vax_2y = float(np.dot(w, [ir_vax[i] for i in TWO_Y_IDX]))
    ve_2y = 1 - vax_2y / unvax_2y if unvax_2y > 0 else float('nan')
    rows.append(dict(seed=d['seed'], coverage=d['coverage'], take=d['take'], ve=ve_2y))

df = pd.DataFrame(rows)

fig, axes = plt.subplots(1, len(COVERAGE_LEVELS), figsize=(16, 5.5), sharey=True)
for ax, cov in zip(axes, COVERAGE_LEVELS):
    sub = df[df.coverage == cov]
    agg = sub.groupby('take')['ve'].agg(['median', 'min', 'max']).sort_index()
    ax.plot(agg.index, agg['median'] * 100, 'o-', color='tab:blue', label='median across 6 seeds')
    ax.fill_between(agg.index, agg['min'] * 100, agg['max'] * 100, color='tab:blue', alpha=0.2,
                     label='range across 6 seeds')
    ax.axhline(TARGET_VE * 100, color='black', ls=':', lw=1.2, label='75% target')
    ax.axvline(BEST_ESTIMATE_TAKE, color='gray', ls='--', lw=1.5, label=f'best-estimate take={BEST_ESTIMATE_TAKE}')
    ax.set_title(f'coverage={cov}')
    ax.set_xlabel('take')
axes[0].set_ylabel('<2y (pop-weighted) VE (%)')
axes[0].legend(fontsize=8, loc='lower right')
plt.suptitle('Exp 90 (age_binned only, FOI x1.0): <2y population-weighted VE vs take, by coverage\n'
             '(solid = median across 6 ridge draws; shading = min/max; dashed gray = best-estimate take)', y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / 've_age_binned_foi1_lt2y.png', dpi=150, bbox_inches='tight')
print(f"Saved {FIG_DIR / 've_age_binned_foi1_lt2y.png'}")
