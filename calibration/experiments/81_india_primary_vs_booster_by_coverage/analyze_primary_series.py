"""Exp 81b -- India: primary-series-only impact vs. take (0.6-0.95), by age
bin AND coverage. Pure post-processing of exp78's already-completed
corrected-ridge sweep -- no new simulations. Extends exp79's analysis
(which only showed coverage=0.664) to all 3 coverage levels, so AK can
see how the primary-series-take lever interacts with coverage.
"""
import pathlib, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
EXP78 = HERE.parents[0] / '78_india_population_impact_corrected'
OUT_DIR = HERE / 'outputs'; FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

AGE_LABELS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']
COVERAGE_LEVELS = [0.40, 0.664, 0.85]
TAKE_RANGE = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
BASELINE_TAKES = [0.5, 0.6]  # AK's revised realistic-range pins (Patel/TN evidence), vs exp61's old 0.74
FOCUS_BINS = ['6-11m', '<2y (pop-weighted)', 'ALL (population-wide)']

unvax = {}
for line in open(EXP78 / 'outputs' / 'unvax_raw.jsonl'):
    d = json.loads(line)
    unvax[(d['seed'], d['foi_scale'])] = (d['ir'], d['pct'])

vax = [json.loads(l) for l in open(EXP78 / 'outputs' / 'vax_raw.jsonl')]

rows = []
for d in vax:
    seed, foi, cov, take = d['seed'], d['foi_scale'], d['coverage'], d['take']
    if foi != 1.0 or round(take, 2) not in TAKE_RANGE:
        continue
    ir_unvax, pct_unvax = unvax[(seed, foi)]
    ir_vax, pct_vax = d['ir'], d['pct']
    for i, label in enumerate(AGE_LABELS):
        ve = 1 - ir_vax[i] / ir_unvax[i] if ir_unvax[i] > 0 else float('nan')
        rows.append(dict(seed=seed, coverage=cov, take=round(take, 2), age_bin=label, ve=ve))
    w = np.array(pct_vax[:3]) / sum(pct_vax[:3])
    ve_2y = 1 - float(np.dot(w, ir_vax[:3])) / float(np.dot(w, ir_unvax[:3]))
    rows.append(dict(seed=seed, coverage=cov, take=round(take, 2), age_bin='<2y (pop-weighted)', ve=ve_2y))
    w_all = np.array(pct_vax) / sum(pct_vax)
    ve_all = 1 - float(np.dot(w_all, ir_vax)) / float(np.dot(w_all, ir_unvax))
    rows.append(dict(seed=seed, coverage=cov, take=round(take, 2), age_bin='ALL (population-wide)', ve=ve_all))

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / 'primary_series_by_coverage.csv', index=False)
print(f"Saved outputs/primary_series_by_coverage.csv ({len(df)} rows)")

print("\n=== Primary-series-only impact vs take, by coverage (FOI x1.0, corrected ridge) ===")
for cov in COVERAGE_LEVELS:
    print(f"\n-- coverage={cov} --")
    for age_bin in FOCUS_BINS:
        line = f"  {age_bin:28s}"
        for take in TAKE_RANGE:
            sub = df[(df.age_bin == age_bin) & (df.coverage == cov) & (df['take'] == take)]
            line += f" {take:.2f}:{sub.ve.median()*100:5.1f}% "
        print(line)

# ---- Figure: rows = age bin, cols = coverage, impact vs take ----
fig, axes = plt.subplots(len(FOCUS_BINS), len(COVERAGE_LEVELS), figsize=(14, 10), sharex=True, sharey='row')
for i, age_bin in enumerate(FOCUS_BINS):
    for j, cov in enumerate(COVERAGE_LEVELS):
        ax = axes[i, j]
        sub = df[(df.age_bin == age_bin) & (df.coverage == cov)]
        agg = sub.groupby('take')['ve'].agg(['median', 'min', 'max']).sort_index()
        ax.plot(agg.index, agg['median'] * 100, 'o-', color='tab:blue')
        ax.fill_between(agg.index, agg['min'] * 100, agg['max'] * 100, color='tab:blue', alpha=0.15)
        ax.axhline(75, color='gray', ls='--', lw=1, alpha=0.6)
        for bt in BASELINE_TAKES:
            ax.axvline(bt, color='firebrick', ls=':', lw=1, alpha=0.7)
        if i == 0:
            ax.set_title(f'coverage={cov}')
        if j == 0:
            ax.set_ylabel(f'{age_bin}\nPop.-impact VE (%)')
        if i == len(FOCUS_BINS) - 1:
            ax.set_xlabel('primary-series take')
plt.suptitle('Exp 81b: primary-series-only impact vs. take (0.5-0.95), by age bin x coverage\n'
             '(no booster; shading = min/max across 6 ridge draws; gray dashed = 75% impact threshold;\n'
             'red dotted = baseline take pins 0.5/0.6)', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / 'primary_series_take_by_coverage.png', dpi=140, bbox_inches='tight')
print("\nSaved figures/primary_series_take_by_coverage.png")
