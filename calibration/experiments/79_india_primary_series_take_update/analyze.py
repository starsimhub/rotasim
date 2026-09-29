"""Post-hoc analysis of exp78's already-completed raw results (corrected
ridge): population-impact VE by individual age bin + population-weighted
'<2y' aggregate, focused on the primary-series take=0.5-0.90 range AK
asked about. No new simulations -- mirrors exp63's analyze_by_age.py.
"""
import pathlib, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
EXP78 = HERE.parents[0] / '78_india_population_impact_corrected'
EXP74 = HERE.parents[0] / '74_india_visit_binned_survival'
OUT_DIR = HERE / 'outputs'; FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

AGE_LABELS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']
TARGET_VE = 0.75
FOCUS_TAKES = [0.5, 0.6, 0.7, 0.74, 0.8, 0.85, 0.9]

unvax = {}
for line in open(EXP78 / 'outputs' / 'unvax_raw.jsonl'):
    d = json.loads(line)
    unvax[(d['seed'], d['foi_scale'])] = (d['ir'], d['pct'])

vax = [json.loads(l) for l in open(EXP78 / 'outputs' / 'vax_raw.jsonl')]

SEED_SUS = {}
for line in open(EXP74 / 'outputs' / 'seed_runs.jsonl'):
    d = json.loads(line)
    SEED_SUS[d['seed']] = dict(sus_r2=d['best_params']['sus_r2'], sus_r3=d['best_params']['sus_r3'])

rows = []
for d in vax:
    seed, foi, cov, take = d['seed'], d['foi_scale'], d['coverage'], d['take']
    ir_unvax, pct_unvax = unvax[(seed, foi)]
    ir_vax, pct_vax = d['ir'], d['pct']
    for i, label in enumerate(AGE_LABELS):
        ve = 1 - ir_vax[i] / ir_unvax[i] if ir_unvax[i] > 0 else float('nan')
        rows.append(dict(seed=seed, foi_scale=foi, coverage=cov, take=take, age_bin=label, ve=ve))
    w = np.array(pct_vax[:3]) / sum(pct_vax[:3])
    ve_2y = 1 - float(np.dot(w, ir_vax[:3])) / float(np.dot(w, ir_unvax[:3]))
    rows.append(dict(seed=seed, foi_scale=foi, coverage=cov, take=take, age_bin='<2y (pop-weighted)', ve=ve_2y))
    w_all = np.array(pct_vax) / sum(pct_vax)
    ve_all = 1 - float(np.dot(w_all, ir_vax)) / float(np.dot(w_all, ir_unvax))
    rows.append(dict(seed=seed, foi_scale=foi, coverage=cov, take=take, age_bin='ALL (population-wide)', ve=ve_all))

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / 'by_age_bin_results.csv', index=False)
print(f"Saved outputs/by_age_bin_results.csv ({len(df)} rows)")

FOCUS_BINS = ['6-11m', '<2y (pop-weighted)', 'ALL (population-wide)']
COV = 0.664   # realistic coverage (NFHS-5), FOI x1.0 -- the reference scenario throughout this arc

print(f"\n=== Primary-series-only impact vs take (coverage={COV}, FOI x1.0), current fitted ridge ===")
for age_bin in FOCUS_BINS:
    print(f"\n{age_bin}:")
    for take in FOCUS_TAKES:
        sub = df[(df.age_bin == age_bin) & (df.coverage == COV) & (df.foi_scale == 1.0)
                 & (abs(df['take'] - take) < 0.02)]
        if len(sub) == 0:
            continue
        print(f"  take={take:.2f}: median={sub.ve.median()*100:5.1f}%  "
              f"[{sub.ve.min()*100:5.1f}, {sub.ve.max()*100:5.1f}]")

# ---- Figure: impact vs take for the 3 focus bins, at realistic coverage, shaded ridge range ----
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
for ax, age_bin in zip(axes, FOCUS_BINS):
    sub_all = df[(df.age_bin == age_bin) & (df.coverage == COV) & (df.foi_scale == 1.0) & (df['take'] <= 0.9)]
    agg = sub_all.groupby('take')['ve'].agg(['median', 'min', 'max']).sort_index()
    ax.plot(agg.index, agg['median'] * 100, 'o-', color='tab:blue')
    ax.fill_between(agg.index, agg['min'] * 100, agg['max'] * 100, color='tab:blue', alpha=0.15)
    ax.axhline(75, color='gray', ls='--', lw=1, alpha=0.6)
    ax.set_title(age_bin)
    ax.set_xlabel('primary-series take')
axes[0].set_ylabel('Population-impact VE (%)\n(no booster, coverage=66.4%, current fitted ridge)')
plt.suptitle('Exp 79: primary-series-only impact vs take, up to 90%\n(shading = min/max across 6 ridge draws)', y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / 'primary_series_take_update.png', dpi=140, bbox_inches='tight')
print("\nSaved figures/primary_series_take_update.png")
