"""<2y (pop-weighted) version of exp91's booster_total_ve.png: ONLY
age_binned (adopted as Bangladesh's primary model, 2026-10-15) and ONLY
the <2y (pop-weighted) age aggregate (<6m+6-11m+12-23m, population-
weighted -- already computed by run_booster.py's ROLLUP_BINS, same
method as India's exp63 analyze_by_age.py). Grid: rows=booster timing
(6mo/9mo) x cols=coverage (0.40/0.664/0.85), matching India's exp87
run_booster.py convention. primary_take=0.6 fixed (the current
best-estimate Bangladesh take pin, exp94). Each panel shows the median
(solid line + points) and min/max range (shading) across the 6 ridge
seeds vs. booster take, plus the no-booster median as a dotted
reference line. No re-simulation -- reads exp91's already-committed
booster_results.csv/noboost_reference.csv.
"""
import pathlib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
FIG_DIR = HERE / 'figures'

BOOSTER_TIMINGS = ['6mo', '9mo']
COVERAGE_LEVELS = [0.40, 0.664, 0.85]
AGE_BIN = '<2y (pop-weighted)'
PTAKE_REF = 0.60   # current best-estimate take (exp94), was 0.50

df = pd.read_csv(HERE / 'outputs' / 'booster_results.csv')
df_nb = pd.read_csv(HERE / 'outputs' / 'noboost_reference.csv')
df = df[(df.model == 'age_binned') & (df.age_bin == AGE_BIN) & (df.primary_take == PTAKE_REF)]
df_nb = df_nb[(df_nb.model == 'age_binned') & (df_nb.age_bin == AGE_BIN) & (df_nb.primary_take == PTAKE_REF)]

fig, axes = plt.subplots(len(BOOSTER_TIMINGS), len(COVERAGE_LEVELS), figsize=(16, 9), sharex=True, sharey=True)
for i, timing in enumerate(BOOSTER_TIMINGS):
    for j, cov in enumerate(COVERAGE_LEVELS):
        ax = axes[i, j]
        sub = df[(df.timing == timing) & (df.coverage == cov)]
        agg = sub.groupby('booster_take')['pop_impact_ve'].agg(['median', 'min', 'max']).sort_index()
        nb_med = df_nb[df_nb.coverage == cov]['pop_impact_ve'].median() * 100
        ax.plot(agg.index, agg['median'] * 100, 'o-', color='tab:blue', label='median across 6 seeds (with booster)')
        ax.fill_between(agg.index, agg['min'] * 100, agg['max'] * 100, color='tab:blue', alpha=0.2,
                         label='range across 6 seeds')
        ax.axhline(nb_med, color='tab:blue', ls=':', lw=1.3, label='no-booster median')
        ax.axhline(75, color='black', ls='--', lw=1, alpha=0.6, label='75% target')
        if i == 0:
            ax.set_title(f'coverage={cov}')
        if j == 0:
            ax.set_ylabel(f'booster @ {timing}\n<2y (pop-weighted) VE (%)')
        if i == len(BOOSTER_TIMINGS) - 1:
            ax.set_xlabel('booster take')
axes[0, 0].legend(fontsize=7, loc='lower right')
plt.suptitle(f'Exp 91 (age_binned only): <2y population-weighted VE with booster vs. without, by coverage\n'
             f'primary take={PTAKE_REF} (current best estimate, exp94)', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / 'booster_lt2y_age_binned_by_coverage.png', dpi=150, bbox_inches='tight')
print(f"Saved {FIG_DIR / 'booster_lt2y_age_binned_by_coverage.png'}")
