"""Single-model version of exp91's booster_total_ve.png: ONLY age_binned
(adopted as Bangladesh's primary model, 2026-10-15), and using
primary_take=0.6 (the current best-estimate Bangladesh take pin, exp94)
as the reference scenario instead of the original 0.50 -- this also
raises the y-axis floor somewhat (0.6 produces higher VE at every age
bin than 0.5 did). Reads exp91's already-committed booster_results.csv/
noboost_reference.csv, no re-simulation.
"""
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
FIG_DIR = HERE / 'figures'

BOOSTER_TIMINGS = ['6mo', '9mo']
AGE_LABELS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']
COV_REF, PTAKE_REF = 0.664, 0.60   # PTAKE_REF updated to the current best-estimate take (exp94), was 0.50

df = pd.read_csv(HERE / 'outputs' / 'booster_results.csv')
df_nb = pd.read_csv(HERE / 'outputs' / 'noboost_reference.csv')
df = df[df.model == 'age_binned']
df_nb = df_nb[df_nb.model == 'age_binned']

fig, axes = plt.subplots(1, len(BOOSTER_TIMINGS), figsize=(13, 6), sharey=True)
age_colors = plt.cm.tab10(np.linspace(0, 1, len(AGE_LABELS)))
for j, timing in enumerate(BOOSTER_TIMINGS):
    ax = axes[j]
    for label, c in zip(AGE_LABELS, age_colors):
        sub = df[(df.timing == timing) & (df.coverage == COV_REF) & (df.primary_take == PTAKE_REF) & (df.age_bin == label)]
        nb = df_nb[(df_nb.coverage == COV_REF) & (df_nb.primary_take == PTAKE_REF) & (df_nb.age_bin == label)]
        agg = sub.groupby('booster_take')['pop_impact_ve'].agg(['median', 'min', 'max']).sort_index()
        nb_med = nb['pop_impact_ve'].median() * 100
        ax.plot(agg.index, agg['median'] * 100, 'o-', color=c, label=label if j == 0 else None)
        ax.fill_between(agg.index, agg['min'] * 100, agg['max'] * 100, color=c, alpha=0.12)
        ax.axhline(nb_med, color=c, ls=':', lw=1.2)
    ax.axhline(75, color='black', ls='--', lw=1, alpha=0.6)
    ax.set_title(f'booster @ {timing}')
    ax.set_xlabel('booster take')
axes[0].set_ylabel('Pop.-impact VE (%)')
axes[0].legend(fontsize=8, loc='lower right')
plt.suptitle(f'Exp 91 (age_binned only): population-impact VE with booster (solid) vs. without (dotted)\n'
             f'primary take={PTAKE_REF} (current best estimate, exp94), coverage={COV_REF}\n'
             f'(black dashed = 75% threshold; shading = min/max across 6 ridge draws)', y=1.04)
plt.tight_layout()
plt.savefig(FIG_DIR / 'booster_total_ve_age_binned_only.png', dpi=150, bbox_inches='tight')
print(f"Saved {FIG_DIR / 'booster_total_ve_age_binned_only.png'}")
