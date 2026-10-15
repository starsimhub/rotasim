"""Single-panel version of exp90's ve_grid_coverage_foi.png: ONLY FOI
scale=1.0 (no FOI-reduction scenarios) and ONLY the age_binned model
(adopted as Bangladesh's primary model, 2026-10-15 -- see
CROSS_SETTING_MODEL_SELECTION_STATUS_2026_08_18.md). Adds a dashed
vertical line at take=0.6, the current best-estimate Bangladesh take
pin (exp94, Bangladesh-specific seroconversion evidence). Reads exp90's
already-committed sweep_results.csv, no re-simulation.
"""
import pathlib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
FIG_DIR = HERE / 'figures'

TARGET_VE = 0.75
BEST_ESTIMATE_TAKE = 0.6
COVERAGE_LEVELS = [0.40, 0.664, 0.85]
coverage_colors = {0.40: 'tab:red', 0.664: 'tab:green', 0.85: 'tab:blue'}

df = pd.read_csv(HERE / 'outputs' / 'sweep_results.csv')
sub = df[(df.model == 'age_binned') & (df.foi_scale == 1.0) & (df.age_bin == 'ALL (population-wide)')]

fig, ax = plt.subplots(figsize=(8, 6))
for cov in COVERAGE_LEVELS:
    s = sub[sub.coverage == cov]
    for i, seed in enumerate(s.seed.unique()):
        s2 = s[s.seed == seed].sort_values('take')
        ax.plot(s2['take'], s2['pop_impact_ve'] * 100, '-', color=coverage_colors[cov], alpha=0.6, linewidth=1.3,
                label=f'coverage={cov}' if i == 0 else None)

ax.axhline(TARGET_VE * 100, color='black', ls=':', lw=1.2, label='75% target')
ax.axvline(BEST_ESTIMATE_TAKE, color='gray', ls='--', lw=1.5, label=f'best-estimate take={BEST_ESTIMATE_TAKE}')
ax.set_xlabel('take')
ax.set_ylabel('Population-wide VE (%)')
ax.set_title('Exp 90 (age_binned only, FOI x1.0): population-wide VE vs take\n'
             '(lines = 6 ridge draws per coverage level; dashed gray = best-estimate take)')
ax.legend(fontsize=9, loc='lower right')
plt.tight_layout()
plt.savefig(FIG_DIR / 've_age_binned_foi1_only.png', dpi=150, bbox_inches='tight')
print(f"Saved {FIG_DIR / 've_age_binned_foi1_only.png'}")
