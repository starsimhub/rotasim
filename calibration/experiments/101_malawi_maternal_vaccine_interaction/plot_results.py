"""Exp 101 figure: refit results under the maternal-track vaccine mechanism (m = 0.43, course take 0.6)."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXP = HERE.parent
L = lambda p: [json.loads(l) for l in open(p)]
R = lambda model, mode: L(HERE / f'outputs/seed_runs_{model}_{mode}_m043.jsonl')
models = [('infage', 'infnum+age\n(monotone)', 'C1'), ('mono', 'infnum\nmonotone', 'C3'), ('agebinned', 'age_binned', 'C2')]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for i, (k, lab, c) in enumerate(models):
    ax[0].scatter([i] * 6, [r['joint_logL'] for r in R(k, 've')], color=c, alpha=.7)
ax[0].axhline(-4131.74, color='C0', ls='--', lw=1); ax[0].text(2.45, -4131.74, 'exp96 unconstrained\ninfnum (shape only)', fontsize=7, va='bottom', ha='right', color='C0')
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([m[1] for m in models]); ax[0].set_ylabel('joint logL (shape + VE), higher = better')
ax[0].set_title('Joint fit, 6 seeds each'); ax[0].set_xlim(-.5, 2.5)
old = {'infage': L(EXP / '100_malawi_infnum_age_symptom/outputs/seed_runs_ve.jsonl'),
       'mono': L(EXP / '99_malawi_infnum_monotone_symp/outputs/seed_runs_ve.jsonl'),
       'agebinned': L(EXP / '97_malawi_ve_constrained/outputs/seed_runs_age_binned.jsonl')}
for i, (k, lab, c) in enumerate(models):
    ax[1].scatter([i - .15] * 6, [r['ve'] for r in old[k]], color='gray', alpha=.5, label='old mechanism (exp97/99/100)' if i == 0 else None)
    ax[1].scatter([i + .15] * 6, [r['ve'] for r in R(k, 've')], color=c, alpha=.8, label='maternal tracks, m=0.43 (exp101)' if i == 0 else None)
ax[1].axhspan(.494 - .125, .494 + .125, color='gray', alpha=.2); ax[1].axhline(.494, color='gray')
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([m[1] for m in models]); ax[1].set_ylabel('VE achieved')
ax[1].set_title('VE vs Madhi 49.4% ± 12.5%'); ax[1].legend(fontsize=7, loc='center left')
diag = [r for r in L(HERE / 'outputs/interaction_diagnostic.jsonl') if r['set'].startswith('exp100')]
for r in diag:
    ms = [(float(m), v['ve']) for m, v in r['by_m'].items() if v['feasible']]
    ax[2].plot(*zip(*ms), 'o-', alpha=.7, ms=3)
ax[2].axhspan(.494 - .125, .494 + .125, color='gray', alpha=.2)
ax[2].set_xlabel('m (take in maternally-immune / take in unprotected)'); ax[2].set_ylabel('VE achieved')
ax[2].set_title('VE barely depends on m (no-refit diagnostic,\nexp100 fits; course take pinned at 0.6)', fontsize=10)
plt.tight_layout(); plt.savefig(HERE / 'figures/refit_vs_old_mechanism.png', dpi=130)
