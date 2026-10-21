"""Exp 97 figure: (A) achieved VE per seed vs. Madhi target, both models;
(B/C) sus_r2 vs sus_r3 per seed, exp96 unconstrained vs exp97 VE-constrained,
one panel per model. Reads committed seed_runs jsonl only, no re-simulation.
"""
import json, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
EXP96 = HERE.parent / '96_malawi_surveillance_anchor' / 'outputs'
EXP97 = HERE / 'outputs'
FIG_DIR = HERE / 'figures'
FIG_DIR.mkdir(exist_ok=True)

VE_TARGET, VE_LO, VE_HI = 0.494, 0.192, 0.683
MODELS = ['age_binned', 'infnum']
COLORS = {'age_binned': 'tab:blue', 'infnum': 'tab:orange'}


def load(path):
    return [json.loads(l) for l in open(path)]


fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

ax = axes[0]
for i, m in enumerate(MODELS):
    rows = load(EXP97 / f'seed_runs_{m}.jsonl')
    ves = [r['ve'] * 100 for r in rows]
    ax.scatter([i] * len(ves), ves, color=COLORS[m], s=50, zorder=3, label=m)
ax.axhline(VE_TARGET * 100, color='black', ls='--', label='Madhi et al. Malawi VE (49.4%)')
ax.axhspan(VE_LO * 100, VE_HI * 100, color='gray', alpha=0.15, label='95% CI')
ax.set_xticks([0, 1]); ax.set_xticklabels(MODELS)
ax.set_xlim(-0.5, 1.5)
ax.set_ylabel('Achieved direct VE, 10wk-12mo (%)')
ax.set_title('A. VE achieved by joint refit (6 seeds each)')
ax.legend(fontsize=8, loc='upper left')

for ax, m in zip(axes[1:], MODELS):
    r96 = load(EXP96 / f'seed_runs_{m}.jsonl')
    r97 = load(EXP97 / f'seed_runs_{m}.jsonl')
    ax.scatter([r['best_params']['sus_r2'] for r in r96], [r['best_params']['sus_r3'] for r in r96],
               facecolors='none', edgecolors='gray', s=70, label='exp96 unconstrained')
    ax.scatter([r['best_params']['sus_r2'] for r in r97], [r['best_params']['sus_r3'] for r in r97],
               color=COLORS[m], s=50, label='exp97 VE-constrained')
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('sus_r2'); ax.set_ylabel('sus_r3')
    ax.set_title(f'{"B" if m == "age_binned" else "C"}. {m}: ridge, unconstrained vs VE-constrained')
    ax.legend(fontsize=8)

plt.suptitle('Exp 97 — Malawi VE-constrained refit (take=0.6 fixed): '
             'age_binned cannot reach the VE target; infnum reaches it and narrows sus_r2/sus_r3', y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / 've_and_ridge_narrowing.png', dpi=150, bbox_inches='tight')
print(f"Saved {FIG_DIR / 've_and_ridge_narrowing.png'}")
