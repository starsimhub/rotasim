"""Exp 109: compare the exp101 fits at m = 0.43 (exp101 outputs) with refits at m = 0.70 (this folder)."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E101 = HERE.parent / '101_malawi_maternal_vaccine_interaction/outputs'
MODELS = ['infage', 'infnum', 'mono', 'agebinned']; LAB = dict(infage='infnum+age', infnum='infnum (unconstrained)', mono='monotone infnum', agebinned='age_binned')
def load(m, md, t): return sorted((json.loads(l) for l in open((HERE / 'outputs' if t == 'm070' else E101) / f'seed_runs_{m}_{md}_{t}.jsonl')), key=lambda r: r['seed'])
L = []; fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for i, m in enumerate(MODELS):
    for t, c, dx in (('m043', 'C7', -0.12), ('m070', 'C3', 0.12)):
        r = load(m, 've', t); x = np.full(len(r), i) + dx
        ax[0].scatter(x, [q['joint_logL'] for q in r], color=c, s=18, label=f'm = {int(t[1:]) / 100:.2f}' if i == 0 else None)
        ax[1].scatter(x, [q['ve'] for q in r], color=c, s=18)
        ax[2].scatter(x, [q['p_U'] for q in r], color=c, s=18)
        L.append(f'{LAB[m]:24s} {t}: joint {[round(q["joint_logL"], 1) for q in r]}  VE {[round(q["ve"], 2) for q in r]}  p_U {min(q["p_U"] for q in r):.2f}-{max(q["p_U"] for q in r):.2f}  '
                 f'mat {min(q["mat_mean_d"] for q in r):.0f}-{max(q["mat_mean_d"] for q in r):.0f} d  best joint {max(q["joint_logL"] for q in r):.1f}')
for a, yl in zip(ax, ('joint logL (VE-constrained)', 'cohort VE (anchor 0.494 +- 0.125)', 'per-dose take p_U')):
    a.set_xticks(range(4)); a.set_xticklabels([LAB[m] for m in MODELS], rotation=15, fontsize=8); a.set_ylabel(yl)
ax[1].axhspan(0.494 - 1.96 * 0.125, 0.494 + 1.96 * 0.125, color='C2', alpha=0.15); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(HERE / 'figures/refit_m070_vs_m043.png', dpi=130)
r = load('infage', 've', 'm070'); L.append('\ninfnum+age m=0.70 order multipliers (order2, order3+): ' + str([(q['seed'], [round(v, 2) for v in q['order_mult'][1:]], round(q['ve'], 2)) for q in r]))
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
