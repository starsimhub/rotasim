"""Exp 119: converged refit of the exp102 Bangladesh fits vs exp102 (popsize 15, 60 generations)."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E102 = HERE.parent / '102_india_bangladesh_maternal_vaccine_interaction/outputs'
rd = lambda p: [json.loads(l) for l in open(p)]
CELLS = [(m, v) for m in ('age_binned', 'infnum') for v in ('pin', 'free')]
N = {c: rd(HERE / f'outputs/fits_{c[0]}_{c[1]}.jsonl') for c in CELLS}
O = {c: rd(E102 / (f'seed_runs_bd_{c[0]}_freetake.jsonl' if c[1] == 'free' else f'seed_runs_bd_{c[0]}_m043.jsonl')) for c in CELLS}
L = []; fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); xs = np.arange(4)
for i, (a, key, lab) in enumerate(zip(ax, ('joint_logL', 've_y1', 've_y2'), ('joint logL', 'Year-1 VE', 'Year-2 VE'))):
    for j, c in enumerate(CELLS):
        a.scatter([j - 0.12] * len(O[c]), [r[key] for r in O[c]], color='0.65', marker='x', s=22, label='exp102 (60 gen)' if j == 0 else None)
        a.scatter([j + 0.12] * len(N[c]), [r[key] for r in N[c]], color='C0', s=22, label='exp119 (150 gen)' if j == 0 else None)
    a.set_xticks(xs); a.set_xticklabels([f'{m}\n{v}' for m, v in CELLS], fontsize=8); a.set_ylabel(lab)
    if key == 've_y1': a.axhspan(0.507 - 1.96 * 0.0788, 0.507 + 1.96 * 0.0788, color='C2', alpha=0.15); a.axhline(0.507, color='C2')
    if key == 've_y2': a.axhspan(0.244 - 1.96 * 0.157, 0.244 + 1.96 * 0.157, color='C2', alpha=0.15); a.axhline(0.244, color='C2')
    a.legend(fontsize=7)
ax[0].set_title('joint logL (higher is better)'); ax[1].set_title('Year-1 VE (band: target 0.507 +/- 1.96 SE)'); ax[2].set_title('Year-2 VE (band: target 0.244 +/- 1.96 SE)')
for c in CELLS:
    n, o = N[c], O[c]; bn = max(n, key=lambda r: r['joint_logL']); bo = max(o, key=lambda r: r['joint_logL'])
    L.append(f"{c[0]:10s} {c[1]:4s}: exp119 per-seed joint {[round(r['joint_logL'], 2) for r in n]} (spread {max(r['joint_logL'] for r in n)-min(r['joint_logL'] for r in n):.2f}); exp102 best {bo['joint_logL']:.2f} (range {min(r['joint_logL'] for r in o):.1f} to {bo['joint_logL']:.1f}); gain {bn['joint_logL']-bo['joint_logL']:+.2f}")
    L.append(f"   best exp119: nh {bn['nh_logL']:.2f} VE y1 {bn['ve_y1']:.3f} y2 {bn['ve_y2']:.3f} take {bn['course_take']:.3f} nit {bn['nit']} wall {bn['wall_s']/60:.0f}min | exp102 best VE y1 {bo['ve_y1']:.3f} y2 {bo['ve_y2']:.3f} take {bo.get('course_take', 0.6):.3f}")
    L.append(f"   exp119 VE y1 per seed {[round(r['ve_y1'], 3) for r in n]}; take per seed {[round(r['course_take'], 3) for r in n]}")
L.append('--- parameter differences, best exp119 per cell ---')
for c in CELLS:
    bn = max(N[c], key=lambda r: r['joint_logL']); L.append(f"{c[0]} {c[1]}: " + ' '.join(f'{k}={v:.3g}' for k, v in bn['best_params'].items()))
L.append('--- age_binned minus infnum, best joint / nh ---')
for v in ('pin', 'free'):
    a = max(N[('age_binned', v)], key=lambda r: r['joint_logL']); i = max(N[('infnum', v)], key=lambda r: r['joint_logL'])
    L.append(f"{v}: joint {a['joint_logL']-i['joint_logL']:+.2f}, nh {a['nh_logL']-i['nh_logL']:+.2f}")
plt.tight_layout(); plt.savefig(HERE / 'figures/bd_converged_refit.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
