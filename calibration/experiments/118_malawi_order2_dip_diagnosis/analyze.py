"""Exp 118: branch-continuation fits across the order-2 multiplier dip (shape mode), against the exp116 profile."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
rd = lambda p: [json.loads(l) for l in open(p)]
D = rd(HERE / 'outputs/dip_fits.jsonl'); P = rd(EXPS / '116_malawi_order2_profile_wide_beta/outputs/profile_shape.jsonl')
bb = lambda q: float(np.exp(q['best_params']['log_base_beta'])); s1 = lambda q: q['best_params']['sus_after_1']
best116 = {r2: max((q for q in P if q['symp_r2'] == r2), key=lambda q: q['joint_logL']) for r2 in sorted({q['symp_r2'] for q in P})}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); L = []
col = {'A': 'C0', 'B': 'C1', 'C': 'C2'}
ax[0].plot(list(best116), [q['joint_logL'] for q in best116.values()], 'k-s', ms=6, label='exp116 best of 3')
for br in 'ABC':
    rows = sorted((q for q in D if q['branch'] == br), key=lambda q: q['symp_r2'])
    ax[0].plot([q['symp_r2'] for q in rows], [q['joint_logL'] for q in rows], 'o-' if br != 'C' else 'D', color=col[br], ms=5, label=f'exp118 branch {br}')
    ax[1].plot([q['symp_r2'] for q in rows], [s1(q) for q in rows], 'o-' if br != 'C' else 'D', color=col[br], ms=5)
    ax[2].plot([q['symp_r2'] for q in rows], [bb(q) for q in rows], 'o-' if br != 'C' else 'D', color=col[br], ms=5)
ax[1].plot(list(best116), [s1(q) for q in best116.values()], 'k-s', ms=6); ax[2].plot(list(best116), [bb(q) for q in best116.values()], 'k-s', ms=6)
ax[0].set_ylim(-4162, -4138); ax[0].set_ylabel('shape-mode logL'); ax[1].set_ylabel('sus_after_1'); ax[2].set_ylabel('base_beta'); ax[2].set_yscale('log')
for a in ax: a.set_xlabel('order-2 symptom multiplier (fixed)')
ax[0].legend(fontsize=7, loc='lower right'); ax[0].set_title('profile logL'); ax[1].set_title('sus_after_1'); ax[2].set_title('base_beta (log axis)')
L.append('--- exp118 fits (shape mode, seed 51) ---')
for q in sorted(D, key=lambda q: (q['symp_r2'], q['branch'])):
    b = q['best_params']; L.append(f"r2={q['symp_r2']:4.2f} branch {q['branch']}: logL {q['joint_logL']:.2f} base_beta {bb(q):.3f} sus_after_1 {s1(q):.2f} sus_r2 {b['sus_r2']:.2f} sus_r3 {b['sus_r3']:.2f} mat_mean_d {q['mat_mean_d']:.0f} p_age {q['p_symp_age']['<6m']:.2f}/{q['p_symp_age']['6-11m']:.2f}/{q['p_symp_age']['12plus']:.2f} order_mult {[round(x,2) for x in q['order_mult']]} wall {q['wall_s']/60:.0f}min")
L.append('--- exp116 best shape fit per multiplier ---')
for r2, q in best116.items():
    b = q['best_params']; L.append(f"r2={r2:4.2f}: logL {q['joint_logL']:.2f} base_beta {bb(q):.3f} sus_after_1 {s1(q):.2f} sus_r2 {b['sus_r2']:.2f} mat_mean_d {q['mat_mean_d']:.0f} p_age {q['p_symp_age']['<6m']:.2f}/{q['p_symp_age']['6-11m']:.2f}/{q['p_symp_age']['12plus']:.2f}")
L.append('--- gain of exp118 best (A/B/C) over exp116 best at the same multiplier ---')
for r2 in sorted({q['symp_r2'] for q in D}):
    top = max(q['joint_logL'] for q in D if q['symp_r2'] == r2)
    if r2 in best116: L.append(f"r2={r2:4.2f}: exp118 best {top:.2f} vs exp116 {best116[r2]['joint_logL']:.2f} ({top-best116[r2]['joint_logL']:+.2f})")
L.append('--- A minus B logL by multiplier ---')
for r2 in sorted({q['symp_r2'] for q in D}):
    a = [q['joint_logL'] for q in D if q['symp_r2'] == r2 and q['branch'] == 'A']; b_ = [q['joint_logL'] for q in D if q['symp_r2'] == r2 and q['branch'] == 'B']
    if a and b_: L.append(f'r2={r2:4.2f}: A-B {a[0]-b_[0]:+.2f}')
# smooth interpolation of best-of-branches over the grid incl. exp116 points
grid = {r2: max(q['joint_logL'] for q in D if q['symp_r2'] == r2) for r2 in sorted({q['symp_r2'] for q in D})}
for r2 in (0.0, 0.5, 0.75, 1.0): grid[r2] = best116[r2]['joint_logL']
L.append('--- combined profile (best over exp116 and exp118) ---'); L.append(' '.join(f'{r2:.2f}:{v:.2f}' for r2, v in sorted(grid.items())))
plt.tight_layout(); plt.savefig(HERE / 'figures/dip_diagnosis.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
