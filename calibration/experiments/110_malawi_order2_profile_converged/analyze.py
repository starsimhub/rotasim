"""Exp 110: converged profile of the order-2 symptom multiplier; compare with exp108 (unconverged) and the exp101 free fits."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
E101 = EXPS / '101_malawi_maternal_vaccine_interaction/outputs'; E108 = EXPS / '108_malawi_order2_symptom_profile/outputs'
rd = lambda p: [json.loads(l) for l in open(p)]
P = {md: rd(HERE / f'outputs/profile_{md}.jsonl') for md in ('ve', 'shape')}
O = {md: rd(E108 / f'profile_{md}.jsonl') for md in ('ve', 'shape')}
free = {md: max(q['joint_logL'] for q in rd(E101 / f'seed_runs_infage_{md}_m043.jsonl')) for md in ('ve', 'shape')}
best = lambda rows: {r2: max(q['joint_logL'] for q in rows if q['symp_r2'] == r2) for r2 in sorted({q['symp_r2'] for q in rows})}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); L = []
for a, md in zip(ax[:2], ('ve', 'shape')):
    for q in O[md]: a.scatter(q['symp_r2'], q['joint_logL'], color='0.7', s=18, marker='x', label='exp108 fits' if q is O[md][0] else None)
    for q in P[md]: a.scatter(q['symp_r2'], q['joint_logL'], color='C0', s=22, label='exp110 fits' if q is P[md][0] else None)
    g = best(P[md]); a.plot(list(g), list(g.values()), 'k-o', ms=4, label='exp110 best of 3')
    a.axhline(free[md], color='C3', ls='--', label=f'exp101 free fit best ({free[md]:.1f})'); a.set_ylim(min(g.values()) - 15 if False else -4175, -4140)
    a.set_xlabel('order-2 symptom multiplier (fixed)'); a.set_ylabel('logL' + (' (joint, with VE anchor)' if md == 've' else ' (natural-history shape only)')); a.set_title(md + ' mode'); a.legend(fontsize=7, loc='lower right')
    top = max(g.values()); gold = best(O[md])
    L.append(f'--- {md} mode (exp101 free-fit best {free[md]:.2f}) ---')
    for r2 in g:
        s = sorted((q['joint_logL'] for q in P[md] if q['symp_r2'] == r2), reverse=True)
        L.append(f'r2={r2:4.2f}: exp110 per-seed {[round(v, 2) for v in s]} spread {s[0]-s[-1]:.2f}  vs-top {g[r2]-top:+.2f}  | exp108 best {gold[r2]:.2f} (gain {g[r2]-gold[r2]:+.2f})')
    L.append(f'LR vs top (2*dlogL): ' + ', '.join(f'r2={r2}: {2*(top-g[r2]):.1f}' for r2 in g))
for q in P['ve']: ax[2].scatter(q['symp_r2'], q['ve'], color='C0', s=22)
ax[2].axhspan(0.494 - 1.96 * 0.125, 0.494 + 1.96 * 0.125, color='C2', alpha=0.15); ax[2].axhline(0.494, color='C2')
ax[2].set_xlabel('order-2 symptom multiplier (fixed)'); ax[2].set_ylabel('cohort VE (ve mode)'); ax[2].set_title('VE follows the multiplier (band = Madhi 95% CI)')
L.append('--- ve mode: VE and key parameters by multiplier (best fit per value) ---')
for r2 in sorted({q['symp_r2'] for q in P['ve']}):
    q = max((q for q in P['ve'] if q['symp_r2'] == r2), key=lambda q: q['joint_logL']); b = q['best_params']
    L.append(f"r2={r2:4.2f}: VE {q['ve']:.3f} p_U {q['p_U']:.3f} mat_mean_d {q['mat_mean_d']:.0f} sus_after_1 {b['sus_after_1']:.2f} sus_r2 {b['sus_r2']:.2f} sus_r3 {b['sus_r3']:.2f} order_mult {[round(x,2) for x in q['order_mult']]} nit {q['nit']} wall {q['wall_s']/60:.0f}min")
L.append('--- shape mode: best-fit parameters ---')
for r2 in sorted({q['symp_r2'] for q in P['shape']}):
    q = max((q for q in P['shape'] if q['symp_r2'] == r2), key=lambda q: q['joint_logL']); b = q['best_params']
    L.append(f"r2={r2:4.2f}: sus_after_1 {b['sus_after_1']:.2f} sus_r2 {b['sus_r2']:.2f} sus_r3 {b['sus_r3']:.2f} mat_mean_d {q['mat_mean_d']:.0f} order_mult {[round(x,2) for x in q['order_mult']]}")
plt.tight_layout(); plt.savefig(HERE / 'figures/profile_converged.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
