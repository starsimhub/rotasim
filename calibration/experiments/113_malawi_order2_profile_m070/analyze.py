"""Exp 113: order-2 symptom multiplier profile at m = 0.70, compared with exp110 (m = 0.43)."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E110 = HERE.parent / '110_malawi_order2_profile_converged/outputs'
rd = lambda p: [json.loads(l) for l in open(p)]
P = {md: rd(HERE / f'outputs/profile_{md}.jsonl') for md in ('ve', 'shape')}; Q = {md: rd(E110 / f'profile_{md}.jsonl') for md in ('ve', 'shape')}
best = lambda rows: {r2: max(q['joint_logL'] for q in rows if q['symp_r2'] == r2) for r2 in sorted({q['symp_r2'] for q in rows})}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); L = []
for a, md in zip(ax[:2], ('ve', 'shape')):
    for rows, c, lab in ((Q[md], 'C0', 'm = 0.43 (exp110)'), (P[md], 'C3', 'm = 0.70 (exp113)')):
        for q in rows: a.scatter(q['symp_r2'], q['joint_logL'], color=c, s=16, alpha=0.6)
        g = best(rows); a.plot(list(g), list(g.values()), color=c, marker='o', ms=4, label=lab)
    a.set_xlabel('order-2 symptom multiplier (fixed)'); a.set_ylabel('logL (joint, VE anchor)' if md == 've' else 'logL (shape only)'); a.set_title(md + ' mode'); a.legend(fontsize=8)
    g7, g4 = best(P[md]), best(Q[md]); top7 = max(g7.values())
    L.append(f'--- {md} mode: best-of-3 logL at m=0.70 | m=0.43 | difference | per-seed spread (m=0.70) | deficit vs top 2*dlogL ---')
    for r2 in g7:
        s = sorted(q['joint_logL'] for q in P[md] if q['symp_r2'] == r2)
        L.append(f'r2={r2:4.2f}: {g7[r2]:.2f} | {g4[r2]:.2f} | {g7[r2]-g4[r2]:+.2f} | {s[-1]-s[0]:.2f} | {2*(top7-g7[r2]):.1f}')
for rows, c, lab in ((Q['ve'], 'C0', 'm = 0.43'), (P['ve'], 'C3', 'm = 0.70')):
    for q in rows: ax[2].scatter(q['symp_r2'], q['ve'], color=c, s=16, alpha=0.6, label=lab if q is rows[0] else None)
ax[2].axhspan(0.494 - 1.96 * 0.125, 0.494 + 1.96 * 0.125, color='C2', alpha=0.15); ax[2].set_xlabel('order-2 symptom multiplier (fixed)'); ax[2].set_ylabel('cohort VE (ve mode)'); ax[2].legend(fontsize=8); ax[2].set_title('VE follows the multiplier at both m')
L.append('--- ve mode best fit per value at m = 0.70 ---')
for r2 in sorted({q['symp_r2'] for q in P['ve']}):
    q = max((q for q in P['ve'] if q['symp_r2'] == r2), key=lambda q: q['joint_logL']); b = q['best_params']
    q4 = max((q for q in Q['ve'] if q['symp_r2'] == r2), key=lambda q: q['joint_logL'])
    L.append(f"r2={r2:4.2f}: VE {q['ve']:.3f} (m=.43: {q4['ve']:.3f}) p_U {q['p_U']:.3f} (m=.43: {q4['p_U']:.3f}) mat {q['mat_mean_d']:.0f}d (m=.43: {q4['mat_mean_d']:.0f}d) sus_r2 {b['sus_r2']:.2f} sus_after_1 {b['sus_after_1']:.2f} maternal_eff {b['maternal_efficacy']:.2f}")
plt.tight_layout(); plt.savefig(HERE / 'figures/profile_m070_vs_m043.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
