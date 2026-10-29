"""Exp 108: profile of the joint logL and VE over the order-2 symptom multiplier (infnum+age, m = 0.43)."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E101 = HERE.parent / '101_malawi_maternal_vaccine_interaction/outputs'
P = {md: [json.loads(l) for l in open(HERE / f'outputs/profile_{md}.jsonl')] for md in ('ve', 'shape')}
free = {md: max(json.loads(l)['joint_logL'] for l in open(E101 / f'seed_runs_infage_{md}_m043.jsonl')) for md in ('ve', 'shape')}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); L = []
for a, md in zip(ax[:2], ('ve', 'shape')):
    for q in P[md]: a.scatter(q['symp_r2'], q['joint_logL'], color='C0', s=22)
    g = {r2: max(q['joint_logL'] for q in P[md] if q['symp_r2'] == r2) for r2 in sorted({q['symp_r2'] for q in P[md]})}
    a.plot(list(g), list(g.values()), 'k-o', ms=4, label='best of 3 seeds'); a.axhline(free[md], color='C3', ls='--', label=f'exp101 free fit best ({free[md]:.1f})')
    a.set_xlabel('order-2 symptom multiplier (fixed)'); a.set_ylabel('logL' + (' (joint, with VE anchor)' if md == 've' else ' (natural-history shape only)')); a.set_title(md + ' mode'); a.legend(fontsize=8)
    L.append(f'--- {md} mode (best exp101 free fit {free[md]:.2f}) ---')
    best = max(g.values())
    for r2 in g:
        s = sorted((q['joint_logL'] for q in P[md] if q['symp_r2'] == r2), reverse=True); ve = sorted({round(q['ve'], 2) for q in P[md] if q['symp_r2'] == r2 and q['ve'] == q['ve']})
        L.append(f'r2={r2:4.2f}: per-seed logL {[round(v, 1) for v in s]}  best-vs-overall {g[r2] - best:+.1f}  VE {ve}')
for q in P['ve']: ax[2].scatter(q['symp_r2'], q['ve'], color='C0', s=22)
ax[2].axhspan(0.494 - 1.96 * 0.125, 0.494 + 1.96 * 0.125, color='C2', alpha=0.15); ax[2].set_xlabel('order-2 symptom multiplier (fixed)'); ax[2].set_ylabel('cohort VE (ve mode)'); ax[2].set_title('VE follows the multiplier')
plt.tight_layout(); plt.savefig(HERE / 'figures/profile_symp_r2.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
