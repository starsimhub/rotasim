"""Exp 144: Malawi infnum+age profile over fixed sus_r3 (ve mode), 2 seeds per value; compared with exp116 free fit (sus_r3 <= 0.02)."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
P = [json.loads(l) for l in open(HERE / 'outputs/profile_ve.jsonl')]
vals = sorted({q['sus_r3'] for q in P}); top = max(q['joint_logL'] for q in P)
best = {v: max((q for q in P if q['sus_r3'] == v), key=lambda q: q['joint_logL']) for v in vals}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); L = []
for q in P:
    c = 'C3' if np.exp(q['best_params']['log_base_beta']) > 5 else 'C0'
    ax[0].scatter(q['sus_r3'], q['joint_logL'], color=c, s=26)
    ax[1].scatter(q['sus_r3'], np.exp(q['best_params']['log_base_beta']), color=c, s=26)
    ax[2].scatter(q['sus_r3'], q['ve'], color=c, s=26)
ax[0].plot(vals, [best[v]['joint_logL'] for v in vals], 'k-o', ms=4)
ax[0].set_ylabel('joint logL'); ax[1].set_ylabel('fitted base_beta (cap 6.0)'); ax[2].set_ylabel('cohort VE')
ax[2].axhspan(0.494 - 1.96 * 0.125, 0.494 + 1.96 * 0.125, color='C2', alpha=0.15); ax[2].axhline(0.494, color='C2')
for a in ax: a.set_xlabel('sus_r3 (fixed): relative susceptibility, 4th+ vs 3rd infection')
ax[0].set_title('profile (red = base_beta > 5)'); ax[1].set_title('base_beta'); ax[2].set_title('VE (band = Madhi 95% CI)')
plt.tight_layout(); plt.savefig(HERE / 'figures/sus_r3_profile.png', dpi=130)
L.append('sus_r3  best-logL  vs-best  2*dlogL | per-seed logL')
for v in vals:
    s = sorted((q['joint_logL'] for q in P if q['sus_r3'] == v), reverse=True)
    L.append(f'{v:5.2f}  {s[0]:.2f}  {s[0]-top:+.2f}  {2*(top-s[0]):.1f} | ' + ', '.join(f'{x:.2f}' for x in s))
L.append('--- per fit ---')
for q in sorted(P, key=lambda q: (q['sus_r3'], q['seed'])):
    b = q['best_params']
    L.append(f"r3={q['sus_r3']:4.2f} seed {q['seed']}: logL {q['joint_logL']:.2f} VE {q['ve']:.3f} p_U {q['p_U']:.3f} mat {q['mat_mean_d']:.0f}d base_beta {np.exp(b['log_base_beta']):.2f} sus_after_1 {b['sus_after_1']:.2f} sus_r2 {b['sus_r2']:.2f} order_mult {[round(x,2) for x in q['order_mult']]} p_symp_age {[round(x,2) for x in q['p_symp_age'].values()]} wall {q['wall_s']/60:.0f}min")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
