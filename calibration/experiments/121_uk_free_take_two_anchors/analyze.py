"""Exp 121: UK ODE fits with the course take free (prior N(0.9, 0.05)); v1 = <12 m VE anchor, v2 = + 12-24 m VE anchor (0.54, sigma 0.153). Compared with exp120 (take pinned 0.9)."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E120 = HERE.parent / '120_uk_ode_shape_ve/outputs'
rd = lambda p: [json.loads(l) for l in open(p)]
MODELS = ['infage', 'agebinned', 'infnum', 'mono']; VARS = ['v1', 'v2']; N_CASES = 3498
F = {(m, v): rd(HERE / f'outputs/fits_{m}_{v}.jsonl') for m in MODELS for v in VARS}
E = {m: rd(E120 / f'fits_{m}_ve.jsonl') for m in MODELS}
best = {k: max(r, key=lambda q: q['joint_logL']) for k, r in F.items()}
L = []
for v in VARS:
    top = max(best[(m, v)]['joint_logL'] for m in MODELS)
    L.append(f'--- {v} (best of 3 seeds; deficit vs best; joint = nh + take prior + VE term(s)) ---')
    for m in MODELS:
        b = best[(m, v)]; ll = b['joint_logL']; k = b['n_params']; s = F[(m, v)]
        L.append(f"{m:9s} k={k} logL {ll:.2f} (deficit {ll-top:+.2f}) nh {b['nh_logL']:.2f} take-prior {b['take_ll']:+.2f} VE1-term {b['ve1_ll']:+.2f} VE2-term {b['ve2_ll']:+.2f} | AIC {2*k-2*b['nh_logL']:.1f} (nh only) | seeds {[round(r['joint_logL'], 2) for r in s]} | VE1 {b['ve1']:.3f} VE2 {b['ve2']:.3f} T {b['course_take']:.3f} p_U {b['p_U']:.3f} mat {b['mat_mean_d']:.0f}d")
L.append('--- per-seed VE1 / VE2 / take ---')
for (m, v), s in F.items(): L.append(f"{m} {v}: VE1 {[round(r['ve1'], 3) for r in s]} VE2 {[round(r['ve2'], 3) for r in s]} T {[round(r['course_take'], 3) for r in s]} mat {[round(r['mat_mean_d']) for r in s]}")
L.append('--- vs exp120 (take pinned 0.9, <12 m anchor): best nh logL, VE1 ---')
for m in MODELS:
    e = max(E[m], key=lambda q: q['joint_logL']); b1 = best[(m, 'v1')]
    L.append(f"{m:9s} exp120 joint {e['joint_logL']:.2f} nh {e['nh_logL']:.2f} VE {e['ve']:.3f} | exp121 v1 nh {b1['nh_logL']:.2f} VE1 {b1['ve1']:.3f} T {b1['course_take']:.3f} (nh gain {b1['nh_logL']-e['nh_logL']:+.2f})")
L.append('--- fitted parameters (best per cell) ---')
for (m, v), b in best.items():
    p = b['best_params']; L.append(f"{m} {v}: base_beta {np.exp(p['log_base_beta']):.3f} sus1 {p['sus_after_1']:.2f} sus_r2 {p['sus_r2']:.2f} sus_r3 {p['sus_r3']:.2f} mat_eff {p['maternal_efficacy']:.2f} order_mult {[round(x, 2) for x in b['order_mult']]} p_age {[round(x, 2) for x in b['p_symp_age'].values()]}")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); x = np.arange(4); w = 0.38
for j, v in enumerate(VARS):
    top = max(best[(m, v)]['joint_logL'] for m in MODELS)
    ax[0].bar(x + (j - 0.5) * w, [best[(m, v)]['joint_logL'] - top for m in MODELS], w, label=v)
    ax[1].scatter(x + (j - 0.5) * w, [best[(m, v)]['course_take'] for m in MODELS], s=40, label=v)
ax[0].set_xticks(x); ax[0].set_xticklabels(MODELS); ax[0].set_ylabel('joint logL minus best in variant'); ax[0].legend(); ax[0].set_title('structure comparison (0 = best)')
ax[1].axhline(0.9, color='gray', ls='--'); ax[1].axhspan(0.9 - 0.1, 0.9 + 0.09, color='gray', alpha=0.1); ax[1].set_xticks(x); ax[1].set_xticklabels(MODELS); ax[1].set_ylabel('fitted course take'); ax[1].legend(); ax[1].set_title('take (prior 0.9 +/- 0.05, 2 SD band)')
for i, m in enumerate(MODELS):
    for j, v in enumerate(VARS):
        ax[2].scatter([i + (j - 0.5) * w] * 3, [r['ve1'] for r in F[(m, v)]], color=f'C{j}', s=22, marker='o')
        ax[2].scatter([i + (j - 0.5) * w] * 3, [r['ve2'] for r in F[(m, v)]], color=f'C{j}', s=22, marker='^')
ax[2].axhspan(0.85 - 1.96 * 0.0434, 0.85 + 1.96 * 0.0434, color='C2', alpha=0.15); ax[2].axhspan(0.54 - 1.96 * 0.153, 0.54 + 1.96 * 0.153, color='C3', alpha=0.1)
ax[2].set_xticks(x); ax[2].set_xticklabels(MODELS); ax[2].set_ylabel('fitted VE (circle 4-12 m, triangle 12-24 m)'); ax[2].set_title('VE vs target bands (green 0.85, red 0.54)\nblue = v1, orange = v2', fontsize=10)
plt.tight_layout(); plt.savefig(HERE / 'figures/uk_free_take.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
