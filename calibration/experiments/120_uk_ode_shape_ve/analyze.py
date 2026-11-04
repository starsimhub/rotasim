"""Exp 120: UK pre-vaccine structure comparison in the ODE pipeline, shape and ve modes."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
rd = lambda p: [json.loads(l) for l in open(p)]
MODELS = ['infage', 'agebinned', 'infnum', 'mono']; MODES = ['shape', 've']; N_CASES = 3498
F = {(m, md): rd(HERE / f'outputs/fits_{m}_{md}.jsonl') for m in MODELS for md in MODES}
best = {k: max(v, key=lambda r: r['joint_logL']) for k, v in F.items()}
L = []
for md in MODES:
    top = max(best[(m, md)]['joint_logL'] for m in MODELS)
    L.append(f'--- {md} mode (best of 3 seeds; deficit vs best; AIC/BIC use n = {N_CASES} cases) ---')
    for m in MODELS:
        b = best[(m, md)]; ll = b['joint_logL']; k = b['n_params']; seeds = [round(r['joint_logL'], 2) for r in F[(m, md)]]
        aic = 2 * k - 2 * ll; bic = k * np.log(N_CASES) - 2 * ll
        L.append(f"{m:9s} k={k:2d} logL {ll:.2f} (deficit {ll-top:+.2f}) nh {b['nh_logL']:.2f} VE-term {ll-b['nh_logL']:+.2f} AIC {aic:.1f} BIC {bic:.1f} | seeds {seeds} | VE {b['ve']:.3f} p_U {b['p_U']:.3f} mat {b['mat_mean_d']:.0f}d" if md == 've' else
                 f"{m:9s} k={k:2d} logL {ll:.2f} (deficit {ll-top:+.2f}) AIC {aic:.1f} BIC {bic:.1f} | seeds {seeds} | mat {b['mat_mean_d']:.0f}d")
L.append('--- fitted parameters, best per cell ---')
for (m, md), b in best.items():
    p = b['best_params']; L.append(f"{m} {md}: base_beta {np.exp(p['log_base_beta']):.3f} sus1 {p['sus_after_1']:.2f} sus_r2 {p['sus_r2']:.2f} sus_r3 {p['sus_r3']:.2f} mat_eff {p['maternal_efficacy']:.2f} order_mult {[round(x, 2) for x in b['order_mult']]} p_age {[round(v, 2) for v in b['p_symp_age'].values()]}")
L.append('--- ve mode, VE per seed and target 0.85 (sigma 0.0434) ---')
for m in MODELS: L.append(f"{m}: " + ' '.join(f"{r['ve']:.3f}" for r in F[(m, 've')]) + f"   z = {[round((r['ve']-0.85)/0.0434, 1) for r in F[(m, 've')]]}")
L.append('--- cost of the VE anchor: best ve-mode nh minus best shape-mode logL ---')
for m in MODELS: L.append(f"{m}: {best[(m,'ve')]['nh_logL'] - best[(m,'shape')]['joint_logL']:+.2f} (nh only) ; {best[(m,'ve')]['joint_logL'] - best[(m,'shape')]['joint_logL']:+.2f} (joint)")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); w = 0.38; x = np.arange(4)
for j, md in enumerate(MODES):
    top = max(best[(m, md)]['joint_logL'] for m in MODELS)
    ax[0].bar(x + (j - 0.5) * w, [best[(m, md)]['joint_logL'] - top for m in MODELS], w, label=md)
ax[0].set_xticks(x); ax[0].set_xticklabels(MODELS); ax[0].set_ylabel('joint logL minus best in mode'); ax[0].legend(); ax[0].set_title('structure comparison (0 = best)')
for i, m in enumerate(MODELS):
    ax[1].scatter([i] * 3, [r['ve'] for r in F[(m, 've')]], color='C0', s=24)
ax[1].axhspan(0.85 - 1.96 * 0.0434, 0.85 + 1.96 * 0.0434, color='C2', alpha=0.15); ax[1].axhline(0.85, color='C2')
ax[1].set_xticks(x); ax[1].set_xticklabels(MODELS); ax[1].set_ylabel('fitted VE, 4-12 months (ve mode)'); ax[1].set_title('VE vs target 0.85 (band 95%)')
for j, md in enumerate(MODES):
    ax[2].scatter(x + (j - 0.5) * w, [best[(m, md)]['mat_mean_d'] for m in MODELS], s=40, label=md)
ax[2].set_xticks(x); ax[2].set_xticklabels(MODELS); ax[2].set_ylabel('mean maternal protection (days)'); ax[2].legend(); ax[2].set_title('maternal duration')
plt.tight_layout(); plt.savefig(HERE / 'figures/uk_structure_comparison.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
