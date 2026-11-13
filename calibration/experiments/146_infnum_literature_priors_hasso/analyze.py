"""Exp 146-148 shared analysis: literature-prior infnum fits vs the literature values and vs the unconstrained fits.
Usage: python analyze.py  (exp146, Hasso, 3 countries). 147/148 analyze.py import `summarize`."""
import json, glob, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
EXPS = pathlib.Path(__file__).resolve().parent.parent
SIG_LIT = [0.61, 0.48, 0.33]; P_LIT = [0.30, 0.28, 0.19]; MAT_LIT = 180
rd = lambda p: [json.loads(l) for l in open(p)]

def summarize(sets, out_dir, title):
    """sets: {label: (fits, baseline_row_or_None)}; each fit has sigma, order_mult, mat_mean_d, base_beta, objective, nh_logL"""
    out_dir = pathlib.Path(out_dir); n = len(sets)
    fig, ax = plt.subplots(n, 3, figsize=(13, 3.4 * n), squeeze=False); L = []
    for i, (lab, (fits, base)) in enumerate(sets.items()):
        for j, (key, lit, nm) in enumerate([('sigma', SIG_LIT, 'susceptibility sigma after k infections'), ('order_mult', P_LIT, 'P(symptomatic | infection), order 1/2/3+')]):
            a = ax[i, j]; x = np.arange(3)
            for f in fits: a.plot(x, (f[key][1:] if key == 'sigma' else f[key]), 'o-', color='C0', alpha=0.6, label='prior fit (3 seeds)' if f is fits[0] else None)
            if base is not None:
                b = base[key]; a.plot(x, (b[1:] if key == 'sigma' else b), 's--', color='C3', label='unconstrained fit')
            a.plot(x, lit, 'k*-', ms=11, label='literature'); a.set_xticks(x); a.set_xticklabels(['1', '2', '3' if key == 'sigma' else '3+']); a.set_ylim(0, 1.05)
            a.set_title(f'{lab}: {nm}', fontsize=8)
        a = ax[i, 2]; a.scatter([f['mat_mean_d'] for f in fits], [f['base_beta'] for f in fits], color='C0', label='prior fits')
        if base is not None: a.scatter([base['mat_mean_d']], [base['base_beta']], marker='s', color='C3', label='unconstrained')
        a.axvline(MAT_LIT, color='k', ls=':'); a.set_xlabel('maternal mean duration (d)'); a.set_ylabel('base_beta'); a.set_title(f'{lab}: maternal duration and FOI multiplier', fontsize=8)
        if i == 0: ax[0, 0].legend(fontsize=7); ax[0, 2].legend(fontsize=7)
        L.append(f'--- {lab} ---')
        for f in sorted(fits, key=lambda f: f['seed']):
            L.append(f"seed {f['seed']}: objective {f['objective']:.2f} (no-prior logL {f['joint_noprior']:.2f}, NH logL {f['nh_logL']:.2f}, prior {f['log_prior']:.2f}) sigma {[round(v,2) for v in f['sigma']]} P(symp) {[round(v,2) for v in f['order_mult']]} maternal {f['mat_mean_d']:.0f}d base_beta {f['base_beta']:.2f} extras {f.get('extras', {k: f.get(k) for k in ('ve','ve1','ve2','course_take') if k in f})} nit {f['nit']} wall {f['wall_s']/60:.0f}min")
        if base is not None: L.append('baseline: ' + base['desc'])
    plt.tight_layout(); plt.savefig(out_dir / 'figures/prior_fits_vs_literature.png', dpi=130)
    (out_dir / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))

if __name__ == '__main__':
    here = pathlib.Path(__file__).resolve().parent; sets = {}
    for c in ('bangladesh', 'india', 'malawi'):
        fits = rd(here / f'outputs/fits_{c}_infnum_litprior.jsonl')
        b = rd(glob.glob(str(EXPS / f'124*/outputs/fits_{c}_infnum_shape.jsonl'))[0]); b = max(b, key=lambda q: q['joint_logL'])
        base = dict(sigma=[1.0, b['best_params']['sus_after_1'], b['best_params']['sus_after_1'] * b['best_params']['sus_r2'], b['best_params']['sus_after_1'] * b['best_params']['sus_r2'] * b['best_params']['sus_r3']],
                    order_mult=b['order_mult'], mat_mean_d=b['mat_mean_d'], base_beta=float(np.exp(b['best_params']['log_base_beta'])),
                    desc=f"exp124 infnum shape fit (best of 2 seeds, seed {b['seed']}): case-age logL {b['joint_logL']:.2f} (unscaled, no priors), P(symp) {[round(v,2) for v in b['order_mult']]}, maternal {b['mat_mean_d']:.0f}d")
        sets[c] = (fits, base)
    summarize(sets, here, 'exp146')
