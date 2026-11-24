"""Exp 161 goodness of fit: observed Hasso case-age shares vs the best fit of each variant (free / vellore / velaz) per site, plus the VE anchors. Writes figures/gof_<site>.png and outputs/gof_numbers.txt.
Run locally after syncing outputs. Usage: python gof_hasso161.py [country ...]"""
import os, sys, json, pathlib, importlib.util
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
countries = sys.argv[1:] or ['india', 'malawi', 'bangladesh', 'guatemala']
COL = {'free': '#1d4fd7', 'vellore': '#c2410c', 'velaz': '#1a9e8a', 'gladsig': '#7a3fa0'}; LAB = {'free': 'free', 'vellore': 'Vellore values fixed', 'velaz': 'Velazquez sigma fixed', 'gladsig': 'Gladstone sigma only fixed'}
TARGET = {'india': ('TN VE 6-24 m', [0.355], [0.071]), 'bangladesh': ('PROVIDE Y1, Y2', [0.507, 0.244], [0.154, 0.157]), 'malawi': ('ITS <1 y', [0.37], [0.11]), 'guatemala': ('Bolivia 6-11 m, 12+ m', [0.64, 0.72], [0.115, 0.085])}
txt = []
for c in countries:
    fp = {v: HERE / f'outputs/fits_{c}_{v}.jsonl' for v in COL}; fits = {v: max((json.loads(l) for l in open(p)), key=lambda r: r['objective']) for v, p in fp.items() if p.exists()}
    if not fits: continue
    os.environ['H_COUNTRY'], os.environ['H_VARIANT'] = c, 'free'; s = importlib.util.spec_from_file_location('rfh_' + c, HERE / 'run_fixed_hasso.py'); R = importlib.util.module_from_spec(s); sys.modules['rfh_' + c] = R; s.loader.exec_module(R); B = R.B
    obs = np.array(B._tgt['positives'], float); obs = obs / obs.sum(); lab = [f'{int(lo)}-{int(hi)}' for lo, hi in zip(B.BIN_LO, B.BIN_HI)]
    pred = {}
    for v, r in fits.items():
        x = np.array([r['best_params'][n] for n in R.NAMES], float); xb = R.xb_of(x); p, (p_age, om) = B.params_from_vec(xb, 'infnum')
        Y = B.simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(B.N_AGE_BINS, B.N_STATE)
        foi = B.N_CONTACTS * p.base_beta * (Y[:, B.IDX_IS].sum() + 0.1 * Y[:, B.IDX_IA].sum()) / Y.sum()
        cp = B.CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=p_age, order_mult=om)
        a, cc = B.cum_symp_curve(B.simulate_cohort(cp, max_age_months=B.MAX_AGE_MONTHS, n_eval=1200))
        m = np.clip(np.interp(B.BIN_HI, a, cc) - np.interp(B.BIN_LO, a, cc), 1e-12, None); pred[v] = m / m.sum()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={'width_ratios': [2.3, 1]}); w = 0.8 / (len(pred) + 1); x0 = np.arange(len(lab))
    ax[0].bar(x0 - 0.4 + w / 2, obs, w, color='#999999', label=f'Hasso curve (observed)')
    for k, v in enumerate(pred): ax[0].bar(x0 - 0.4 + w * (k + 1.5), pred[v], w, color=COL[v], label=f"{LAB[v]} (objective {fits[v]['objective']:.1f})")
    ax[0].set_xticks(x0); ax[0].set_xticklabels(lab, fontsize=8); ax[0].set_xlabel('age at hospitalised case (months)'); ax[0].set_ylabel('share of cases'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.25, axis='y'); ax[0].set_title(f'{c.capitalize()}: case-age distribution', fontsize=10)
    nm, tv, ts = TARGET[c]; ax[1].errorbar(np.arange(len(tv)), tv, 1.96 * np.array(ts), fmt='ks', capsize=4, label='target (95% CI)')
    for k, v in enumerate(fits):
        e = fits[v]['extras']; vals = [e.get(q) for q in (('ve1', 've2') if c in ('bangladesh', 'guatemala') else ('ve1',) if c == 'india' else ('ve',))]
        ax[1].plot(np.arange(len(vals)) + 0.12 * (k + 1), vals, 'o', color=COL[v])
    ax[1].set_xticks(np.arange(len(tv))); ax[1].set_xticklabels(nm.split(', ') if c in ('bangladesh', 'guatemala') else [nm], fontsize=8); ax[1].set_ylim(0, 1); ax[1].set_title('VE anchor', fontsize=10); ax[1].grid(alpha=.25); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / f'figures/gof_{c}.png', dpi=140); plt.close(fig)
    for v in pred: txt.append(f"{c} {v}: shares {np.round(pred[v], 3).tolist()} | obs {np.round(obs, 3).tolist()} | max abs diff {np.abs(pred[v] - obs).max():.3f} | extras {fits[v]['extras']}")
(HERE / 'outputs/gof_numbers.txt').write_text('\n'.join(txt) + '\n'); print('\n'.join(txt))
