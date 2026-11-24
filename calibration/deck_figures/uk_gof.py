"""UK pre-vaccine goodness of fit for the deck: observed case-age shares vs the exp120 shape-mode best fits per structure (same predictor as exp120 composite_logL)."""
import sys, json, pathlib, importlib.util, os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[v] = '1'
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; X = HERE.parent / 'experiments/120_uk_ode_shape_ve'; sys.path.insert(0, str(X))
sp = importlib.util.spec_from_file_location('uk', X / 'run_one_seed_uk.py'); B = importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
rd = lambda p: [json.loads(l) for l in open(p)]
out = {}
for m in ('infage', 'agebinned', 'infnum', 'mono'):
    b = max(rd(X / f'outputs/fits_{m}_shape.jsonl'), key=lambda r: r['joint_logL'])
    names, _ = B.names_bounds(m); x = np.array([b['best_params'][n] for n in names], float)
    p, (p_age, om) = B.params_from_vec(x, m)
    Y = B.simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(B.N_AGE_BINS, B.N_STATE)
    foi = B.N_CONTACTS * p.base_beta * (Y[:, B.IDX_IS].sum() + 0.1 * Y[:, B.IDX_IA].sum()) / Y.sum()
    cp = B.CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=p_age, order_mult=om)
    a, c = B.cum_symp_curve(B.simulate_cohort(cp, max_age_months=B.MAX_AGE_MONTHS, n_eval=1200))
    mass = np.clip(np.interp(B.BIN_HI, a, c) - np.interp(B.BIN_LO, a, c), 1e-12, None); out[m] = (mass / mass.sum(), b['joint_logL'])
obs = np.array(B.BIN_POS, float); obs = obs / obs.sum(); lab = [f'{int(lo)}-{int(hi)}' for lo, hi in zip(B.BIN_LO, B.BIN_HI)]
fig, ax = plt.subplots(figsize=(7.5, 4.2)); w = 0.18; x0 = np.arange(len(lab))
ax.bar(x0 - 2 * w, obs, w, color='#999999', label=f'Observed (n = {int(sum(B.BIN_POS))})')
for k, (m, col) in enumerate(zip(out, ['#1d4fd7', '#d9a400', '#c2410c', '#3AC9B1'])):
    ax.bar(x0 + (k - 1) * w, out[m][0], w, color=col, label=f'{m} (log-lik {out[m][1]:.1f})')
ax.set_xticks(x0); ax.set_xticklabels(lab); ax.set_xlabel('age at case (months)'); ax.set_ylabel('share of cases'); ax.grid(alpha=.25, axis='y'); ax.legend(fontsize=8)
ax.set_title('UK England and Wales pre-vaccine: observed vs fitted case-age distribution (exp120, shape mode)', fontsize=10); fig.tight_layout(); fig.savefig(HERE / 'uk_gof.png', dpi=150)
print({m: np.round(v[0], 3).tolist() for m, v in out.items()}, np.round(obs, 3).tolist(), lab)
