"""Exp 156 goodness of fit for one configuration: gof_one.py <infnum|agebinned> <prior|noprior>. Takes the highest-objective seed, recomputes the model's first-infection CDF, repeat-gap conditional CDFs, diarrhea probabilities and, by simulating 20,000 children from the fitted process (maternal Erlang + exposure; repeat gaps = refractory chain + exposure, conditioned on >= 60 d as in the likelihood), infections and diarrhea per 100 child-months by age. Writes outputs/gof_<model>_<prior>.json."""
import os, sys, json
os.environ['MX_MODEL'], os.environ['MX_PRIOR'] = sys.argv[1], sys.argv[2]
import numpy as np
import run_one_fit as R
MODEL, PRI = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(R.HERE / f'outputs/fits_mexico_{MODEL}_{PRI}.jsonl')]; best = max(rows, key=lambda r: r['objective']); x = [best['best_params'][n] for n in R.B.PARAM_NAMES]
p, sym = R.B.params_from_vec(np.asarray(x, float)); lam = R.foi_of(p); sig = np.asarray(p.sigma); mat = p.mat_mean_duration
S0, f0 = R.first_chain(mat, lam); out = dict(model=MODEL, prior=PRI, seed=best['seed'], n_seeds=len(rows), objective=best['objective'], loglik=best['loglik'], grid=R.GRID.tolist(), first_cdf=(1 - S0).tolist(), sigma=sig.tolist(), mat=mat, foi_per_year=lam * 365.25)
rep = {}
for j in (1, 2, 3):
    S, f = R.repeat_chain(lam * sig[min(j, 3)]); S60 = np.interp(R.TAU, R.GRID, S); rep[str(j)] = (1 - np.where(R.GRID >= R.TAU, S / S60, 1.0)).tolist()
out['repeat_cdf'] = rep
rng = np.random.default_rng(11); N = 20000; HOR = 731.0; rs, ra, om = R.GAM_S, R.GAM_A, R.OMEGA
def pdiar(num, age):
    if MODEL == 'infnum': return sym[min(num, 2)]
    return sym['<6m'] if age < 182.625 else (sym['6-11m'] if age < 365.25 else sym['12plus'])
bins = [(0, 182.625), (182.625, 365.25), (365.25, 731.0)]; inf = np.zeros(3); dia = np.zeros(3); n_inf_by_order = np.zeros(5); dia_by_order = np.zeros(5); n_by_age = np.zeros(3); d_by_age = np.zeros(3); n_rep = 0; n_all = 0
for _ in range(N):
    t = rng.gamma(R.CM.N_MAT_STAGES, mat / R.CM.N_MAT_STAGES) + rng.exponential(1 / lam); j = 0
    while t <= HOR:
        k = 0 if t < bins[0][1] else (1 if t < bins[1][1] else 2); d = rng.random() < pdiar(j, t)
        inf[k] += 1; dia[k] += d; n_by_age[k] += 1; d_by_age[k] += d; n_inf_by_order[min(j, 4)] += 1; dia_by_order[min(j, 4)] += d; n_all += 1; n_rep += (j >= 1); j += 1
        while True:
            g = rng.exponential(1 / rs) + rng.exponential(1 / ra) + rng.exponential(1 / om) + rng.exponential(1 / (lam * sig[min(j, 3)]))
            if g >= R.TAU: break
        t += g
cm = N * np.array([b[1] - b[0] for b in bins]) / 30.4375
out.update(sim_inf_per100cm=(100 * inf / cm).tolist(), sim_dia_per100cm=(100 * dia / cm).tolist(), sim_dia_by_order=(dia_by_order / np.maximum(n_inf_by_order, 1)).tolist(), sim_dia_by_age=(d_by_age / np.maximum(n_by_age, 1)).tolist(), sim_repeat_fraction=n_rep / n_all)
json.dump(out, open(R.HERE / f'outputs/gof_{MODEL}_{PRI}.json', 'w')); print(MODEL, PRI, 'seed', best['seed'], 'of', len(rows), 'sim inf/100cm', np.round(out['sim_inf_per100cm'], 2), 'dia/100cm', np.round(out['sim_dia_per100cm'], 2), 'repeat frac', round(out['sim_repeat_fraction'], 3))
