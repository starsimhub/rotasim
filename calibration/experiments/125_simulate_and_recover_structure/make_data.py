"""Exp 125: simulated case-age data from each structure at its exp124 Malawi best fit.
For each generating structure g: (a) 'expected' table = N * model mass (no sampling noise, N = 806 as in the Malawi curve),
(b) 'draw' table = one multinomial sample of N cases (rng seed 125). Also writes truth.json with logL at the true parameters and the saturated logL."""
import os, sys, json, pathlib, importlib.util
os.environ['HASSO_COUNTRY'] = 'malawi'
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location('B125', HERE / 'run_one_seed_uk.py'); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
from ode_model_age import simulate_age, N_CONTACTS, IDX_IS, IDX_IA, N_STATE, N_AGE_BINS
from cohort_model_infnum_age_maternal import CohortParams, simulate_cohort, cum_symp_curve
MODELS = ['infage', 'agebinned', 'infnum', 'mono']
N = int(round(B.BIN_POS.sum()))


def mass_of(x, model):
    p, (p_age, order_mult) = B.params_from_vec(x, model)
    Y = simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(N_AGE_BINS, N_STATE)
    foi = N_CONTACTS * p.base_beta * (Y[:, IDX_IS].sum() + 0.1 * Y[:, IDX_IA].sum()) / Y.sum()
    cp = CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=p_age, order_mult=order_mult)
    a, c = cum_symp_curve(simulate_cohort(cp, max_age_months=B.MAX_AGE_MONTHS, n_eval=1200))
    m = np.clip(np.interp(B.BIN_HI, a, c) - np.interp(B.BIN_LO, a, c), 1e-12, None)
    return m / m.sum()


if __name__ == '__main__':
    rng = np.random.default_rng(125); truth = {}
    for g in MODELS:
        fits = [json.loads(l) for l in open(HERE.parent / '124_hasso_hospital_age_by_site/outputs' / f'fits_malawi_{g}_shape.jsonl')]
        best = max(fits, key=lambda r: r['joint_logL']); names, _ = B.names_bounds(g)
        x = np.array([best['best_params'][k] for k in names], float); mass = mass_of(x, g)
        for tag, n in (('expected', N * mass), ('draw', rng.multinomial(N, mass).astype(float))):
            pd.DataFrame(dict(age_lo_m=B.BIN_LO, age_hi_m=B.BIN_HI, negatives=0, positives=n)).to_csv(HERE / f'sim_{g}_{tag}.csv', index=False)
            ll_true = float(np.sum(n * np.log(mass))); sat = float(np.sum(n[n > 0] * np.log(n[n > 0] / n.sum())))
            truth[f'{g}_{tag}'] = dict(logL_at_truth=ll_true, saturated=sat, mass=mass.tolist(), counts=n.tolist(), exp124_logL=best['joint_logL'], mat_mean_d=best['mat_mean_d'])
            print(g, tag, 'logL at truth', round(ll_true, 2), 'saturated', round(sat, 2), 'counts', n.round(1).tolist())
    (HERE / 'outputs/truth.json').write_text(json.dumps(truth, indent=1))
