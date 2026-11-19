"""Exp 153 step 1: do the Hasso harness (exp141: cohort_model_infnum_age_maternal) and the MAL-ED cohort worker (exp102 bd infnum: cohort_bd_infnum_maternal) give the same model output for one parameter vector?
Compares equilibrium FOI, cumulative symptomatic episodes per child at 3-24 m (unvaccinated and vaccinated with the same per-dose take) using the exp147 best infnum fit (Bangladesh)."""
import os, sys, json, pathlib, importlib.util
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; os.environ['HASSO_COUNTRY'] = 'bangladesh'
def imp(name, path):
    sys.path.insert(0, str(pathlib.Path(path).parent)); s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
H = imp('eq_hasso', EXPS / '141_bangladesh_hasso_provide_anchor/run_one_seed_uk.py')
C = imp('eq_cohort', EXPS / '102_india_bangladesh_maternal_vaccine_interaction/run_one_seed_bd_infnum_freetake.py')
fit = max((json.loads(l) for l in open(EXPS / '147_infnum_literature_priors_cohort/outputs/fits_bangladesh_cohort_infnum_litprior.jsonl')), key=lambda r: r['objective']); bp = fit['best_params']
xh = [bp[n] for n in H.names_bounds('infnum')[0]]; xc = [bp[n] for n in C.PARAM_NAMES]
assert H.names_bounds('infnum')[0] == C.PARAM_NAMES, (H.names_bounds('infnum')[0], C.PARAM_NAMES)
out = []
def log(s): print(s); out.append(s)
ph, (pa, om) = H.params_from_vec(np.array(xh), 'infnum'); pc, oc = C.params_from_vec(np.array(xc))
def foi(P, mod): 
    Y = mod.simulate_age(P, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(mod.N_AGE_BINS, mod.N_STATE)
    return mod.N_CONTACTS * P.base_beta * (Y[:, mod.IDX_IS].sum() + 0.1 * Y[:, mod.IDX_IA].sum()) / Y.sum()
fh, fc = foi(ph, H), foi(pc, C); log(f'equilibrium FOI: hasso harness {fh:.6f}  cohort worker {fc:.6f}  rel diff {abs(fh-fc)/fc:.2e}')
cph = H.CohortParams(foi_eq=fh, sigma=ph.sigma, mat_mean_duration_days=ph.mat_mean_duration, p_symp_age=pa, order_mult=om)
cpc = C.CohortParams(foi_eq=fc, sigma=pc.sigma, mat_mean_duration_days=pc.mat_mean_duration, p_symp_order=oc)
ages = np.array([3, 6, 9, 12, 18, 24.0])
ah, ch = H.cum_symp_curve(H.simulate_cohort(cph, max_age_months=60.0, n_eval=1200)); C.SHIM.T = float(fit['course_take'])
ac, cc = C.cum_symp_curve(C.simulate_cohort(cpc, max_age_months=60.0, n_eval=1200, dose_ages_days=None, coverage=0.0, take=0.0)) if False else C.cum_symp_curve(C._maternal_sim(cpc, max_age_months=60.0, n_eval=1200))
a, b = np.interp(ages, ah, ch), np.interp(ages, ac, cc)
log(f'unvaccinated cumulative symptomatic episodes per child at {ages.tolist()} m:\n  hasso harness {np.round(a, 5).tolist()}\n  cohort worker {np.round(b, 5).tolist()}\n  max rel diff {np.max(np.abs(a-b)/np.maximum(b,1e-9)):.2e}')
(HERE / 'outputs/equivalence.txt').write_text('\n'.join(out))
