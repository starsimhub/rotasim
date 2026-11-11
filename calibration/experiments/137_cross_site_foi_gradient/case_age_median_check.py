"""Median age (months) of symptomatic cases in each fit, computed with the exp124 cohort predictor (the one the Hasso fits were scored with) over 0-60 months, against the Hasso hospital data median
for the same site. Also reports the median from the coarse-bin population model (exp137 med_symp, FOI x1, 9-month layout) for comparison. Usage: python case_age_median_check.py"""
import os, sys, json, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
site = sys.argv[1] if len(sys.argv) > 1 else None
if site is None:
    import subprocess
    out = []
    for s in ('malawi', 'bangladesh', 'india'):
        out.append(subprocess.run([sys.executable, __file__, s], capture_output=True, text=True).stdout)
    (HERE / 'outputs/case_age_median_check.txt').write_text(''.join(out)); print(''.join(out)); sys.exit()
os.environ['HASSO_COUNTRY'] = site
sys.path.insert(0, str(EXPS / '124_hasso_hospital_age_by_site'))
s_ = importlib.util.spec_from_file_location('B124', EXPS / '124_hasso_hospital_age_by_site/run_one_seed_uk.py'); B = importlib.util.module_from_spec(s_); s_.loader.exec_module(B)
R137 = importlib.util.spec_from_file_location('r137', HERE / 'run.py'); R = importlib.util.module_from_spec(R137); R137.loader.exec_module(R)
R0 = R.R0; X136 = R.X136
birth, death = B.BIRTH_RATE, B.DEATH_RATE


def binned_median(mass, lo, hi):
    c = np.cumsum(mass) / mass.sum(); prev = 0.0
    for a, b, cc in zip(lo, hi, c):
        if cc >= 0.5: return a + (0.5 - prev) / (cc - prev) * (b - a)
        prev = cc


def predict(bp, spec):
    p = R0.make_params(bp, birth, death, 1.0)
    Y = B.simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(B.N_AGE_BINS, B.N_STATE)
    foi = B.N_CONTACTS * p.base_beta * (Y[:, B.IDX_IS].sum() + 0.1 * Y[:, B.IDX_IA].sum()) / Y.sum()
    cp = B.CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=spec['p_age'], order_mult=spec['order_mult'])
    age, cum = B.cum_symp_curve(B.simulate_cohort(cp, max_age_months=60.0, n_eval=1200))
    mass = np.clip(np.interp(B.BIN_HI, age, cum) - np.interp(B.BIN_LO, age, cum), 1e-12, None)
    cont = float(np.interp(0.5 * np.interp(60.0, age, cum), cum, age))
    return cont, binned_median(mass, B.BIN_LO, B.BIN_HI), float(np.sum(B.BIN_POS * np.log(mass / mass.sum()))), p.mat_mean_duration


fits = {}
if site == 'malawi':
    for k, r in R.load_malawi().items(): fits[k] = r
elif site == 'bangladesh':
    for k, r in X136.load().items(): fits[k] = r
else:
    for k, r in X136.__dict__['R0'].load_ridges().items():
        if k[0] in ('india_tn',): fits[('cohort_tn|age_binned', k[1])] = dict(bp=r['bp'], spec=r['spec'])
    for m in ('infage', 'agebinned', 'infnum', 'mono'):
        for l in open(EXPS / f'124_hasso_hospital_age_by_site/outputs/fits_india_{m}_shape.jsonl'):
            r = json.loads(l); fits[(f'hasso_shape|{m}', r['seed'])] = dict(bp=r['best_params'], spec=dict(p_age=r['p_symp_age'], order_mult=r['order_mult']), logL=r['nh_logL'])
if site != 'india':
    for m in ('infage', 'agebinned', 'infnum', 'mono'):
        for l in open(EXPS / f'124_hasso_hospital_age_by_site/outputs/fits_{site}_{m}_shape.jsonl'):
            r = json.loads(l); fits[(f'hasso_shape|{m}', r['seed'])] = dict(bp=r['best_params'], spec=dict(p_age=r['p_symp_age'], order_mult=r['order_mult']), logL=r['nh_logL'])
data = binned_median(B.BIN_POS, B.BIN_LO, B.BIN_HI)
print(f'=== {site}: Hasso data median {data:.2f} months (binned, n={int(B.BIN_POS.sum())}); columns: cohort-predictor median continuous / binned, nh logL here (recorded), mat duration')
for (g, sd), r in fits.items():
    try:
        c, b, ll, md = predict(r['bp'], r['spec'])
        print(f'{g} seed {sd}: {c:.1f} / {b:.1f}  logL {ll:.1f}' + (f' (recorded {r["logL"]:.1f})' if r.get('logL') is not None else '') + f'  mat {md:.0f}d', flush=True)
    except Exception as e:
        print(f'{g} seed {sd}: failed {type(e).__name__} {e}', flush=True)
