"""Exp 173: exp170 with the six exp172 Hasso infnum refits (wide, tight; Malawi, India, Bangladesh), course take 0.6, k for mode B fitted per fit (exp149 procedure). Original exp170 docstring follows.
Exp 177 Mexico City runner (cohort exp156 ridges, base_beta matched to the cohort median age of first infection, four declines); derived from exp176/run.py, the exp176 take-1 ceiling runner, from exp174/run_forecast.py: env PERDOSE (per-dose primary take, default course-take solve), BT (booster take, default 0.85), MFIX (maternal take factor, default 0.43), SCEN (output tag), TRAJS; fits = exp137/exp135 loaders (all structures, three sites). Exp 174 forecast: exp173 booster forecast (take 0.6; fast, slow, none; booster 2035/2040) for the four exp174 beta-cap-30 fits (fits_*_infnum_*.jsonl in this folder's outputs), written to outputs/raw_forecast.jsonl. Exp173 docstring follows.
Exp 170: exp167 for Bangladesh and India, under fast (-7.66%/yr, mode B, k from exp139), slow (-1.45%/yr, mode B, k from exp149) and no decline (mode A, rate 0), SITES_RUN env selects sites. Original exp167 docstring follows.
Exp 167: exp140 restricted to Malawi, mode B, with the primary course take as a sweep (TAKES env, default 0.7,0.6,0.5,0.4). Original exp140 docstring follows.
Exp 140: exp139 with the actual primary rollout series. Primary coverage by calendar year is the IRV WUENIC ROTAC series (coverage_rotac_series.csv: Malawi 2012-, India ramp 2016-2022, Bangladesh 0 until a 2028 introduction then 41.7% and 84%); the burn-in is unvaccinated at the fitted FOI (held at multiplier 1 until 2022), the program runs from 2012 (annual steps), and the booster is added on top in 2035 or 2040. Mode B decay constants are reused from exp139 (the unvaccinated trajectory is unchanged). Exp 139 docstring follows.
Exp 139: booster impact over time with declining force of infection, 2022-2050, Malawi / India / Bangladesh.
Unvaccinated (counterfactual), primary-only, and primary + blind 9-month booster introduced in 2035 or 2040. Primary program is assumed already at steady state in 2022 (burn-in of 60 years at the fitted FOI with primary coverage).
Transmission declines continuously at the group-median annual rate of the vaccine-free burden scenario (generate_burden_scenarios.R, IRV project: SEARO -7.66%/yr for Bangladesh and India, AFRO core -4.29%/yr for Malawi): the base_beta multiplier (the 'FOI multiplier' of exp134-137) is m(t) = (1 + rate)^(t - 2022), t in years since 1 Jan 2022. This is applied to transmissibility, not to incidence, so model incidence falls faster than the forecast. Demography, coverage and take are constant. Common course take 0.7; booster take 0.85; blind booster at MCV1.
Coverage: Bangladesh 1.0 (trial setting), India 0.92, Malawi 0.89 (WUENIC 2024). Resumable by fit; spawn pool (WORKERS env); BLAS pinned to 1.  Usage: python run.py [smoke]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, time, importlib.util
import numpy as np
import multiprocessing as mp
from scipy.integrate import solve_ivp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)


def _imp(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


X137 = _imp('exp137_run', EXPS / '137_cross_site_foi_gradient/run.py'); X135 = _imp('exp135_run', EXPS / '135_india_median_age_sweep/run.py')
PM = X137.PM; R0 = X137.R0; ages = X137.ages; R0.M_FIX = float(os.environ.get('MFIX', R0.M_FIX)); PERDOSE = os.environ.get('PERDOSE')
YEARS = list(range(2022, 2051)); FULL = list(range(2012, 2051)); import pandas as _pd
_COV = _pd.read_csv(HERE / 'outputs/coverage_rotac_series.csv').set_index('ctry')
ISO = dict(malawi='MWI', bangladesh='BGD', india='IND', mexico='MEX')
def cov_of(site, yr):
    v = _COV.loc[ISO[site], str(yr)]
    return 0.0 if not np.isfinite(v) else float(v) / 100.0
BOOST_YEARS = (2035,); BT = float(os.environ.get('BT', '0.85'))
TAKES = [float(v) for v in os.environ.get('TAKES', '0.6').split(',')]
SITES = dict(india=dict(doses=[42.0, 70.0, 98.0], birth=16, death=7, mcv1=0.97, rate=-0.0766),
             bangladesh=dict(doses=[42.0, 70.0], birth=19, death=6, mcv1=0.96, rate=-0.0766),
             malawi=dict(doses=[42.0, 70.0], birth=35, death=8, mcv1=0.89, rate=-0.0429),
             mexico=dict(doses=[60.0, 120.0], birth=26.8, death=5.81, mcv1=0.80, rate=-0.0766))
GRID = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.27, 0.24, 0.21, 0.18, 0.16, 0.14, 0.12, 0.1, 0.085, 0.07, 0.06, 0.05]
IDX = [0, 1, 2]


TARGET_MED_FIRST = 195 / 30.4375  # observed Mexico City cohort median age at first infection, months


def mexico_ridge(model, prior, i):
    r = [json.loads(l) for l in open(EXPS / f"156_mexico_city_cohort_fit/outputs/fits_mexico_{model}_{'prior' if prior else 'noprior'}.jsonl")][i]; bp = dict(r['best_params'])
    if model == 'agebinned': spec = dict(p_age={'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'], '12plus': bp['p_symp_age_12plus']}, order_mult=[1.0, 1.0, 1.0])
    else: spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
    return r['seed'], bp, spec


def load():
    from scipy.optimize import minimize_scalar
    S = dict(SITES['mexico']); lay = PM.Layout(S['doses'], '9mo'); out = {}
    for model in ('agebinned', 'infnum'):
        for prior in (False, True):
            for i in range(3):
                seed, bp, spec = mexico_ridge(model, prior, i)
                def med(lb):
                    b2 = dict(bp); b2['log_base_beta'] = lb; rg = dict(bp=b2, spec=spec); y, vp = steady(rg, S, lay, 1.0, 0.0); return ages(_S(y), vp, spec)['med_first']
                res = minimize_scalar(lambda lb: (med(lb) - TARGET_MED_FIRST) ** 2, bounds=(np.log(0.03), np.log(0.4)), method='bounded', options=dict(xatol=1e-3)); bp['log_base_beta'] = float(res.x)
                out[('mexico', f"cohort_mx|{model}|{'prior' if prior else 'noprior'}", seed)] = dict(bp=bp, spec=spec, matched_med=float(med(res.x)), beta=float(np.exp(res.x)))
    return out


class _S:
    def __init__(self, y): self.y = np.asarray(y).reshape(-1, 1)


def bcov_vec(n, mcv1): return np.full(n + 1, mcv1)


def make_vp(ridge, S, lay, m, pU, boost, cov=0.0):
    p = R0.make_params(ridge['bp'], S['birth'], S['death'], m)
    n = lay.n_doses
    return PM.VaxCfg(lay, p, pU, R0.M_FIX * pU, cov, pb=BT if boost else 0.0, pMb=R0.M_FIX * BT if boost else 0.0, booster_coverage=bcov_vec(n, S['mcv1']) if boost else 0.0)


def snap(y, vp, spec):
    s = PM.summarize(_S(y), vp, spec)
    w = np.array(s['pct'])[IDX]; w = w / w.sum()
    return dict(ir_symp=s['ir_symp'], ir_all=s['ir_all'], pct=s['pct'], inc_lt2=float(w @ np.array(s['ir_symp'])[IDX]))


def mult(ms, t_years):
    """Base_beta multiplier at t_years since 1 Jan 2022: ('rate', r) -> (1 + r)^t; ('exp', k) -> exp(-k t)."""
    if t_years <= 0: return 1.0
    return (1 + ms[1]) ** t_years if ms[0] == 'rate' else float(np.exp(-ms[1] * t_years))


def rhs_t(t, y, vp, beta0, ms, t0_days):
    vp.p.base_beta = beta0 * mult(ms, (t0_days + t) / 365.25)
    return PM.rhs(t, y, vp)


def step_year(y, vp, beta0, ms, yr):
    """Integrate calendar year yr (365.25 d) with continuously declining base_beta; return (state at mid-year, state at year end, multiplier at mid-year)."""
    t0 = (yr - 2022) * 365.25
    sol = solve_ivp(rhs_t, (0, 365.25), y, args=(vp, beta0, ms, t0), method='BDF', t_eval=[182.625, 365.25], rtol=1e-8, atol=1e-6, max_step=10.0)
    m_mid = mult(ms, yr - 2022 + 0.5); vp.p.base_beta = beta0 * m_mid
    return sol.y[:, 0], sol.y[:, -1], m_mid


def steady(ridge, S, lay, m, pU, boost=False):
    vp = make_vp(ridge, S, lay, m, pU if pU is not None else 0.0, boost)
    sol = PM.simulate(lay, vp.p, vp.pU, vp.pM, S['cov'] if vp.pU > 0 else 0.0)[0] if False else solve_ivp(PM.rhs, (0, 60 * 365.25), PM.initial_state(lay), args=(vp,), method='BDF', t_eval=[60 * 365.25], rtol=1e-8, atol=1e-6, max_step=10.0)
    return sol.y[:, -1], vp


RATES = dict(fast=-0.0766, mid=-0.0429, slow=-0.0145, none=0.0)
KSRC = dict(fast='139_booster_forecast_2035_2040/outputs/raw_results.jsonl', slow='149_booster_forecast_slow_and_no_decline/outputs/raw_slow.jsonl')


def kfit_prev(traj):
    out = {}
    for l in open(EXPS / KSRC[traj]):
        r = json.loads(l)
        if r.get('kind') == 'kfit': out[(r['site'], r['grp'], r['seed'])] = r['k']
    return out


def do_fit(task):
    site, grp, seed, ridge, mode, kB, T_COURSE, traj = task; S = dict(SITES[site]); S['rate'] = RATES[traj] if RATES[traj] is not None else S['rate']; lay = PM.Layout(S['doses'], '9mo'); recs = []; t0 = time.time()
    p1 = R0.make_params(ridge['bp'], S['birth'], S['death'], 1.0)
    pU = float(PERDOSE) if PERDOSE else PM.course_to_per_dose(T_COURSE, R0.M_FIX, p1.mat_mean_duration, S['doses'])
    base = dict(site=site, grp=grp, seed=seed, mode=mode, traj=traj, take=T_COURSE, mat_mean_d=p1.mat_mean_duration)
    if pU is None: return [dict(base, infeasible=True)]
    y_u, vp_u = steady(ridge, S, lay, 1.0, 0.0)
    recs.append(dict(base, kind='burnin', inc0=snap(y_u, vp_u, ridge['spec'])['inc_lt2']))
    beta0 = float(vp_u.p.base_beta); rate = S['rate']; inc0 = recs[-1]['inc0']; ms = ('rate', rate)
    if mode == 'B':
        from scipy.optimize import minimize_scalar

        def proj_u(k):
            y = y_u.copy(); out = []
            for yr in YEARS:
                vp = make_vp(ridge, S, lay, 1.0, 0.0, False); ym, y, _ = step_year(y, vp, beta0, ('exp', k), yr); out.append(snap(ym, vp, ridge['spec'])['inc_lt2'])
            return np.array(out)
        tgt = np.array([inc0 * (1 + rate) ** (yr - 2022 + 0.5) for yr in YEARS])
        res = minimize_scalar(lambda k: float(np.sum((np.log(np.maximum(proj_u(k), 1e-6 * inc0)) - np.log(tgt)) ** 2)), bounds=(0.0, 0.12), method='bounded', options=dict(xatol=2e-4)); ms = ('exp', float(res.x))
        recs.append(dict(base, kind='kfit', k=float(res.x), sse=float(res.fun)))
    state = {'U': y_u.copy(), 'P': y_u.copy()}; saved = {}
    for yr in FULL:
        if yr in BOOST_YEARS: saved[yr] = state['P'].copy()
        cov = cov_of(site, yr)
        for sc in (('U', 'P') if yr >= 2022 else ('P',)):
            vp = make_vp(ridge, S, lay, 1.0, pU if sc == 'P' else 0.0, False, cov if sc == 'P' else 0.0)
            ym, state[sc], m_mid = step_year(state[sc], vp, beta0, ms, yr)
            if yr >= 2022:
                rec = dict(base, kind='year', scen=sc, year=yr, m=m_mid, cov=cov if sc == 'P' else 0.0, **snap(ym, vp, ridge['spec']))
                if sc == 'U': rec.update(ages(_S(ym), vp, ridge['spec']))
                recs.append(rec)
    for tb in BOOST_YEARS:
        y = saved[tb].copy()
        for yr in [yy for yy in FULL if yy >= tb]:
            vp = make_vp(ridge, S, lay, 1.0, pU, True, cov_of(site, yr)); ym, y, m_mid = step_year(y, vp, beta0, ms, yr)
            recs.append(dict(base, kind='year', scen=f'B{tb}', year=yr, m=m_mid, cov=cov_of(site, yr), **snap(ym, vp, ridge['spec'])))
    recs.append(dict(base, kind='done', wall_s=time.time() - t0)); return recs


if __name__ == '__main__':
    smoke = len(sys.argv) > 1 and sys.argv[1] == 'smoke'
    raw = OUT / ('raw_smoke.jsonl' if smoke else f"raw_{os.environ.get('SCEN', 'take06')}.jsonl"); Rg = load(); print({k[1] + str(k[2]): (round(v['beta'], 3), round(v['matched_med'], 2)) for k, v in Rg.items()}, flush=True)
    SR = ['mexico']
    tasks = [(s, g, sd, r, 'A' if tj == 'none' else 'B', None, T, tj) for tj in os.environ.get('TRAJS', 'fast,mid,slow,none').split(',') for T in TAKES for (s, g, sd), r in Rg.items() if s in SR]
    if smoke: tasks = [t for t in tasks if t[0] == 'bangladesh' and t[7] == 'slow'][:1]
    done = set()
    if raw.exists():
        for l in open(raw):
            r = json.loads(l)
            if r['kind'] in ('done',) or r.get('infeasible'): done.add((r['site'], r['grp'], r['seed'], r['traj'], r['take']))
    todo = [t for t in tasks if (t[0], t[1], t[2], t[7], t[6]) not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} fits done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', mp.cpu_count()))) as pool, raw.open('a') as f:
        for i, recs in enumerate(pool.imap_unordered(do_fit, todo, chunksize=1)):
            for r in recs: f.write(json.dumps(r) + '\n')
            f.flush(); print(f'  fit {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
