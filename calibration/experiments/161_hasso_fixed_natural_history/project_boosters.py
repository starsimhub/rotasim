"""Exp 161: forward projection (2022-2050) of <2 y symptomatic VE, primary only and blind 9-month booster from 2035/2040, for the exp161 Hasso fits, using exp140's machinery in mode A
(base_beta declining at the IRV vaccine-free burden rate; common course take 0.7; actual primary rollout series). Comparators (cohort age_binned, free Hasso fits from exp132/127/141) are read from exp140's own mode B results, not re-run.
India, Bangladesh, Malawi only (exp140 has no Guatemala site settings or rollout series). Usage: python project_boosters.py [smoke]; env WORKERS."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, glob, pathlib, time, importlib.util
import multiprocessing as mp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
s = importlib.util.spec_from_file_location('exp140_run', EXPS / '140_booster_forecast_rollout_series/run.py'); X = importlib.util.module_from_spec(s); sys.modules['exp140_run'] = X; s.loader.exec_module(X)
RAW = HERE / 'outputs/booster_raw.jsonl'
s139 = importlib.util.spec_from_file_location('exp139_run', EXPS / '139_booster_forecast_2035_2040/run.py'); X139 = importlib.util.module_from_spec(s139); sys.modules['exp139_run'] = X139; s139.loader.exec_module(X139)


def load():
    out = {}; best = {}
    for f in sorted(glob.glob(str(HERE / 'outputs/fits_*_*.jsonl'))):
        rr = [json.loads(l) for l in open(f)]
        if rr: m = max(rr, key=lambda r: r['objective']); best[(m['country'], m['variant'])] = m['seed']
    for f in sorted(glob.glob(str(HERE / 'outputs/fits_*_*.jsonl'))):
        for l in open(f):
            r = json.loads(l)
            if r['country'] == 'guatemala': continue
            if r['variant'] == 'vellore' and r['country'] in ('india', 'malawi'): continue   # zero-transmission fits (uniform case ages): no epidemic to project
            if (r['country'], r['variant']) in best and best[(r['country'], r['variant'])] != r['seed']: continue   # best seed per site and variant
            out[(r['country'], f"hasso161_{r['variant']}|infnum", r['seed'])] = dict(bp=r['best_params'], spec=dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=r['order_mult']), T=r['extras'].get('T', 0.7), T_src='fitted')
    return out


def cap_take(ridge, site, target=0.7):
    """highest course take (<= target) the projection model can deliver for this fit's maternal duration (exp140 uses a common 0.7; infeasible for long maternal protection)"""
    S = X.SITES[site]; p = X.R0.make_params(ridge['bp'], S['birth'], S['death'], 1.0)
    if X.PM.course_to_per_dose(target, X.R0.M_FIX, p.mat_mean_duration, S['doses']) is not None: return target
    lo, hi = 0.0, target
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if X.PM.course_to_per_dose(mid, X.R0.M_FIX, p.mat_mean_duration, S['doses']) is None: hi = mid
        else: lo = mid
    return round(lo - 0.005, 3)


def work(task):
    """mode B as exp140: fit the single exponential decay constant k (exp139 least squares on the unvaccinated incidence), then run exp140's rollout with that k"""
    site, grp, seed, ridge, mode, kB = task; X.T_COURSE = ridge['T_use']; X139.T_COURSE = ridge['T_use']
    r139 = X139.do_fit((site, grp, seed, ridge, 'B')); k = [r['k'] for r in r139 if r.get('kind') == 'kfit']
    if not k: return [dict(r, T_used=ridge['T_use']) for r in r139]
    return [dict(r, T_used=ridge['T_use'], k=k[0]) for r in X.do_fit((site, grp, seed, ridge, 'B', k[0]))]


if __name__ == '__main__':
    smoke = len(sys.argv) > 1 and sys.argv[1] == 'smoke'; Rg = load()
    done = {(r['site'], r['grp'], r['seed']) for r in map(json.loads, RAW.open()) if r['kind'] == 'done' or r.get('infeasible')} if RAW.exists() else set()
    for (s_, g, sd), r in Rg.items(): r['T_use'] = cap_take(r, s_)
    tasks = [(s_, g, sd, r, 'B', None) for (s_, g, sd), r in Rg.items() if (s_, g, sd) not in done]
    if smoke: tasks = tasks[:1]
    print(f'{len(Rg) - len(tasks)}/{len(Rg)} done; running {len(tasks)}', flush=True); t0 = time.time()
    with mp.get_context('fork').Pool(processes=int(os.environ.get('WORKERS', 4))) as pool, RAW.open('a') as f:
        for i, recs in enumerate(pool.imap_unordered(work, tasks, chunksize=1)):
            for r in recs: f.write(json.dumps(r) + '\n')
            f.flush(); print(f'  fit {i + 1}/{len(tasks)} [{time.time() - t0:.0f}s]', flush=True)
