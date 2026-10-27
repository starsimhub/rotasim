"""Exp 103: population impact (take sweep, coverage, FOI) and booster sweeps on the exp101/102 ridges.
Sites: malawi (exp101 infnum+age, 2-dose Rotarix 6/10 wk, course take 0.6) and india_{tn,nair,chaud} (exp102, 3-dose, fitted
course take per seed). Bangladesh excluded (does not fit). Course take -> per-dose p_U per fit (independence, m = 0.43).
Unvaccinated reference = the SAME layout at coverage 0. Resumable; spawn-safe (task tuples); BLAS pinned to 1.
Usage: python run.py [smoke]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, time
import numpy as np
import multiprocessing as mp

HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
sys.path.insert(0, str(HERE))
import pop_model as PM
from ode_model import ODEParams

OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
M_FIX = 0.43
TAKES = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98]
FOIS = [1.0, 0.85, 0.7]
BTAKES = [0.75, 0.80, 0.85, 0.90, 0.95]
TIMINGS = ['6mo', '9mo']
SITES = {
    'malawi': dict(file=EXPS / '101_malawi_maternal_vaccine_interaction/outputs/seed_runs_infage_ve_m043.jsonl', doses=[42.0, 70.0],
                   birth=35, death=8, covs=[0.40, 0.664, 0.85, 0.89], fixed_T=0.6),
    **{f'india_{a}': dict(file=EXPS / f'102_india_bangladesh_maternal_vaccine_interaction/outputs/seed_runs_india_{a}_m043.jsonl',
                          doses=[42.0, 70.0, 98.0], birth=16, death=7, covs=[0.40, 0.664, 0.85], fixed_T=None) for a in ('tn', 'nair', 'chaud')},
}


def load_ridges():
    R = {}
    for site, c in SITES.items():
        for r in (json.loads(l) for l in open(c['file'])):
            bp = r['best_params']
            if site == 'malawi':
                spec = dict(p_age=r['p_symp_age'], order_mult=r['order_mult']); T = c['fixed_T']
            else:
                spec = dict(p_age={'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'], '12plus': bp['p_symp_age_12plus']}, order_mult=[1.0, 1.0, 1.0]); T = r['course_take']
            R[(site, r['seed'])] = dict(bp=bp, spec=spec, T_fit=T, doses=c['doses'], birth=c['birth'], death=c['death'])
    return R


def make_params(bp, birth, death, foi):
    return ODEParams(base_beta=np.exp(bp['log_base_beta']) * foi, sus_after_1=bp['sus_after_1'], sus_r2=bp['sus_r2'], sus_r3=bp['sus_r3'],
                     maternal_titer_median=np.exp(bp['log_titer_median']), maternal_titer_gsd=bp['titer_gsd'],
                     maternal_titer_half_life_days=bp['titer_half_life_days'], maternal_hill_slope=bp['hill_slope'],
                     maternal_immunity_efficacy=bp['maternal_efficacy'], birth_rate_per_1000=birth, death_rate_per_1000=death)


def _run(task):
    kind, site, seed, foi, timing, cov, T, btake, bcov, ridge = task
    p = make_params(ridge['bp'], ridge['birth'], ridge['death'], foi)
    lay = PM.Layout(ridge['doses'], timing)
    rec = dict(kind=kind, site=site, seed=seed, foi=foi, timing=timing, cov=cov, T=T, btake=btake, bcov=bcov, mat_mean_d=p.mat_mean_duration)
    if cov == 0.0:
        pU = 0.0
    else:
        pU = PM.course_to_per_dose(T, M_FIX, p.mat_mean_duration, ridge['doses'])
        if pU is None:
            rec['infeasible'] = True
            return rec
    rec['pU'] = pU
    sol, vp = PM.simulate(lay, p, pU, M_FIX * pU, cov, pb=btake, pMb=M_FIX * btake, booster_coverage=bcov)
    s = PM.summarize(sol, vp, ridge['spec'])
    rec.update(n=s['n'], pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp'])
    return rec


def key(d):
    return (d['kind'], d['site'], d['seed'], round(d['foi'], 4), d['timing'], round(d['cov'], 4), round(d['T'], 6), round(d['btake'], 4), round(d['bcov'], 4))


def build_tasks(R, smoke=False):
    tasks = []
    for (site, seed), r in R.items():
        c = SITES[site]
        Tfit = r['T_fit']
        for timing in TIMINGS:                                                    # references (coverage 0), both layouts
            for foi in (FOIS if timing == '6mo' else [1.0]):
                tasks.append(('ref', site, seed, foi, timing, 0.0, 0.0, 0.0, 0.0, r))
        for foi in FOIS:                                                          # primary-series impact, 6mo layout
            for cov in c['covs']:
                for T in sorted(set(TAKES + ([round(Tfit, 6)] if site != 'malawi' else []))):
                    tasks.append(('impact', site, seed, foi, '6mo', cov, T, 0.0, 0.0, r))
        for timing in TIMINGS:                                                    # booster at the fitted/pinned course take, FOI x1
            for cov in c['covs']:
                tasks.append(('boost', site, seed, 1.0, timing, cov, round(Tfit, 6), 0.0, 0.0, r))   # no-booster, same layout
                for bt in BTAKES:
                    tasks.append(('boost', site, seed, 1.0, timing, cov, round(Tfit, 6), bt, cov, r))
    if smoke:
        tasks = [t for t in tasks if t[2] in (1,) or t[0] == 'ref'][:12]
    return tasks


if __name__ == '__main__':
    smoke = len(sys.argv) > 1 and sys.argv[1] == 'smoke'
    raw = OUT / ('raw_smoke.jsonl' if smoke else 'raw_results.jsonl')
    R = load_ridges()
    tasks = build_tasks(R, smoke)
    done = set()
    if raw.exists():
        done = {key(json.loads(l)) for l in raw.open()}
    def tkey(t): return key(dict(kind=t[0], site=t[1], seed=t[2], foi=t[3], timing=t[4], cov=t[5], T=t[6], btake=t[7], bcov=t[8]))
    todo = [t for t in tasks if tkey(t) not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True)
    t0 = time.time()
    nproc = int(os.environ.get('WORKERS', mp.cpu_count()))
    with mp.get_context('spawn').Pool(processes=nproc) as pool, raw.open('a') as f:
        for i, res in enumerate(pool.imap_unordered(_run, todo, chunksize=1)):
            f.write(json.dumps(res) + '\n'); f.flush()
            if (i + 1) % 200 == 0 or i + 1 == len(todo):
                print(f'  {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
