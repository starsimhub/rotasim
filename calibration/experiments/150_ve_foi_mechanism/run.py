"""Exp 150: why does VE fall when burden falls more slowly? Steady-state <2 y symptomatic VE (primary series, coverage 0.85, take 0.6; and with the blind 9-month booster) against force of infection (base_beta x 0.25-2),
for the winning fits of each site (Bangladesh and India cohort age_binned, Malawi infnum+age r2=1.0; all seeds), with ONE immune ingredient swapped at a time:
 base      fitted parameters
 mat180    maternal protection mean duration set to 180 d (literature)
 sig_lit   susceptibility after 1/2/3 infections = 0.61/0.48/0.33 (literature)
 sig_none  susceptibility 1 after any number of infections (no natural protection against reinfection)
 sym_lit   P(symptomatic | infection) = 0.30/0.28/0.19 by order, no age term (literature infnum)
 sym_flat  P(symptomatic | infection) = 0.30 for every age and order
 all_lit   mat180 + sig_lit + sym_lit
Each run reports unvaccinated and vaccinated <2 y incidence and the unvaccinated median age of first infection. Course take 0.7 is re-solved to a per-dose take for each variant's maternal duration. Resumable; WORKERS env."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, time, importlib.util
import numpy as np
import multiprocessing as mp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)


def _imp(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


X138 = _imp('exp138_run', EXPS / '138_site_ve_distribution/run.py'); X137 = X138.X137; PM = X138.PM; R0 = X138.R0; SITES = X138.SITES; ages = X137.ages
WIN = (('bangladesh', 'cohort_bd_free|age_binned'), ('india', 'cohort_tn|age_binned'), ('malawi', 'infnum+age r2=1.0'))
VARIANTS = ['base', 'mat180', 'sig_lit', 'sig_none', 'sym_lit', 'sym_flat', 'all_lit']
MULTS = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]; COV = 0.85; T = 0.6; BT = 0.85   # take 0.6 (not 0.7): at 180 d maternal protection two doses at 6 and 10 wk cannot reach 0.7 (max about 0.675)
SIG_LIT = [1.0, 0.61, 0.48, 0.33]; LIT_ORDER = [0.30, 0.28, 0.19]
IDX = [0, 1, 2]


def apply(variant, p, spec):
    spec = dict(p_age=dict(spec['p_age']), order_mult=list(spec['order_mult']))
    if variant in ('mat180', 'all_lit'): p.mat_mean_duration = 180.0; p.rate_M = PM.N_MAT_STAGES / 180.0 if hasattr(PM, 'N_MAT_STAGES') else 6 / 180.0
    if variant in ('sig_lit', 'all_lit'): p.sigma = np.array(SIG_LIT)
    if variant == 'sig_none': p.sigma = np.ones(4)
    if variant in ('sym_lit', 'all_lit'): spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=list(LIT_ORDER))
    if variant == 'sym_flat': spec = dict(p_age={'<6m': 0.3, '6-11m': 0.3, '12plus': 0.3}, order_mult=[1.0, 1.0, 1.0])
    return p, spec


def _run(task):
    site, grp, seed, variant, m, scen, ridge = task; S = SITES[site]
    p = R0.make_params(ridge['bp'], S['birth'], S['death'], m); p, spec = apply(variant, p, ridge['spec']); lay = PM.Layout(S['doses'], '9mo'); n = lay.n_doses
    rec = dict(site=site, grp=grp, seed=seed, variant=variant, m=m, scen=scen, mat_mean_d=p.mat_mean_duration)
    if scen == 'ref':
        sol, vp = PM.simulate(lay, p, 0.0, 0.0, 0.0); rec.update(ages(sol, vp, spec))
    else:
        pU = PM.course_to_per_dose(T, R0.M_FIX, p.mat_mean_duration, S['doses'])
        if pU is None: rec['infeasible'] = True; return rec
        boost = scen == 'boost'
        sol, vp = PM.simulate(lay, p, pU, R0.M_FIX * pU, COV, pb=BT if boost else 0.0, pMb=R0.M_FIX * BT if boost else 0.0, booster_coverage=X138.bcov_vec('blind', n, S['mcv1']) if boost else 0.0)
    s = PM.summarize(sol, vp, spec); rec.update(pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp']); return rec


def key(d): return (d['site'], d['grp'], d['seed'], d['variant'], d['m'], d['scen'])


if __name__ == '__main__':
    raw = OUT / 'raw_results.jsonl'; Rg = {k: v for k, v in X138.load().items() if (k[0], k[1]) in WIN}; tasks = []
    for (s, g, sd), r in Rg.items():
        for v in VARIANTS:
            for m in MULTS:
                for sc in ('ref', 'primary', 'boost'): tasks.append((s, g, sd, v, m, sc, r))
    done = {key(json.loads(l)) for l in raw.open()} if raw.exists() else set(); todo = [t for t in tasks if t[:6] not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', mp.cpu_count()))) as pool, raw.open('a') as f:
        for i, res in enumerate(pool.imap_unordered(_run, todo, chunksize=2)):
            f.write(json.dumps(res) + '\n')
            if i % 100 == 0: f.flush(); print(f'  {i}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
