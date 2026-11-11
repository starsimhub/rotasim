"""Exp 126: exp117's Malawi impact and booster grid (unchanged) run on 32 ridges: exp114 fits (detailed Malawi data) vs exp124 fits (pooled Hasso curve), 4 structures each, m = 0.43.
Ridge groups: detailed_ve|detailed_shape|hasso_shape x structure. 2-dose Rotarix at 6/10 wk, course take sweep (headline 0.6).
Uses exp106's pop_model_hist (vector booster coverage; reduces to exp103's scalar case). Booster take 0.85, single dose.
Booster rules at MCV1 0.89 (exp105/106): blind / anydose / series; plus 'primcov' = booster coverage equal to primary coverage (exp103).
Unvaccinated reference = same layout at coverage 0. Resumable; spawn pool (WORKERS env); BLAS pinned to 1.  Usage: python run.py [smoke]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, time, importlib.util
import numpy as np
import multiprocessing as mp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
E103 = EXPS / '103_population_impact_booster_maternal_ridges'; E106 = EXPS / '106_history_dependent_booster'
sys.path.insert(0, str(E106)); sys.path.insert(0, str(E103))
import pop_model_hist as PM
_s = importlib.util.spec_from_file_location('exp103_run', E103 / 'run.py'); R0 = importlib.util.module_from_spec(_s); _s.loader.exec_module(R0)
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
MCV1 = 0.89; BT = 0.85; DOSES = [42.0, 70.0]; BIRTH, DEATH = 35, 8
TAKES = R0.TAKES; FOIS = R0.FOIS; COVS = [0.40, 0.664, 0.85, 0.89]; BCOVS = [0.664, 0.89]; SCEN = ['primcov', 'blind', 'anydose', 'series']


def load():
    """Ridges: exp114 fits (QEH Malawi detail; ve = shape + Madhi VE anchor, shape = shape only; seeds 31-33) and exp124 fits (pooled Hasso Malawi curve, shape only; seeds 111-112); 4 structures each."""
    out = {}
    for src, path in (('detailed_ve', EXPS / '114_malawi_model_comparison_wide_beta/outputs/fits_{m}_ve.jsonl'),
                      ('detailed_shape', EXPS / '114_malawi_model_comparison_wide_beta/outputs/fits_{m}_shape.jsonl'),
                      ('hasso_shape', EXPS / '124_hasso_hospital_age_by_site/outputs/fits_malawi_{m}_shape.jsonl')):
        for m in ('infage', 'agebinned', 'infnum', 'mono'):
            for l in open(str(path).format(m=m)):
                r = json.loads(l)
                out[(f'{src}|{m}', r['seed'])] = dict(bp=r['best_params'], spec=dict(p_age=r['p_symp_age'], order_mult=r['order_mult']), r2=r['order_mult'][1], logL=r['joint_logL'], ve_fit=r['ve'])
    return out


def bcov_vec(scen, n, cov):
    v = np.zeros(n + 1)
    if scen == 'primcov': v[:] = cov
    elif scen == 'blind': v[:] = MCV1
    elif scen == 'anydose': v[1:] = MCV1
    elif scen == 'series': v[n] = MCV1
    return v


def _run(task):
    kind, grp, seed, foi, timing, cov, T, scen, ridge = task
    p = R0.make_params(ridge['bp'], BIRTH, DEATH, foi); lay = PM.Layout(DOSES, timing); n = lay.n_doses
    rec = dict(kind=kind, site='malawi', grp=grp, seed=seed, foi=foi, timing=timing, cov=cov, T=T, scen=scen, r2=ridge['r2'], mat_mean_d=p.mat_mean_duration)
    pU = 0.0 if cov == 0.0 else PM.course_to_per_dose(T, R0.M_FIX, p.mat_mean_duration, DOSES)
    if pU is None: rec['infeasible'] = True; return rec
    rec['pU'] = pU; boost = scen != 'none'
    sol, vp = PM.simulate(lay, p, pU, R0.M_FIX * pU, cov, pb=BT if boost else 0.0, pMb=R0.M_FIX * BT if boost else 0.0,
                          booster_coverage=bcov_vec(scen, n, cov) if boost else 0.0)
    s = PM.summarize(sol, vp, ridge['spec']); rec.update(n=s['n'], pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp'])
    return rec


def key(d): return (d['kind'], d['grp'], d['seed'], round(d['foi'], 4), d['timing'], round(d['cov'], 4), round(d['T'], 6), d['scen'])


def build(Rg):
    tasks = []
    for (grp, seed), r in Rg.items():
        for timing in ('6mo', '9mo'):
            for foi in (FOIS if timing == '6mo' else [1.0]): tasks.append(('ref', grp, seed, foi, timing, 0.0, 0.0, 'none', r))
        for foi in FOIS:
            for cov in COVS:
                for T in TAKES: tasks.append(('impact', grp, seed, foi, '6mo', cov, T, 'none', r))
        for timing in ('6mo', '9mo'):
            for cov in BCOVS:
                tasks.append(('boost', grp, seed, 1.0, timing, cov, 0.6, 'none', r))
                for sc in SCEN: tasks.append(('boost', grp, seed, 1.0, timing, cov, 0.6, sc, r))
    return tasks


if __name__ == '__main__':
    smoke = len(sys.argv) > 1 and sys.argv[1] == 'smoke'
    raw = OUT / ('raw_smoke.jsonl' if smoke else 'raw_results.jsonl'); Rg = load()
    tasks = build(Rg)
    if smoke: tasks = [t for t in tasks if t[1] == 'x' and t[2] == 11][:10]
    done = {key(json.loads(l)) for l in raw.open()} if raw.exists() else set()
    todo = [t for t in tasks if key(dict(kind=t[0], grp=t[1], seed=t[2], foi=t[3], timing=t[4], cov=t[5], T=t[6], scen=t[7])) not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', mp.cpu_count()))) as pool, raw.open('a') as f:
        for i, res in enumerate(pool.imap_unordered(_run, todo, chunksize=1)):
            f.write(json.dumps(res) + '\n'); f.flush()
            if (i + 1) % 200 == 0 or i + 1 == len(todo): print(f'  {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
