"""Exp 134 (copy of exp130 machinery): FOI sweep with natural history fixed. base_beta x FOI multiplier 0.25-2 on India ridges (Hasso agebinned, Hasso infnum, cohort TN age_binned); take 0.5/0.6; primary 0.664; boosters 6/9 mo. Exp 130 docstring follows:
Exp 130: India impact and booster grid (exp126/exp106 machinery) on the cohort-selected ridges (exp102 India TN and Nair age_binned fits, VE-constrained, fitted course take)
against the exp124 Hasso India fits (four structures, shape only). Site settings as exp103/106: 3-dose 6/10/14 wk, births 16 / deaths 7 per 1,000, primary coverage 0.664 and 0.85,
MCV1 0.97, booster take 0.85 (single dose, 6 or 9 months), m = 0.43. Takes: common pins 0.5 and 0.6 for every ridge, plus each exp102 ridge's own fitted take.
Resumable; spawn pool (WORKERS env); BLAS pinned to 1.  Usage: python run.py [smoke]"""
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
MCV1 = 0.97; BT = 0.85; DOSES = [42.0, 70.0, 98.0]; BIRTH, DEATH = 16, 7
TAKES = [0.4, 0.5, 0.6, 0.7, 0.8]; FOIS = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0]; COVS = [0.664, 0.85]; BCOVS = [0.664]; SCEN = ['primcov', 'blind', 'anydose', 'series']; BTAKES = [0.5, 0.6]


def load():
    """Ridges: exp102 India cohort fits (age_binned, TN and Nair VE anchors, 6 seeds each, fitted course take) and exp124 Hasso India fits (4 structures x 2 seeds)."""
    out = {}
    for (site, seed), r in R0.load_ridges().items():
        if site in ('india_tn', 'india_nair'):
            out[(f"cohort_{site.split('_')[1]}|age_binned", seed)] = dict(bp=r['bp'], spec=r['spec'], r2=1.0, logL=None, T_fit=round(float(r['T_fit']), 2))
    for m in ('infage', 'agebinned', 'infnum', 'mono'):
        for l in open(EXPS / f'124_hasso_hospital_age_by_site/outputs/fits_india_{m}_shape.jsonl'):
            r = json.loads(l); out[(f'hasso_shape|{m}', r['seed'])] = dict(bp=r['best_params'], spec=dict(p_age=r['p_symp_age'], order_mult=r['order_mult']), r2=r['order_mult'][1], logL=r['joint_logL'], T_fit=None)
    return {k: v for k, v in out.items() if k[0] in ('cohort_tn|age_binned', 'hasso_shape|agebinned', 'hasso_shape|infnum')}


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
    rec = dict(kind=kind, site='india', grp=grp, seed=seed, foi=foi, timing=timing, cov=cov, T=T, scen=scen, r2=ridge['r2'], mat_mean_d=p.mat_mean_duration)
    pU = 0.0 if cov == 0.0 else PM.course_to_per_dose(T, R0.M_FIX, p.mat_mean_duration, DOSES)
    if pU is None: rec['infeasible'] = True; return rec
    rec['pU'] = pU; boost = scen != 'none'
    sol, vp = PM.simulate(lay, p, pU, R0.M_FIX * pU, cov, pb=BT if boost else 0.0, pMb=R0.M_FIX * BT if boost else 0.0,
                          booster_coverage=bcov_vec(scen, n, cov) if boost else 0.0)
    s = PM.summarize(sol, vp, ridge['spec']); rec.update(n=s['n'], pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp'])
    return rec


def key(d): return (d['kind'], d['grp'], d['seed'], round(d['foi'], 4), d['timing'], round(d['cov'], 4), round(d['T'], 6), d['scen'])


def takes_of(ridge): return [0.5, 0.6]


def build(Rg):
    tasks = []
    for (grp, seed), r in Rg.items():
        for foi in FOIS:
            for timing in ('6mo', '9mo'): tasks.append(('ref', grp, seed, foi, timing, 0.0, 0.0, 'none', r))
            for T in takes_of(r):
                for timing in ('6mo', '9mo'):
                    tasks.append(('boost', grp, seed, foi, timing, 0.664, T, 'none', r))
                    for sc in SCEN: tasks.append(('boost', grp, seed, foi, timing, 0.664, T, sc, r))
    return tasks


if __name__ == '__main__':
    smoke = len(sys.argv) > 1 and sys.argv[1] == 'smoke'
    raw = OUT / ('raw_smoke.jsonl' if smoke else 'raw_results.jsonl'); Rg = load()
    tasks = build(Rg)
    if smoke: tasks = [t for t in tasks if t[1] == 'hasso_shape|infnum' and t[2] == 111][:10]
    done = {key(json.loads(l)) for l in raw.open()} if raw.exists() else set()
    todo = [t for t in tasks if key(dict(kind=t[0], grp=t[1], seed=t[2], foi=t[3], timing=t[4], cov=t[5], T=t[6], scen=t[7])) not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', mp.cpu_count()))) as pool, raw.open('a') as f:
        for i, res in enumerate(pool.imap_unordered(_run, todo, chunksize=1)):
            f.write(json.dumps(res) + '\n'); f.flush()
            if (i + 1) % 200 == 0 or i + 1 == len(todo): print(f'  {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
