"""Exp 177: direct VE of the exp156 Mexico City cohort fits over age 4.4-12 months (15 d after dose 2 at 2 and 4 months to 1 year) as a function of course take, against Salinas 2005 (RIX4414 efficacy against any rotavirus gastroenteritis 70%, CI 46-84). Output outputs/anchor_ve_by_take.csv, anchor_summary.txt, figures/anchor_ve.png. Env WORKERS."""
import os, sys, json, pathlib, time
import numpy as np
import multiprocessing as mp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
sys.path.insert(0, str(EXPS / '163_counterfactual_ve'))
import cf_ve as F
F.RATES['mexico'] = (26.8, 5.81); F.M_FIX = float(os.environ.get('MFIX', F.M_FIX)); MTAG = os.environ.get('MFIX', 'default'); DOSES = [60.0, 120.0]; WIN = (4.44, 12.0); TAKES = [float(v) for v in os.environ.get('ATAKES', '0.4,0.5,0.6,0.7,0.8,0.9,1.0').split(',')]


def fits():
    out = []
    for model in ('agebinned', 'infnum'):
        for prior in os.environ.get('PRIORS', 'noprior,prior').split(','):
            for l in open(EXPS / f'156_mexico_city_cohort_fit/outputs/fits_mexico_{model}_{prior}.jsonl'):
                r = json.loads(l); bp = r['best_params']
                spec = dict(p_age={'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'], '12plus': bp['p_symp_age_12plus']}, order_mult=[1.0, 1.0, 1.0]) if model == 'agebinned' else dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
                out.append((model, prior, r['seed'], bp, spec))
    return out


def one(task):
    (model, prior, seed, bp, spec), T = task; t0 = time.time()
    res = F.solve_arms(bp, spec, 'mexico', T, DOSES)
    if not res.get('feasible'): return dict(model=model, prior=prior, seed=seed, T=T, feasible=False)
    m = F.measures(res, windows=[], extra_windows=[WIN])['windows'][f'{WIN[0]}-{WIN[1]}']
    return dict(model=model, prior=prior, seed=seed, T=T, feasible=True, pU=res['pU'], mat=res['mat'], ve_det=m['ve_det'], ve_sev=m['ve_sev'], ve_all=m['ve_all'], wall=time.time() - t0)


if __name__ == '__main__':
    tasks = [(f, T) for f in fits() for T in TAKES]; print(len(tasks), 'tasks', flush=True); rows = []
    with mp.get_context('spawn').Pool(int(os.environ.get('WORKERS', 6))) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=1)): rows.append(r); print(i + 1, flush=True)
    (HERE / f'outputs/anchor_ve_by_take_m{MTAG}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
