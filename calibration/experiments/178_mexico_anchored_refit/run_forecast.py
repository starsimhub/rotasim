"""Exp 178 forecast: exp177's Mexico City booster runner (exp177/run.py, imported as a module) with the exp178 anchored fits (outputs/fits_mexico_{model}_{prior}.jsonl, two seeds each) in place of the exp156 ridges. base_beta is re-matched to the cohort median age of first infection as in exp177. Env: MFIX (default 1.0), PERDOSE / BT (take 1 ceiling), SCEN (output tag), TRAJS, WORKERS."""
import os, sys, json, time, pathlib, importlib.util
os.environ.setdefault('MFIX', '1.0')
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
_sp = importlib.util.spec_from_file_location('run177', EXPS / '177_mexico_city_booster_headroom/run.py'); R = importlib.util.module_from_spec(_sp); sys.modules['run177'] = R; _sp.loader.exec_module(R)


def mexico_ridge(model, prior, i):
    r = [json.loads(l) for l in open(HERE / f"outputs/fits_mexico_{model}_{'prior' if prior else 'noprior'}.jsonl")][i]; bp = dict(r['best_params'])
    if model == 'agebinned': spec = dict(p_age={'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'], '12plus': bp['p_symp_age_12plus']}, order_mult=[1.0, 1.0, 1.0])
    else: spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
    return r['seed'], bp, spec


def load():
    from scipy.optimize import minimize_scalar
    import numpy as np
    S = dict(R.SITES['mexico']); lay = R.PM.Layout(S['doses'], '9mo'); out = {}
    for model in ('agebinned', 'infnum'):
        for prior in (False, True):
            for i in range(2):
                seed, bp, spec = mexico_ridge(model, prior, i)
                def med(lb):
                    b2 = dict(bp); b2['log_base_beta'] = lb; rg = dict(bp=b2, spec=spec); y, vp = R.steady(rg, S, lay, 1.0, 0.0); return R.ages(R._S(y), vp, spec)['med_first']
                res = minimize_scalar(lambda lb: (med(lb) - R.TARGET_MED_FIRST) ** 2, bounds=(np.log(0.03), np.log(0.4)), method='bounded', options=dict(xatol=1e-3)); bp['log_base_beta'] = float(res.x)
                out[('mexico', f"cohort_mx|{model}|{'prior' if prior else 'noprior'}", seed)] = dict(bp=bp, spec=spec, matched_med=float(med(res.x)), beta=float(np.exp(res.x)))
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    raw = HERE / 'outputs' / f"raw_{os.environ.get('SCEN', 'take06_m1')}.jsonl"; Rg = load()
    tasks = [(s, g, sd, r, 'A' if tj == 'none' else 'B', None, T, tj) for tj in os.environ.get('TRAJS', 'fast,mid,slow,none').split(',') for T in R.TAKES for (s, g, sd), r in Rg.items()]
    done = set()
    if raw.exists():
        for l in open(raw):
            r = json.loads(l)
            if r['kind'] == 'done' or r.get('infeasible'): done.add((r['site'], r['grp'], r['seed'], r['traj'], r['take']))
    todo = [t for t in tasks if (t[0], t[1], t[2], t[7], t[6]) not in done]; print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', 8))) as pool, raw.open('a') as f:
        for i, recs in enumerate(pool.imap_unordered(R.do_fit, todo, chunksize=1)):
            for r in recs: f.write(json.dumps(r) + '\n')
            f.flush(); print(f'  fit {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
