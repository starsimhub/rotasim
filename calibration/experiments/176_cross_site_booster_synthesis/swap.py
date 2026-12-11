"""Exp 176 part C: natural-immunity swap. For recipient Hasso infnum fits (India, Bangladesh: hasso_shape|infnum; Malawi: hasso_its|infnum), replace sus_after_1, sus_r2, sus_r3 with those of a donor fit (other sites, and the other seed of the same site as a within-site control),
re-solve base_beta so the unvaccinated under-2 symptomatic incidence at the 2022 steady state equals the recipient's own, then run the exp176 forecast (course take 0.6, booster 2035, fast and none decline, k searched on 0 to 0.5). Output outputs/raw_swap.jsonl. Env: WORKERS, SWAP (sus | sus_titer)."""
import os, sys, json, time, itertools
import numpy as np
import multiprocessing as mp
from scipy.optimize import minimize_scalar
import importlib.util, pathlib
_sp = importlib.util.spec_from_file_location('run176', pathlib.Path(__file__).resolve().parent / 'run.py'); R = importlib.util.module_from_spec(_sp); sys.modules['run176'] = R; _sp.loader.exec_module(R)
HERE = R.HERE; OUT = R.OUT
FAM = {'india': 'hasso_shape|infnum', 'bangladesh': 'hasso_shape|infnum', 'malawi': 'hasso_its|infnum'}
SWAP = os.environ.get('SWAP', 'sus')
KEYS = dict(sus=['sus_after_1', 'sus_r2', 'sus_r3'], sus_titer=['sus_after_1', 'sus_r2', 'sus_r3', 'log_titer_median', 'titer_gsd', 'titer_half_life_days', 'hill_slope'])[SWAP]


def inc0_of(ridge, S, lay):
    y_u, vp = R.steady(ridge, S, lay, 1.0, 0.0); return R.snap(y_u, vp, ridge['spec'])['inc_lt2']


def task_fn(task):
    site, grp, seed, rec, donor, traj = task; S = dict(R.SITES[site]); lay = R.PM.Layout(S['doses'], '9mo')
    if donor is None: ridge = rec['ridge']
    else:
        bp = dict(rec['ridge']['bp']); bp.update({k: rec['donor_bp'][k] for k in KEYS}); ridge = dict(bp=bp, spec=rec['ridge']['spec'])
        tgt = inc0_of(rec['ridge'], S, lay); t0 = time.time()
        def f(lb):
            bp2 = dict(bp); bp2['log_base_beta'] = lb; return (np.log(max(inc0_of(dict(bp=bp2, spec=ridge['spec']), S, lay), 1e-12)) - np.log(tgt)) ** 2
        res = minimize_scalar(f, bounds=(np.log(0.05), np.log(60.0)), method='bounded', options=dict(xatol=2e-3)); bp['log_base_beta'] = float(res.x); ridge = dict(bp=bp, spec=ridge['spec'])
    tag = f'swap{SWAP}|from {donor[0]} {donor[1]} {donor[2]}' if donor else 'own'
    out = R.do_fit((site, f'{tag}|{grp}', seed, ridge, 'A' if traj == 'none' else 'B', None, 0.6, traj))
    for r in out: r['donor'] = None if donor is None else list(donor); r['recv'] = [site, grp, seed]
    if donor is not None: out.append(dict(kind='match', recv=[site, grp, seed], donor=list(donor), traj=traj, beta=float(np.exp(res.x)), beta_own=float(np.exp(rec['ridge']['bp']['log_base_beta'])), match_err=float(res.fun)))
    return out


if __name__ == '__main__':
    L = R.load(); fits = {k: v for k, v in L.items() if k[1] == FAM[k[0]]}; raw = OUT / f'raw_swap_{SWAP}.jsonl'; tasks = []
    for k, ridge in fits.items():
        for traj in ('fast', 'none'):
            tasks.append((k[0], k[1], k[2], dict(ridge=ridge), None, traj))
            for d, dr in fits.items():
                if d != k: tasks.append((k[0], k[1], k[2], dict(ridge=ridge, donor_bp=dr['bp']), d, traj))
    print(f'{len(tasks)} tasks', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(int(os.environ.get('WORKERS', 12))) as pool, raw.open('a') as f:
        for i, recs in enumerate(pool.imap_unordered(task_fn, tasks, chunksize=1)):
            for r in recs: f.write(json.dumps(r) + '\n')
            f.flush(); print(f'  {i + 1}/{len(tasks)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
