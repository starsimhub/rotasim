"""Exp 181: exp177's population booster forecast (exp177/run.py imported as a module) on posterior draws of the exp180 India cohort MCMC. Env: PRIOR (flat|litprior, default flat), NDRAW (default 60), SEED, SCEN, TRAJS (default fast,slow,none), KMAX (default 0.5), PERDOSE/BT (take 1 ceiling), WORKERS, MFIX."""
import os, sys, json, time, pathlib, importlib.util
os.environ.setdefault('KMAX', '0.5')
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
_sp = importlib.util.spec_from_file_location('run177', EXPS / '177_mexico_city_booster_headroom/run.py'); R = importlib.util.module_from_spec(_sp); sys.modules['run177'] = R; _sp.loader.exec_module(R)
NAMES = ['log_base_beta', 'sus_after_1', 'sus_r2', 'sus_r3', 'log_titer_median', 'titer_gsd', 'titer_half_life_days', 'hill_slope', 'maternal_efficacy', 'p_symp_order1', 'p_symp_order2', 'p_symp_order3plus']
PRIOR = os.environ.get('PRIOR', 'flat'); NDRAW = int(os.environ.get('NDRAW', 60))


def load():
    S = np.load(EXPS / f'180_india_cohort_mcmc/outputs/posterior_samples_{PRIOR}.npy'); rng = np.random.default_rng(int(os.environ.get('SEED', 1811))); idx = rng.choice(len(S), NDRAW, replace=False); out = {}
    for k, i in enumerate(idx):
        bp = dict(zip(NAMES, [float(v) for v in S[i][:12]])); spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
        out[('india', f'post_{PRIOR}', k)] = dict(bp=bp, spec=spec, sample_index=int(i), course_take_sampled=float(S[i][12]))
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    raw = HERE / 'outputs' / f"raw_{os.environ.get('SCEN', 'post_' + PRIOR)}.jsonl"; Rg = load()
    json.dump({f'{k[1]}_{k[2]}': dict(sample_index=v['sample_index'], bp=v['bp']) for k, v in Rg.items()}, open(HERE / f'outputs/draws_{PRIOR}.json', 'w'))
    tasks = [(s, g, sd, r, 'A' if tj == 'none' else 'B', None, T, tj) for tj in os.environ.get('TRAJS', 'fast,slow,none').split(',') for T in R.TAKES for (s, g, sd), r in Rg.items()]
    done = set()
    if raw.exists():
        for l in open(raw):
            r = json.loads(l)
            if r['kind'] == 'done' or r.get('infeasible'): done.add((r['site'], r['grp'], r['seed'], r['traj'], r['take']))
    todo = [t for t in tasks if (t[0], t[1], t[2], t[7], t[6]) not in done]; print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', 12))) as pool, raw.open('a') as f:
        for i, recs in enumerate(pool.imap_unordered(R.do_fit, todo, chunksize=1)):
            for r in recs: f.write(json.dumps(r) + '\n')
            f.flush(); print(f'  fit {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
