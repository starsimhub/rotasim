"""Exp 187 (Bangladesh): exp181's booster forecast on each profile refit (outputs/profile_fits.jsonl). Usage: run_forecast.py <fits file name in outputs/>. Env: TRAJS, WORKERS, KMAX."""
import os, sys, json, time, pathlib, importlib.util
os.environ.setdefault('KMAX', '0.5')
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
_sp = importlib.util.spec_from_file_location('run177', EXPS / '177_mexico_city_booster_headroom/run.py'); R = importlib.util.module_from_spec(_sp); sys.modules['run177'] = R; _sp.loader.exec_module(R)
NAMES = ['log_base_beta', 'sus_after_1', 'sus_r2', 'sus_r3', 'log_titer_median', 'titer_gsd', 'titer_half_life_days', 'hill_slope', 'maternal_efficacy', 'p_symp_order1', 'p_symp_order2', 'p_symp_order3plus']


def load():
    out = {}
    FITS = sys.argv[1]
    for k, l in enumerate(open(HERE / 'outputs' / FITS)):
        r = json.loads(l); bp = dict(zip(NAMES, r['x'][:12])); spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
        out[('bangladesh', f"b_{r['param']}_{r['grid_index']}_t{r['take']}", k)] = dict(bp=bp, spec=spec, take=r['take'])
    return out


def safe(t):
    try: return R.do_fit(t)
    except Exception as e: return [dict(site=t[0], grp=t[1], seed=t[2], traj=t[7], take=t[6], infeasible=True, error=repr(e)[:200])]


if __name__ == '__main__':
    import multiprocessing as mp
    raw = HERE / 'outputs' / ('raw_' + sys.argv[1]); Rg = load()
    tasks = [(s, g, sd, r, 'A' if tj == 'none' else 'B', None, r['take'], tj) for tj in os.environ.get('TRAJS', 'fast,slow,none').split(',') for (s, g, sd), r in Rg.items()]
    done = set()
    if raw.exists():
        for l in open(raw):
            r = json.loads(l)
            if r['kind'] == 'done' or r.get('infeasible'): done.add((r['site'], r['grp'], r['seed'], r['traj'], r['take']))
    todo = [t for t in tasks if (t[0], t[1], t[2], t[7], t[6]) not in done]; print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', 12))) as pool, raw.open('a') as f:
        for i, recs in enumerate(pool.imap_unordered(safe, todo, chunksize=1)):
            for r in recs: f.write(json.dumps(r) + '\n')
            f.flush(); print(f'  fit {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
