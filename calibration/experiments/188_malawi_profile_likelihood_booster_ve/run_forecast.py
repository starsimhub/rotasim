"""Exp 188 (Malawi): exp179 S0 / pin B baseline forecast (= exp176 Malawi)'s booster forecast on each profile refit (outputs/profile_fits.jsonl). Env: TRAJS, WORKERS, KMAX."""
import os, sys, json, time, pathlib, importlib.util
os.environ.setdefault('KMAX', '0.5')
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; os.environ.setdefault('SCHED', 'S0'); os.environ.setdefault('PIN', 'B')
_sp = importlib.util.spec_from_file_location('run179', EXPS / '179_malawi_neonatal_dose/run.py'); R = importlib.util.module_from_spec(_sp); sys.modules['run179'] = R; _sp.loader.exec_module(R)
NAMES = ['log_base_beta', 'sus_after_1', 'sus_r2', 'sus_r3', 'log_titer_median', 'titer_gsd', 'titer_half_life_days', 'hill_slope', 'maternal_efficacy', 'p_symp_order1', 'p_symp_order2', 'p_symp_order3plus']


def load():
    out = {}
    for k, l in enumerate(open(HERE / 'outputs/profile_fits.jsonl')):
        r = json.loads(l); bp = dict(zip(NAMES, r['x'][:12])); spec = dict(p_age=r['p_symp_age'], order_mult=r['order_mult'])
        out[('malawi', f"mw_{r['param']}_{r['grid_index']}", k)] = dict(bp=bp, spec=spec)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    raw = HERE / 'outputs/raw_profile.jsonl'; Rg = load()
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
