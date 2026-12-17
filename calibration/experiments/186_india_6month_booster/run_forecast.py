"""Exp 186: exp181's booster forecast on the exp181 posterior draws with the booster at BTIME (6mo|9mo). Env: BTIME (default 6mo), TRAJS (default fast,mid,slow,none), WORKERS, KMAX."""
import os, sys, json, time, pathlib, importlib.util, types
os.environ.setdefault('KMAX', '0.5')
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; BTIME = os.environ.get('BTIME', '6mo')
src = (EXPS / '177_mexico_city_booster_headroom/run.py').read_text(); assert src.count("PM.Layout(S['doses'], '9mo')") == 2
src = src.replace("PM.Layout(S['doses'], '9mo')", f"PM.Layout(S['doses'], '{BTIME}')").replace('HERE = pathlib.Path(__file__).resolve().parent', f"HERE = pathlib.Path(r'{EXPS / '177_mexico_city_booster_headroom'}')")
R = types.ModuleType('run177'); R.__file__ = str(EXPS / '177_mexico_city_booster_headroom/run.py'); sys.modules['run177'] = R; exec(compile(src, R.__file__, 'exec'), R.__dict__)


def load():
    d = json.load(open(EXPS / '181_india_posterior_booster_forecast/outputs/draws_flat.json')); out = {}
    for k, (name, v) in enumerate(sorted(d.items(), key=lambda kv: int(kv[0].split('_')[-1]))):
        bp = v['bp']; spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
        out[('india', 'post_flat', int(name.split('_')[-1]))] = dict(bp=bp, spec=spec)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    raw = HERE / f'outputs/raw_{BTIME}.jsonl'; Rg = load()
    tasks = [(s, g, sd, r, 'A' if tj == 'none' else 'B', None, T, tj) for tj in os.environ.get('TRAJS', 'fast,mid,slow,none').split(',') for T in R.TAKES for (s, g, sd), r in Rg.items()]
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
