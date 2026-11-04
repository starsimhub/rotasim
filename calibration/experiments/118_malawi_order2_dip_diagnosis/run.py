"""Exp 118 orchestrator: one shard of the dip-diagnosis grid, one fresh OS process per fit. Resumable.  Usage: run.py <shard> <n_shards>"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
R2 = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]; SEED = 51
TASKS = [(r2, br) for r2 in R2 for br in ('A', 'B')] + [(0.25, 'C')]

if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    for i, (r2, br) in enumerate(TASKS):
        if i % n != shard: continue
        f = HERE / 'outputs' / 'dip_fits.jsonl'
        if f.exists() and any((r['symp_r2'], r['branch']) == (r2, br) for r in map(json.loads, f.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_profile.py'), str(r2), br, str(SEED)]).returncode
        print(f'[r2={r2} branch {br}] rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Shard {shard} done.')
