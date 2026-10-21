"""Exp 100 orchestrator: both modes x 6 seeds, one fresh OS process per fit
(avoids exp58's fd-exhaustion from looping DE in one process). Resumable."""
import pathlib, subprocess, sys, time, json

HERE = pathlib.Path(__file__).resolve().parent
SEEDS = [20260817, 1, 2, 3, 4, 5]

if __name__ == '__main__':
    for mode in ('shape', 've'):
        f = HERE / 'outputs' / f'seed_runs_{mode}.jsonl'
        done = {json.loads(l)['seed'] for l in f.open()} if f.exists() else set()
        for seed in SEEDS:
            if seed in done:
                continue
            t0 = time.time()
            rc = subprocess.run([sys.executable, str(HERE / 'run_one_seed.py'), mode, str(seed)]).returncode
            print(f"[{mode}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]", flush=True)
    print("All fits attempted.")
