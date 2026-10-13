"""Exp 89 orchestrator -- runs both `run_one_seed_age_binned.py <seed>` and
`run_one_seed_infnum.py <seed>` as fresh OS processes per seed (sequentially;
each already saturates all cores via workers=-1), same pattern as
exp58/59/60/61/64/65/74. Same 6 seeds as exp64/65, for direct comparability.
"""
import pathlib, subprocess, sys, time, json

HERE = pathlib.Path(__file__).resolve().parent
SEEDS = [20260817, 1, 2, 3, 4, 5]

WORKERS = {
    'age_binned': HERE / 'run_one_seed_age_binned.py',
    'infnum': HERE / 'run_one_seed_infnum.py',
}

if __name__ == '__main__':
    for model_name, worker in WORKERS.items():
        runs_file = HERE / 'outputs' / f'seed_runs_{model_name}.jsonl'
        done = set()
        if runs_file.exists():
            done = {json.loads(l)['seed'] for l in runs_file.open()}
            print(f"[{model_name}] Resuming: seeds already completed = {sorted(done)}")

        for seed in SEEDS:
            if seed in done:
                print(f"[{model_name}] seed {seed}: already in {runs_file.name}, skipping")
                continue
            t0 = time.time()
            r = subprocess.run([sys.executable, str(worker), str(seed)])
            dt = time.time() - t0
            if r.returncode != 0:
                print(f"\n!!! [{model_name}] seed {seed} FAILED (rc={r.returncode}) after {dt:.0f}s -- continuing")
            else:
                print(f"\n[{model_name}] seed {seed} subprocess finished cleanly [{dt:.0f}s]")

    print("\nAll seeds attempted for both models.")
