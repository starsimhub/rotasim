"""Exp 102 orchestrator for ONE site/model: 6 seeds, one fresh OS process per fit, resumable.
Usage: run.py bd_age_binned | bd_infnum | india_tn | india_nair | india_chaud | bd_age_binned_freetake | bd_infnum_freetake   (one tmux session each)"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
SEEDS = [20260817, 1, 2, 3, 4, 5]
if __name__ == '__main__':
    key = sys.argv[1]
    if key.endswith('_freetake'):
        script, args, f = 'run_one_seed_' + key + '.py', [], HERE / 'outputs' / f'seed_runs_{key}.jsonl'
    elif key.startswith('bd_'):
        script, args, f = 'run_one_seed_' + key + '.py', [], HERE / 'outputs' / f'seed_runs_{key}_m043.jsonl'
    else:
        anchor = key.split('_', 1)[1]
        script, args, f = 'run_one_seed_india.py', [anchor], HERE / 'outputs' / f'seed_runs_india_{anchor}_m043.jsonl'
    done = {json.loads(l)['seed'] for l in f.open()} if f.exists() else set()
    for seed in SEEDS:
        if seed in done:
            continue
        t0 = time.time()
        rc = subprocess.run([sys.executable, str(HERE / script)] + args + [str(seed)]).returncode
        print(f"[{key}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]", flush=True)
    print(f"All {key} fits attempted.")
