"""Exp 101 orchestrator for ONE model: both modes x 6 seeds at fixed m, one fresh OS process per fit. Resumable.
Usage: run.py <model> [m]   (run one tmux session per model so the three models run concurrently)"""
import pathlib, subprocess, sys, time, json

HERE = pathlib.Path(__file__).resolve().parent
SEEDS = [20260817, 1, 2, 3, 4, 5]

if __name__ == '__main__':
    model = sys.argv[1]; m = float(sys.argv[2]) if len(sys.argv) > 2 else 0.43
    tag = f"m{int(round(m * 100)):03d}"
    for mode in ('shape', 've'):
        f = HERE / 'outputs' / f'seed_runs_{model}_{mode}_{tag}.jsonl'
        done = {json.loads(l)['seed'] for l in f.open()} if f.exists() else set()
        for seed in SEEDS:
            if seed in done:
                continue
            t0 = time.time()
            rc = subprocess.run([sys.executable, str(HERE / 'run_one_seed.py'), model, mode, str(seed), str(m)]).returncode
            print(f"[{model} {mode} {tag}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]", flush=True)
    print(f"All {model} fits attempted.")
