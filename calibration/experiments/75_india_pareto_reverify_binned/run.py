"""Exp 75 orchestrator -- dispatches each grid point (both sweeps) as its
own OS process via run_one_point.py (exp58/69's documented open-file-
descriptor fix, applied from the start this time).
"""
import pathlib, subprocess, sys, json

HERE = pathlib.Path(__file__).resolve().parent
WORKER = HERE / 'run_one_point.py'
OUT_DIR = HERE / 'outputs'; OUT_DIR.mkdir(exist_ok=True)

M6_GRID = [0.10, 0.20, 0.30, 0.396, 0.50, 0.65, 0.80, 1.00, 1.30]
REPEAT_GRID = [0.03, 0.06, 0.09, 0.1385, 0.18, 0.22, 0.28, 0.35, 0.45]


def _done(path):
    if not path.exists():
        return set()
    return {json.loads(l)['target'] for l in path.open()}


if __name__ == '__main__':
    for sweep, grid in [('m6', M6_GRID), ('repeatfrac', REPEAT_GRID)]:
        raw_path = OUT_DIR / f'{sweep}_raw.jsonl'
        done = _done(raw_path)
        todo = [t for t in grid if t not in done]
        print(f"\n##### Sweep {sweep}: {len(done)}/{len(grid)} done, running {len(todo)} more #####")
        for target in todo:
            print(f"\n=== {sweep} target = {target} ===")
            r = subprocess.run([sys.executable, str(WORKER), sweep, str(target)])
            if r.returncode != 0:
                print(f"!!! {sweep} target={target} FAILED (rc={r.returncode}) -- continuing")

    print("\nAll grid points attempted.")
