"""Exp 69 -- India: map the <6m/6-11m Pareto frontier via a constrained sweep
(exp57's own suggested next step), and attribute which of the 12 free
parameters actually drive the tension vs. which are unidentified for an
unrelated reason (the sus_r2/sus_r3 ridge tied to the 36m+ bin). See README.md.

Reuses exp57's model_predict/IR_DATA/REPEAT_OBS/FIRSTINF/BOUNDS unchanged; the
only new piece is the constrained objective (composite_logL_pin6m below),
which replaces the real <6m Poisson term with a strong quadratic pin toward
each grid target, while scoring everything else (6-11m, 12-23m, repeat_frac,
first-infection survival) against the REAL data exactly as exp57 does.

MUST set single-threaded BLAS env vars before numpy is imported (exp63's
documented gotcha) -- differential_evolution(workers=-1) forks/spawns a pool
whose first large BLAS op can deadlock post-fork without this. Must also run
as a real script (`python3 run.py`), not `python3 -c ...` -- spawned workers
re-import __main__, which only works cleanly against a real file on disk
(confirmed by direct reproduction: the -c form hangs indefinitely on a
pickling/import handshake that a real script does not hit).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys, pathlib, json, time, signal
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution

HERE = pathlib.Path(__file__).resolve().parent
EXP57 = HERE.parents[0] / '57_india_ode_direct_fit'
sys.path.insert(0, str(EXP57.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(EXP57.parents[0] / '55_india_age_structured_ode'))
sys.path.insert(0, str(EXP57))
import run as base  # exp57's run.py: model_predict, IR_DATA, REPEAT_OBS/N, FIRSTINF, BOUNDS, PARAM_NAMES, EPS

OUT_DIR = HERE / 'outputs'
FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

DE_WORKERS = int(os.environ.get('DE_WORKERS', '-1'))  # cap via env var on shared VMs; -1 = all local cores

REAL_TARGET_6M = base.IR_DATA['<6 m'][0] / base.IR_DATA['<6 m'][1] * 100  # 0.396
REAL_TARGET_611M = base.IR_DATA['6-11 m'][0] / base.IR_DATA['6-11 m'][1] * 100  # 1.706
GRID_TARGETS = [0.10, 0.20, 0.30, round(REAL_TARGET_6M, 3), 0.50, 0.65, 0.80, 1.00, 1.30]
LAM_PIN = 3000.0


def _alarm_handler(signum, frame):
    raise base._EvalTimeout(f"model_predict exceeded {base.EVAL_TIMEOUT_S}s")


def model_predict_safe(x):
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, base.EVAL_TIMEOUT_S)
    try:
        return base.model_predict(x)
    except Exception:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


def neg_objective_pin6m(x, target_6m):
    pred = model_predict_safe(x)
    if pred is None:
        return 1e6
    ll = 0.0
    for b, label in [('6-11 m', '6-11m'), ('12-23 m', '12-23m')]:
        cases, PT = base.IR_DATA[b]
        lam = pred['ir_symp'][label] / 100.0 * PT
        if lam <= 0:
            return 1e6
        ll += cases * np.log(lam) - lam
    p_rep = min(max(pred['repeat_frac'], 1e-6), 1 - 1e-6)
    ll += base.REPEAT_OBS * np.log(p_rep) + (base.REPEAT_N - base.REPEAT_OBS) * np.log(1 - p_rep)
    S = pred['S']
    for a, ev in base.FIRSTINF:
        m = int(min(np.floor(a), 35))
        if ev == 1:
            ll += np.log(max(S[m] - S[m + 1], base.EPS))
        else:
            c = int(min(np.ceil(a), 36))
            ll += np.log(max(S[c], base.EPS))
    pin_penalty = LAM_PIN * (pred['ir_symp']['<6m'] - target_6m) ** 2
    return -ll + pin_penalty


RAW = OUT_DIR / 'frontier_raw.jsonl'


def _load_done():
    if not RAW.exists():
        return {}
    return {json.loads(l)['target_6m']: json.loads(l) for l in RAW.open()}


if __name__ == '__main__':
    done = _load_done()
    todo = [t for t in GRID_TARGETS if t not in done]
    print(f"Resuming: {len(done)}/{len(GRID_TARGETS)} grid points already done. "
          f"Running {len(todo)} more (real target ={REAL_TARGET_6M:.3f}).")

    for target in todo:
        t0 = time.time()
        print(f"\n=== target <6m IR = {target:.3f} ===")
        result = differential_evolution(neg_objective_pin6m, base.BOUNDS, args=(target,),
                                         maxiter=60, popsize=15, tol=1e-6,
                                         seed=20260924, workers=DE_WORKERS, updating='deferred', polish=True)
        pred = model_predict_safe(result.x)
        best = dict(zip(base.PARAM_NAMES, result.x))
        row = dict(target_6m=target, neg_obj=float(result.fun), nfev=result.nfev,
                   wall_s=time.time() - t0, best_params=best,
                   achieved=dict(ir_symp=pred['ir_symp'], repeat_frac=pred['repeat_frac']))
        # Q25/median age-at-first-detection from the survival curve
        S = pred['S']
        for q, label in [(0.75, 'q25'), (0.5, 'median')]:
            below = np.where(S <= q)[0]
            row['achieved'][label] = float(base.GRID[below[0]]) if len(below) else float('nan')
        with RAW.open('a') as f:
            f.write(json.dumps(row) + '\n')
        print(f"  achieved: <6m={pred['ir_symp']['<6m']:.3f} (target {target:.3f})  "
              f"6-11m={pred['ir_symp']['6-11m']:.3f}  12-23m={pred['ir_symp']['12-23m']:.3f}  "
              f"repeat_frac={pred['repeat_frac']:.3f}  Q25={row['achieved']['q25']:.1f}mo  "
              f"[{time.time()-t0:.0f}s, nfev={result.nfev}]")

    # ---- build summary table ----
    rows = sorted(_load_done().values(), key=lambda r: r['target_6m'])
    tab = []
    for r in rows:
        d = dict(target_6m=r['target_6m'], achieved_6m=r['achieved']['ir_symp']['<6m'],
                  achieved_611m=r['achieved']['ir_symp']['6-11m'],
                  achieved_1223m=r['achieved']['ir_symp']['12-23m'],
                  repeat_frac=r['achieved']['repeat_frac'], q25=r['achieved']['q25'])
        d.update(r['best_params'])
        tab.append(d)
    df = pd.DataFrame(tab)
    df.to_csv(OUT_DIR / 'frontier_summary.csv', index=False)
    print(f"\nSaved outputs/frontier_summary.csv ({len(df)} rows)")
    print(df[['target_6m', 'achieved_6m', 'achieved_611m', 'achieved_1223m', 'repeat_frac', 'q25']]
          .to_string(index=False))

    # ---- Figure 1: the frontier -- achieved <6m (pinned, ~=target) vs achieved 6-11m,
    # with the real MAL-ED data point marked ----
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(df['achieved_6m'], df['achieved_611m'], 'o-', color='tab:blue', label='achievable frontier')
    ax.plot(REAL_TARGET_6M, REAL_TARGET_611M, '*', color='red', markersize=20, label='real MAL-ED data', zorder=5)
    ax.set_xlabel('Achieved symptomatic IR, <6m (per 100 person-months)')
    ax.set_ylabel('Best achievable symptomatic IR, 6-11m (per 100 person-months)')
    ax.set_title("Exp 69: India's <6m/6-11m Pareto frontier\n(constrained sweep, pin <6m, freely re-optimize everything else)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'pareto_frontier.png', dpi=140, bbox_inches='tight')
    print("Saved figures/pareto_frontier.png")

    # ---- Figure 2: parameter attribution -- each of the 12 params vs frontier position ----
    param_names = base.PARAM_NAMES
    fig2, axes2 = plt.subplots(3, 4, figsize=(16, 11))
    for ax, pname in zip(axes2.flat, param_names):
        ax.plot(df['target_6m'], df[pname], 'o-', color='tab:green')
        ax.axvline(REAL_TARGET_6M, color='red', ls='--', lw=1, alpha=0.7)
        ax.set_title(pname, fontsize=10)
        ax.set_xlabel('target <6m IR')
    plt.suptitle("Exp 69: parameter values along the <6m/6-11m frontier\n"
                 "(flat = not part of this tension; red dashed = real data's <6m value)", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'parameter_attribution.png', dpi=140, bbox_inches='tight')
    print("Saved figures/parameter_attribution.png")
