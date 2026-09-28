"""Exp 70 -- India: does forcing Q25/repeat_frac toward their real values
degrade the real IR-by-age fit? Mirrors exp69's constrained-sweep method but
pins the OTHER axis. Two sweeps:
  A) pin Q25 (age at which the survival curve S(age)=0.75) across a grid of
     target ages, keep the REAL IR-by-age (3 bins) + REAL repeat_frac terms.
  B) pin repeat_frac across a grid of target values, keep the REAL IR-by-age
     (3 bins) + REAL survival-curve likelihood term.

Reuses exp57's model_predict/IR_DATA/REPEAT_OBS/FIRSTINF/BOUNDS unchanged.
Same single-threaded-BLAS-env / real-script-not-`-c` requirements as exp69
(both confirmed necessary by direct reproduction there).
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
# NOTE: load exp57's run.py under a distinct module name (NOT "run") -- this
# file is ALSO named run.py, and run_one_point.py imports it as `import run`;
# a bare `import run as base` here collides with that outer import (Python's
# sys.modules only keys on the bare name "run"), causing a circular-import
# AttributeError on exp57's own module-level constants. Confirmed by direct
# reproduction on zebra.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('exp57_run', str(EXP57 / 'run.py'))
base = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(base)

OUT_DIR = HERE / 'outputs'
FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

DE_WORKERS = int(os.environ.get('DE_WORKERS', '-1'))
REAL_Q25 = 15.1
REAL_REPEAT = base.REPEAT_OBS / base.REPEAT_N  # 9/65 = 0.1385
Q25_GRID = [10.0, 12.0, 14.0, REAL_Q25, 17.0, 19.0, 22.0, 26.0, 30.0]
REPEAT_GRID = [0.03, 0.06, 0.09, round(REAL_REPEAT, 4), 0.18, 0.22, 0.28, 0.35, 0.45]
LAM_PIN_Q25 = 3000.0
LAM_PIN_RF = 3000.0

IR_TERMS = [('<6 m', '<6m'), ('6-11 m', '6-11m'), ('12-23 m', '12-23m')]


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


def real_ir_ll(pred):
    ll = 0.0
    for b, label in IR_TERMS:
        cases, PT = base.IR_DATA[b]
        lam = pred['ir_symp'][label] / 100.0 * PT
        if lam <= 0:
            return None
        ll += cases * np.log(lam) - lam
    return ll


def real_repeat_ll(pred):
    p_rep = min(max(pred['repeat_frac'], 1e-6), 1 - 1e-6)
    return base.REPEAT_OBS * np.log(p_rep) + (base.REPEAT_N - base.REPEAT_OBS) * np.log(1 - p_rep)


def real_survival_ll(pred):
    S = pred['S']
    ll = 0.0
    for a, ev in base.FIRSTINF:
        m = int(min(np.floor(a), 35))
        if ev == 1:
            ll += np.log(max(S[m] - S[m + 1], base.EPS))
        else:
            c = int(min(np.ceil(a), 36))
            ll += np.log(max(S[c], base.EPS))
    return ll


def neg_objective_pinQ25(x, target_age):
    pred = model_predict_safe(x)
    if pred is None:
        return 1e6
    ll_ir = real_ir_ll(pred)
    if ll_ir is None:
        return 1e6
    ll = ll_ir + real_repeat_ll(pred)
    s_at_target = float(np.interp(target_age, base.GRID, pred['S']))
    pin_penalty = LAM_PIN_Q25 * (s_at_target - 0.75) ** 2
    return -ll + pin_penalty


def neg_objective_pinRepeat(x, target_repeat):
    pred = model_predict_safe(x)
    if pred is None:
        return 1e6
    ll_ir = real_ir_ll(pred)
    if ll_ir is None:
        return 1e6
    ll = ll_ir + real_survival_ll(pred)
    pin_penalty = LAM_PIN_RF * (pred['repeat_frac'] - target_repeat) ** 2
    return -ll + pin_penalty


def achieved_q25_median(S):
    out = {}
    for q, label in [(0.75, 'q25'), (0.5, 'median')]:
        below = np.where(S <= q)[0]
        out[label] = float(base.GRID[below[0]]) if len(below) else float('nan')
    return out


def run_sweep(name, grid, sweep_key, raw_path):
    """Dispatches each grid point as its own OS subprocess (run_one_point.py)
    -- exp58's documented fix for looping differential_evolution(workers=N)
    calls inside one long-lived process, which exhausts zebra's open-file-
    descriptor limit (reproduced directly here on this sweep's 4th point,
    same failure mode/threshold as exp58's original finding)."""
    import subprocess

    def _load_done():
        if not raw_path.exists():
            return {}
        return {json.loads(l)['target']: json.loads(l) for l in raw_path.open()}

    done = _load_done()
    todo = [t for t in grid if t not in done]
    print(f"\n##### Sweep {name}: {len(done)}/{len(grid)} done, running {len(todo)} more #####")
    for target in todo:
        print(f"\n=== {name} target = {target} ===")
        subprocess.run([sys.executable, str(HERE / 'run_one_point.py'), sweep_key, str(target)], check=True)
    return _load_done()


def build_table(done_dict):
    rows = sorted(done_dict.values(), key=lambda r: r['target'])
    tab = []
    for r in rows:
        d = dict(target=r['target'], achieved_6m=r['achieved']['ir_symp']['<6m'],
                  achieved_611m=r['achieved']['ir_symp']['6-11m'],
                  achieved_1223m=r['achieved']['ir_symp']['12-23m'],
                  repeat_frac=r['achieved']['repeat_frac'], q25=r['achieved']['q25'])
        d.update(r['best_params'])
        tab.append(d)
    return pd.DataFrame(tab)


if __name__ == '__main__':
    done_q25 = run_sweep('Q25', Q25_GRID, 'q25', OUT_DIR / 'q25_raw.jsonl')
    done_rf = run_sweep('repeat_frac', REPEAT_GRID, 'repeatfrac', OUT_DIR / 'repeatfrac_raw.jsonl')

    df_q25 = build_table(done_q25); df_q25.to_csv(OUT_DIR / 'q25_sweep_summary.csv', index=False)
    df_rf = build_table(done_rf); df_rf.to_csv(OUT_DIR / 'repeatfrac_sweep_summary.csv', index=False)
    print(f"\nSaved outputs/q25_sweep_summary.csv ({len(df_q25)} rows)")
    print(df_q25[['target', 'achieved_6m', 'achieved_611m', 'achieved_1223m', 'repeat_frac', 'q25']].to_string(index=False))
    print(f"\nSaved outputs/repeatfrac_sweep_summary.csv ({len(df_rf)} rows)")
    print(df_rf[['target', 'achieved_6m', 'achieved_611m', 'achieved_1223m', 'repeat_frac', 'q25']].to_string(index=False))

    # ---- Figure 1: does IR-by-age degrade as Q25/repeat_frac are pinned toward real? ----
    REAL_IR = {'<6m': base.IR_DATA['<6 m'][0] / base.IR_DATA['<6 m'][1] * 100,
               '6-11m': base.IR_DATA['6-11 m'][0] / base.IR_DATA['6-11 m'][1] * 100,
               '12-23m': base.IR_DATA['12-23 m'][0] / base.IR_DATA['12-23 m'][1] * 100}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=False)
    for row_i, (df, xcol, xlabel, real_x) in enumerate([
            (df_q25, 'target', 'target Q25 (mo)', REAL_Q25),
            (df_rf, 'target', 'target repeat_frac', REAL_REPEAT)]):
        for col_i, (ycol, ylabel, real_y) in enumerate([
                ('achieved_6m', 'IR <6m', REAL_IR['<6m']),
                ('achieved_611m', 'IR 6-11m', REAL_IR['6-11m']),
                ('achieved_1223m', 'IR 12-23m', REAL_IR['12-23m'])]):
            ax = axes[row_i, col_i]
            ax.plot(df[xcol], df[ycol], 'o-', color='tab:purple')
            ax.axvline(real_x, color='red', ls='--', lw=1, alpha=0.7)
            ax.axhline(real_y, color='red', ls=':', lw=1, alpha=0.7)
            ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    plt.suptitle('Exp 70: IR-by-age vs. pinned Q25 (top row) / pinned repeat_frac (bottom row)\n'
                 '(red dashed = real target on each axis)', y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'ir_vs_pinned_targets.png', dpi=140, bbox_inches='tight')
    print("Saved figures/ir_vs_pinned_targets.png")

    # ---- Figure 2: parameter attribution, both sweeps ----
    param_names = base.PARAM_NAMES
    for df, tag, xlabel in [(df_q25, 'q25', 'target Q25 (mo)'), (df_rf, 'repeatfrac', 'target repeat_frac')]:
        fig2, axes2 = plt.subplots(3, 4, figsize=(16, 11))
        for ax, pname in zip(axes2.flat, param_names):
            ax.plot(df['target'], df[pname], 'o-', color='tab:green')
            ax.set_title(pname, fontsize=10)
            ax.set_xlabel(xlabel)
        plt.suptitle(f"Exp 70: parameter values along the {tag} sweep", y=1.01)
        plt.tight_layout()
        plt.savefig(FIG_DIR / f'parameter_attribution_{tag}.png', dpi=140, bbox_inches='tight')
        print(f"Saved figures/parameter_attribution_{tag}.png")
