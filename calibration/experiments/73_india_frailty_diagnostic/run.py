"""Exp 73 -- India: can a 2-class risk-heterogeneity ("frailty") mixture
reproduce the real data's 12-month drop-and-plateau, which exp72 showed
detection-model tuning cannot? See README.md.

Freezes the 12 transmission/immunity parameters AND the detection-model
constants at their real/literature values (exp71's baseline, not exp72's
fitted detection params -- isolates frailty's effect cleanly). Only 2 free
parameters: f_hi (high-risk population fraction) and RR (relative risk of
high- vs low-risk, mean-1-constrained so population-average susceptibility
is unchanged from the frozen homogeneous fit).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys, pathlib, json, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution

HERE = pathlib.Path(__file__).resolve().parent
EXP57 = HERE.parents[0] / '57_india_ode_direct_fit'
EXP71 = HERE.parents[0] / '71_india_recalibrate_wide_repeatfrac'
sys.path.insert(0, str(EXP57.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(EXP57.parents[0] / '55_india_age_structured_ode'))
sys.path.insert(0, str(EXP57))

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('exp57_run', str(EXP57 / 'run.py'))
exp57 = _ilu.module_from_spec(_spec)
sys.modules['exp57_run'] = exp57
_spec.loader.exec_module(exp57)

import cohort_model  # same already-loaded module exp57.run imported from; NOT monkeypatched here (real detection constants)

OUT_DIR = HERE / 'outputs'; FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

# ---- frozen core fit (exp71's best seed) ----
seeds = [json.loads(l) for l in open(EXP71 / 'outputs' / 'seed_runs.jsonl')]
BEST = max(seeds, key=lambda s: s['best_logL'])
X_FROZEN = [BEST['best_params'][k] for k in exp57.PARAM_NAMES]
print(f"Frozen core fit: seed {BEST['seed']}, logL={BEST['best_logL']:.2f}")

# ---- frozen homogeneous baseline (IR-by-age unaffected by frailty; real detection constants) ----
p_frozen, p_symp_age_frozen = exp57.params_from_vec(X_FROZEN)
sol_age = exp57.simulate_age(p_frozen, n_agents=40_000, years=60, n_eval=400)
Y = sol_age.y[:, -1].reshape(exp57.N_AGE_BINS, exp57.N_STATE)
N_total = Y.sum()
IS_total = Y[:, exp57.IDX_IS].sum(); IA_total = Y[:, exp57.IDX_IA].sum()
FOI_EQ = exp57.N_CONTACTS * p_frozen.base_beta * (IS_total + 0.1 * IA_total) / N_total

AGE_BIN_LABELS = ['<6m', '6-11m', '12-23m', '24-35m']
IR_SYMP_FROZEN = {}
for a, label in enumerate(AGE_BIN_LABELS):
    y = Y[a]; n_a = y.sum()
    s_weighted = float((p_frozen.sigma * y[exp57.IDX_S]).sum())
    incidence_per_day = FOI_EQ * s_weighted / n_a
    ps = (p_symp_age_frozen['<6m'] if label == '<6m' else
          p_symp_age_frozen['6-11m'] if label == '6-11m' else p_symp_age_frozen['12plus'])
    IR_SYMP_FROZEN[label] = incidence_per_day * (365.25 / 12.0) * 100 * ps * exp57.DET_SYMP

FRAILTY_NAMES = ['f_hi', 'RR']
FRAILTY_BOUNDS = [(0.05, 0.95), (1.5, 500.0)]


def run_one_class(sigma_k):
    cp = cohort_model.CohortParams(foi_eq=FOI_EQ, sigma=sigma_k,
                                    mat_mean_duration_days=p_frozen.mat_mean_duration,
                                    p_symp_age=p_symp_age_frozen)
    sol = cohort_model.simulate_cohort(cp, max_age_months=40, n_eval=600)
    return cohort_model.detected_count_distribution(sol)  # (age_m, p0, p1, p2)


def model_predict_frailty(fr_x):
    f_hi, RR = fr_x
    r_lo = 1.0 / (f_hi * RR + (1 - f_hi))  # mean-1 constraint: f_hi*RR*r_lo + (1-f_hi)*r_lo = 1
    r_hi = RR * r_lo

    age_hi, p0_hi, p1_hi, p2_hi = run_one_class(r_hi * p_frozen.sigma)
    age_lo, p0_lo, p1_lo, p2_lo = run_one_class(r_lo * p_frozen.sigma)
    # same t_eval grid both calls (identical max_age_months/n_eval) -- safe to mix directly
    p0 = f_hi * p0_hi + (1 - f_hi) * p0_lo
    p1 = f_hi * p1_hi + (1 - f_hi) * p1_lo
    p2 = f_hi * p2_hi + (1 - f_hi) * p2_lo

    S = np.clip(np.interp(exp57.GRID, age_hi, p0), 0.0, 1.0)
    d1_at_cens = np.interp(exp57.CENS_AGES, age_hi, p1)
    d2_at_cens = np.interp(exp57.CENS_AGES, age_hi, p2)
    sum_d1plus = float((d1_at_cens + d2_at_cens).sum())
    sum_d2plus = float(d2_at_cens.sum())
    repeat_frac = sum_d2plus / sum_d1plus if sum_d1plus > 0 else 0.0
    return dict(ir_symp=IR_SYMP_FROZEN, repeat_frac=repeat_frac, S=S, r_hi=r_hi, r_lo=r_lo)


def neg_logL_frailty(fr_x):
    pred = model_predict_frailty(fr_x)
    ll = 0.0
    for b in exp57.IR_BINS:
        label = {'<6 m': '<6m', '6-11 m': '6-11m', '12-23 m': '12-23m'}[b]
        cases, PT = exp57.IR_DATA[b]
        lam = pred['ir_symp'][label] / 100.0 * PT
        if lam <= 0:
            return 1e6
        ll += cases * np.log(lam) - lam
    p_rep = min(max(pred['repeat_frac'], 1e-6), 1 - 1e-6)
    ll += exp57.REPEAT_OBS * np.log(p_rep) + (exp57.REPEAT_N - exp57.REPEAT_OBS) * np.log(1 - p_rep)
    S = pred['S']
    for a, ev in exp57.FIRSTINF:
        m = int(min(np.floor(a), 35))
        if ev == 1:
            ll += np.log(max(S[m] - S[m + 1], exp57.EPS))
        else:
            c = int(min(np.ceil(a), 36))
            ll += np.log(max(S[c], exp57.EPS))
    return -ll


if __name__ == '__main__':
    ll0 = -neg_logL_frailty([0.05, 1.0])  # near-homogeneous baseline (tiny f_hi, RR~1)
    print(f"logL at near-homogeneous baseline: {ll0:.2f}")

    t0 = time.time()
    result = differential_evolution(neg_logL_frailty, FRAILTY_BOUNDS, maxiter=100, popsize=30,
                                     tol=1e-8, seed=1, workers=-1, updating='deferred', polish=True)
    dt = time.time() - t0
    best_fr = dict(zip(FRAILTY_NAMES, result.x))
    print(f"\nDone in {dt:.0f}s, nfev={result.nfev}. Best logL={-result.fun:.2f} (vs. hardcoded/homogeneous {ll0:.2f})")
    print("Best frailty params:", {k: round(v, 3) for k, v in best_fr.items()})

    pred_best = model_predict_frailty(result.x)
    below = np.where(pred_best['S'] <= 0.75)[0]
    q25 = float(exp57.GRID[below[0]]) if len(below) else float('nan')
    print(f"r_hi={pred_best['r_hi']:.3f}  r_lo={pred_best['r_lo']:.3f}")
    print(f"Achieved: <6m={pred_best['ir_symp']['<6m']:.3f}  6-11m={pred_best['ir_symp']['6-11m']:.3f}  "
          f"12-23m={pred_best['ir_symp']['12-23m']:.3f}  repeat_frac={pred_best['repeat_frac']:.3f}  Q25={q25:.1f}mo")

    out = dict(frozen_seed=BEST['seed'], frozen_logL=BEST['best_logL'],
               logL_homogeneous=ll0, logL_best_frailty=-result.fun,
               best_frailty_params=best_fr, r_hi=pred_best['r_hi'], r_lo=pred_best['r_lo'],
               nfev=result.nfev, wall_s=dt,
               achieved=dict(ir_symp=pred_best['ir_symp'], repeat_frac=pred_best['repeat_frac'], q25=q25))
    with (OUT_DIR / 'result.json').open('w') as f:
        json.dump(out, f, indent=2)
    print("Saved outputs/result.json")

    # ---- comparison figure: homogeneous vs frailty-mixture vs real KM ----
    def km_survival(firstinf):
        times = firstinf[:, 0]; events = firstinf[:, 1]
        order = np.argsort(times); times = times[order]; events = events[order]
        n = len(times); at_risk = n; surv = 1.0
        km_t = [0.0]; km_s = [1.0]; i = 0
        while i < n:
            t = times[i]; d = 0; c = 0; j = i
            while j < n and times[j] == t:
                if events[j] == 1:
                    d += 1
                else:
                    c += 1
                j += 1
            if d > 0:
                surv *= (1 - d / at_risk); km_t.append(t); km_s.append(surv)
            at_risk -= (d + c); i = j
        return np.array(km_t), np.array(km_s)

    km_t, km_s = km_survival(exp57.FIRSTINF)
    pred_homog = model_predict_frailty([0.001, 1.0])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.step(km_t, km_s, where='post', color='gray', lw=2, label='MAL-ED data (Kaplan-Meier)')
    ax.plot(exp57.GRID, pred_homog['S'], '--', color='tab:red', lw=1.5, label='homogeneous (exp71)')
    ax.plot(exp57.GRID, pred_best['S'], '-', color='tab:blue', lw=2,
             label=f"frailty mixture (f_hi={best_fr['f_hi']:.2f}, RR={best_fr['RR']:.1f})")
    ax.axhline(0.75, color='gray', ls=':', lw=1)
    ax.axvline(15.1, color='red', ls='--', lw=1, alpha=0.6, label='real Q25 = 15.1mo')
    ax.axvline(q25, color='tab:blue', ls='--', lw=1, alpha=0.6, label=f'frailty Q25 = {q25:.0f}mo')
    ax.set_xlabel('Age (months)'); ax.set_ylabel('P(not yet detected)')
    ax.set_title('Exp 73: can a 2-class frailty mixture reproduce the 12-month plateau?')
    ax.legend(fontsize=9)
    ax.set_xlim(0, 36)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'frailty_fit.png', dpi=140, bbox_inches='tight')
    print("Saved figures/frailty_fit.png")
