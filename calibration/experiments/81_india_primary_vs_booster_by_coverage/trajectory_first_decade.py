"""Exp 81e -- for EDGE: what does the FIRST DECADE after a booster rollout
actually look like, not just the eventual steady state? Two-phase run per
(seed, primary_take, coverage) scenario -- primary series alone to its own
steady state, then switch on the booster and track population-impact VE at
fine-grained checkpoints out to 10 years -- reusing check_steady_state.py's
validated two-phase method (confirmed to match the "always-on" steady
state used everywhere else in this arc). Fixed booster_take=0.85 and
timing=6mo (population-wide, timing barely matters -- see exp68/80/81a);
this is about the ROLLOUT TRAJECTORY, not re-litigating those choices.
"""
import os
# MUST be set before numpy is imported anywhere (see run_booster.py's note):
# the booster model's ~440-462-state Jacobian crosses OpenBLAS's auto-
# threading threshold; without this, each forked multiprocessing worker
# spawns its own BLAS thread pool, causing massive CPU oversubscription.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys, pathlib, json, time
import numpy as np
import multiprocessing as mp
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[1]
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(HERE.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(HERE.parents[0] / '55_india_age_structured_ode'))
sys.path.insert(0, str(HERE.parents[0] / '62_india_population_impact'))
sys.path.insert(0, str(HERE))

from ode_model import ODEParams
import ode_model_age as base
import ode_model_age_booster as booster

OUT_DIR = HERE / 'outputs'; FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

SEEDS = [json.loads(l) for l in open(CALIB / 'experiments/74_india_visit_binned_survival/outputs/seed_runs.jsonl')]
SEED_PARAMS = {r['seed']: r['best_params'] for r in SEEDS}

PRIMARY_TAKE_VALUES = [0.5, 0.6]
SCENARIOS = [(0.85, 0.95), (0.664, 0.75)]  # (coverage, booster_take) pairs, per AK
TIMING = '6mo'
CHECKPOINT_YEARS = [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10]
AGE_LABELS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']


def params_from_seed(best_params):
    return ODEParams(
        base_beta=np.exp(best_params['log_base_beta']),
        sus_after_1=best_params['sus_after_1'], sus_r2=best_params['sus_r2'], sus_r3=best_params['sus_r3'],
        maternal_titer_median=np.exp(best_params['log_titer_median']), maternal_titer_gsd=best_params['titer_gsd'],
        maternal_titer_half_life_days=best_params['titer_half_life_days'], maternal_hill_slope=best_params['hill_slope'],
        maternal_immunity_efficacy=best_params['maternal_efficacy'],
        birth_rate_per_1000=16, death_rate_per_1000=7,
    )


def ir_and_ve_at(y_flat, vp, p, ir_unvax):
    class FakeSol:
        y = y_flat.reshape(-1, 1)
    rows = booster.summarize_by_age_booster(FakeSol(), p, vp)
    ir, pct = booster.ir_agg_canonical(rows, vp.booster_timing)
    ve = [1 - v / u if u > 0 else float('nan') for v, u in zip(ir, ir_unvax)]
    w = np.array(pct) / sum(pct)
    overall_ve = 1 - float(np.dot(w, ir)) / float(np.dot(w, ir_unvax))
    w2y = np.array(pct[:3]) / sum(pct[:3])
    ve_2y = 1 - float(np.dot(w2y, ir[:3])) / float(np.dot(w2y, ir_unvax[:3]))
    return ve, overall_ve, ve_2y


def run_one(args):
    seed, primary_take, coverage, booster_take = args
    p = params_from_seed(SEED_PARAMS[seed])

    # unvax reference for VE
    sol_unvax = base.simulate_age(p, n_agents=40_000, years=60, n_eval=10)
    rows_unvax = base.summarize_by_age(sol_unvax, p)
    ir_unvax = [r['ir_all_per_100pm'] for r in rows_unvax]

    # Phase 1: primary series only, to steady state
    vp1 = booster.BoosterVaxParams(p, take=primary_take, coverage3=coverage,
                                    booster_take=booster_take, booster_coverage=0.0, booster_timing=TIMING)
    y0 = booster.initial_state_age_booster(40_000, vp1.layout)
    t1_span = (0, 60 * 365.25)
    sol1 = solve_ivp(booster.rhs_age_booster, t1_span, y0, args=(vp1,), method='BDF',
                      t_eval=np.linspace(*t1_span, 3), rtol=1e-8, atol=1e-6, max_step=10.0)
    y_phase1_final = sol1.y[:, -1]

    # Phase 2: switch on booster, track checkpoints out to 10y
    vp2 = booster.BoosterVaxParams(p, take=primary_take, coverage3=coverage,
                                    booster_take=booster_take, booster_coverage=coverage, booster_timing=TIMING)
    t2_span = (0, 10 * 365.25)
    t2_eval = np.array(CHECKPOINT_YEARS) * 365.25
    sol2 = solve_ivp(booster.rhs_age_booster, t2_span, y_phase1_final, args=(vp2,), method='BDF',
                      t_eval=t2_eval, rtol=1e-8, atol=1e-6, max_step=10.0)

    rows_out = []
    for yr, y_flat in zip(CHECKPOINT_YEARS, sol2.y.T):
        ve, overall_ve, ve_2y = ir_and_ve_at(y_flat, vp2, p, ir_unvax)
        rows_out.append(dict(seed=seed, primary_take=primary_take, coverage=coverage,
                              booster_take=booster_take, years=yr,
                              overall_ve=overall_ve, ve_2y=ve_2y,
                              **{f've_{label}': v for label, v in zip(AGE_LABELS, ve)}))
    return rows_out


if __name__ == '__main__':
    tasks = [(seed, ptake, cov, btake) for seed in SEED_PARAMS
             for ptake in PRIMARY_TAKE_VALUES for cov, btake in SCENARIOS]
    print(f"Running {len(tasks)} two-phase (seed x primary_take x scenario) trajectories...")
    t0 = time.time()
    with mp.Pool(processes=min(mp.cpu_count(), len(tasks))) as pool:
        all_rows = []
        for i, rows in enumerate(pool.imap_unordered(run_one, tasks)):
            all_rows.extend(rows)
            print(f"  {i+1}/{len(tasks)}  [{time.time()-t0:.0f}s]")
    print(f"Done in {time.time()-t0:.0f}s")

    import pandas as pd
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / 'trajectory_first_decade.csv', index=False)
    print(f"Saved outputs/trajectory_first_decade.csv ({len(df)} rows)")

    # ---- Figure: rows = {overall, <2y}, cols = scenario, lines = primary_take ----
    fig, axes = plt.subplots(2, len(SCENARIOS), figsize=(11, 8), sharex=True)
    take_colors = {0.5: 'tab:blue', 0.6: 'tab:orange'}
    for row, (metric, metric_label) in enumerate([('overall_ve', 'ALL (population-wide)'),
                                                    ('ve_2y', '<2y (pop-weighted)')]):
        for j, (cov, btake) in enumerate(SCENARIOS):
            ax = axes[row, j]
            for ptake in PRIMARY_TAKE_VALUES:
                sub = df[(df.coverage == cov) & (df.booster_take == btake) & (df.primary_take == ptake)]
                agg = sub.groupby('years')[metric].agg(['median', 'min', 'max']).sort_index()
                ax.plot(agg.index, agg['median'] * 100, 'o-', color=take_colors[ptake],
                         label=f'primary take={ptake}' if (row == 0 and j == 0) else None)
                ax.fill_between(agg.index, agg['min'] * 100, agg['max'] * 100, color=take_colors[ptake], alpha=0.15)
            if row == 0:
                ax.set_title(f'coverage={cov}, booster take={btake}')
            if j == 0:
                ax.set_ylabel(f'{metric_label}\nPop.-impact VE (%)')
            if row == 1:
                ax.set_xlabel('years since booster rollout')
    axes[0, 0].legend(fontsize=8, loc='lower right')
    plt.suptitle('Exp 81e: booster rollout trajectory, first 10 years\n'
                 '(primary series already at steady state before rollout; 6mo timing;\n'
                 'shading = min/max across 6 ridge draws) -- for EDGE', y=1.03)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'booster_rollout_trajectory_first_decade.png', dpi=140, bbox_inches='tight')
    print("Saved figures/booster_rollout_trajectory_first_decade.png")
