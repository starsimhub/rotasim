"""Exp 81d -- diagnostic: does it matter that run_booster.py holds the
booster "always on" for the full 60-year integration (reading out only the
final state), vs. a genuine phase-in (run primary-series-only to its own
steady state, THEN switch on the booster and let it settle)? And how long
after the booster switches on does population impact actually stabilize?

Two-phase run for ONE representative scenario (median-ish seed, realistic
coverage=0.664, primary take=0.6, booster take=0.85, timing=6mo):
  Phase 1: booster_coverage=0 (primary series only), integrate 0->60y,
           take y(60y) as the pre-booster steady state.
  Phase 2: switch on the booster (booster_coverage=coverage), continue
           integrating from that state for another 60y, saving IR/VE at
           checkpoints (1,2,5,10,20,40,60y post-introduction) to see the
           settling curve.
Compare Phase-2-final to the "always-on" approach (run_booster.py's
existing method: booster on from t=0, read out at 60y) -- if they match,
the always-on shortcut already returns the correct long-run steady state
(expected for this class of nonlinear-but-globally-stable age-structured
SIR system) and only the settling-TIME question is new information.
"""
import sys, pathlib, json
import numpy as np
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

FIG_DIR = HERE / 'figures'; FIG_DIR.mkdir(exist_ok=True)

SEEDS = [json.loads(l) for l in open(CALIB / 'experiments/74_india_visit_binned_survival/outputs/seed_runs.jsonl')]
SEED_PARAMS = {r['seed']: r['best_params'] for r in SEEDS}
SEED = 20260817  # first seed, representative

COVERAGE = 0.664
PRIMARY_TAKE = 0.6
BOOSTER_TAKE = 0.85
TIMING = '6mo'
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


p = params_from_seed(SEED_PARAMS[SEED])

# ---- unvax reference (for VE) ----
sol_unvax = base.simulate_age(p, n_agents=40_000, years=60, n_eval=10)
rows_unvax = base.summarize_by_age(sol_unvax, p)
ir_unvax = [r['ir_all_per_100pm'] for r in rows_unvax]

# ---- Phase 1: primary-series-only to its own steady state ----
vp1 = booster.BoosterVaxParams(p, take=PRIMARY_TAKE, coverage3=COVERAGE,
                                booster_take=BOOSTER_TAKE, booster_coverage=0.0, booster_timing=TIMING)
y0 = booster.initial_state_age_booster(40_000, vp1.layout)
t1_span = (0, 60 * 365.25)
sol1 = solve_ivp(booster.rhs_age_booster, t1_span, y0, args=(vp1,), method='BDF',
                  t_eval=np.linspace(*t1_span, 5), rtol=1e-8, atol=1e-6, max_step=10.0)
y_phase1_final = sol1.y[:, -1]

# ---- Phase 2: switch on the booster, continue from phase-1 steady state ----
vp2 = booster.BoosterVaxParams(p, take=PRIMARY_TAKE, coverage3=COVERAGE,
                                booster_take=BOOSTER_TAKE, booster_coverage=COVERAGE, booster_timing=TIMING)
checkpoints_years = [0, 0.5, 1, 2, 5, 10, 20, 40, 60]
t2_span = (0, 60 * 365.25)
t2_eval = np.array(checkpoints_years) * 365.25
sol2 = solve_ivp(booster.rhs_age_booster, t2_span, y_phase1_final, args=(vp2,), method='BDF',
                  t_eval=t2_eval, rtol=1e-8, atol=1e-6, max_step=10.0)


def ir_and_ve_at(y_flat, vp):
    class FakeSol:
        y = y_flat.reshape(-1, 1)
    rows = booster.summarize_by_age_booster(FakeSol(), p, vp)
    ir, pct = booster.ir_agg_canonical(rows, vp.booster_timing)
    ve = [1 - v / u if u > 0 else float('nan') for v, u in zip(ir, ir_unvax)]
    w = np.array(pct) / sum(pct)
    overall_ve = 1 - float(np.dot(w, ir)) / float(np.dot(w, ir_unvax))
    return ir, ve, overall_ve


print(f"Phase-in check: seed={SEED}, coverage={COVERAGE}, primary_take={PRIMARY_TAKE}, "
      f"booster_take={BOOSTER_TAKE}, timing={TIMING}")
print(f"\n{'years post-booster':>20}", end='')
for label in AGE_LABELS + ['ALL']:
    print(f"{label:>12}", end='')
print()

settle_rows = []
for yr, y_flat in zip(checkpoints_years, sol2.y.T):
    ir, ve, overall_ve = ir_and_ve_at(y_flat, vp2)
    print(f"{yr:>20.1f}", end='')
    for v in list(ve) + [overall_ve]:
        print(f"{v*100:>11.1f}%", end='')
    print()
    settle_rows.append(dict(years=yr, ve=ve, overall_ve=overall_ve))

# ---- Compare Phase-2-final (genuine phase-in) to the "always-on" approach ----
sol_always, vp_always = booster.simulate_age_booster(
    p, take=PRIMARY_TAKE, coverage3=COVERAGE, booster_take=BOOSTER_TAKE,
    booster_coverage=COVERAGE, booster_timing=TIMING, n_agents=40_000, years=60, n_eval=5)
rows_always = booster.summarize_by_age_booster(sol_always, p, vp_always)
ir_always, pct_always = booster.ir_agg_canonical(rows_always, TIMING)
ve_always = [1 - v / u if u > 0 else float('nan') for v, u in zip(ir_always, ir_unvax)]
w = np.array(pct_always) / sum(pct_always)
overall_ve_always = 1 - float(np.dot(w, ir_always)) / float(np.dot(w, ir_unvax))

print(f"\n{'Comparison at 60y':>20}", end='')
print()
print(f"{'phase-in (final)':>20}", end='')
for v in list(settle_rows[-1]['ve']) + [settle_rows[-1]['overall_ve']]:
    print(f"{v*100:>11.1f}%", end='')
print()
print(f"{'always-on (60y)':>20}", end='')
for v in list(ve_always) + [overall_ve_always]:
    print(f"{v*100:>11.1f}%", end='')
print()

# ---- Figure: settling curve per age bin ----
fig, ax = plt.subplots(figsize=(8, 5))
colors = plt.cm.tab10(np.linspace(0, 1, len(AGE_LABELS) + 1))
for i, label in enumerate(AGE_LABELS + ['ALL (population-wide)']):
    ys = [r['ve'][i] * 100 if i < len(AGE_LABELS) else r['overall_ve'] * 100 for r in settle_rows]
    ax.plot(checkpoints_years, ys, 'o-', color=colors[i], label=label)
ax.set_xscale('symlog')
ax.set_xlabel('years since booster program introduced\n(primary series already at steady state)')
ax.set_ylabel('Population-impact VE (%)')
ax.set_title(f'Exp 81d: booster settling curve\n(seed={SEED}, coverage={COVERAGE}, '
             f'primary take={PRIMARY_TAKE}, booster take={BOOSTER_TAKE}, {TIMING})')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / 'booster_settling_curve.png', dpi=140, bbox_inches='tight')
print("\nSaved figures/booster_settling_curve.png")
