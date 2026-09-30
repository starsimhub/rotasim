"""Exp 81c -- check what direct/test-negative-design VE (exp61/77's cohort
model: coverage=1.0 fully-dosed cohort vs. coverage=0.0 undosed cohort,
SAME fixed foi_eq -- no herd effect, matching Nair's TND methodology) the
CURRENT corrected natural-history fit (exp74's seed_runs.jsonl, 6 seeds)
implies at take=0.55 and take=0.60, instead of exp61's Nair-matched
take=0.74. Per AK: Patel et al. (PMC3673012) found India/middle-income
Rotavac seroconversion closer to ~58%, and it's not clear take has risen
with income since -- so 0.55-0.60 is a more defensible primary-series-take
pin than 0.74. No re-optimization of natural history here (that's a bigger
question -- exp61's sus_r2/sus_r3 narrowing was FIT jointly with
take=0.74 fixed; this script only asks "what would the ALREADY-FITTED
model predict at a different take", the same kind of check exp68's
validation-against-real-world-VE did).
"""
import sys, pathlib, json, importlib.util
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[1]
EXP57 = HERE.parents[0] / '57_india_ode_direct_fit'
EXP61 = HERE.parents[0] / '61_india_ve_constrained_fit'
EXP74 = HERE.parents[0] / '74_india_visit_binned_survival'
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(HERE.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(HERE.parents[0] / '55_india_age_structured_ode'))

# ---- load exp57's run.py (gives PARAM_NAMES, params_from_vec, model_predict) ----
_spec = importlib.util.spec_from_file_location("exp57_run", str(EXP57 / "run.py"))
exp57 = importlib.util.module_from_spec(_spec)
sys.modules["exp57_run"] = exp57
_spec.loader.exec_module(exp57)

# ---- swap in exp61's vaccine-extended cohort_model.py (dose mechanism) ----
_spec2 = importlib.util.spec_from_file_location("exp61_cohort_model", str(EXP61 / "cohort_model.py"))
cohort_model = importlib.util.module_from_spec(_spec2)
sys.modules["exp61_cohort_model"] = cohort_model
_spec2.loader.exec_module(cohort_model)
exp57.CohortParams = cohort_model.CohortParams
exp57.simulate_cohort = cohort_model.simulate_cohort
exp57.detected_count_distribution = cohort_model.detected_count_distribution

CohortParams = cohort_model.CohortParams
simulate_cohort = cohort_model.simulate_cohort
cum_symp_curve = cohort_model.cum_symp_curve

DOSE_AGES_DAYS = [42.0, 70.0, 98.0]  # Rotavac: 6, 10, 14 weeks -- same as exp61/77


def symp_rate_6_11m(cp, dose, take):
    sol = simulate_cohort(cp, max_age_months=14, n_eval=400,
                           dose_ages_days=DOSE_AGES_DAYS if dose else None,
                           coverage=1.0 if dose else 0.0, take=take if dose else 0.0)
    age_m, cum_symp = cum_symp_curve(sol)
    c6 = np.interp(6.0, age_m, cum_symp)
    c12 = np.interp(12.0, age_m, cum_symp)
    return c12 - c6


SEEDS = [json.loads(l) for l in open(EXP74 / 'outputs' / 'seed_runs.jsonl')]
TAKE_CANDIDATES = [0.50, 0.55, 0.60, 0.74]  # 0.74 kept as the Nair-anchor reference point

print(f"{'seed':>10} {'logL':>10}", end='')
for t in TAKE_CANDIDATES:
    print(f"  VE@take={t:.2f}", end='')
print()

results = {t: [] for t in TAKE_CANDIDATES}
for rec in SEEDS:
    seed, best_params = rec['seed'], rec['best_params']
    x = [best_params[name] for name in exp57.PARAM_NAMES]
    pred = exp57.model_predict(x)
    p, p_symp_age = exp57.params_from_vec(x)
    cp = CohortParams(foi_eq=pred['foi_eq'], sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration,
                       p_symp_age=p_symp_age)
    unvax = symp_rate_6_11m(cp, dose=False, take=0.0)
    print(f"{seed:>10} {rec['best_logL']:>10.2f}", end='')
    for t in TAKE_CANDIDATES:
        vax = symp_rate_6_11m(cp, dose=True, take=t)
        ve = 1.0 - vax / unvax if unvax > 0 else float('nan')
        results[t].append(ve)
        print(f"  {ve*100:11.1f}%", end='')
    print()

print(f"\n{'take':>10} {'median VE':>12} {'range':>20}")
for t in TAKE_CANDIDATES:
    arr = np.array(results[t]) * 100
    print(f"{t:>10.2f} {np.median(arr):>11.1f}%   [{arr.min():.1f}, {arr.max():.1f}]")

print(f"\nNair target: 59% [47, 68] (95% CI)  ->  the fixed value exp61 pinned take=0.74 to match.")
print("Reference: Patel et al. PMC3673012 -- middle-income seroconversion ~58%, "
      "used as basis for reconsidering take=0.55-0.60.")
