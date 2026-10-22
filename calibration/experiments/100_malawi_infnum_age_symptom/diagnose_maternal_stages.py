"""Exp 100 diagnostic: the cohort vaccine dose (_apply_vaccine_dose) never acts on the
maternal-immunity stages. (1) Fraction of infants still maternally immune at each dose age
under each site's fitted maternal duration (Erlang-6 stages). (2) VE ceiling for exp100 seed 4
at take 0.6 and 1.0. Writes outputs/maternal_diagnostic.txt. Run with OMP_NUM_THREADS=1."""
import sys, pathlib, json, math
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / '54_india_ode_approximation')); sys.path.insert(0, str(HERE))
sys.argv = sys.argv[:1]
from ode_model import ODEParams
import run_one_seed as R
from cohort_model_infnum_age import CohortParams, simulate_cohort, cum_symp_curve, IDX_MAT

L = lambda p: [json.loads(l) for l in open(EXP / p)]
frac_M = lambda mean, t, k=6: sum(math.exp(-(k * t / mean)) * (k * t / mean) ** i / math.factorial(i) for i in range(k))


def mat_mean(bp):
    return ODEParams(base_beta=1.0, sus_after_1=bp['sus_after_1'], sus_r2=bp['sus_r2'], sus_r3=bp['sus_r3'],
                     maternal_titer_median=float(np.exp(bp['log_titer_median'])), maternal_titer_gsd=bp['titer_gsd'],
                     maternal_titer_half_life_days=bp['titer_half_life_days'], maternal_hill_slope=bp['hill_slope'],
                     maternal_immunity_efficacy=bp['maternal_efficacy'], birth_rate_per_1000=30,
                     death_rate_per_1000=8).mat_mean_duration


SETS = [('Bangladesh exp92 infnum', '92_bangladesh_ve_constrained_corrected/outputs/seed_runs_infnum.jsonl', [42, 70, 98]),
        ('Bangladesh exp92 age_binned', '92_bangladesh_ve_constrained_corrected/outputs/seed_runs_age_binned.jsonl', [42, 70, 98]),
        ('India exp83', '83_india_ve_constrained_tn_regenerated/outputs/seed_runs.jsonl', [42, 70, 98]),
        ('Malawi infnum exp97 (unconstrained)', '97_malawi_ve_constrained/outputs/seed_runs_infnum.jsonl', [42, 70]),
        ('Malawi age_binned exp97', '97_malawi_ve_constrained/outputs/seed_runs_age_binned.jsonl', [42, 70]),
        ('Malawi infnum exp99 monotone (ve)', '99_malawi_infnum_monotone_symp/outputs/seed_runs_ve.jsonl', [42, 70]),
        ('Malawi infnum+age exp100 (ve)', '100_malawi_infnum_age_symptom/outputs/seed_runs_ve.jsonl', [42, 70])]
lines = ['site/fit : mean maternal duration range over seeds (d) | frac still maternally immune at dose ages (min-max over seeds)']
for name, f, doses in SETS:
    ms = [mat_mean(r['best_params']) for r in L(f)]
    fr = [[frac_M(m, d) for m in ms] for d in doses]
    lines.append(f"{name:38s}: {min(ms):5.0f}-{max(ms):5.0f} d | " +
                 ', '.join(f"{d}d={min(x):.2f}-{max(x):.2f}" for d, x in zip(doses, fr)))

b = [r for r in L('100_malawi_infnum_age_symptom/outputs/seed_runs_ve.jsonl') if r['seed'] == 4][0]
x = [b['best_params'][k] for k in R.PARAM_NAMES]
p, (pa, om) = R.params_from_vec(x)
Y = R.simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(R.N_AGE_BINS, R.N_STATE)
foi = R.N_CONTACTS * p.base_beta * (Y[:, R.IDX_IS].sum() + 0.1 * Y[:, R.IDX_IA].sum()) / Y.sum()
cp = CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=pa, order_mult=om)
sol = simulate_cohort(cp, max_age_months=60, n_eval=1200)
au, cu = cum_symp_curve(sol)
u = np.interp(R.VE_HI_M, au, cu) - np.interp(R.VE_LO_M, au, cu)
lines.append(f"\nexp100 seed 4 (order mult {om}): frac in M at 42d={sol.y[IDX_MAT, np.argmin(abs(sol.t-42))].sum():.3f}, "
             f"70d={sol.y[IDX_MAT, np.argmin(abs(sol.t-70))].sum():.3f}")
for take in (0.6, 1.0):
    sv = simulate_cohort(cp, max_age_months=60, n_eval=1200, dose_ages_days=R.DOSE_AGES_DAYS, coverage=1.0, take=take)
    av, cv = cum_symp_curve(sv)
    v = np.interp(R.VE_HI_M, av, cv) - np.interp(R.VE_LO_M, av, cv)
    lines.append(f"  take={take}: VE = {1 - v / u:.3f}")
txt = '\n'.join(lines); print(txt)
(HERE / 'outputs' / 'maternal_diagnostic.txt').write_text(txt + '\n')
