"""Exp 101 step 1-2: self-tests of the maternal-track model, then the no-refit diagnostic:
achieved VE for every existing Malawi parameter set on a grid of m (p_M = m * p_U), with p_U solved so the
average 2-dose course seroconversion = 0.6. Writes outputs/interaction_diagnostic.jsonl and .txt.
Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1."""
import sys, pathlib, json
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / '54_india_ode_approximation')); sys.path.insert(0, str(EXP / '55_india_age_structured_ode'))
sys.path.insert(0, str(HERE))
from ode_model import ODEParams
from ode_model_age import simulate_age, N_CONTACTS, IDX_IS, IDX_IA, N_STATE, N_AGE_BINS
import cohort_model_infnum_age_maternal as C
sys.path.insert(0, str(EXP / '100_malawi_infnum_age_symptom'))
import cohort_model_infnum_age as C100

DOSES = [42.0, 70.0]; VE_LO_M, VE_HI_M = 70 / 30.4375, 12.0; T_COURSE = 0.6
M_GRID = [0.0, 0.25, 0.43, 0.6, 0.8, 1.0]
L = lambda p: [json.loads(l) for l in open(EXP / p)]


def build(bp, kind):
    """-> ODEParams, p_symp_age dict, order_mult list (exp97 non-monotone infnum expressed via mult > 1)."""
    p = ODEParams(base_beta=float(np.exp(bp['log_base_beta'])), sus_after_1=bp['sus_after_1'], sus_r2=bp['sus_r2'],
                  sus_r3=bp['sus_r3'], maternal_titer_median=float(np.exp(bp['log_titer_median'])),
                  maternal_titer_gsd=bp['titer_gsd'], maternal_titer_half_life_days=bp['titer_half_life_days'],
                  maternal_hill_slope=bp['hill_slope'], maternal_immunity_efficacy=bp['maternal_efficacy'],
                  birth_rate_per_1000=35, death_rate_per_1000=8)
    if kind == 'age_binned':
        pa = {'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'], '12plus': bp['p_symp_age_12plus']}; om = [1., 1., 1.]
    elif kind == 'infnum97':
        v = [bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']]; base = max(v)
        pa = {'<6m': base, '6-11m': base, '12plus': base}; om = [x / base for x in v]
    elif kind == 'infnum99':
        p1 = bp['p_symp_order1']; pa = {'<6m': p1, '6-11m': p1, '12plus': p1}; om = [1., bp['p_symp_r2'], bp['p_symp_r2'] * bp['p_symp_r3']]
    elif kind == 'infnum100':
        pa = {'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'], '12plus': bp['p_symp_age_12plus']}
        om = [1., bp['symp_r2'], bp['symp_r2'] * bp['symp_r3']]
    return p, pa, om


def foi_of(p):
    Y = simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(N_AGE_BINS, N_STATE)
    return N_CONTACTS * p.base_beta * (Y[:, IDX_IS].sum() + 0.1 * Y[:, IDX_IA].sum()) / Y.sum()


def ve_of(mod, cp, **vkw):
    s0 = mod.simulate_cohort(cp, max_age_months=60, n_eval=1200)
    s1 = mod.simulate_cohort(cp, max_age_months=60, n_eval=1200, dose_ages_days=DOSES, coverage=1.0, **vkw)
    au, cu = mod.cum_symp_curve(s0); av, cv = mod.cum_symp_curve(s1)
    u = np.interp(VE_HI_M, au, cu) - np.interp(VE_LO_M, au, cu); v = np.interp(VE_HI_M, av, cv) - np.interp(VE_LO_M, av, cv)
    return 1 - v / u, s1


lines = []
def log(msg): print(msg, flush=True); lines.append(msg)

# ---- self-tests on one set (exp100 seed 4)
b = [r for r in L('100_malawi_infnum_age_symptom/outputs/seed_runs_ve.jsonl') if r['seed'] == 4][0]['best_params']
p, pa, om = build(b, 'infnum100'); foi = foi_of(p)
cp100 = C100.CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=pa, order_mult=om)
cp = C.CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=pa, order_mult=om)
ve_old, _ = ve_of(C100, cp100, take=0.6)
ve_leg, _ = ve_of(C, cp, take=0.6)
ve_m0, _ = ve_of(C, cp, take=0.6, take_M=0.0)
ve_m1, s = ve_of(C, cp, take=0.6, take_M=0.6)
log(f"[selftest] exp100 module VE={ve_old:.6f} | new module legacy path VE={ve_leg:.6f} | new module take_M=0 VE={ve_m0:.6f}  (must all match)")
assert abs(ve_old - ve_leg) < 1e-6 and abs(ve_old - ve_m0) < 1e-6  # BDF step-choice noise (~3e-8) from the larger state vector
mass = s.y[:C.IDX_CUM_SYMP].sum(axis=0) + s.y[C.IDX_MV].sum(axis=0)
log(f"[selftest] mass conservation with take_M=0.6: min={mass.min():.9f} max={mass.max():.9f}  (must be 1)")
assert abs(mass.min() - 1) < 1e-6 and abs(mass.max() - 1) < 1e-6
log(f"[selftest] take_M=0.6 (=p_U) VE={ve_m1:.4f} (> legacy {ve_leg:.4f} expected)")
assert ve_m1 > ve_leg
p_U, feas, T = C.solve_p_U(0.6, 0.43, p.mat_mean_duration)
a_, b_ = C.frac_maternal(p.mat_mean_duration, 42), C.frac_maternal(p.mat_mean_duration, 70)
log(f"[selftest] solve_p_U(T=0.6, m=0.43): p_U={p_U:.4f} feasible={feas}; course_take check={C.course_take(p_U, 0.43, a_, b_):.6f}")

# ---- diagnostic grid
SETS = [('exp97 infnum (unconstrained, non-monotone)', '97_malawi_ve_constrained/outputs/seed_runs_infnum.jsonl', 'infnum97'),
        ('exp97 age_binned', '97_malawi_ve_constrained/outputs/seed_runs_age_binned.jsonl', 'age_binned'),
        ('exp99 monotone infnum (ve)', '99_malawi_infnum_monotone_symp/outputs/seed_runs_ve.jsonl', 'infnum99'),
        ('exp100 infnum+age (ve)', '100_malawi_infnum_age_symptom/outputs/seed_runs_ve.jsonl', 'infnum100')]
out = HERE / 'outputs'; out.mkdir(exist_ok=True)
rec = []
for name, f, kind in SETS:
    for r in L(f):
        p, pa, om = build(r['best_params'], kind); foi = foi_of(p)
        cp = C.CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=pa, order_mult=om)
        ve_legacy, _ = ve_of(C, cp, take=0.6)
        row = dict(set=name, seed=r['seed'], mat_mean_d=p.mat_mean_duration, ve_original=r['ve'], ve_legacy_perdose06=ve_legacy, by_m={})
        for m in M_GRID:
            p_U, feas, T = C.solve_p_U(T_COURSE, m, p.mat_mean_duration)
            ve, _ = ve_of(C, cp, take=p_U, take_M=m * p_U)
            row['by_m'][str(m)] = dict(p_U=p_U, feasible=feas, course_T=T, ve=ve)
        rec.append(row)
        log(f"{name:44s} seed {str(r['seed'])[-3:]:>3s} mat={p.mat_mean_duration:5.0f}d orig={r['ve']:.3f} legacy={ve_legacy:.3f} | " +
            ' '.join(f"m={m}:{'%.3f' % row['by_m'][str(m)]['ve'] if row['by_m'][str(m)]['feasible'] else 'infeas'}" for m in M_GRID))
with (out / 'interaction_diagnostic.jsonl').open('w') as fh:
    for r in rec: fh.write(json.dumps(r) + '\n')
(out / 'interaction_diagnostic.txt').write_text('\n'.join(lines) + '\n')
