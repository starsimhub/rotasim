"""Exp 102 step 1-2: self-tests, then the no-refit diagnostic. For each existing fitted parameter set, achieved VE under
(a) the original mechanism, (a2) [Bangladesh] original per-dose 0.6 but the corrected 2-dose 70/119 d schedule,
(b) per-course pin 0.6 with maternal tracks and m = 1 (maternal status irrelevant to take; isolates course
reinterpretation + schedule), (c) per-course pin with m = 0.43. Writes outputs/sites_diagnostic.{jsonl,txt}.
Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1."""
import sys, pathlib, json, importlib.util, os
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import maternal_common as MC
import cohort_india_maternal as MI
import cohort_bd_age_binned_maternal as MBA
import cohort_bd_infnum_maternal as MBI

L = lambda p: [json.loads(l) for l in open(EXP / p)]
lines = []
def log(msg): print(msg, flush=True); lines.append(msg)


def load(path, name):
    d = str(pathlib.Path(path).parent)
    sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


# ---------------- self-tests ----------------
log('[selftest] n-dose course_take vs exp101 two-dose formula')
sys.path.insert(0, str(EXP / '101_malawi_maternal_vaccine_interaction'))
import cohort_model_infnum_age_maternal as C101
for mean in (30., 90., 118.):
    a, b = C101.frac_maternal(mean, 42), C101.frac_maternal(mean, 70)
    for m_, pU in ((0.43, 0.7), (1.0, 0.37), (0.0, 0.5)):
        assert abs(C101.course_take(pU, m_, a, b) - MC.course_take(pU, m_, mean, [42., 70.])) < 1e-12
log('  ok (9 combos)')
# no-take_M reproduction of the source models and mass conservation
from cohort_model_infnum_age_maternal import CohortParams as _unused  # noqa
bd_ab = load(str(EXP / '94_bangladesh_take_pin_revision/run_one_seed_age_binned.py'), 'bd_ab')
bd_in = load(str(EXP / '94_bangladesh_take_pin_revision/run_one_seed_infnum.py'), 'bd_in')
ind83 = load(str(EXP / '83_india_ve_constrained_tn_regenerated/run_one_seed.py'), 'ind83')
ind85 = load(str(EXP / '85_india_ve_constrained_nair_take06/run_one_seed.py'), 'ind85')

def curve(sim, cp, **kw):
    s = sim(cp, max_age_months=26, n_eval=300, **kw); return np.asarray(s.y)[54], s

for name, src_sim, mat_sim, cp in [
        ('india', ind83.cohort_model.simulate_cohort, MI.simulate_cohort,
         ind83.cohort_model.CohortParams(foi_eq=0.006, sigma=np.array([1, .8, .5, .2]), mat_mean_duration_days=30.,
                                         p_symp_age={'<6m': .3, '6-11m': .5, '12plus': .4})),
        ('bd_age_binned', bd_ab.simulate_cohort, MBA.simulate_cohort,
         bd_ab.CohortParams(foi_eq=0.006, sigma=np.array([1, .8, .5, .2]), mat_mean_duration_days=30.,
                            p_symp_age={'<6m': .3, '6-11m': .5, '12plus': .4}))]:
    sched = [42., 70., 98.]
    c0, _ = curve(src_sim, cp, dose_ages_days=sched, coverage=1.0, take=0.6)
    c1, _ = curve(mat_sim, cp, dose_ages_days=sched, coverage=1.0, take=0.6)
    c2, s2 = curve(mat_sim, cp, dose_ages_days=sched, coverage=1.0, take=0.6, take_M=0.3)
    mass = np.asarray(s2.y)[:54].sum(0) + np.asarray(s2.y)[55:].sum(0)
    log(f'[selftest] {name}: max|source-patched| cum_symp (take_M None) = {np.abs(c0 - c1).max():.2e}; '
        f'mass with take_M=0.3: [{mass.min():.9f}, {mass.max():.9f}]')
    assert np.abs(c0 - c1).max() < 1e-6 and abs(mass.min() - 1) < 1e-6 and abs(mass.max() - 1) < 1e-6
log('[selftest] passed')

# ---------------- diagnostic ----------------
BD_SCHED, IN_SCHED = [70., 119.], [42., 70., 98.]
M_FIX = 0.43
SETS = [  # (label, module, maternal sim, schedule orig, schedule corrected, record file, x-names, kind)
    ('Bangladesh age_binned (exp94)', bd_ab, MBA.simulate_cohort, BD_SCHED, '94_bangladesh_take_pin_revision/outputs/seed_runs_age_binned.jsonl', 'bd'),
    ('Bangladesh infnum (exp94)', bd_in, MBI.simulate_cohort, BD_SCHED, '94_bangladesh_take_pin_revision/outputs/seed_runs_infnum.jsonl', 'bd'),
    ('India TN (exp83)', ind83, MI.simulate_cohort, IN_SCHED, '83_india_ve_constrained_tn_regenerated/outputs/seed_runs.jsonl', 'in'),
    ('India Nair (exp85)', ind85, MI.simulate_cohort, IN_SCHED, '85_india_ve_constrained_nair_take06/outputs/seed_runs.jsonl', 'in')]


def run(mod, kind, x):
    """-> tuple of VEs (Bangladesh: ve_y1, ve_y2; India: ve)"""
    if kind == 'bd':
        r = mod.composite_logL(x); return (r[2], r[3])
    r = mod.composite_logL_binned_with_ve(x); return (r[2],)


rec = []
for label, mod, msim, sched, f, kind in SETS:
    names = mod.PARAM_NAMES if kind == 'bd' else mod.exp57.PARAM_NAMES
    holder = (mod if kind == 'bd' else mod.cohort_model)
    orig_sim = holder.simulate_cohort
    orig_dose = getattr(mod, 'DOSE_AGES_DAYS')
    for r in L(f):
        x = [r['best_params'][k] for k in names]
        out = dict(set=label, seed=r['seed'])
        holder.simulate_cohort = orig_sim; mod.DOSE_AGES_DAYS = orig_dose
        out['a_orig'] = run(mod, kind, x)
        if kind == 'bd':
            mod.DOSE_AGES_DAYS = sched; out['a2_corrected_schedule_perdose'] = run(mod, kind, x); mod.DOSE_AGES_DAYS = orig_dose
        for tag, m in (('b_course_m1', 1.0), ('c_course_m043', M_FIX)):
            holder.simulate_cohort = MC.make_shim(msim, sched, T=0.6, m=m)
            try:
                out[tag] = run(mod, kind, x)
            except ValueError as e:
                out[tag] = f'infeasible: {e}'
        holder.simulate_cohort = orig_sim; mod.DOSE_AGES_DAYS = orig_dose
        mean = float(mod.params_from_vec(x)[0].mat_mean_duration) if kind == 'bd' else float(mod.exp57.params_from_vec(x)[0].mat_mean_duration)
        out['mat_mean_d'] = mean
        rec.append(out)
        fmt = lambda v: (', '.join(f'{u:.3f}' for u in v) if isinstance(v, (tuple, list)) else str(v)[:40])
        log(f"{label:32s} seed {str(r['seed'])[-3:]:>3s} mat={mean:4.0f}d | " + ' | '.join(f'{k}: {fmt(v)}' for k, v in out.items() if k.startswith(('a', 'b', 'c'))))
os.makedirs(HERE / 'outputs', exist_ok=True)
with (HERE / 'outputs' / 'sites_diagnostic.jsonl').open('w') as fh:
    for o in rec: fh.write(json.dumps(o) + '\n')
(HERE / 'outputs' / 'sites_diagnostic.txt').write_text('\n'.join(lines) + '\n')
