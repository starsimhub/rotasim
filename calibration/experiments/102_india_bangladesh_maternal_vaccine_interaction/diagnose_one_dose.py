"""Exp 102 add-on: model-implied one-dose / two-dose VE ratio under the independence default (m = 0.43, course take 0.6
defines p_U over the full schedule; the one-dose arm receives only the FIRST dose). Empirical anchors (AK): VIMC analysis
one-dose efficacy = 57% of two-dose; Ecuador one-dose impact > 50% of two-dose. Covers Malawi (exp101 fits) and
Bangladesh/India (exp94/83/85 fits under the exp102 mechanism). Writes outputs/one_dose_ratio.{jsonl,txt}."""
import sys, pathlib, json, importlib.util, os
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(EXP / '101_malawi_maternal_vaccine_interaction'))
import maternal_common as MC
import cohort_india_maternal as MI, cohort_bd_age_binned_maternal as MBA, cohort_bd_infnum_maternal as MBI
L = lambda p: [json.loads(l) for l in open(p)]
lines = []
def log(msg): print(msg, flush=True); lines.append(msg)

def load(path, name):
    sys.path.insert(0, str(pathlib.Path(path).parent))
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

rec = []
# ---------- Malawi (exp101 worker; one-dose arm by truncating dose_ages_days to the first dose) ----------
import run_one_seed as R101
orig = R101.simulate_cohort
def first_dose_only(cp, **kw):
    if kw.get('dose_ages_days'): kw = dict(kw, dose_ages_days=kw['dose_ages_days'][:1])
    return orig(cp, **kw)
for model in ('infage', 'mono', 'agebinned'):
    names, _ = R101.names_bounds(model)
    for r in L(EXP / f'101_malawi_maternal_vaccine_interaction/outputs/seed_runs_{model}_ve_m043.jsonl'):
        x = [r['best_params'][k] for k in names]
        R101.simulate_cohort = orig;           ve2 = R101.composite_logL(x, 've', model, 0.43)[2]
        R101.simulate_cohort = first_dose_only; ve1 = R101.composite_logL(x, 've', model, 0.43)[2]
        R101.simulate_cohort = orig
        rec.append(dict(site='Malawi', model=model, seed=r['seed'], ve2=[ve2], ve1=[ve1], ratio=[ve1 / ve2 if ve2 > 0 else None]))
        log(f"Malawi {model:10s} seed {str(r['seed'])[-3:]:>3s}  VE2={ve2:.3f} VE1={ve1:.3f} ratio={ve1 / ve2:.2f}")
R101.simulate_cohort = orig

# ---------- Bangladesh / India ----------
bd_ab = load(str(EXP / '94_bangladesh_take_pin_revision/run_one_seed_age_binned.py'), 'bd_ab')
bd_in = load(str(EXP / '94_bangladesh_take_pin_revision/run_one_seed_infnum.py'), 'bd_in')
ind83 = load(str(EXP / '83_india_ve_constrained_tn_regenerated/run_one_seed.py'), 'ind83')
ind85 = load(str(EXP / '85_india_ve_constrained_nair_take06/run_one_seed.py'), 'ind85')
SETS = [('Bangladesh age_binned', bd_ab, MBA.simulate_cohort, [70., 119.], '94_bangladesh_take_pin_revision/outputs/seed_runs_age_binned.jsonl', 'bd'),
        ('Bangladesh infnum', bd_in, MBI.simulate_cohort, [70., 119.], '94_bangladesh_take_pin_revision/outputs/seed_runs_infnum.jsonl', 'bd'),
        ('India TN', ind83, MI.simulate_cohort, [42., 70., 98.], '83_india_ve_constrained_tn_regenerated/outputs/seed_runs.jsonl', 'in'),
        ('India Nair', ind85, MI.simulate_cohort, [42., 70., 98.], '85_india_ve_constrained_nair_take06/outputs/seed_runs.jsonl', 'in')]
def run(mod, kind, x):
    if kind == 'bd': r = mod.composite_logL(x); return [r[2], r[3]]
    return [mod.composite_logL_binned_with_ve(x)[2]]
for label, mod, msim, sched, f, kind in SETS:
    names = mod.PARAM_NAMES if kind == 'bd' else mod.exp57.PARAM_NAMES
    holder = mod if kind == 'bd' else mod.cohort_model
    orig_sim = holder.simulate_cohort
    for r in L(EXP / f):
        x = [r['best_params'][k] for k in names]
        holder.simulate_cohort = MC.make_shim(msim, sched, 0.6, 0.43);                          v2 = run(mod, kind, x)
        holder.simulate_cohort = MC.make_shim(msim, sched, 0.6, 0.43, apply_schedule=sched[:1]); v1 = run(mod, kind, x)
        holder.simulate_cohort = orig_sim
        ratio = [a / b if b > 0 else None for a, b in zip(v1, v2)]
        rec.append(dict(site=label, seed=r['seed'], ve2=v2, ve1=v1, ratio=ratio))
        log(f"{label:22s} seed {str(r['seed'])[-3:]:>3s}  VE2=" + '/'.join(f'{v:.3f}' for v in v2) + '  VE1=' + '/'.join(f'{v:.3f}' for v in v1) +
            '  ratio=' + '/'.join('na' if q is None else f'{q:.2f}' for q in ratio))
os.makedirs(HERE / 'outputs', exist_ok=True)
with (HERE / 'outputs' / 'one_dose_ratio.jsonl').open('w') as fh:
    for o in rec: fh.write(json.dumps(o) + '\n')
(HERE / 'outputs' / 'one_dose_ratio.txt').write_text('\n'.join(lines) + '\n')
