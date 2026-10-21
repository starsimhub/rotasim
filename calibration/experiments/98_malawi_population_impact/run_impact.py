"""Exp 98 -- Malawi population-impact sweep (herd-inclusive), 2-dose Rotarix
at 6/10wk. Ridges: exp97 VE-constrained fits (infnum primary; age_binned
secondary, known unable to reach the VE target). Unvaccinated reference is
the SAME 2-dose model at coverage=0 (not ode_model_age.py) -- the fine <6m
sub-binning shifts the equilibrium by 5-11% vs the base model, so comparing
across structures would bias VE (see README).

Grid: take 0.40-0.98 x coverage {0.40, 0.664, 0.85, 0.89 (Malawi real)} x
FOI {x1.0, x0.85, x0.7} x 6 seeds x 2 models. Task data travels through task
tuples (spawn-safe); BLAS threads pinned to 1 before numpy import.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys, pathlib, json, time
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(HERE))
from ode_model import ODEParams
import ode_model_age_vax2dose as vax

OUT_DIR = HERE / 'outputs'
OUT_DIR.mkdir(exist_ok=True)

TAKE_VALUES = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98]
COVERAGE_LEVELS = [0.40, 0.664, 0.85, 0.89]
FOI_SCALES = [1.0, 0.85, 0.7]
BIRTH_RATE, DEATH_RATE = 35, 8

MODELS = {
    'infnum': HERE.parents[0] / '97_malawi_ve_constrained' / 'outputs' / 'seed_runs_infnum.jsonl',
    'age_binned': HERE.parents[0] / '97_malawi_ve_constrained' / 'outputs' / 'seed_runs_age_binned.jsonl',
}


def params_from_seed(bp, foi_scale):
    return ODEParams(
        base_beta=np.exp(bp['log_base_beta']) * foi_scale,
        sus_after_1=bp['sus_after_1'], sus_r2=bp['sus_r2'], sus_r3=bp['sus_r3'],
        maternal_titer_median=np.exp(bp['log_titer_median']), maternal_titer_gsd=bp['titer_gsd'],
        maternal_titer_half_life_days=bp['titer_half_life_days'], maternal_hill_slope=bp['hill_slope'],
        maternal_immunity_efficacy=bp['maternal_efficacy'],
        birth_rate_per_1000=BIRTH_RATE, death_rate_per_1000=DEATH_RATE,
    )


def p_symp_spec(model_name, bp):
    if model_name == 'infnum':
        return ('infnum', [bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
    return ('age_binned', {'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'],
                           '12plus': bp['p_symp_age_12plus']})


def _run(task):
    model_name, seed, bp, foi, cov, take = task
    p = params_from_seed(bp, foi)
    sol = vax.simulate_age_vax(p, take=take, coverage_last=cov, n_agents=40_000, years=60, n_eval=400)
    rows = vax.aggregate_to_coarse(vax.summarize_by_age_vax(sol, p, p_symp_spec(model_name, bp)))
    return dict(model=model_name, seed=seed, foi_scale=foi, coverage=cov, take=take,
                n=[r['n_agents'] for r in rows], ir_all=[r['ir_all_per_100pm'] for r in rows],
                ir_symp=[r['ir_symp_per_100pm'] for r in rows])


if __name__ == '__main__':
    raw = OUT_DIR / 'raw_results.jsonl'
    done = set()
    if raw.exists():
        for line in raw.open():
            d = json.loads(line)
            done.add((d['model'], d['seed'], d['foi_scale'], d['coverage'], d['take']))

    tasks = []
    for model_name, path in MODELS.items():
        for r in (json.loads(l) for l in open(path)):
            for foi in FOI_SCALES:
                tasks.append((model_name, r['seed'], r['best_params'], foi, 0.0, 0.0))  # reference
                for cov in COVERAGE_LEVELS:
                    for take in TAKE_VALUES:
                        tasks.append((model_name, r['seed'], r['best_params'], foi, cov, take))
    todo = [t for t in tasks if (t[0], t[1], t[3], t[4], t[5]) not in done]
    print(f"{len(tasks) - len(todo)}/{len(tasks)} already done; running {len(todo)}")

    t0 = time.time()
    with mp.Pool(processes=mp.cpu_count()) as pool, raw.open('a') as f:
        for i, res in enumerate(pool.imap_unordered(_run, todo)):
            f.write(json.dumps(res) + '\n'); f.flush()
            if (i + 1) % 100 == 0 or i + 1 == len(todo):
                print(f"  {i + 1}/{len(todo)}  [{time.time() - t0:.0f}s]", flush=True)
    print(f"Done in {time.time() - t0:.0f}s")
