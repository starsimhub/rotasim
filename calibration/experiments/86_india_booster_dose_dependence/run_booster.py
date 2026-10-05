"""Exp 86 -- India: how much does the booster's dose-history-independence
assumption matter? Reuses exp81's exact grid (ridge=exp74 unconstrained,
primary take in {0.5, 0.6}, booster take 0.75-0.95, coverage
0.40/0.664/0.85, BOTH booster timings) but adds a `require_prior_dose`
dimension (False = exp68's original dose-blind assumption, True =
booster restricted to children who received >=1 primary dose). See
ode_model_age_booster_dosedep.py and README.md for the mechanism; its
require_prior_dose=False path was validated to exactly reproduce the
original ode_model_age_booster.py before this grid was trusted.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys, pathlib, json, time
import numpy as np, pandas as pd
import multiprocessing as mp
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
import ode_model_age_booster_dosedep as booster

OUT_DIR = HERE / 'outputs'
FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

BOOSTER_TIMINGS = ['6mo', '9mo']
PRIMARY_TAKE_VALUES = [0.5, 0.6]
BOOSTER_TAKE_VALUES = [0.75, 0.80, 0.85, 0.90, 0.95]
COVERAGE_LEVELS = [0.40, 0.664, 0.85]
REQUIRE_PRIOR_DOSE_VALUES = [False, True]
AGE_LABELS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']

SEEDS = [json.loads(l) for l in open(CALIB / 'experiments/74_india_visit_binned_survival/outputs/seed_runs.jsonl')]
SEED_PARAMS = {r['seed']: r['best_params'] for r in SEEDS}
SEED_LOGL = {r['seed']: r['best_logL'] for r in SEEDS}


def params_from_seed(best_params):
    return ODEParams(
        base_beta=np.exp(best_params['log_base_beta']),
        sus_after_1=best_params['sus_after_1'], sus_r2=best_params['sus_r2'], sus_r3=best_params['sus_r3'],
        maternal_titer_median=np.exp(best_params['log_titer_median']), maternal_titer_gsd=best_params['titer_gsd'],
        maternal_titer_half_life_days=best_params['titer_half_life_days'], maternal_hill_slope=best_params['hill_slope'],
        maternal_immunity_efficacy=best_params['maternal_efficacy'],
        birth_rate_per_1000=16, death_rate_per_1000=7,
    )


def compute_unvax(seed):
    p = params_from_seed(SEED_PARAMS[seed])
    sol = base.simulate_age(p, n_agents=40_000, years=60, n_eval=400)
    rows = base.summarize_by_age(sol, p)
    ir = [r['ir_all_per_100pm'] for r in rows]; pct = [r['pct_of_pop'] for r in rows]
    return dict(seed=seed, ir=ir, pct=pct)


def compute_booster(args):
    seed, timing, primary_take, booster_take, coverage, require_prior_dose = args
    p = params_from_seed(SEED_PARAMS[seed])
    sol, vp = booster.simulate_age_booster(
        p, take=primary_take, coverage3=coverage,
        booster_take=booster_take, booster_coverage=coverage, booster_timing=timing,
        n_agents=40_000, years=60, n_eval=400, require_prior_dose=require_prior_dose)
    rows = booster.summarize_by_age_booster(sol, p, vp)
    ir, pct = booster.ir_agg_canonical(rows, timing)
    return dict(seed=seed, timing=timing, primary_take=primary_take,
                booster_take=booster_take, coverage=coverage,
                require_prior_dose=require_prior_dose, ir=ir, pct=pct)


def rollup_ve(ir, pct, ir_u, idx):
    w = np.array([pct[i] for i in idx]); w = w / w.sum()
    ir_v = np.array([ir[i] for i in idx]); ir_uv = np.array([ir_u[i] for i in idx])
    return 1 - float(np.dot(w, ir_v)) / float(np.dot(w, ir_uv))


ROLLUP_BINS = {'<2y (pop-weighted)': [0, 1, 2], '6-23m (pop-weighted)': [1, 2]}

UNVAX_RAW = OUT_DIR / 'unvax_raw.jsonl'
BOOSTER_RAW = OUT_DIR / 'booster_raw.jsonl'


def _load_done(path, keys):
    if not path.exists():
        return {}
    out = {}
    for line in path.open():
        d = json.loads(line)
        out[tuple(d[k] for k in keys)] = d
    return out


if __name__ == '__main__':
    unvax_tasks = list(SEED_PARAMS.keys())
    booster_tasks = [(seed, timing, ptake, btake, cov, req)
                      for seed in SEED_PARAMS
                      for timing in BOOSTER_TIMINGS
                      for ptake in PRIMARY_TAKE_VALUES
                      for btake in BOOSTER_TAKE_VALUES
                      for cov in COVERAGE_LEVELS
                      for req in REQUIRE_PRIOR_DOSE_VALUES]

    done_unvax = _load_done(UNVAX_RAW, ['seed'])
    done_booster = _load_done(BOOSTER_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage', 'require_prior_dose'])
    unvax_todo = [s for s in unvax_tasks if (s,) not in done_unvax]
    booster_todo = [t for t in booster_tasks if t not in done_booster]
    print(f"Resuming: {len(done_unvax)}/{len(unvax_tasks)} unvax and "
          f"{len(done_booster)}/{len(booster_tasks)} booster tasks already done.")
    print(f"Running {len(unvax_todo)} unvax + {len(booster_todo)} booster sims via "
          f"multiprocessing.Pool ({mp.cpu_count()} cores)...")
    t0 = time.time()
    with mp.Pool(processes=mp.cpu_count()) as pool:
        if unvax_todo:
            with UNVAX_RAW.open('a') as f:
                for i, res in enumerate(pool.imap_unordered(compute_unvax, unvax_todo)):
                    f.write(json.dumps(res) + '\n'); f.flush()
                    print(f"  unvax {i+1}/{len(unvax_todo)}  [{time.time()-t0:.0f}s]")
        with BOOSTER_RAW.open('a') as f:
            for i, res in enumerate(pool.imap_unordered(compute_booster, booster_todo)):
                f.write(json.dumps(res) + '\n'); f.flush()
                if (i + 1) % 40 == 0 or i + 1 == len(booster_todo):
                    print(f"  booster {i+1}/{len(booster_todo)}  [{time.time()-t0:.0f}s]")
    print(f"Done in {time.time()-t0:.0f}s")

    unvax_results = {(d['seed'],): (d['ir'], d['pct']) for d in _load_done(UNVAX_RAW, ['seed']).values()}
    booster_results = _load_done(BOOSTER_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage', 'require_prior_dose'])

    rows_out = []
    for key, d in booster_results.items():
        seed, timing, ptake, btake, cov, req = key
        ir_unvax, pct_unvax = unvax_results[(seed,)]
        ir_b, pct_b = d['ir'], d['pct']
        pop_ve = [1 - v / u if u > 0 else float('nan') for v, u in zip(ir_b, ir_unvax)]
        w = np.array(pct_b) / sum(pct_b)
        overall_unvax = float(np.dot(w, ir_unvax)); overall_b = float(np.dot(w, ir_b))
        overall_ve = 1 - overall_b / overall_unvax
        for label, ve in zip(AGE_LABELS, pop_ve):
            rows_out.append(dict(seed=seed, logL=SEED_LOGL[seed], timing=timing, primary_take=ptake,
                                  booster_take=btake, coverage=cov, require_prior_dose=req,
                                  age_bin=label, pop_impact_ve=ve))
        rows_out.append(dict(seed=seed, logL=SEED_LOGL[seed], timing=timing, primary_take=ptake,
                              booster_take=btake, coverage=cov, require_prior_dose=req,
                              age_bin='ALL (population-wide)', pop_impact_ve=overall_ve))
        for label, idx in ROLLUP_BINS.items():
            rows_out.append(dict(seed=seed, logL=SEED_LOGL[seed], timing=timing, primary_take=ptake,
                                  booster_take=btake, coverage=cov, require_prior_dose=req,
                                  age_bin=label, pop_impact_ve=rollup_ve(ir_b, pct_b, ir_unvax, idx)))

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT_DIR / 'booster_results.csv', index=False)
    print(f"Saved outputs/booster_results.csv ({len(df)} rows)")

    # ---- Figure: incremental impact LOST by requiring prior dose, by age
    # bin, at mid coverage, one panel per timing x primary_take ----
    mid_cov = 0.664
    fig, axes = plt.subplots(len(BOOSTER_TIMINGS), len(PRIMARY_TAKE_VALUES), figsize=(13, 9), sharex=True, sharey=True)
    age_colors = plt.cm.tab10(np.linspace(0, 1, len(AGE_LABELS)))
    for i, timing in enumerate(BOOSTER_TIMINGS):
        for j, ptake in enumerate(PRIMARY_TAKE_VALUES):
            ax = axes[i, j]
            for label, c in zip(AGE_LABELS, age_colors):
                sub_f = df[(df.timing == timing) & (df.coverage == mid_cov) & (df.primary_take == ptake)
                           & (df.age_bin == label) & (~df.require_prior_dose)]
                sub_t = df[(df.timing == timing) & (df.coverage == mid_cov) & (df.primary_take == ptake)
                           & (df.age_bin == label) & (df.require_prior_dose)]
                agg_f = sub_f.groupby('booster_take')['pop_impact_ve'].median()
                agg_t = sub_t.groupby('booster_take')['pop_impact_ve'].median()
                delta = (agg_t - agg_f) * 100  # change from requiring prior dose
                ax.plot(delta.index, delta.values, 'o-', color=c, label=label if (i == 0 and j == 0) else None)
            ax.axhline(0, color='gray', lw=0.8)
            if i == 0:
                ax.set_title(f'primary take={ptake}')
            if j == 0:
                ax.set_ylabel(f'booster @ {timing}\nChange in pop. VE from\nrequiring prior dose (pct pts)')
            if i == len(BOOSTER_TIMINGS) - 1:
                ax.set_xlabel('booster take')
    axes[0, 0].legend(fontsize=7, loc='lower left')
    plt.suptitle(f'Exp 86: impact of requiring >=1 prior primary dose for booster eligibility\n'
                 f'(coverage={mid_cov}, by age bin, timing x primary take; negative = assumption cost impact)', y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'dose_dependence_impact.png', dpi=140, bbox_inches='tight')
    print("Saved figures/dose_dependence_impact.png")
