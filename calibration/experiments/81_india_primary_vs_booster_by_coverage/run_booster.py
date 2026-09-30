"""Exp 81a -- India: booster incremental impact at AK's revised realistic
primary-series take pins (0.5, 0.6 -- see README.md and check_ve_at_take.py:
Patel et al. ~58% seroconversion, AK's own 40% all-India TN estimate, and a
~50% population-level VE estimate all point lower than exp61/77's original
Nair-matched take=0.74), swept across booster take (0.75-0.95), timing
(6mo/9mo), and coverage (0.40/0.664/0.85, shared between primary and
booster as in exp68/80). Byte-for-byte reuse of ode_model_age_booster.py
(unchanged). Reuses exp80's already-computed unvax_raw.jsonl (the
unvaccinated baseline depends only on seed params, not take/booster).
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
import ode_model_age_booster as booster

OUT_DIR = HERE / 'outputs'
FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

BOOSTER_TIMINGS = ['6mo', '9mo']
PRIMARY_TAKE_VALUES = [0.5, 0.6]  # revised realistic-range pins (see README/check_ve_at_take.py)
BOOSTER_TAKE_VALUES = [0.75, 0.80, 0.85, 0.90, 0.95]
COVERAGE_LEVELS = [0.40, 0.664, 0.85]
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
    seed, timing, primary_take, booster_take, coverage = args
    p = params_from_seed(SEED_PARAMS[seed])
    sol, vp = booster.simulate_age_booster(
        p, take=primary_take, coverage3=coverage,
        booster_take=booster_take, booster_coverage=coverage, booster_timing=timing,
        n_agents=40_000, years=60, n_eval=400)
    rows = booster.summarize_by_age_booster(sol, p, vp)
    ir, pct = booster.ir_agg_canonical(rows, timing)
    return dict(seed=seed, timing=timing, primary_take=primary_take,
                booster_take=booster_take, coverage=coverage, ir=ir, pct=pct)


def rollup_ve(ir, pct, ir_u, idx):
    w = np.array([pct[i] for i in idx]); w = w / w.sum()
    ir_v = np.array([ir[i] for i in idx]); ir_uv = np.array([ir_u[i] for i in idx])
    return 1 - float(np.dot(w, ir_v)) / float(np.dot(w, ir_uv))


ROLLUP_BINS = {'<2y (pop-weighted)': [0, 1, 2], '6-23m (pop-weighted)': [1, 2]}

UNVAX_RAW = OUT_DIR / 'unvax_raw.jsonl'
BOOSTER_RAW = OUT_DIR / 'booster_raw.jsonl'
NOBOOST_RAW = OUT_DIR / 'noboost_raw.jsonl'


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
    booster_tasks = [(seed, timing, ptake, btake, cov)
                      for seed in SEED_PARAMS
                      for timing in BOOSTER_TIMINGS
                      for ptake in PRIMARY_TAKE_VALUES
                      for btake in BOOSTER_TAKE_VALUES
                      for cov in COVERAGE_LEVELS]
    noboost_tasks = [(seed, '6mo', ptake, 0.0, cov)
                      for seed in SEED_PARAMS for ptake in PRIMARY_TAKE_VALUES for cov in COVERAGE_LEVELS]

    done_unvax = _load_done(UNVAX_RAW, ['seed'])
    done_booster = _load_done(BOOSTER_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage'])
    done_noboost = _load_done(NOBOOST_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage'])
    unvax_todo = [s for s in unvax_tasks if (s,) not in done_unvax]
    booster_todo = [t for t in booster_tasks if t not in done_booster]
    noboost_todo = [t for t in noboost_tasks if t not in done_noboost]
    print(f"Resuming: {len(done_unvax)}/{len(unvax_tasks)} unvax, "
          f"{len(done_booster)}/{len(booster_tasks)} booster, "
          f"{len(done_noboost)}/{len(noboost_tasks)} noboost tasks already done.")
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
                if (i + 1) % 20 == 0 or i + 1 == len(booster_todo):
                    print(f"  booster {i+1}/{len(booster_todo)}  [{time.time()-t0:.0f}s]")
        with NOBOOST_RAW.open('a') as f:
            for i, res in enumerate(pool.imap_unordered(compute_booster, noboost_todo)):
                f.write(json.dumps(res) + '\n'); f.flush()
    print(f"Done in {time.time()-t0:.0f}s")

    unvax_results = {(d['seed'],): (d['ir'], d['pct']) for d in _load_done(UNVAX_RAW, ['seed']).values()}
    booster_results = _load_done(BOOSTER_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage'])
    noboost_results = _load_done(NOBOOST_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage'])

    def rows_for(results_dict):
        rows = []
        for key, d in results_dict.items():
            seed, timing, ptake, btake, cov = key
            ir_unvax, pct_unvax = unvax_results[(seed,)]
            ir_b, pct_b = d['ir'], d['pct']
            pop_ve = [1 - v / u if u > 0 else float('nan') for v, u in zip(ir_b, ir_unvax)]
            w = np.array(pct_b) / sum(pct_b)
            overall_ve = 1 - float(np.dot(w, ir_b)) / float(np.dot(w, ir_unvax))
            for label, ve in zip(AGE_LABELS, pop_ve):
                rows.append(dict(seed=seed, logL=SEED_LOGL[seed], timing=timing, primary_take=ptake,
                                  booster_take=btake, coverage=cov, age_bin=label, pop_impact_ve=ve))
            rows.append(dict(seed=seed, logL=SEED_LOGL[seed], timing=timing, primary_take=ptake,
                              booster_take=btake, coverage=cov, age_bin='ALL (population-wide)',
                              pop_impact_ve=overall_ve))
            for label, idx in ROLLUP_BINS.items():
                rows.append(dict(seed=seed, logL=SEED_LOGL[seed], timing=timing, primary_take=ptake,
                                  booster_take=btake, coverage=cov, age_bin=label,
                                  pop_impact_ve=rollup_ve(ir_b, pct_b, ir_unvax, idx)))
        return rows

    df = pd.DataFrame(rows_for(booster_results))
    df.to_csv(OUT_DIR / 'booster_results.csv', index=False)
    print(f"Saved outputs/booster_results.csv ({len(df)} rows)")
    df_nb = pd.DataFrame(rows_for(noboost_results))
    df_nb.to_csv(OUT_DIR / 'noboost_reference.csv', index=False)
    print(f"Saved outputs/noboost_reference.csv ({len(df_nb)} rows)")

    # ---- One incremental-impact figure per primary_take pin: booster VE - no-booster
    # VE, by age bin and coverage, one row per timing ----
    age_colors = plt.cm.tab10(np.linspace(0, 1, len(AGE_LABELS)))
    for ptake in PRIMARY_TAKE_VALUES:
        fig, axes = plt.subplots(len(BOOSTER_TIMINGS), len(COVERAGE_LEVELS), figsize=(15, 8), sharex=True, sharey=True)
        for i, timing in enumerate(BOOSTER_TIMINGS):
            for j, cov in enumerate(COVERAGE_LEVELS):
                ax = axes[i, j]
                for label, c in zip(AGE_LABELS, age_colors):
                    sub = df[(df.timing == timing) & (df.coverage == cov) & (df.primary_take == ptake) & (df.age_bin == label)]
                    nb = df_nb[(df_nb.coverage == cov) & (df_nb.primary_take == ptake) & (df_nb.age_bin == label)]
                    agg = sub.groupby('booster_take')['pop_impact_ve'].median()
                    nb_med = nb['pop_impact_ve'].median()
                    delta = (agg - nb_med) * 100
                    ax.plot(delta.index, delta.values, 'o-', color=c,
                            label=label if (i == 0 and j == 0) else None)
                ax.axhline(0, color='gray', lw=0.8)
                if i == 0:
                    ax.set_title(f'coverage={cov}')
                if j == 0:
                    ax.set_ylabel(f'booster @ {timing}\nIncremental pop. VE\nfrom booster (pct pts)')
                if i == len(BOOSTER_TIMINGS) - 1:
                    ax.set_xlabel('booster take')
        axes[0, 0].legend(fontsize=7, loc='upper left')
        plt.suptitle(f'Exp 81a: incremental booster impact at primary take={ptake} (revised realistic pin),\n'
                     'by age bin, timing x coverage', y=1.02)
        plt.tight_layout()
        fname = f'booster_incremental_by_coverage_take{int(ptake*100):03d}.png'
        plt.savefig(FIG_DIR / fname, dpi=140, bbox_inches='tight')
        print(f"Saved figures/{fname}")
