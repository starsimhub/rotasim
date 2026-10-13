"""Exp 91 -- Bangladesh: 4th-dose booster on top of the primary series,
BOTH models (age_binned + infnum), using exp89's corrected ridge (not
exp64/65's original mis-specified-likelihood fits -- see exp89/90).
Reuses India's exp68/81 ode_model_age_booster.py mechanism unchanged;
only ridge source and demographics differ. Same grid as India's
exp68/80/81: primary take {0.40,0.50,0.60}, booster take 0.75-0.95,
timing 6mo/9mo, coverage 0.40/0.664/0.85.

Task data (seed params) passed directly through task tuples, not via
module-level globals reassigned per model -- this environment's
multiprocessing uses 'spawn', under which a global reassigned after
import is invisible to workers (see exp88's SUMMARY/the
feedback_multiprocessing_spawn_vs_fork_globals memory note).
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
PRIMARY_TAKE_VALUES = [0.40, 0.50, 0.60]
BOOSTER_TAKE_VALUES = [0.75, 0.80, 0.85, 0.90, 0.95]
COVERAGE_LEVELS = [0.40, 0.664, 0.85]
AGE_LABELS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']
BIRTH_RATE, DEATH_RATE = 19, 6  # Bangladesh

MODELS = {
    'age_binned': CALIB / 'experiments/89_bangladesh_visit_binned_survival/outputs/seed_runs_age_binned.jsonl',
    'infnum': CALIB / 'experiments/89_bangladesh_visit_binned_survival/outputs/seed_runs_infnum.jsonl',
}


def params_from_seed(best_params):
    return ODEParams(
        base_beta=np.exp(best_params['log_base_beta']),
        sus_after_1=best_params['sus_after_1'], sus_r2=best_params['sus_r2'], sus_r3=best_params['sus_r3'],
        maternal_titer_median=np.exp(best_params['log_titer_median']), maternal_titer_gsd=best_params['titer_gsd'],
        maternal_titer_half_life_days=best_params['titer_half_life_days'], maternal_hill_slope=best_params['hill_slope'],
        maternal_immunity_efficacy=best_params['maternal_efficacy'],
        birth_rate_per_1000=BIRTH_RATE, death_rate_per_1000=DEATH_RATE,
    )


def rollup_ve(ir, pct, ir_u, idx):
    w = np.array([pct[i] for i in idx]); w = w / w.sum()
    ir_v = np.array([ir[i] for i in idx]); ir_uv = np.array([ir_u[i] for i in idx])
    return 1 - float(np.dot(w, ir_v)) / float(np.dot(w, ir_uv))


ROLLUP_BINS = {'<2y (pop-weighted)': [0, 1, 2], '6-23m (pop-weighted)': [1, 2]}


def _wrap_unvax(a):
    seed, seed_params = a
    p = params_from_seed(seed_params)
    sol = base.simulate_age(p, n_agents=40_000, years=60, n_eval=400)
    rows = base.summarize_by_age(sol, p)
    ir = [r['ir_all_per_100pm'] for r in rows]; pct = [r['pct_of_pop'] for r in rows]
    return dict(seed=seed, ir=ir, pct=pct)


def _wrap_booster(a):
    seed, seed_params, timing, primary_take, booster_take, coverage = a
    p = params_from_seed(seed_params)
    sol, vp = booster.simulate_age_booster(
        p, take=primary_take, coverage3=coverage,
        booster_take=booster_take, booster_coverage=coverage, booster_timing=timing,
        n_agents=40_000, years=60, n_eval=400)
    rows = booster.summarize_by_age_booster(sol, p, vp)
    ir, pct = booster.ir_agg_canonical(rows, timing)
    return dict(seed=seed, timing=timing, primary_take=primary_take,
                booster_take=booster_take, coverage=coverage, ir=ir, pct=pct)


def _load_done(path, keys):
    if not path.exists():
        return {}
    out = {}
    for line in path.open():
        d = json.loads(line)
        out[tuple(d[k] for k in keys)] = d
    return out


def run_one_model(model_name, seeds_path):
    print(f"\n=== model={model_name} ===")
    SEEDS = [json.loads(l) for l in open(seeds_path)]
    SEED_PARAMS = {r['seed']: r['best_params'] for r in SEEDS}
    SEED_LOGL = {r['seed']: r['best_logL'] for r in SEEDS}

    UNVAX_RAW = OUT_DIR / f'unvax_raw_{model_name}.jsonl'
    BOOSTER_RAW = OUT_DIR / f'booster_raw_{model_name}.jsonl'
    NOBOOST_RAW = OUT_DIR / f'noboost_raw_{model_name}.jsonl'

    unvax_tasks = [(seed, SEED_PARAMS[seed]) for seed in SEED_PARAMS]
    booster_tasks = [(seed, SEED_PARAMS[seed], timing, ptake, btake, cov)
                      for seed in SEED_PARAMS
                      for timing in BOOSTER_TIMINGS
                      for ptake in PRIMARY_TAKE_VALUES
                      for btake in BOOSTER_TAKE_VALUES
                      for cov in COVERAGE_LEVELS]
    noboost_tasks = [(seed, SEED_PARAMS[seed], '6mo', ptake, 0.0, cov)
                      for seed in SEED_PARAMS for ptake in PRIMARY_TAKE_VALUES for cov in COVERAGE_LEVELS]

    done_unvax = _load_done(UNVAX_RAW, ['seed'])
    done_booster = _load_done(BOOSTER_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage'])
    done_noboost = _load_done(NOBOOST_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage'])
    unvax_todo = [t for t in unvax_tasks if (t[0],) not in done_unvax]
    booster_todo = [t for t in booster_tasks if (t[0], t[2], t[3], t[4], t[5]) not in done_booster]
    noboost_todo = [t for t in noboost_tasks if (t[0], t[2], t[3], t[4], t[5]) not in done_noboost]
    print(f"Resuming: {len(done_unvax)}/{len(unvax_tasks)} unvax, {len(done_booster)}/{len(booster_tasks)} booster, "
          f"{len(done_noboost)}/{len(noboost_tasks)} noboost tasks already done.")

    t0 = time.time()
    with mp.Pool(processes=mp.cpu_count()) as pool:
        if unvax_todo:
            with UNVAX_RAW.open('a') as f:
                for i, res in enumerate(pool.imap_unordered(_wrap_unvax, unvax_todo)):
                    f.write(json.dumps(res) + '\n'); f.flush()
        with BOOSTER_RAW.open('a') as f:
            for i, res in enumerate(pool.imap_unordered(_wrap_booster, booster_todo)):
                f.write(json.dumps(res) + '\n'); f.flush()
                if (i + 1) % 40 == 0 or i + 1 == len(booster_todo):
                    print(f"  [{model_name}] booster {i+1}/{len(booster_todo)}  [{time.time()-t0:.0f}s]")
        with NOBOOST_RAW.open('a') as f:
            for i, res in enumerate(pool.imap_unordered(_wrap_booster, noboost_todo)):
                f.write(json.dumps(res) + '\n'); f.flush()
    print(f"[{model_name}] Done in {time.time()-t0:.0f}s")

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
                rows.append(dict(model=model_name, seed=seed, logL=SEED_LOGL[seed], timing=timing,
                                  primary_take=ptake, booster_take=btake, coverage=cov,
                                  age_bin=label, pop_impact_ve=ve))
            rows.append(dict(model=model_name, seed=seed, logL=SEED_LOGL[seed], timing=timing,
                              primary_take=ptake, booster_take=btake, coverage=cov,
                              age_bin='ALL (population-wide)', pop_impact_ve=overall_ve))
            for label, idx in ROLLUP_BINS.items():
                rows.append(dict(model=model_name, seed=seed, logL=SEED_LOGL[seed], timing=timing,
                                  primary_take=ptake, booster_take=btake, coverage=cov,
                                  age_bin=label, pop_impact_ve=rollup_ve(ir_b, pct_b, ir_unvax, idx)))
        return rows

    return pd.DataFrame(rows_for(booster_results)), pd.DataFrame(rows_for(noboost_results))


if __name__ == '__main__':
    all_booster, all_noboost = [], []
    for model_name, seeds_path in MODELS.items():
        df_b, df_nb = run_one_model(model_name, seeds_path)
        all_booster.append(df_b)
        all_noboost.append(df_nb)

    df = pd.concat(all_booster, ignore_index=True)
    df_nb = pd.concat(all_noboost, ignore_index=True)
    df.to_csv(OUT_DIR / 'booster_results.csv', index=False)
    df_nb.to_csv(OUT_DIR / 'noboost_reference.csv', index=False)
    print(f"\nSaved outputs/booster_results.csv ({len(df)} rows), outputs/noboost_reference.csv ({len(df_nb)} rows)")

    # ---- Figure: TOTAL population-impact VE with booster (solid) vs. without
    # (dotted), at primary_take=0.50, coverage=0.664 mid-reference, one row
    # per model, one column per timing, colored by age bin ----
    cov_ref = 0.664; ptake_ref = 0.50
    fig, axes = plt.subplots(len(MODELS), len(BOOSTER_TIMINGS), figsize=(13, 10), sharex=True, sharey=True)
    age_colors = plt.cm.tab10(np.linspace(0, 1, len(AGE_LABELS)))
    for i, model_name in enumerate(MODELS):
        for j, timing in enumerate(BOOSTER_TIMINGS):
            ax = axes[i, j]
            for label, c in zip(AGE_LABELS, age_colors):
                sub = df[(df.model == model_name) & (df.timing == timing) & (df.coverage == cov_ref)
                         & (df.primary_take == ptake_ref) & (df.age_bin == label)]
                nb = df_nb[(df_nb.model == model_name) & (df_nb.coverage == cov_ref)
                           & (df_nb.primary_take == ptake_ref) & (df_nb.age_bin == label)]
                agg = sub.groupby('booster_take')['pop_impact_ve'].agg(['median', 'min', 'max']).sort_index()
                nb_med = nb['pop_impact_ve'].median() * 100
                ax.plot(agg.index, agg['median'] * 100, 'o-', color=c, label=label if (i == 0 and j == 0) else None)
                ax.fill_between(agg.index, agg['min'] * 100, agg['max'] * 100, color=c, alpha=0.12)
                ax.axhline(nb_med, color=c, ls=':', lw=1.2)
            ax.axhline(75, color='black', ls='--', lw=1, alpha=0.6)
            if i == 0:
                ax.set_title(f'booster @ {timing}')
            if j == 0:
                ax.set_ylabel(f'{model_name}\nPop.-impact VE (%)')
            if i == len(MODELS) - 1:
                ax.set_xlabel('booster take')
    axes[0, 0].legend(fontsize=7, loc='lower right')
    plt.suptitle(f'Exp 91: Bangladesh TOTAL population-impact VE with booster (solid) vs. without (dotted)\n'
                 f'primary take={ptake_ref}, coverage={cov_ref}, both models\n'
                 f'(black dashed = 75% threshold; shading = min/max across 6 ridge draws)', y=1.04)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'booster_total_ve.png', dpi=140, bbox_inches='tight')
    print("Saved figures/booster_total_ve.png")
