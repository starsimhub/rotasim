"""Exp 68 -- India: population-level impact of a 4th booster dose on top of
the primary series, across booster timing (6mo/9mo) x primary-series take
(0.40/0.50/0.60, revised down from exp60-63's optimistic sweep) x booster
take (0.75-0.95) x coverage (0.40/0.664/0.85, exp60-63's convention, shared
between primary cascade and booster) x exp58's 6 ridge draws. See README.md
for the mechanism (booster independent of primary-dose completion) and the
one flagged simplifying assumption.
"""
import os
# MUST be set before numpy is imported anywhere (see exp63's note): the
# booster model's ~440-462-state Jacobian crosses OpenBLAS's auto-threading
# threshold; a forked multiprocessing worker's first big BLAS op can
# deadlock post-fork without this.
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

SEEDS = [json.loads(l) for l in open(CALIB / 'experiments/58_india_ode_seed_stability/outputs/seed_runs.jsonl')]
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
    """Population-weighted VE over a SUBSET of the 5 canonical age bins
    (weights = the vaccinated-equilibrium pct_of_pop for those bins only,
    renormalized) -- e.g. '<2y' (idx 0,1,2) or '6-23m' (idx 1,2), the bands
    AK's real-world India VE analysis reports on, so model output is
    directly comparable to that empirical anchor rather than only to the
    full-population number."""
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
    booster_tasks = [(seed, timing, ptake, btake, cov)
                      for seed in SEED_PARAMS
                      for timing in BOOSTER_TIMINGS
                      for ptake in PRIMARY_TAKE_VALUES
                      for btake in BOOSTER_TAKE_VALUES
                      for cov in COVERAGE_LEVELS]

    done_unvax = _load_done(UNVAX_RAW, ['seed'])
    done_booster = _load_done(BOOSTER_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage'])
    unvax_todo = [s for s in unvax_tasks if (s,) not in done_unvax]
    booster_todo = [t for t in booster_tasks if t not in done_booster]
    print(f"Resuming: {len(done_unvax)}/{len(unvax_tasks)} unvax and "
          f"{len(done_booster)}/{len(booster_tasks)} booster tasks already done.")
    print(f"Running {len(unvax_todo)} unvax + {len(booster_todo)} booster sims via "
          f"multiprocessing.Pool ({mp.cpu_count()} cores), writing incrementally...")
    t0 = time.time()
    with mp.Pool(processes=mp.cpu_count()) as pool:
        with UNVAX_RAW.open('a') as f:
            for i, res in enumerate(pool.imap_unordered(compute_unvax, unvax_todo)):
                f.write(json.dumps(res) + '\n'); f.flush()
                print(f"  unvax {i+1}/{len(unvax_todo)}  [{time.time()-t0:.0f}s]")
        with BOOSTER_RAW.open('a') as f:
            for i, res in enumerate(pool.imap_unordered(compute_booster, booster_todo)):
                f.write(json.dumps(res) + '\n'); f.flush()
                if (i + 1) % 20 == 0 or i + 1 == len(booster_todo):
                    print(f"  booster {i+1}/{len(booster_todo)}  [{time.time()-t0:.0f}s]")
    print(f"Done in {time.time()-t0:.0f}s")

    unvax_results = {(d['seed'],): (d['ir'], d['pct']) for d in _load_done(UNVAX_RAW, ['seed']).values()}
    booster_results = _load_done(BOOSTER_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage'])

    rows_out = []
    for key, d in booster_results.items():
        seed, timing, ptake, btake, cov = key
        ir_unvax, pct_unvax = unvax_results[(seed,)]
        ir_b, pct_b = d['ir'], d['pct']
        pop_ve = [1 - v / u if u > 0 else float('nan') for v, u in zip(ir_b, ir_unvax)]
        w = np.array(pct_b) / sum(pct_b)
        overall_unvax = float(np.dot(w, ir_unvax)); overall_b = float(np.dot(w, ir_b))
        overall_ve = 1 - overall_b / overall_unvax
        for label, ve in zip(AGE_LABELS, pop_ve):
            rows_out.append(dict(seed=seed, logL=SEED_LOGL[seed], timing=timing, primary_take=ptake,
                                  booster_take=btake, coverage=cov, age_bin=label, pop_impact_ve=ve))
        rows_out.append(dict(seed=seed, logL=SEED_LOGL[seed], timing=timing, primary_take=ptake,
                              booster_take=btake, coverage=cov, age_bin='ALL (population-wide)',
                              pop_impact_ve=overall_ve))
        for label, idx in ROLLUP_BINS.items():
            rows_out.append(dict(seed=seed, logL=SEED_LOGL[seed], timing=timing, primary_take=ptake,
                                  booster_take=btake, coverage=cov, age_bin=label,
                                  pop_impact_ve=rollup_ve(ir_b, pct_b, ir_unvax, idx)))

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT_DIR / 'booster_results.csv', index=False)
    print(f"Saved outputs/booster_results.csv ({len(df)} rows)")

    # ---- also compute the primary-series-ONLY (no booster) VE at the same
    # primary_take/coverage grid, for the "how much does the booster add"
    # comparison -- booster_take irrelevant here, so just booster_coverage=0 ----
    print("Computing no-booster reference (booster_coverage=0) for comparison...")
    noboost_tasks = [(seed, '6mo', ptake, 0.0, cov)  # timing doesn't matter when booster_coverage=0
                      for seed in SEED_PARAMS for ptake in PRIMARY_TAKE_VALUES for cov in COVERAGE_LEVELS]
    NOBOOST_RAW = OUT_DIR / 'noboost_raw.jsonl'
    done_noboost = _load_done(NOBOOST_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage'])
    noboost_todo = [t for t in noboost_tasks if t not in done_noboost]
    with mp.Pool(processes=mp.cpu_count()) as pool:
        with NOBOOST_RAW.open('a') as f:
            for res in pool.imap_unordered(compute_booster, noboost_todo):
                f.write(json.dumps(res) + '\n'); f.flush()
    noboost_results = _load_done(NOBOOST_RAW, ['seed', 'timing', 'primary_take', 'booster_take', 'coverage'])
    rows_nb = []
    for key, d in noboost_results.items():
        seed, timing, ptake, btake, cov = key
        ir_unvax, pct_unvax = unvax_results[(seed,)]
        ir_b, pct_b = d['ir'], d['pct']
        pop_ve = [1 - v / u if u > 0 else float('nan') for v, u in zip(ir_b, ir_unvax)]
        w = np.array(pct_b) / sum(pct_b)
        overall_ve = 1 - float(np.dot(w, ir_b)) / float(np.dot(w, ir_unvax))
        for label, ve in zip(AGE_LABELS, pop_ve):
            rows_nb.append(dict(seed=seed, primary_take=ptake, coverage=cov, age_bin=label, pop_impact_ve=ve))
        rows_nb.append(dict(seed=seed, primary_take=ptake, coverage=cov,
                             age_bin='ALL (population-wide)', pop_impact_ve=overall_ve))
        for label, idx in ROLLUP_BINS.items():
            rows_nb.append(dict(seed=seed, primary_take=ptake, coverage=cov, age_bin=label,
                                 pop_impact_ve=rollup_ve(ir_b, pct_b, ir_unvax, idx)))
    df_nb = pd.DataFrame(rows_nb)
    df_nb.to_csv(OUT_DIR / 'noboost_reference.csv', index=False)
    print(f"Saved outputs/noboost_reference.csv ({len(df_nb)} rows)")

    # ---- Figure 1: population-wide VE vs booster_take, one row per timing,
    # one column per coverage, lines = primary_take, dots-per-seed shown as
    # median with min/max shading across the 6 ridge draws ----
    df_all = df[df.age_bin == 'ALL (population-wide)']
    fig, axes = plt.subplots(len(BOOSTER_TIMINGS), len(COVERAGE_LEVELS), figsize=(14, 8), sharex=True, sharey=True)
    ptake_colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(PRIMARY_TAKE_VALUES)))
    for i, timing in enumerate(BOOSTER_TIMINGS):
        for j, cov in enumerate(COVERAGE_LEVELS):
            ax = axes[i, j]
            for ptake, c in zip(PRIMARY_TAKE_VALUES, ptake_colors):
                sub = df_all[(df_all.timing == timing) & (df_all.coverage == cov) & (df_all.primary_take == ptake)]
                agg = sub.groupby('booster_take')['pop_impact_ve'].agg(['median', 'min', 'max']).sort_index()
                ax.plot(agg.index, agg['median'] * 100, 'o-', color=c,
                        label=f'primary take={ptake}' if (i == 0 and j == 0) else None)
                ax.fill_between(agg.index, agg['min'] * 100, agg['max'] * 100, color=c, alpha=0.15)
                # no-booster reference line at this (ptake, cov)
                nb = df_nb[(df_nb.age_bin == 'ALL (population-wide)') & (df_nb.primary_take == ptake)
                           & (df_nb.coverage == cov)]
                ax.axhline(nb['pop_impact_ve'].median() * 100, color=c, ls=':', lw=1)
            if i == 0:
                ax.set_title(f'coverage={cov}')
            if j == 0:
                ax.set_ylabel(f'booster @ {timing}\nPop. VE (%)')
            if i == len(BOOSTER_TIMINGS) - 1:
                ax.set_xlabel('booster take')
    axes[0, 0].legend(fontsize=7, loc='lower right')
    plt.suptitle('Exp 68: population-wide VE vs booster take, by timing x coverage\n'
                 '(dotted lines = no-booster reference at matching primary take/coverage; '
                 'shading = min/max across 6 ridge draws)', y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'booster_ve_grid.png', dpi=140, bbox_inches='tight')
    print("Saved figures/booster_ve_grid.png")

    # ---- Figure 2: incremental impact of the booster (booster VE - no-booster VE),
    # by age bin, at the mid coverage level, one panel per timing ----
    mid_cov = 0.664
    fig2, axes2 = plt.subplots(1, len(BOOSTER_TIMINGS), figsize=(12, 4.5), sharey=True)
    for ax, timing in zip(axes2, BOOSTER_TIMINGS):
        for label, c in zip(AGE_LABELS, plt.cm.tab10(np.linspace(0, 1, len(AGE_LABELS)))):
            sub = df[(df.timing == timing) & (df.coverage == mid_cov) & (df.age_bin == label)]
            nb = df_nb[(df_nb.coverage == mid_cov) & (df_nb.age_bin == label)]
            deltas = []
            for ptake in PRIMARY_TAKE_VALUES:
                for btake in BOOSTER_TAKE_VALUES:
                    s2 = sub[(sub.primary_take == ptake) & (sub.booster_take == btake)]
                    n2 = nb[nb.primary_take == ptake]
                    delta = s2['pop_impact_ve'].median() - n2['pop_impact_ve'].median()
                    deltas.append((btake, delta))
            deltas_by_btake = pd.DataFrame(deltas, columns=['booster_take', 'delta']).groupby('booster_take').mean()
            ax.plot(deltas_by_btake.index, deltas_by_btake['delta'] * 100, 'o-', color=c, label=label)
        ax.set_title(f'booster @ {timing}')
        ax.set_xlabel('booster take')
        ax.axhline(0, color='gray', lw=0.8)
    axes2[0].set_ylabel('Incremental pop. VE from booster (pct pts)\n(avg over primary_take x coverage)')
    axes2[-1].legend(fontsize=7, loc='upper left')
    plt.suptitle('Exp 68: incremental population impact from adding the booster, by age bin', y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'booster_incremental_impact.png', dpi=140, bbox_inches='tight')
    print("Saved figures/booster_incremental_impact.png")
