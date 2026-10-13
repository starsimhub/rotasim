"""Exp 90 -- Bangladesh: population impact vs take, across coverage levels
(0.40/0.664/0.85) and FOI scenarios (base_beta x 1.0/0.85/0.7), across
BOTH Bangladesh ridges (exp64 age_binned, exp65 infnum) -- not selecting
one, per AK's standing instruction for this arc. Reuses exp62's
ode_model_age_vax.py mechanism unchanged; only the ridge source and
demographics (birth=19/death=6, Bangladesh) differ from India's exp63.

Take grid WIDENED vs exp63's 0.5-0.98 to include down to 0.40, since some
Bangladesh studies found take as low as ~41% (per AK).

Runs the full grid via one multiprocessing.Pool per model (not the
repeated-pool-creation pattern that caused exp58's file-descriptor bug).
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
sys.path.insert(0, str(HERE))

from ode_model import ODEParams
import ode_model_age as base
import ode_model_age_vax as vax

OUT_DIR = HERE / 'outputs'
FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

TAKE_VALUES = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98]
COVERAGE_LEVELS = [0.40, 0.664, 0.85]
FOI_SCALES = [1.0, 0.85, 0.7]
AGE_LABELS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']
TARGET_VE = 0.75
BIRTH_RATE, DEATH_RATE = 19, 6  # Bangladesh, per exp64/65/66/67

MODELS = {
    'age_binned': CALIB / 'experiments/89_bangladesh_visit_binned_survival/outputs/seed_runs_age_binned.jsonl',
    'infnum': CALIB / 'experiments/89_bangladesh_visit_binned_survival/outputs/seed_runs_infnum.jsonl',
}


def params_from_seed(best_params, foi_scale=1.0):
    return ODEParams(
        base_beta=np.exp(best_params['log_base_beta']) * foi_scale,
        sus_after_1=best_params['sus_after_1'], sus_r2=best_params['sus_r2'], sus_r3=best_params['sus_r3'],
        maternal_titer_median=np.exp(best_params['log_titer_median']), maternal_titer_gsd=best_params['titer_gsd'],
        maternal_titer_half_life_days=best_params['titer_half_life_days'], maternal_hill_slope=best_params['hill_slope'],
        maternal_immunity_efficacy=best_params['maternal_efficacy'],
        birth_rate_per_1000=BIRTH_RATE, death_rate_per_1000=DEATH_RATE,
    )


def ir_agg(rows):
    fine = rows[:4]; coarse = rows[4:]
    n_fine = sum(r['n_agents'] for r in fine)
    ir_fine = sum(r['ir_all_per_100pm'] * r['n_agents'] for r in fine) / n_fine
    pct_fine = sum(r['pct_of_pop'] for r in fine)
    return [ir_fine] + [r['ir_all_per_100pm'] for r in coarse], [pct_fine] + [r['pct_of_pop'] for r in coarse]


def compute_unvax(args):
    seed_params, foi_scale = args
    p = params_from_seed(seed_params, foi_scale)
    sol = base.simulate_age(p, n_agents=40_000, years=60, n_eval=400)
    rows = base.summarize_by_age(sol, p)
    ir = [r['ir_all_per_100pm'] for r in rows]; pct = [r['pct_of_pop'] for r in rows]
    return ir, pct


def compute_vax(args):
    seed_params, foi_scale, coverage, take = args
    p = params_from_seed(seed_params, foi_scale)
    sol = vax.simulate_age_vax(p, take=take, coverage3=coverage, n_agents=40_000, years=60, n_eval=400)
    return ir_agg(vax.summarize_by_age_vax(sol, p))


# Module-level (not nested) so multiprocessing can pickle them. The needed
# seed_params dict travels THROUGH the task tuple itself -- this process
# pool uses macOS/this-environment's 'spawn' start method, not 'fork', so
# workers re-import the module fresh and never see global mutations a
# parent made after import; a global set-then-reassign trick (what looked
# like exp63's pattern) silently gives every worker an empty dict under
# spawn. Confirmed by an actual end-to-end local test run before this was
# caught -- an inline function-call smoke test alone did not catch it.
def _wrap_unvax(a):
    seed, seed_params, foi = a
    ir, pct = compute_unvax((seed_params, foi))
    return dict(seed=seed, foi_scale=foi, ir=ir, pct=pct)


def _wrap_vax(a):
    seed, seed_params, foi, cov, take = a
    ir, pct = compute_vax((seed_params, foi, cov, take))
    return dict(seed=seed, foi_scale=foi, coverage=cov, take=take, ir=ir, pct=pct)


def run_one_model(model_name, seeds_path):
    print(f"\n=== model={model_name} ===")
    SEEDS = [json.loads(l) for l in open(seeds_path)]
    SEED_PARAMS = {r['seed']: r['best_params'] for r in SEEDS}
    SEED_LOGL = {r['seed']: r['best_logL'] for r in SEEDS}

    UNVAX_RAW = OUT_DIR / f'unvax_raw_{model_name}.jsonl'
    VAX_RAW = OUT_DIR / f'vax_raw_{model_name}.jsonl'

    def _load_done(path, keys):
        if not path.exists():
            return {}
        out = {}
        for line in path.open():
            d = json.loads(line)
            out[tuple(d[k] for k in keys)] = d
        return out

    unvax_tasks = [(seed, SEED_PARAMS[seed], foi) for seed in SEED_PARAMS for foi in FOI_SCALES]
    vax_tasks = [(seed, SEED_PARAMS[seed], foi, cov, take) for seed in SEED_PARAMS for foi in FOI_SCALES
                 for cov in COVERAGE_LEVELS for take in TAKE_VALUES]

    done_unvax = _load_done(UNVAX_RAW, ['seed', 'foi_scale'])
    done_vax = _load_done(VAX_RAW, ['seed', 'foi_scale', 'coverage', 'take'])
    unvax_todo = [t for t in unvax_tasks if (t[0], t[2]) not in done_unvax]
    vax_todo = [t for t in vax_tasks if (t[0], t[2], t[3], t[4]) not in done_vax]
    print(f"Resuming: {len(done_unvax)}/{len(unvax_tasks)} unvax and {len(done_vax)}/{len(vax_tasks)} "
          f"vax tasks already done.")
    t0 = time.time()
    with mp.Pool(processes=mp.cpu_count()) as pool:
        if unvax_todo:
            with UNVAX_RAW.open('a') as f:
                for i, res in enumerate(pool.imap_unordered(_wrap_unvax, unvax_todo)):
                    f.write(json.dumps(res) + '\n'); f.flush()
                    print(f"  [{model_name}] unvax {i+1}/{len(unvax_todo)}  [{time.time()-t0:.0f}s]")
        with VAX_RAW.open('a') as f:
            for i, res in enumerate(pool.imap_unordered(_wrap_vax, vax_todo)):
                f.write(json.dumps(res) + '\n'); f.flush()
                if (i + 1) % 40 == 0 or i + 1 == len(vax_todo):
                    print(f"  [{model_name}] vax {i+1}/{len(vax_todo)}  [{time.time()-t0:.0f}s]")
    print(f"[{model_name}] Done in {time.time()-t0:.0f}s")

    unvax_results = {(d['seed'], d['foi_scale']): (d['ir'], d['pct'])
                      for d in _load_done(UNVAX_RAW, ['seed', 'foi_scale']).values()}
    vax_results = {(d['seed'], d['foi_scale'], d['coverage'], d['take']): (d['ir'], d['pct'])
                    for d in _load_done(VAX_RAW, ['seed', 'foi_scale', 'coverage', 'take']).values()}

    rows_out = []
    for (seed, foi, cov, take), (ir_vax, pct_vax) in vax_results.items():
        ir_unvax, pct_unvax = unvax_results[(seed, foi)]
        pop_ve = [1 - v / u if u > 0 else float('nan') for v, u in zip(ir_vax, ir_unvax)]
        w = np.array(pct_vax) / sum(pct_vax)
        overall_unvax = float(np.dot(w, ir_unvax)); overall_vax = float(np.dot(w, ir_vax))
        overall_ve = 1 - overall_vax / overall_unvax
        sus_r3 = SEED_PARAMS[seed]['sus_r3']
        for label, ve in zip(AGE_LABELS, pop_ve):
            rows_out.append(dict(model=model_name, seed=seed, logL=SEED_LOGL[seed], sus_r3=sus_r3, foi_scale=foi,
                                  coverage=cov, take=take, age_bin=label, pop_impact_ve=ve))
        rows_out.append(dict(model=model_name, seed=seed, logL=SEED_LOGL[seed], sus_r3=sus_r3, foi_scale=foi,
                              coverage=cov, take=take, age_bin='ALL (population-wide)', pop_impact_ve=overall_ve))
    return pd.DataFrame(rows_out), SEED_PARAMS


if __name__ == '__main__':
    all_dfs = []
    seed_params_by_model = {}
    for model_name, seeds_path in MODELS.items():
        df_m, seed_params = run_one_model(model_name, seeds_path)
        all_dfs.append(df_m)
        seed_params_by_model[model_name] = seed_params

    df = pd.concat(all_dfs, ignore_index=True)
    df.to_csv(OUT_DIR / 'sweep_results.csv', index=False)
    print(f"\nSaved outputs/sweep_results.csv ({len(df)} rows)")

    # ---- Figure 1: 3x3 grid (rows=FOI, cols=coverage), pop-wide VE vs take,
    # one line per (model, seed) -- solid=age_binned, dashed=infnum ----
    df_all = df[df.age_bin == 'ALL (population-wide)']
    model_styles = {'age_binned': '-', 'infnum': '--'}
    model_colors = {'age_binned': 'tab:blue', 'infnum': 'tab:orange'}
    fig, axes = plt.subplots(len(FOI_SCALES), len(COVERAGE_LEVELS), figsize=(13, 11), sharex=True, sharey=True)
    for i, foi in enumerate(FOI_SCALES):
        for j, cov in enumerate(COVERAGE_LEVELS):
            ax = axes[i, j]
            for model_name in MODELS:
                sub = df_all[(df_all.foi_scale == foi) & (df_all.coverage == cov) & (df_all.model == model_name)]
                for seed in sub.seed.unique():
                    s2 = sub[sub.seed == seed].sort_values('take')
                    ax.plot(s2['take'], s2['pop_impact_ve'] * 100, model_styles[model_name],
                            color=model_colors[model_name], alpha=0.6, linewidth=1.2,
                            label=model_name if (i == 0 and j == 0 and seed == sub.seed.unique()[0]) else None)
            ax.axhline(TARGET_VE * 100, color='black', ls=':', lw=1, alpha=0.6)
            if i == 0:
                ax.set_title(f'coverage={cov}')
            if j == 0:
                ax.set_ylabel(f'FOI x{foi}\nPop. VE (%)')
            if i == len(FOI_SCALES) - 1:
                ax.set_xlabel('take')
    axes[0, 0].legend(fontsize=8, loc='lower right')
    plt.suptitle(f'Exp 90: Bangladesh population-wide VE vs take (0.40-0.98), by coverage x FOI\n'
                 f'(solid=age_binned, dashed=infnum; dotted line = {int(TARGET_VE*100)}% target)', y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 've_grid_coverage_foi.png', dpi=140, bbox_inches='tight')
    print("Saved figures/ve_grid_coverage_foi.png")

    # ---- Threshold-take-to-hit-75%, per (model, seed, coverage, foi_scale) ----
    thresh_rows = []
    for model_name in MODELS:
        seeds_sorted = sorted(seed_params_by_model[model_name].keys())
        for foi in FOI_SCALES:
            for cov in COVERAGE_LEVELS:
                for seed in seeds_sorted:
                    s2 = df_all[(df_all.model == model_name) & (df_all.foi_scale == foi) &
                                (df_all.coverage == cov) & (df_all.seed == seed)].sort_values('take')
                    ve = s2['pop_impact_ve'].values; tk = s2['take'].values
                    if len(ve) == 0:
                        continue
                    if ve.max() < TARGET_VE:
                        req_take = float('nan'); status = 'not reached by take=0.98'
                    elif ve.min() >= TARGET_VE:
                        req_take = float(tk.min()); status = f'already exceeded at take={tk.min()}'
                    else:
                        req_take = float(np.interp(TARGET_VE, ve, tk))
                        status = 'interpolated'
                    thresh_rows.append(dict(model=model_name, foi_scale=foi, coverage=cov, seed=seed,
                                             sus_r3=seed_params_by_model[model_name][seed]['sus_r3'],
                                             required_take=req_take, status=status))
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv(OUT_DIR / 'required_take_for_75pct.csv', index=False)
    print(f"\nSaved outputs/required_take_for_75pct.csv")
    print(thresh_df.to_string(index=False))
