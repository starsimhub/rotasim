"""Exp 96, Step B -- forward-prediction vaccine validation (no refit),
mirroring UK's exp30 design. Uses exp96's own fitted Step-A ridges
(both models), Rotarix 2-dose schedule at 6/10 weeks (42/70 days, the
real Malawi EPI schedule), coverage=0.89 (the real, stable observed
value).

Two checks, across a take sweep:
(1) VE magnitude: direct-effect VE (coverage=1.0, full-vs-no-vaccine
    cohort comparison, matching an RCT design) over a first-year-of-life
    window (10wk-12mo, right after dose 2 through 1y), vs. Madhi et al.
    2010 NEJM's Malawi-specific trial VE (49.4%, 95% CI 19.2-68.3).
(2) Age-shift structure: population-weighted case-age shape
    (coverage*vax + (1-coverage)*unvax, coverage=0.89) vs. unvaccinated
    shape, aggregated to the same 5 coarse bins as the real pre/post
    comparison, checked against the REAL observed shift (the same test
    UK's no-waning model (exp30) failed).
"""
import sys, pathlib, json
import numpy as np, pandas as pd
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
import cohort_model_age_binned as CMA
import cohort_model_infnum as CMI

OUT_DIR = HERE / 'outputs'
FIG_DIR = HERE / 'figures'

DOSE_AGES_DAYS = [42.0, 70.0]        # Rotarix, 6 and 10 weeks -- real Malawi EPI schedule
COVERAGE_REAL = 0.89                  # stable observed coverage
MAX_AGE_MONTHS = 60.0
VE_LO_M, VE_HI_M = 70 / 30.4375, 12.0  # 10wk (post dose-2) to 12mo, first-year-efficacy window
VE_TARGET, VE_LO_CI, VE_HI_CI = 0.494, 0.192, 0.683   # Madhi et al. 2010 NEJM, Malawi arm
TAKE_VALUES = np.arange(0.40, 0.99, 0.05)

BIRTH_RATE, DEATH_RATE = 35, 8

# Real coarse-bin pre/post shift in the AGE DISTRIBUTION OF POSITIVE CASES (proportions),
# the like-for-like target for the model's case-age proportions. Pre positives 442/665/310/32/2
# (N=1451, 1997-2011); post 116/513/448/56/14 (N=1147, 2013-2024). NOT positivity rates.
REAL_SHIFT = {'<6m': (442 / 1451, 116 / 1147), '6-11m': (665 / 1451, 513 / 1147),
              '12-23m': (310 / 1451, 448 / 1147), '24-36m': (32 / 1451, 56 / 1147),
              '>=36m': (2 / 1451, 14 / 1147)}
COARSE_EDGES = {'<6m': (0, 6), '6-11m': (6, 12), '12-23m': (12, 24), '24-36m': (24, 36), '>=36m': (36, 60)}


def params_from_best(best_params):
    return ODEParams(
        base_beta=float(np.exp(best_params['log_base_beta'])), sus_after_1=best_params['sus_after_1'],
        sus_r2=best_params['sus_r2'], sus_r3=best_params['sus_r3'],
        maternal_titer_median=float(np.exp(best_params['log_titer_median'])), maternal_titer_gsd=best_params['titer_gsd'],
        maternal_titer_half_life_days=best_params['titer_half_life_days'], maternal_hill_slope=best_params['hill_slope'],
        maternal_immunity_efficacy=best_params['maternal_efficacy'],
        birth_rate_per_1000=BIRTH_RATE, death_rate_per_1000=DEATH_RATE,
    )


def foi_eq_for(p):
    from ode_model_age import simulate_age, N_CONTACTS, IDX_IS, IDX_IA, N_STATE, N_AGE_BINS
    sol = simulate_age(p, n_agents=40_000, years=60, n_eval=400)
    Y = sol.y[:, -1].reshape(N_AGE_BINS, N_STATE)
    N_total = Y.sum(); IS_total = Y[:, IDX_IS].sum(); IA_total = Y[:, IDX_IA].sum()
    return N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / N_total


def run_model(model_name, seeds_path, CM):
    rows = [json.loads(l) for l in open(seeds_path)]
    results = []
    for r in rows:
        seed = r['seed']
        p = params_from_best(r['best_params'])
        foi_eq = foi_eq_for(p)
        if model_name == 'age_binned':
            p_symp_kw = dict(p_symp_age={'<6m': r['best_params']['p_symp_age_0_6'],
                                          '6-11m': r['best_params']['p_symp_age_6_11'],
                                          '12plus': r['best_params']['p_symp_age_12plus']})
        else:
            p_symp_kw = dict(p_symp_order=[r['best_params']['p_symp_order1'],
                                            r['best_params']['p_symp_order2'],
                                            r['best_params']['p_symp_order3plus']])
        cp = CM.CohortParams(foi_eq=foi_eq, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, **p_symp_kw)

        sol_unvax = CM.simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=1200)
        age_m_u, cum_u = CM.cum_symp_curve(sol_unvax)

        for take in TAKE_VALUES:
            sol_vax = CM.simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=1200,
                                          dose_ages_days=DOSE_AGES_DAYS, coverage=1.0, take=take)
            age_m_v, cum_v = CM.cum_symp_curve(sol_vax)

            unvax_window = np.interp(VE_HI_M, age_m_u, cum_u) - np.interp(VE_LO_M, age_m_u, cum_u)
            vax_window = np.interp(VE_HI_M, age_m_v, cum_v) - np.interp(VE_LO_M, age_m_v, cum_v)
            ve_direct = 1 - vax_window / unvax_window if unvax_window > 0 else float('nan')

            shift_pred = {}
            for label, (lo, hi) in COARSE_EDGES.items():
                u = np.interp(hi, age_m_u, cum_u) - np.interp(lo, age_m_u, cum_u)
                v = np.interp(hi, age_m_v, cum_v) - np.interp(lo, age_m_v, cum_v)
                mix = COVERAGE_REAL * v + (1 - COVERAGE_REAL) * u
                shift_pred[label] = dict(unvax=u, mix=mix)

            tot_u = sum(d['unvax'] for d in shift_pred.values())
            tot_mix = sum(d['mix'] for d in shift_pred.values())
            row = dict(model=model_name, seed=seed, take=round(float(take), 3), ve_direct=ve_direct)
            for label, d in shift_pred.items():
                row[f'{label}_pre_prop'] = d['unvax'] / tot_u
                row[f'{label}_post_prop'] = d['mix'] / tot_mix
            results.append(row)
    return pd.DataFrame(results)


if __name__ == '__main__':
    df_age = run_model('age_binned', OUT_DIR / 'seed_runs_age_binned.jsonl', CMA)
    df_inf = run_model('infnum', OUT_DIR / 'seed_runs_infnum.jsonl', CMI)
    df = pd.concat([df_age, df_inf], ignore_index=True)
    df.to_csv(OUT_DIR / 'vaccine_validation_results.csv', index=False)
    print(f"Saved outputs/vaccine_validation_results.csv ({len(df)} rows)")

    # ---- Figure 1: VE vs take, both models, vs Madhi target ----
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {'age_binned': 'tab:blue', 'infnum': 'tab:orange'}
    for model_name, c in colors.items():
        sub = df[df.model == model_name]
        agg = sub.groupby('take')['ve_direct'].agg(['median', 'min', 'max'])
        ax.plot(agg.index, agg['median'] * 100, 'o-', color=c, label=model_name)
        ax.fill_between(agg.index, agg['min'] * 100, agg['max'] * 100, color=c, alpha=0.15)
    ax.axhline(VE_TARGET * 100, color='black', ls='--', label='Madhi et al. Malawi trial VE (49.4%)')
    ax.axhspan(VE_LO_CI * 100, VE_HI_CI * 100, color='gray', alpha=0.15, label='95% CI')
    ax.set_xlabel('take'); ax.set_ylabel('Direct VE, 10wk-12mo (%)')
    ax.set_title('Exp 96 Step B: Malawi direct VE vs take\n(coverage=1.0, Rotarix 2-dose @ 6/10wk)')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 've_vs_take.png', dpi=150, bbox_inches='tight')
    print("Saved figures/ve_vs_take.png")

    # ---- Find take matching VE target per model (median across seeds), report age-shift there ----
    print("\n=== Take matching Madhi's 49.4% VE, and predicted age-shift at that take ===")
    for model_name in colors:
        sub = df[df.model == model_name]
        agg = sub.groupby('take')['ve_direct'].median()
        take_match = float(np.interp(VE_TARGET, agg.values, agg.index)) if agg.is_monotonic_increasing \
            else float(agg.index[np.argmin(np.abs(agg.values - VE_TARGET))])
        print(f"\n--- {model_name}: take matching VE target ~ {take_match:.3f} ---")
        near = sub[np.isclose(sub['take'], take_match, atol=0.03)]
        for label in COARSE_EDGES:
            pre = near[f'{label}_pre_prop'].median()
            post = near[f'{label}_post_prop'].median()
            real_pre, real_post = REAL_SHIFT[label]
            print(f"  {label:8s} model pre={pre*100:5.1f}% post={post*100:5.1f}% (change {100*(post-pre):+5.1f}pt)"
                  f"   | real pre={real_pre*100:5.1f}% post={real_post*100:5.1f}% (change {100*(real_post-real_pre):+5.1f}pt)")
