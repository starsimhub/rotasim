"""Generates fit-quality figures for exp89's best seed, both models
(age_binned, infnum) -- IR-by-age (model vs. real MAL-ED Poisson rate +
95% CI), repeat_frac (model vs. real binomial rate + 95% CI), and the
age-at-first-detected-infection survival curve (model p0 vs. an
empirical Kaplan-Meier estimate from the raw first_infection_bangladesh
data). exp89 was closed (SUMMARY.md committed) without ever generating
these -- this fills that gap, no re-fitting involved, reads the already-
committed seed_runs_*.jsonl.
"""
import sys, pathlib, json
import numpy as np, pandas as pd
from scipy.stats import poisson, beta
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
from ode_model_age import simulate_age, N_CONTACTS, IDX_S, IDX_IS, IDX_IA, N_STATE, N_AGE_BINS
import process_incidence_maled as P

FIG_DIR = HERE / 'figures'
FIG_DIR.mkdir(exist_ok=True)

SITE = 'bangladesh'
BIRTH_RATE, DEATH_RATE = 19, 6
IR_BIN_LABELS = ['<6m', '6-11m', '12-23m', '24-35m']
IR_FIT_BINS = {'<6m', '6-11m', '12-23m'}   # 24-35m shown but NOT a likelihood target (1 case, too sparse)

t = P.load_targets(SITE)
ir_real = t['ir_by_age']
rf_real = t['repeat_frac']
fi = pd.read_csv(CALIB / 'maled_data' / f'first_infection_{SITE}.csv')


def poisson_rate_ci(cases, pt):
    """Exact Poisson 95% CI on the rate via the chi-square relation."""
    from scipy.stats import chi2
    lo = 0.5 * chi2.ppf(0.025, 2 * cases) if cases > 0 else 0.0
    hi = 0.5 * chi2.ppf(0.975, 2 * (cases + 1))
    return lo / pt * 100, hi / pt * 100


def km_survival(ages, events):
    """Simple Kaplan-Meier estimator for age-at-first-detected-infection."""
    df = pd.DataFrame({'age': ages, 'event': events}).sort_values('age')
    uniq_times = sorted(df.loc[df.event == 1, 'age'].unique())
    s = 1.0
    curve_t, curve_s = [0.0], [1.0]
    for tt in uniq_times:
        d = int(((df.age == tt) & (df.event == 1)).sum())
        n = int((df.age >= tt).sum())
        s *= (1 - d / n)
        curve_t.append(tt); curve_s.append(s)
    return np.array(curve_t), np.array(curve_s)


def params_from_best(best_params, model):
    p = ODEParams(
        base_beta=float(np.exp(best_params['log_base_beta'])), sus_after_1=best_params['sus_after_1'],
        sus_r2=best_params['sus_r2'], sus_r3=best_params['sus_r3'],
        maternal_titer_median=float(np.exp(best_params['log_titer_median'])), maternal_titer_gsd=best_params['titer_gsd'],
        maternal_titer_half_life_days=best_params['titer_half_life_days'], maternal_hill_slope=best_params['hill_slope'],
        maternal_immunity_efficacy=best_params['maternal_efficacy'],
        birth_rate_per_1000=BIRTH_RATE, death_rate_per_1000=DEATH_RATE,
    )
    if model == 'age_binned':
        p_symp = {'<6m': best_params['p_symp_age_0_6'], '6-11m': best_params['p_symp_age_6_11'],
                  '12plus': best_params['p_symp_age_12plus']}
    else:
        p_symp = [best_params['p_symp_order1'], best_params['p_symp_order2'], best_params['p_symp_order3plus']]
    return p, p_symp


DET_SYMP = 0.80 * 0.85


def model_predict(model, best_params):
    from cohort_model_age_binned import CohortParams as CP_age, simulate_cohort as sim_age, \
        detected_count_distribution as dcd_age
    from cohort_model_infnum import CohortParams as CP_inf, simulate_cohort as sim_inf, \
        detected_count_distribution as dcd_inf

    p, p_symp = params_from_best(best_params, model)
    sol_age = simulate_age(p, n_agents=40_000, years=60, n_eval=400)
    Y = sol_age.y[:, -1].reshape(N_AGE_BINS, N_STATE)
    N_total = Y.sum()
    IS_total = Y[:, IDX_IS].sum(); IA_total = Y[:, IDX_IA].sum()
    foi_eq = N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / N_total

    ir_symp = {}
    if model == 'age_binned':
        for a, label in enumerate(IR_BIN_LABELS):
            y = Y[a]; n_a = y.sum()
            s_weighted = float((p.sigma * y[IDX_S]).sum())
            incidence_per_day = foi_eq * s_weighted / n_a
            ps = p_symp['<6m'] if label == '<6m' else (p_symp['6-11m'] if label == '6-11m' else p_symp['12plus'])
            ir_symp[label] = incidence_per_day * (365.25 / 12.0) * 100 * ps * DET_SYMP
    else:
        # infnum mixes orders within each age bin (matches run_one_seed_infnum.py exactly)
        for a, label in enumerate(IR_BIN_LABELS):
            y = Y[a]; n_a = y.sum()
            s_by_order = y[IDX_S]
            ir = 0.0
            for j in range(4):
                incidence_j_per_day = foi_eq * p.sigma[j] * s_by_order[j] / n_a
                ps_j = p_symp[min(j, 2)]
                ir += incidence_j_per_day * (365.25 / 12.0) * 100 * ps_j * DET_SYMP
            ir_symp[label] = ir

    if model == 'age_binned':
        cp = CP_age(foi_eq=foi_eq, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=p_symp)
        sol_c = sim_age(cp, max_age_months=40, n_eval=600)
        age_m, p0, p1, p2 = dcd_age(sol_c)
    else:
        cp = CP_inf(foi_eq=foi_eq, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_order=p_symp)
        sol_c = sim_inf(cp, max_age_months=40, n_eval=600)
        age_m, p0, p1, p2 = dcd_inf(sol_c)

    return dict(ir_symp=ir_symp, age_m=age_m, p0=p0)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    colors = {'age_binned': 'tab:blue', 'infnum': 'tab:orange'}

    # --- Panel 1: IR by age ---
    ax = axes[0]
    x = np.arange(len(IR_BIN_LABELS))
    real_rate, real_lo, real_hi = [], [], []
    for lbl, row_lbl in zip(IR_BIN_LABELS, ['<6 m', '6-11 m', '12-23 m', '24-35 m']):
        row = ir_real.loc[row_lbl]
        lo, hi = poisson_rate_ci(int(row['cases']), float(row['PT']))
        real_rate.append(float(row['IR'])); real_lo.append(lo); real_hi.append(hi)
    yerr = np.array([np.array(real_rate) - np.array(real_lo), np.array(real_hi) - np.array(real_rate)])
    ax.errorbar(x, real_rate, yerr=yerr, fmt='ks', capsize=4, label='MAL-ED data (95% Poisson CI)', zorder=5)
    for model, c in colors.items():
        seeds_path = HERE / 'outputs' / f'seed_runs_{model}.jsonl'
        rows = [json.loads(l) for l in open(seeds_path)]
        best = max(rows, key=lambda r: r['best_logL'])
        pred = model_predict(model, best['best_params'])
        model_rate = [pred['ir_symp'][lbl] for lbl in IR_BIN_LABELS]
        ax.plot(x, model_rate, 'o--', color=c, label=f'{model} (seed {best["seed"]}, logL={best["best_logL"]:.1f})')
        globals()[f'_pred_{model}'] = pred
        globals()[f'_best_{model}'] = best
    ax.set_xticks(x); ax.set_xticklabels(IR_BIN_LABELS)
    ax.set_ylabel('Symptomatic IR per 100 person-months')
    ax.set_title('IR by age (24-35m shown but not a fit target -- 1 case, sparse)')
    ax.axvline(2.5, color='gray', ls=':', lw=0.8)
    ax.legend(fontsize=8)

    # --- Panel 2: repeat_frac ---
    ax = axes[1]
    real_frac = rf_real['frac']; real_n = rf_real['n']
    # exact binomial 95% CI (Clopper-Pearson)
    k = int(round(real_frac * real_n))
    lo_b = beta.ppf(0.025, k, real_n - k + 1) if k > 0 else 0.0
    hi_b = beta.ppf(0.975, k + 1, real_n - k) if k < real_n else 1.0
    ax.errorbar([0], [real_frac], yerr=[[real_frac - lo_b], [hi_b - real_frac]], fmt='ks', capsize=4,
                label='MAL-ED data (95% CI)')
    for i, (model, c) in enumerate(colors.items()):
        best = globals()[f'_best_{model}']
        ax.plot([i * 0 + 0.3 + i * 0.3], [best['achieved']['repeat_frac']], 'o', color=c,
                label=f'{model} (achieved)')
    ax.set_xlim(-0.5, 1.0); ax.set_xticks([])
    ax.set_ylabel('Repeat-detected fraction (>=2 detected infections)')
    ax.set_title(f'Repeat-detected fraction (n={real_n})')
    ax.legend(fontsize=8)

    # --- Panel 3: survival curve (age-at-first-detected-infection) ---
    ax = axes[2]
    km_t, km_s = km_survival(fi['age_event_months'].values, fi['event_observed'].values)
    ax.step(km_t, km_s, where='post', color='black', label='MAL-ED empirical KM', zorder=5)
    for model, c in colors.items():
        pred = globals()[f'_pred_{model}']
        ax.plot(pred['age_m'], pred['p0'], '--', color=c, label=f'{model} model')
    ax.axhline(0.5, color='gray', ls=':', lw=0.8)
    ax.set_xlim(0, 36)
    ax.set_xlabel('Age (months)')
    ax.set_ylabel('P(not yet detected-infected)')
    ax.set_title('Age-at-first-detected-infection survival curve')
    ax.legend(fontsize=8)

    plt.suptitle('Exp 89 — Bangladesh natural-history fit vs. MAL-ED data, best seed per model '
                 '(age_binned seed 4, infnum seed 20260817)', y=1.03)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fit_vs_data_both_models.png', dpi=150, bbox_inches='tight')
    print(f"Saved {FIG_DIR / 'fit_vs_data_both_models.png'}")


if __name__ == '__main__':
    main()
