"""exp101: exp100's cohort model + parallel maternal tracks so a dose can advance the order
counter in maternally-immune infants (take p_M = m * p_U). Legacy behaviour (maternal stages untouched)
is recovered when take_M is None. Two dose tracks (Malawi, 2 doses): Mv0 = vaccinated once, exits to order
block 1; Mv1 = vaccinated twice, exits to order block 2.
exp100 docstring: exp99's infnum cohort model with an age-modulated symptom term:
P(symp | order, age) = p_age[bin(age)] * m_order (m1=1, m2=r2, m3+=r2*r3),
so cum_symp_rate is keyed on both age and order.
Original docstring: exp92 infnum cohort model: exp89's corrected (visit-binned-likelihood)
infnum cohort ODE, extended with the same cum_symp accumulator + dose-based
vaccination mechanism as exp67's infnum_cohort_model.py (ported here;
cum_symp_rate accumulated per-order since p_symp is order-keyed, not
age-keyed, unlike the age_binned variant)."""
import numpy as np
from scipy.integrate import solve_ivp

N_ORDERS, N_PHASES, N_DET = 4, 4, 3
N_MAT_STAGES = 6
N_COHORT_STATE_BASE = N_MAT_STAGES + N_ORDERS * N_PHASES * N_DET   # 6 + 48 = 54
IDX_CUM_SYMP = N_COHORT_STATE_BASE
N_COHORT_STATE_NOMV = N_COHORT_STATE_BASE + 1
N_MV_TRACKS = 2
IDX_MV = slice(N_COHORT_STATE_NOMV, N_COHORT_STATE_NOMV + N_MV_TRACKS * N_MAT_STAGES)
N_COHORT_STATE = N_COHORT_STATE_NOMV + N_MV_TRACKS * N_MAT_STAGES

IDX_MAT = slice(0, N_MAT_STAGES)


def _block(order, phase, det):
    return N_MAT_STAGES + order * (N_PHASES * N_DET) + phase * N_DET + det


DUR_SYMP_DAYS = 5.0
DUR_ASYMP_DAYS = 8.0
WANING_MEAN_DAYS = 91.0
MONTHLY_D, QUARTERLY_D, SHED_DAYS, EIA = 30.4375, 91.3125, 13.0, 0.85
DET_SYMP = 0.80 * 0.85


def p_symp_of_order_age(j, age_m, p_symp_age, order_mult):
    """j = number of PRIOR infections (0..3); new infection is order j+1
    (j=2,3 both map to order 3+). p_symp_age: dict '<6m','6-11m','12plus';
    order_mult: [m1, m2, m3plus] (m1 = 1)."""
    if age_m < 6:
        pa = p_symp_age['<6m']
    elif age_m < 12:
        pa = p_symp_age['6-11m']
    else:
        pa = p_symp_age['12plus']
    return pa * order_mult[min(j, 2)]


def det_asymp_of_age_months(age_m):
    interval = MONTHLY_D if age_m < 12 else QUARTERLY_D
    return (SHED_DAYS / interval) * EIA


def p_det_of_order_age(j, age_m, p_symp_age, order_mult):
    ps = p_symp_of_order_age(j, age_m, p_symp_age, order_mult)
    return ps * DET_SYMP + (1 - ps) * det_asymp_of_age_months(age_m)


class CohortParams:
    def __init__(self, foi_eq, sigma, mat_mean_duration_days, p_symp_age, order_mult):
        self.foi = foi_eq
        self.sigma = sigma  # array len 4: [1, sus_after_1, sus_after_2, sus_after_3plus]
        self.rate_M = N_MAT_STAGES / mat_mean_duration_days
        self.gamma_s = 1.0 / DUR_SYMP_DAYS
        self.gamma_a = 1.0 / DUR_ASYMP_DAYS
        self.omega_R = 1.0 / WANING_MEAN_DAYS
        self.p_symp_age = p_symp_age
        self.order_mult = order_mult  # [1, r2, r2*r3]


def rhs_cohort(t, y, p: CohortParams):
    age_m = t / 30.4375
    dydt = np.zeros(N_COHORT_STATE)

    M = y[IDX_MAT]
    dM = np.zeros(N_MAT_STAGES)
    dM[0] = -p.rate_M * M[0]
    for i in range(1, N_MAT_STAGES):
        dM[i] = p.rate_M * M[i - 1] - p.rate_M * M[i]
    dydt[IDX_MAT] = dM
    for k in range(N_MV_TRACKS):                      # vaccinated-while-maternal tracks (same Erlang waning)
        lo = N_COHORT_STATE_NOMV + k * N_MAT_STAGES
        Mv = y[lo:lo + N_MAT_STAGES]
        dMv = np.zeros(N_MAT_STAGES)
        dMv[0] = -p.rate_M * Mv[0]
        for i in range(1, N_MAT_STAGES):
            dMv[i] = p.rate_M * Mv[i - 1] - p.rate_M * Mv[i]
        dydt[lo:lo + N_MAT_STAGES] = dMv
        dydt[_block(k + 1, 0, 0)] += p.rate_M * Mv[-1]

    cum_symp_rate = 0.0
    for j in range(N_ORDERS):
        ps = p_symp_of_order_age(j, age_m, p.p_symp_age, p.order_mult)
        pdet = ps * DET_SYMP + (1 - ps) * det_asymp_of_age_months(age_m)
        for d in range(N_DET):
            S = y[_block(j, 0, d)]
            IS = y[_block(j, 1, d)]
            IA = y[_block(j, 2, d)]
            R = y[_block(j, 3, d)]

            new_inf = p.foi * p.sigma[j] * S
            cum_symp_rate += new_inf * ps * DET_SYMP
            new_inf_undet = new_inf * (1 - pdet)
            new_inf_det = new_inf * pdet
            d_next_undet = d
            d_next_det = min(d + 1, N_DET - 1)

            dydt[_block(j, 0, d)] -= new_inf
            dydt[_block(j, 1, d_next_undet)] += new_inf_undet
            dydt[_block(j, 1, d_next_det)] += new_inf_det
            dydt[_block(j, 1, d)] -= p.gamma_s * IS
            dydt[_block(j, 2, d)] += p.gamma_s * IS - p.gamma_a * IA
            dydt[_block(j, 3, d)] += p.gamma_a * IA - p.omega_R * R

    for d in range(N_DET):
        R0 = y[_block(0, 3, d)]; R1 = y[_block(1, 3, d)]
        R2 = y[_block(2, 3, d)]; R3 = y[_block(3, 3, d)]
        dydt[_block(1, 0, d)] += p.omega_R * R0
        dydt[_block(2, 0, d)] += p.omega_R * R1
        dydt[_block(3, 0, d)] += p.omega_R * (R2 + R3)

    dydt[_block(0, 0, 0)] += p.rate_M * M[-1]
    dydt[IDX_CUM_SYMP] = cum_symp_rate

    return dydt


def _y0():
    y0 = np.zeros(N_COHORT_STATE)
    y0[0] = 1.0
    return y0


def _apply_vaccine_dose(y, coverage, take, take_M=None):
    """take = p_U (order blocks). take_M = p_M for maternally-immune infants; None = legacy (M untouched)."""
    frac = coverage * take
    y = y.copy()
    if take_M is not None:
        fM = coverage * take_M
        a0 = N_COHORT_STATE_NOMV; a1 = a0 + N_MAT_STAGES
        moved = fM * y[a0:a0 + N_MAT_STAGES]            # vaccinated once -> vaccinated twice
        y[a0:a0 + N_MAT_STAGES] -= moved; y[a1:a1 + N_MAT_STAGES] += moved
        moved = fM * y[IDX_MAT]                          # still maternal, unvaccinated -> vaccinated once
        y[IDX_MAT] -= moved; y[a0:a0 + N_MAT_STAGES] += moved
    for j in (2, 1, 0):
        for phase in range(N_PHASES):
            for d in range(N_DET):
                idx_from = _block(j, phase, d)
                idx_to = _block(j + 1, phase, d)
                moved = frac * y[idx_from]
                y[idx_from] -= moved
                y[idx_to] += moved
    return y


def frac_maternal(mean_duration_days, t_days, k=N_MAT_STAGES):
    """P(still in the k-stage Erlang maternal compartment at t)."""
    import math
    x = k * t_days / mean_duration_days
    return sum(math.exp(-x) * x ** i / math.factorial(i) for i in range(k))


def course_take(p_U, m, a, b):
    """Average 2-dose seroconversion: 1 - E[(1-p1)(1-p2)] over maternal status at dose 1 (prob a) and dose 2 (prob b)."""
    pM = m * p_U
    return 1 - (b * (1 - pM) ** 2 + (a - b) * (1 - pM) * (1 - p_U) + (1 - a) * (1 - p_U) ** 2)


def solve_p_U(T, m, mean_duration_days, dose_ages_days=(42.0, 70.0)):
    """p_U such that average course seroconversion = T. Returns (p_U, feasible, T_achieved)."""
    from scipy.optimize import brentq
    a = frac_maternal(mean_duration_days, dose_ages_days[0]); b = frac_maternal(mean_duration_days, dose_ages_days[1])
    t_max = course_take(1.0, m, a, b)
    if t_max < T:
        return 1.0, False, t_max
    return brentq(lambda p: course_take(p, m, a, b) - T, 0.0, 1.0), True, T


def simulate_cohort(p: CohortParams, max_age_months=40.0, n_eval=800,
                     dose_ages_days=None, coverage=0.0, take=0.0, take_M=None):
    t_final = max_age_months * 30.4375
    if not dose_ages_days:
        y0 = _y0()
        t_eval = np.linspace(0, t_final, n_eval)
        sol = solve_ivp(rhs_cohort, (0, t_final), y0, args=(p,), method='BDF',
                         t_eval=t_eval, rtol=1e-9, atol=1e-10, max_step=1.0)
        return sol

    boundaries = sorted(dose_ages_days) + [t_final]
    y = _y0()
    t_prev = 0.0
    all_t, all_y = [], []
    for i, t_bound in enumerate(boundaries):
        n_this = max(int(n_eval * (t_bound - t_prev) / t_final), 5)
        t_eval = np.linspace(t_prev, t_bound, n_this)
        sol = solve_ivp(rhs_cohort, (t_prev, t_bound), y, args=(p,), method='BDF',
                         t_eval=t_eval, rtol=1e-9, atol=1e-10, max_step=1.0)
        start = 1 if all_t else 0
        all_t.append(sol.t[start:])
        all_y.append(sol.y[:, start:])
        y = sol.y[:, -1]
        if i < len(dose_ages_days):
            y = _apply_vaccine_dose(y, coverage, take, take_M)
        t_prev = t_bound

    class _Sol:
        pass
    out = _Sol()
    out.t = np.concatenate(all_t)
    out.y = np.concatenate(all_y, axis=1)
    return out


def detected_count_distribution(sol):
    age_m = sol.t / 30.4375
    Y = sol.y
    p0 = Y[IDX_MAT].sum(axis=0)
    for j in range(N_ORDERS):
        for ph in range(N_PHASES):
            p0 += Y[_block(j, ph, 0)]
    p1 = np.zeros_like(p0)
    for j in range(N_ORDERS):
        for ph in range(N_PHASES):
            p1 += Y[_block(j, ph, 1)]
    p2 = np.zeros_like(p0)
    for j in range(N_ORDERS):
        for ph in range(N_PHASES):
            p2 += Y[_block(j, ph, 2)]
    return age_m, p0, p1, p2


def cum_symp_curve(sol):
    return sol.t / 30.4375, sol.y[IDX_CUM_SYMP]
