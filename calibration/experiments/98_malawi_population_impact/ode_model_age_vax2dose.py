"""Exp 98: 2-dose (Rotarix 6/10wk, Malawi EPI) version of exp62/90/95's
population-level vaccine model (ode_model_age_vax.py, built for the 3-dose
Rotavac 6/10/14wk schedule). Same mechanics -- the <6m window is split into
fine sub-bins at the real dose ages, each carrying a doses-received axis,
doses applied as continuous flow splits at fine-bin boundaries, dose axis
collapsed on exit into 6-11m -- with 3 fine bins ([0,6wk), [6,10wk),
[10wk,26wk)) and 3 dose levels (0,1,2) instead of 4/4.

Per-dose coverage cascade under the same independence assumption as the
3-dose model, adapted to 2 doses: C2 = coverage_last, C1 = sqrt(C2).

Also adds SYMPTOMATIC incidence by age bin (not just all-infection), because
for infnum P(symptomatic) depends on infection order and vaccination
advances order, so symptomatic impact can differ from infection impact.
"""
import sys, pathlib
import numpy as np
from scipy.integrate import solve_ivp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / '54_india_ode_approximation'))
from ode_model import (ODEParams, N_MAT_STAGES, N_ORDERS, N_STATE, N_CONTACTS,
                        IDX_M, IDX_S, IDX_IS, IDX_IA, IDX_R)

N_DOSES = 2
N_DOSE_LEVELS = N_DOSES + 1  # 0, 1, 2 doses received so far

FINE_BIN_EDGES_DAYS = [0.0, 42.0, 70.0, 182.625]  # birth, dose1 (6wk), dose2 (10wk), end of <6m
N_FINE_BINS = len(FINE_BIN_EDGES_DAYS) - 1
FINE_BIN_WIDTHS = np.diff(FINE_BIN_EDGES_DAYS)
FINE_EXIT_RATE = 1.0 / FINE_BIN_WIDTHS

COARSE_BIN_LABELS = ['6-11m', '12-23m', '24-35m', '36m+']
COARSE_BIN_WIDTHS_DAYS = [182.625, 365.25, 365.25, None]
N_COARSE_BINS = len(COARSE_BIN_LABELS)
COARSE_EXIT_RATE = np.array([1.0 / w if w is not None else 0.0 for w in COARSE_BIN_WIDTHS_DAYS])

AGE_BIN_LABELS = ['0-6wk', '6-10wk', '10-26wk'] + COARSE_BIN_LABELS

N_STATE_FINE = N_DOSE_LEVELS * N_STATE
N_STATE_FLAT = N_FINE_BINS * N_STATE_FINE + N_COARSE_BINS * N_STATE
FINE_OFFSETS = [i * N_STATE_FINE for i in range(N_FINE_BINS)]
COARSE_START = N_FINE_BINS * N_STATE_FINE
COARSE_OFFSETS = [COARSE_START + i * N_STATE for i in range(N_COARSE_BINS)]


class VaxParams:
    def __init__(self, ode_params: ODEParams, take: float, coverage_last: float):
        self.p = ode_params
        self.take = take
        c2 = coverage_last
        c1 = np.sqrt(c2)
        self.cond = [c1, (c2 / c1) if c1 > 0 else 0.0]  # conditional coverage at dose 1, dose 2


def _fine_idx(bin_idx, dose_level):
    return FINE_OFFSETS[bin_idx] + dose_level * N_STATE


def _coarse_idx(bin_idx):
    return COARSE_OFFSETS[bin_idx]


def _shift_order_by_1(block):
    out = block.copy()
    for g in (IDX_S, IDX_IS, IDX_IA, IDX_R):
        vec = block[g]
        shifted = np.zeros(N_ORDERS)
        shifted[1] += vec[0]; shifted[2] += vec[1]; shifted[3] += vec[2] + vec[3]
        out[g] = shifted
    return out


def _local_dynamics(block, p: ODEParams, foi, birth_inflow=0.0):
    M = block[IDX_M]; S = block[IDX_S]; IS = block[IDX_IS]; IA = block[IDX_IA]; R = block[IDX_R]
    dM = np.zeros(N_MAT_STAGES)
    dM[0] = birth_inflow - p.rate_M * M[0]
    for i in range(1, N_MAT_STAGES):
        dM[i] = p.rate_M * M[i - 1] - p.rate_M * M[i]
    dS = np.zeros(N_ORDERS)
    dS[0] = p.rate_M * M[-1] - foi * p.sigma[0] * S[0]
    dS[1] = p.omega_R * R[0] - foi * p.sigma[1] * S[1]
    dS[2] = p.omega_R * R[1] - foi * p.sigma[2] * S[2]
    dS[3] = p.omega_R * (R[2] + R[3]) - foi * p.sigma[3] * S[3]
    dIS = foi * p.sigma * S - p.gamma_s * IS
    dIA = p.gamma_s * IS - p.gamma_a * IA
    dR = p.gamma_a * IA - p.omega_R * R
    out = np.zeros(N_STATE)
    out[IDX_M] = dM; out[IDX_S] = dS; out[IDX_IS] = dIS; out[IDX_IA] = dIA; out[IDX_R] = dR
    return out


def rhs_age_vax(t, y, vp: VaxParams):
    p = vp.p
    dydt = np.zeros(N_STATE_FLAT)
    IS_total = 0.0; IA_total = 0.0; N_total = 0.0
    for b in range(N_FINE_BINS):
        for d in range(N_DOSE_LEVELS):
            blk = y[_fine_idx(b, d):_fine_idx(b, d) + N_STATE]
            IS_total += blk[IDX_IS].sum(); IA_total += blk[IDX_IA].sum(); N_total += blk.sum()
    for b in range(N_COARSE_BINS):
        blk = y[_coarse_idx(b):_coarse_idx(b) + N_STATE]
        IS_total += blk[IDX_IS].sum(); IA_total += blk[IDX_IA].sum(); N_total += blk.sum()
    foi = N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / max(N_total, 1e-9)
    births = p.birth_rate * N_total

    for b in range(N_FINE_BINS):
        for d in range(N_DOSE_LEVELS):
            i = _fine_idx(b, d)
            birth_inflow = births if (b == 0 and d == 0) else 0.0
            dydt[i:i + N_STATE] += _local_dynamics(y[i:i + N_STATE], p, foi, birth_inflow)
    for b in range(N_COARSE_BINS):
        i = _coarse_idx(b)
        dydt[i:i + N_STATE] += _local_dynamics(y[i:i + N_STATE], p, foi, 0.0)

    for b in range(N_FINE_BINS):
        rate = FINE_EXIT_RATE[b]
        is_dose_boundary = b < N_DOSES
        for d in range(N_DOSE_LEVELS):
            i = _fine_idx(b, d)
            flow = rate * y[i:i + N_STATE]
            dydt[i:i + N_STATE] -= flow
            if is_dose_boundary and d == b:
                cond = vp.cond[b]
                j_same = _fine_idx(b + 1, d)
                j_dosed = _fine_idx(b + 1, d + 1)
                dydt[j_same:j_same + N_STATE] += (1 - cond) * flow
                dydt[j_dosed:j_dosed + N_STATE] += cond * (1 - vp.take) * flow + _shift_order_by_1(cond * vp.take * flow)
            elif b < N_FINE_BINS - 1:
                j = _fine_idx(b + 1, d)
                dydt[j:j + N_STATE] += flow
            else:
                j = _coarse_idx(0)
                dydt[j:j + N_STATE] += flow

    for b in range(N_COARSE_BINS - 1):
        i = _coarse_idx(b)
        flow = COARSE_EXIT_RATE[b] * y[i:i + N_STATE]
        dydt[i:i + N_STATE] -= flow
        j = _coarse_idx(b + 1)
        dydt[j:j + N_STATE] += flow

    dydt -= p.death_rate * y
    return dydt


def initial_state_age_vax(n_agents, init_prevalence=0.04):
    y0 = np.zeros(N_STATE_FLAT)
    widths = list(FINE_BIN_WIDTHS) + [w if w is not None else 3 * 365.25 for w in COARSE_BIN_WIDTHS_DAYS]
    weights = np.array(widths) / sum(widths)
    s0 = IDX_S.start; is0 = IDX_IS.start
    for b in range(N_FINE_BINS):
        y0[_fine_idx(b, 0) + s0] = n_agents * weights[b]
    for b in range(N_COARSE_BINS):
        y0[_coarse_idx(b) + s0] = n_agents * weights[N_FINE_BINS + b]
    seed_i = _coarse_idx(1)
    n_seed = n_agents * init_prevalence
    y0[seed_i + s0] -= n_seed
    y0[seed_i + is0] += n_seed
    return y0


def simulate_age_vax(p: ODEParams, take: float, coverage_last: float, n_agents=40_000, years=60, n_eval=400):
    vp = VaxParams(p, take, coverage_last)
    y0 = initial_state_age_vax(n_agents)
    t_span = (0, years * 365.25)
    sol = solve_ivp(rhs_age_vax, t_span, y0, args=(vp,), method='BDF',
                     t_eval=np.linspace(*t_span, n_eval), rtol=1e-8, atol=1e-6, max_step=10.0)
    return sol


def _p_symp_vector(label, p_symp_spec):
    """Per-order P(symptomatic) for one age bin. age_binned: one value for all
    orders, keyed by age; infnum: keyed by order (3+ shares order-3 value)."""
    kind, vals = p_symp_spec
    if kind == 'infnum':
        return np.array([vals[0], vals[1], vals[2], vals[2]])
    if label in ('0-6wk', '6-10wk', '10-26wk'):
        v = vals['<6m']
    elif label == '6-11m':
        v = vals['6-11m']
    else:
        v = vals['12plus']
    return np.full(N_ORDERS, v)


def summarize_by_age_vax(sol, p: ODEParams, p_symp_spec):
    """Final-timepoint per-age-bin summary: all-infection and symptomatic
    incidence (per 100 person-months) and population share. Fine bins are
    dose-level-collapsed."""
    Y = sol.y[:, -1]
    blocks = []
    for b in range(N_FINE_BINS):
        agg = np.zeros(N_STATE)
        for d in range(N_DOSE_LEVELS):
            agg += Y[_fine_idx(b, d):_fine_idx(b, d) + N_STATE]
        blocks.append(agg)
    for b in range(N_COARSE_BINS):
        blocks.append(Y[_coarse_idx(b):_coarse_idx(b) + N_STATE])
    IS_total = sum(bk[IDX_IS].sum() for bk in blocks)
    IA_total = sum(bk[IDX_IA].sum() for bk in blocks)
    N_total = sum(bk.sum() for bk in blocks)
    foi = N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / N_total
    rows = []
    for label, y in zip(AGE_BIN_LABELS, blocks):
        n_a = y.sum()
        inc_by_order = foi * p.sigma * y[IDX_S] / n_a  # per day
        scale = (365.25 / 12.0) * 100
        rows.append(dict(age_bin=label, n_agents=n_a, pct_of_pop=100 * n_a / Y.sum(),
                          ir_all_per_100pm=float(inc_by_order.sum()) * scale,
                          ir_symp_per_100pm=float((inc_by_order * _p_symp_vector(label, p_symp_spec)).sum()) * scale))
    return rows


def aggregate_to_coarse(rows):
    """Collapse the 3 fine <6m bins into one '<6m' bin (pop-weighted rates,
    summed populations) so output aligns with the 5 reporting bins."""
    fine, coarse = rows[:N_FINE_BINS], rows[N_FINE_BINS:]
    n_fine = sum(r['n_agents'] for r in fine)
    lt6 = dict(age_bin='<6m', n_agents=n_fine, pct_of_pop=sum(r['pct_of_pop'] for r in fine),
               ir_all_per_100pm=sum(r['ir_all_per_100pm'] * r['n_agents'] for r in fine) / n_fine,
               ir_symp_per_100pm=sum(r['ir_symp_per_100pm'] * r['n_agents'] for r in fine) / n_fine)
    return [lt6] + list(coarse)
