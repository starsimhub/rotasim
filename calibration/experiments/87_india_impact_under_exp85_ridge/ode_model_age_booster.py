"""exp68: 4th booster dose extending exp62's population-level vaccination
mechanism (ode_model_age_vax.py). The booster is modeled INDEPENDENTLY of
primary-series completion (per AK, 2026-09-22): it is its own flow-split +
order-shift event at one additional age boundary, keyed only on a child's
CURRENT susceptibility order at that age (not on dose history) -- so no new
dose-level state axis is needed. This mirrors how vaccination and natural
infection already update the same order state identically in exp60-63.

Two booster-timing variants:
  - '6mo': the booster boundary coincides with the existing fine/coarse
    collapse point (end of the 14-26wk primary-dose window, ~182.6 days) --
    inserted exactly where the primary dose-level axis is already being
    summed away, no new bin needed.
  - '9mo': the original 6-11m coarse bin (182.625-365.25 days) is split into
    two sub-bins, [6,9m) and [9,11m), with the booster boundary between them.
    The remaining coarse bins (12-23m, 24-35m, 36m+) are unchanged.

Reuses ode_model_age_vax.py's fine-bin/primary-dose logic, N_STATE layout,
and order-shift helper unchanged.
"""
import sys, pathlib
import numpy as np
from scipy.integrate import solve_ivp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(HERE.parents[0] / '62_india_population_impact'))
from ode_model import N_CONTACTS, IDX_S, IDX_IS, IDX_IA
import ode_model_age_vax as v62

N_DOSE_LEVELS = v62.N_DOSE_LEVELS
N_FINE_BINS = v62.N_FINE_BINS
FINE_BIN_WIDTHS = v62.FINE_BIN_WIDTHS
FINE_EXIT_RATE = v62.FINE_EXIT_RATE
N_STATE = v62.N_STATE
_fine_idx = v62._fine_idx
_shift_order_by_1 = v62._shift_order_by_1
_local_dynamics = v62._local_dynamics

MONTH_DAYS = 30.4375
FINE_BIN_LABELS = ['0-6wk', '6-10wk', '10-14wk', '14-26wk']


def coarse_structure(booster_timing):
    """Returns (labels, widths_days, booster_boundary) where booster_boundary
    is the coarse-bin index AFTER which the booster is applied (None if the
    booster instead happens at the fine->coarse0 collapse, the '6mo' case)."""
    if booster_timing == '6mo':
        labels = ['6-11m', '12-23m', '24-35m', '36m+']
        widths = [182.625, 365.25, 365.25, None]
        booster_boundary = None
    elif booster_timing == '9mo':
        w1 = 9 * MONTH_DAYS - 6 * MONTH_DAYS   # ~91.3 days, [6m,9m)
        w2 = 365.25 - 9 * MONTH_DAYS           # ~91.3 days, [9m,11m)  (365.25d = 12mo boundary)
        labels = ['6-9m', '9-11m', '12-23m', '24-35m', '36m+']
        widths = [w1, w2, 365.25, 365.25, None]
        booster_boundary = 0  # applied between coarse[0] (6-9m) and coarse[1] (9-11m)
    else:
        raise ValueError(f"unknown booster_timing {booster_timing!r}")
    return labels, widths, booster_boundary


def build_layout(booster_timing):
    labels, widths, booster_boundary = coarse_structure(booster_timing)
    n_coarse = len(labels)
    coarse_offsets = [N_FINE_BINS * v62.N_STATE_FINE + i * N_STATE for i in range(n_coarse)]
    n_state_flat = N_FINE_BINS * v62.N_STATE_FINE + n_coarse * N_STATE
    exit_rate = np.array([1.0 / w if w is not None else 0.0 for w in widths])
    return dict(labels=labels, widths=widths, booster_boundary=booster_boundary,
                n_coarse=n_coarse, coarse_offsets=coarse_offsets,
                n_state_flat=n_state_flat, exit_rate=exit_rate)


class BoosterVaxParams(v62.VaxParams):
    def __init__(self, ode_params, take, coverage3, booster_take, booster_coverage, booster_timing):
        super().__init__(ode_params, take, coverage3)
        self.booster_take = booster_take
        self.booster_coverage = booster_coverage
        self.booster_timing = booster_timing
        self.layout = build_layout(booster_timing)


def _apply_booster_split(dydt, dest_idx, flow, vp):
    boosted = vp.booster_coverage * vp.booster_take * flow
    not_boosted = flow - boosted  # covers (1-coverage) AND coverage*(1-take)
    dydt[dest_idx:dest_idx + N_STATE] += not_boosted + _shift_order_by_1(boosted)


def rhs_age_booster(t, y, vp: BoosterVaxParams):
    p = vp.p
    L = vp.layout
    coarse_offsets = L['coarse_offsets']; exit_rate = L['exit_rate']; n_coarse = L['n_coarse']
    dydt = np.zeros(L['n_state_flat'])

    # ---- population-wide FOI (well-mixed across ages AND dose-levels) ----
    IS_total = 0.0; IA_total = 0.0; N_total = 0.0
    for b in range(N_FINE_BINS):
        for d in range(N_DOSE_LEVELS):
            i = _fine_idx(b, d); blk = y[i:i + N_STATE]
            IS_total += blk[IDX_IS].sum(); IA_total += blk[IDX_IA].sum(); N_total += blk.sum()
    for i in coarse_offsets:
        blk = y[i:i + N_STATE]
        IS_total += blk[IDX_IS].sum(); IA_total += blk[IDX_IA].sum(); N_total += blk.sum()
    foi = N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / max(N_total, 1e-9)
    births = p.birth_rate * N_total

    # ---- local transmission dynamics, every (fine bin, dose level) and coarse bin ----
    for b in range(N_FINE_BINS):
        for d in range(N_DOSE_LEVELS):
            i = _fine_idx(b, d)
            birth_inflow = births if (b == 0 and d == 0) else 0.0
            dydt[i:i + N_STATE] += _local_dynamics(y[i:i + N_STATE], p, foi, birth_inflow)
    for i in coarse_offsets:
        dydt[i:i + N_STATE] += _local_dynamics(y[i:i + N_STATE], p, foi, 0.0)

    # ---- fine-bin aging + primary 3-dose logic (identical to v62), final
    # collapse into coarse[0] applies the booster split if booster_timing=='6mo' ----
    for b in range(N_FINE_BINS):
        rate = FINE_EXIT_RATE[b]
        is_dose_boundary = b < 3
        for d in range(N_DOSE_LEVELS):
            i = _fine_idx(b, d)
            flow = rate * y[i:i + N_STATE]
            dydt[i:i + N_STATE] -= flow
            if is_dose_boundary and d == b:
                cond = vp.cond[b]
                not_dosed = (1 - cond) * flow
                dosed_no_take = cond * (1 - vp.take) * flow
                dosed_take = cond * vp.take * flow
                j_next_same = _fine_idx(b + 1, d)
                j_next_dosed = _fine_idx(b + 1, d + 1)
                dydt[j_next_same:j_next_same + N_STATE] += not_dosed
                dydt[j_next_dosed:j_next_dosed + N_STATE] += dosed_no_take + _shift_order_by_1(dosed_take)
            elif b < N_FINE_BINS - 1:
                j_next = _fine_idx(b + 1, d)
                dydt[j_next:j_next + N_STATE] += flow
            else:
                # last fine bin -> coarse[0]; dose-level axis collapsed (summed over d
                # via repeated per-d calls below, since booster is dose-history-blind)
                if vp.booster_timing == '6mo':
                    _apply_booster_split(dydt, coarse_offsets[0], flow, vp)
                else:
                    dydt[coarse_offsets[0]:coarse_offsets[0] + N_STATE] += flow

    # ---- coarse-bin aging, booster split inserted at the flagged boundary (9mo case) ----
    booster_boundary = L['booster_boundary']
    for b in range(n_coarse - 1):
        i = coarse_offsets[b]
        flow = exit_rate[b] * y[i:i + N_STATE]
        dydt[i:i + N_STATE] -= flow
        if booster_boundary is not None and b == booster_boundary:
            _apply_booster_split(dydt, coarse_offsets[b + 1], flow, vp)
        else:
            j = coarse_offsets[b + 1]
            dydt[j:j + N_STATE] += flow

    # ---- deaths: uniform per-capita, every compartment ----
    dydt -= p.death_rate * y
    return dydt


def initial_state_age_booster(n_agents, layout, init_prevalence=0.04):
    y0 = np.zeros(layout['n_state_flat'])
    all_widths = list(FINE_BIN_WIDTHS) + [w if w is not None else 3 * 365.25 for w in layout['widths']]
    weights = np.array(all_widths) / sum(all_widths)
    s0_offset = IDX_S.start; is0_offset = IDX_IS.start
    for b in range(N_FINE_BINS):
        i = _fine_idx(b, 0)  # all initial mass at dose-level 0
        y0[i + s0_offset] = n_agents * weights[b]
    for bi, i in enumerate(layout['coarse_offsets']):
        y0[i + s0_offset] = n_agents * weights[N_FINE_BINS + bi]
    # seed infection prevalence in a middle-ish coarse bin, same trick as v62/base
    seed_bi = min(1, layout['n_coarse'] - 1)
    seed_i = layout['coarse_offsets'][seed_bi]
    n_seed = n_agents * init_prevalence
    y0[seed_i + s0_offset] -= n_seed
    y0[seed_i + is0_offset] += n_seed
    return y0


def simulate_age_booster(p, take, coverage3, booster_take, booster_coverage, booster_timing,
                          n_agents=40_000, years=60, n_eval=400):
    vp = BoosterVaxParams(p, take, coverage3, booster_take, booster_coverage, booster_timing)
    y0 = initial_state_age_booster(n_agents, vp.layout)
    t_span = (0, years * 365.25)
    t_eval = np.linspace(*t_span, n_eval)
    sol = solve_ivp(rhs_age_booster, t_span, y0, args=(vp,), method='BDF',
                     t_eval=t_eval, rtol=1e-8, atol=1e-6, max_step=10.0)
    return sol, vp


def summarize_by_age_booster(sol, p, vp: BoosterVaxParams):
    L = vp.layout
    Y_final = sol.y[:, -1]
    blocks = []
    for b in range(N_FINE_BINS):
        agg = np.zeros(N_STATE)
        for d in range(N_DOSE_LEVELS):
            i = _fine_idx(b, d)
            agg += Y_final[i:i + N_STATE]
        blocks.append(agg)
    for i in L['coarse_offsets']:
        blocks.append(Y_final[i:i + N_STATE])
    all_labels = FINE_BIN_LABELS + L['labels']

    IS_total = sum(b[IDX_IS].sum() for b in blocks)
    IA_total = sum(b[IDX_IA].sum() for b in blocks)
    N_total = sum(b.sum() for b in blocks)
    foi = N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / N_total

    rows = []
    for label, y in zip(all_labels, blocks):
        n_a = y.sum()
        s_weighted = float((p.sigma * y[IDX_S]).sum())
        incidence_per_day = foi * s_weighted / n_a
        ir_per_100pm = incidence_per_day * (365.25 / 12.0) * 100
        rows.append(dict(age_bin=label, n_agents=n_a, pct_of_pop=100 * n_a / Y_final.sum(),
                          ir_all_per_100pm=ir_per_100pm))
    return rows


def ir_agg_canonical(rows, booster_timing):
    """Aggregate the fine <6m sub-bins (and, for '9mo', the split 6-9m/9-11m
    sub-bins) back into the canonical 5-bin layout (<6m, 6-11m, 12-23m,
    24-35m, 36m+) used everywhere else in this arc (exp60-63), so results are
    directly comparable regardless of booster_timing."""
    fine = rows[:4]
    rest = rows[4:]
    n_fine = sum(r['n_agents'] for r in fine)
    ir_fine = sum(r['ir_all_per_100pm'] * r['n_agents'] for r in fine) / n_fine
    pct_fine = sum(r['pct_of_pop'] for r in fine)

    if booster_timing == '9mo':
        b1, b2 = rest[0], rest[1]  # '6-9m', '9-11m'
        n_611 = b1['n_agents'] + b2['n_agents']
        ir_611 = (b1['ir_all_per_100pm'] * b1['n_agents'] + b2['ir_all_per_100pm'] * b2['n_agents']) / n_611
        pct_611 = b1['pct_of_pop'] + b2['pct_of_pop']
        tail = rest[2:]
    else:
        ir_611 = rest[0]['ir_all_per_100pm']; pct_611 = rest[0]['pct_of_pop']
        tail = rest[1:]

    ir = [ir_fine, ir_611] + [r['ir_all_per_100pm'] for r in tail]
    pct = [pct_fine, pct_611] + [r['pct_of_pop'] for r in tail]
    return ir, pct
