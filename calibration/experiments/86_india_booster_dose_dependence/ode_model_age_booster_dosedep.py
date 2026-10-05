"""exp86: extends exp68/80/81/84's ode_model_age_booster.py with an
optional `require_prior_dose` flag -- when True, the booster is only
applied to children who received AT LEAST 1 primary dose (dose_level
d>=1, tracked separately from whether a dose successfully "took"), rather
than exp68's dose-history-blind default (booster applied regardless of d).

Mechanism: the model already tracks dose RECEIPT via a `dose_level` axis
`d` in {0,1,2,3} on every fine age bin, independent of the susceptibility
`order` axis (which only advances on take-success). For the '6mo' booster
timing, `d` is still known exactly where the booster split is applied
(the fine->coarse transition), so restricting on d there is a direct
parameter change. For '9mo' timing, the booster boundary is LATER
(between coarse bins '6-9m'/'9-11m') -- by default d is collapsed away at
the fine->coarse transition before reaching there, so supporting
`require_prior_dose` for '9mo' requires carrying a d-stratified sub-state
through coarse[0] (coarse[0] becomes N_DOSE_LEVELS blocks of N_STATE
instead of one) until the booster split, then merging back into a single
undifferentiated coarse[1] onward -- `d` doesn't matter to anything after
the booster-eligibility decision is made.

When require_prior_dose=False, this reduces EXACTLY to the original
ode_model_age_booster.py's behavior (validated in run.py's smoke test
before trusting the require_prior_dose=True results).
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
    if booster_timing == '6mo':
        labels = ['6-11m', '12-23m', '24-35m', '36m+']
        widths = [182.625, 365.25, 365.25, None]
        booster_boundary = None
    elif booster_timing == '9mo':
        w1 = 9 * MONTH_DAYS - 6 * MONTH_DAYS
        w2 = 365.25 - 9 * MONTH_DAYS
        labels = ['6-9m', '9-11m', '12-23m', '24-35m', '36m+']
        widths = [w1, w2, 365.25, 365.25, None]
        booster_boundary = 0
    else:
        raise ValueError(f"unknown booster_timing {booster_timing!r}")
    return labels, widths, booster_boundary


def build_layout(booster_timing, require_prior_dose=False):
    labels, widths, booster_boundary = coarse_structure(booster_timing)
    n_coarse = len(labels)
    # coarse[0] needs a dose-level sub-axis ONLY for '9mo' + require_prior_dose
    # (the '6mo' case already has d available right where the split happens).
    coarse0_dosed = (booster_timing == '9mo' and require_prior_dose)
    if coarse0_dosed:
        coarse_offsets = [N_FINE_BINS * v62.N_STATE_FINE]
        off = N_FINE_BINS * v62.N_STATE_FINE + N_DOSE_LEVELS * N_STATE
        for _ in range(1, n_coarse):
            coarse_offsets.append(off)
            off += N_STATE
        n_state_flat = off
    else:
        coarse_offsets = [N_FINE_BINS * v62.N_STATE_FINE + i * N_STATE for i in range(n_coarse)]
        n_state_flat = N_FINE_BINS * v62.N_STATE_FINE + n_coarse * N_STATE
    exit_rate = np.array([1.0 / w if w is not None else 0.0 for w in widths])
    return dict(labels=labels, widths=widths, booster_boundary=booster_boundary,
                n_coarse=n_coarse, coarse_offsets=coarse_offsets,
                n_state_flat=n_state_flat, exit_rate=exit_rate, coarse0_dosed=coarse0_dosed)


class BoosterVaxParams(v62.VaxParams):
    def __init__(self, ode_params, take, coverage3, booster_take, booster_coverage, booster_timing,
                 require_prior_dose=False):
        super().__init__(ode_params, take, coverage3)
        self.booster_take = booster_take
        self.booster_coverage = booster_coverage
        self.booster_timing = booster_timing
        self.require_prior_dose = require_prior_dose
        self.layout = build_layout(booster_timing, require_prior_dose)


def _apply_booster_split(dydt, dest_idx, flow, vp, dosed=True):
    """dosed=False means this flow is children with NO prior primary-dose
    history; if vp.require_prior_dose, they're booster-ineligible and just
    pass through unboosted. When require_prior_dose=False, `dosed` is
    ignored -- always applies the split (original exp68 behavior)."""
    if vp.require_prior_dose and not dosed:
        dydt[dest_idx:dest_idx + N_STATE] += flow
        return
    boosted = vp.booster_coverage * vp.booster_take * flow
    not_boosted = flow - boosted
    dydt[dest_idx:dest_idx + N_STATE] += not_boosted + _shift_order_by_1(boosted)


def _coarse_blocks(L):
    """Yields (start_idx, N_STATE) for every coarse 'population unit' --
    coarse[0] split into N_DOSE_LEVELS sub-blocks if coarse0_dosed, else
    one block per coarse bin."""
    coarse_offsets = L['coarse_offsets']
    if L['coarse0_dosed']:
        for d in range(N_DOSE_LEVELS):
            yield coarse_offsets[0] + d * N_STATE
        for i in coarse_offsets[1:]:
            yield i
    else:
        for i in coarse_offsets:
            yield i


def rhs_age_booster(t, y, vp: BoosterVaxParams):
    p = vp.p
    L = vp.layout
    coarse_offsets = L['coarse_offsets']; exit_rate = L['exit_rate']; n_coarse = L['n_coarse']
    coarse0_dosed = L['coarse0_dosed']
    dydt = np.zeros(L['n_state_flat'])

    # ---- population-wide FOI (well-mixed across ages AND dose-levels) ----
    IS_total = 0.0; IA_total = 0.0; N_total = 0.0
    for b in range(N_FINE_BINS):
        for d in range(N_DOSE_LEVELS):
            i = _fine_idx(b, d); blk = y[i:i + N_STATE]
            IS_total += blk[IDX_IS].sum(); IA_total += blk[IDX_IA].sum(); N_total += blk.sum()
    for i in _coarse_blocks(L):
        blk = y[i:i + N_STATE]
        IS_total += blk[IDX_IS].sum(); IA_total += blk[IDX_IA].sum(); N_total += blk.sum()
    foi = N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / max(N_total, 1e-9)
    births = p.birth_rate * N_total

    # ---- local transmission dynamics, every (fine bin, dose level) and coarse block ----
    for b in range(N_FINE_BINS):
        for d in range(N_DOSE_LEVELS):
            i = _fine_idx(b, d)
            birth_inflow = births if (b == 0 and d == 0) else 0.0
            dydt[i:i + N_STATE] += _local_dynamics(y[i:i + N_STATE], p, foi, birth_inflow)
    for i in _coarse_blocks(L):
        dydt[i:i + N_STATE] += _local_dynamics(y[i:i + N_STATE], p, foi, 0.0)

    # ---- fine-bin aging + primary 3-dose logic (identical to v62); final
    # collapse into coarse[0]: '6mo' applies the dose-conditional booster
    # split right here (d is known); '9mo'+require_prior_dose keeps d
    # distinct into coarse[0]'s dose-stratified sub-blocks instead ----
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
                if vp.booster_timing == '6mo':
                    _apply_booster_split(dydt, coarse_offsets[0], flow, vp, dosed=(d >= 1))
                elif coarse0_dosed:
                    j0 = coarse_offsets[0] + d * N_STATE
                    dydt[j0:j0 + N_STATE] += flow
                else:
                    dydt[coarse_offsets[0]:coarse_offsets[0] + N_STATE] += flow

    # ---- coarse-bin aging. If coarse0_dosed, coarse[0]'s exit (always the
    # booster boundary for the 9mo case) applies the dose-conditional split,
    # merging all d into coarse[1] (undifferentiated from here on); otherwise
    # unchanged from exp68/80/81/84's plain-coarse-bin logic. ----
    booster_boundary = L['booster_boundary']
    if coarse0_dosed:
        for d in range(N_DOSE_LEVELS):
            i = coarse_offsets[0] + d * N_STATE
            flow = exit_rate[0] * y[i:i + N_STATE]
            dydt[i:i + N_STATE] -= flow
            _apply_booster_split(dydt, coarse_offsets[1], flow, vp, dosed=(d >= 1))
        start_b = 1
    else:
        start_b = 0
    for b in range(start_b, n_coarse - 1):
        i = coarse_offsets[b]
        flow = exit_rate[b] * y[i:i + N_STATE]
        dydt[i:i + N_STATE] -= flow
        if (not coarse0_dosed) and booster_boundary is not None and b == booster_boundary:
            _apply_booster_split(dydt, coarse_offsets[b + 1], flow, vp, dosed=True)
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
        # i always points to a valid N_STATE-sized slot (the d=0 sub-block,
        # when coarse0_dosed) -- putting all initial mass at "never dosed"
        # is consistent with the fine-bin convention above, and the initial
        # condition doesn't affect the long-run steady state (exp81d).
        y0[i + s0_offset] = n_agents * weights[N_FINE_BINS + bi]
    seed_bi = min(1, layout['n_coarse'] - 1)
    seed_i = layout['coarse_offsets'][seed_bi]
    n_seed = n_agents * init_prevalence
    y0[seed_i + s0_offset] -= n_seed
    y0[seed_i + is0_offset] += n_seed
    return y0


def simulate_age_booster(p, take, coverage3, booster_take, booster_coverage, booster_timing,
                          n_agents=40_000, years=60, n_eval=400, require_prior_dose=False):
    vp = BoosterVaxParams(p, take, coverage3, booster_take, booster_coverage, booster_timing,
                           require_prior_dose)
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
    if L['coarse0_dosed']:
        agg0 = np.zeros(N_STATE)
        for d in range(N_DOSE_LEVELS):
            i = L['coarse_offsets'][0] + d * N_STATE
            agg0 += Y_final[i:i + N_STATE]
        blocks.append(agg0)
        for i in L['coarse_offsets'][1:]:
            blocks.append(Y_final[i:i + N_STATE])
    else:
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
    fine = rows[:4]
    rest = rows[4:]
    n_fine = sum(r['n_agents'] for r in fine)
    ir_fine = sum(r['ir_all_per_100pm'] * r['n_agents'] for r in fine) / n_fine
    pct_fine = sum(r['pct_of_pop'] for r in fine)

    if booster_timing == '9mo':
        b1, b2 = rest[0], rest[1]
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
