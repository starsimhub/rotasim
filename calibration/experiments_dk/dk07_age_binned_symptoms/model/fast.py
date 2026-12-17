"""dk07 copy of dk04's fast India cohort likelihood, with Alicia Kraay's "age_binned" symptom structure: P(symptomatic)
depends on age band (<6 m, 6-11 m, 12 m+), the same for every infection whatever its order (her exp57 cohort_model.py,
exp102 cohort_india_maternal.py). Edits are marked "dk07:":
  - phase 1: the symptomatic incidence of each population age bin uses that bin's band probability (<6 m -> lt6,
    6-11 m -> 6_11, 12-23 m / 24-35 m / 36 m+ -> 12plus), as her exp57 run.py;
  - phase 2: the cohort generator has one regime per band (switches at 6 and 12 months, 182.625 and 365.25 days); the
    asymptomatic-detection step stays at 12 months, so it coincides with the second switch. The band probability
    enters the detection probability pdet and the symptomatic accumulator IDX_CUM, as her rhs_cohort.

dk04's description follows.

dk04 copy of dk02's fast India cohort likelihood. Changes from dk02: data, constants and parameters come from
constants.py (Alicia's incidence targets; one maternal-duration parameter instead of five titer parameters).
Model code and likelihood terms are unchanged.

dk02's description follows. Fast re-implementation of the exp148/exp180 India cohort composite log-likelihood.

Same inputs, same outputs, same semantics as B.composite_logL (see ref.py), with the two ODE integrations replaced:

Phase 1 (age-structured population, 5 age bins x 22 states, integrated 60 years by BDF in the reference):
    Deaths are uniform and births are b*N, so N(t) grows exactly as exp((b-d) t) and only proportions matter. For a
    FIXED force of infection lam the system is linear, and its stable (growing) proportions solve, bin by bin,
        (K(lam) - (e_a + b) I) y_a = -(e_{a-1} y_{a-1} + b * delta_{a0} * e_M0),    sum(y) = 1 automatically,
    where K is the within-bin generator (no deaths) and e_a the ageing exit rate. Self-consistency
        lam = 7 * beta * (IS_tot + 0.1 * IA_tot)
    is a 1-D root in lam, bracketed in (0, 7*beta]. No root above 0 => no endemic equilibrium.
    `phase1='integrate'` (reference solver settings) or `phase1='lsoda'` (tight LSODA, no step cap, ~30 ms) instead
    reproduce the reference's 60-year run with a vectorised RHS and analytic Jacobian: the exact-reproduction mode.

Phase 2 (birth cohort, 73 states, constant lam): linear with constant coefficients except that the asymptomatic
    detection probability steps at age 12 months (t = 365.25 d), and vaccine doses are linear jumps. So the state on
    the reference's own output grids is propagated exactly with matrix exponentials (scipy.linalg.expm), and the
    reference's np.interp calls are applied to the same grids.

Nothing here changes a likelihood term, a target, a prior, a bound or a sentinel; data and constants are read from
the reference worker module.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sl
from scipy.optimize import brentq

import constants as B  # noqa: E402  (dk04: data, constants and parameters; was the exp148 worker)
from constants import LO, HI  # noqa: E402,F401
import maternal_common as MC
import cohort_india_infnum_maternal as CM
from ode_model import N_CONTACTS, N_STATE, IDX_S, IDX_IS, IDX_IA, IDX_R, IDX_M
from ode_model_age import N_AGE_BINS, AGE_EXIT_RATE, AGE_BIN_LABELS, AGE_BIN_WIDTHS_DAYS  # dk07: labels, widths

# ---------------------------------------------------------------------------------------------------------------------
# Phase 1: endemic equilibrium
# ---------------------------------------------------------------------------------------------------------------------
_iS = np.arange(22)[IDX_S]; _iIS = np.arange(22)[IDX_IS]; _iIA = np.arange(22)[IDX_IA]; _iR = np.arange(22)[IDX_R]
_iM = np.arange(22)[IDX_M]


def _K_parts(p):
    """Within-bin generator (no deaths, no ageing) split as K0 + lam * K1."""
    K0 = np.zeros((22, 22)); K1 = np.zeros((22, 22))
    rM = p.rate_M
    for i in range(6):
        K0[_iM[i], _iM[i]] -= rM
        K0[(_iM[i + 1] if i < 5 else _iS[0]), _iM[i]] += rM
    for j in range(4):
        K1[_iS[j], _iS[j]] -= p.sigma[j]; K1[_iIS[j], _iS[j]] += p.sigma[j]
        K0[_iIS[j], _iIS[j]] -= p.gamma_s; K0[_iIA[j], _iIS[j]] += p.gamma_s
        K0[_iIA[j], _iIA[j]] -= p.gamma_a; K0[_iR[j], _iIA[j]] += p.gamma_a
        K0[_iR[j], _iR[j]] -= p.omega_R; K0[_iS[min(j + 1, 3)], _iR[j]] += p.omega_R
    return K0, K1


_W = np.zeros(22); _W[_iIS] = 1.0; _W[_iIA] = 0.1


def equilibrium_state(p, lam):
    """Stable-growth proportions Y (5 x 22, sums to 1) for a fixed force of infection lam (vectorised over lam)."""
    lam = np.atleast_1d(np.asarray(lam, float))
    K0, K1 = _K_parts(p)
    Kl = K0[None] + lam[:, None, None] * K1[None]
    b = p.birth_rate
    Y = np.zeros((lam.size, N_AGE_BINS, 22))
    rhs = np.zeros((lam.size, 22)); rhs[:, _iM[0]] = -b
    eye = np.eye(22)
    for a in range(N_AGE_BINS):
        Y[:, a] = np.linalg.solve(Kl - (AGE_EXIT_RATE[a] + b) * eye, rhs[..., None])[..., 0]
        rhs = -AGE_EXIT_RATE[a] * Y[:, a]
    return Y


def implied_foi(p, lam):
    Y = equilibrium_state(p, lam)
    return N_CONTACTS * p.base_beta * (Y @ _W).sum(axis=1) / Y.sum(axis=(1, 2))


class NoEndemic(Exception):
    pass


def solve_equilibrium(p, lam_floor_rel=1e-12):
    """Endemic equilibrium force of infection and proportions. Raises NoEndemic if lam -> 0 is the only solution."""
    lam_hi = N_CONTACTS * p.base_beta                    # implied foi < 7*beta since weights <= 1 and sum(y) = 1
    lam_lo = lam_hi * lam_floor_rel
    h = lambda ll: np.log(implied_foi(p, np.exp(ll))[0]) - ll
    if not h(np.log(lam_lo)) > 0:
        raise NoEndemic()
    ll = brentq(h, np.log(lam_lo), np.log(lam_hi), xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=200)
    lam = float(np.exp(ll))
    return lam, equilibrium_state(p, lam)[0]


# ---------------------------------------------------------------------------------------------------------------------
# Phase 1 alternative: the reference's 60-year integration, vectorised (exact-reproduction mode)
# ---------------------------------------------------------------------------------------------------------------------
class _Budget(Exception):
    pass


def integrate_age(p, years=60, max_fev=None, **kw):
    """The reference's 60-year run from its initial state. max_fev: raise _Budget after that many RHS calls (LSODA can
    stall on some corners, as exp57 found; the caller then falls back to the reference's own BDF settings)."""
    from scipy.integrate import solve_ivp
    from ode_model_age import initial_state_age
    K0, K1 = _K_parts(p)
    nA = N_AGE_BINS
    b, d = p.birth_rate, p.death_rate
    # full linear part with deaths, ageing and births (births = b * N into bin 0 M0)
    Afix = np.zeros((nA * 22, nA * 22)); A1 = np.zeros_like(Afix)
    for a in range(nA):
        s = slice(a * 22, (a + 1) * 22)
        Afix[s, s] = K0 - (AGE_EXIT_RATE[a] + d) * np.eye(22); A1[s, s] = K1
        if a + 1 < nA:
            Afix[(a + 1) * 22:(a + 2) * 22, s] += AGE_EXIT_RATE[a] * np.eye(22)
    Afix[_iM[0], :] += b
    w = np.tile(_W, nA)
    c = N_CONTACTS * p.base_beta

    nfev = [0]

    def f(t, y):
        nfev[0] += 1
        if max_fev is not None and nfev[0] > max_fev:
            raise _Budget()
        N = y.sum(); lam = c * (w @ y) / max(N, 1e-9)
        return Afix @ y + lam * (A1 @ y)

    def jac(t, y):
        N = max(y.sum(), 1e-9); lam = c * (w @ y) / N
        dlam = c * (w / N - (w @ y) / N ** 2)
        return Afix + lam * A1 + np.outer(A1 @ y, dlam)

    y0 = initial_state_age(40_000)
    T = years * 365.25
    opts = dict(method='BDF', rtol=1e-8, atol=1e-6, max_step=10.0); opts.update(kw)
    sol = solve_ivp(f, (0, T), y0, jac=jac, **opts)
    return sol


# ---------------------------------------------------------------------------------------------------------------------
# Phase 2: closed-form cohort
# ---------------------------------------------------------------------------------------------------------------------
NC = CM.N_COHORT_STATE
_blk = CM._block
IDX_CUM = CM.IDX_CUM_SYMP
T_SWITCH = 12 * 30.4375                                # age 12 months: det_asymp steps from monthly to quarterly
# dk07: the symptom bands switch at 6 and 12 months (30.4375-day months, as the reference's age_m = t / 30.4375).
# Regime r holds on [T_SWITCHES[r-1], T_SWITCHES[r]); the det_asymp step (T_SWITCH) is the second switch.
T_SWITCHES = (6 * 30.4375, T_SWITCH)
_MV0 = CM.N_COHORT_STATE_NOMV


def cohort_generator(foi, sigma, rate_M, p_symp, old):
    """73 x 73 generator of the cohort RHS (it is linear in y); old = age >= 12 months.

    dk07: p_symp is one number, the age band's P(symptomatic), applied to every infection order (Alicia's age_binned
    rhs_cohort, exp102 cohort_india_maternal.py); dk04 took p_symp_order and keyed it by order j."""
    A = np.zeros((NC, NC))
    gs, ga, om = 1.0 / CM.DUR_SYMP_DAYS, 1.0 / CM.DUR_ASYMP_DAYS, 1.0 / CM.WANING_MEAN_DAYS
    for base, exit_to in [(0, _blk(0, 0, 0))] + [(_MV0 + k * 6, _blk(k + 1, 0, 0)) for k in range(3)]:
        for i in range(6):
            A[base + i, base + i] -= rate_M
            A[(base + i + 1) if i < 5 else exit_to, base + i] += rate_M
    da = CM.det_asymp_of_age_months(13.0 if old else 0.0)
    ps = float(p_symp)                                   # dk07: the band's probability, the same for every order
    pdet = ps * CM.DET_SYMP + (1 - ps) * da
    for j in range(4):
        r = foi * sigma[j]
        for d in range(3):
            S, IS, IA, R = (_blk(j, ph, d) for ph in range(4))
            A[S, S] -= r
            A[_blk(j, 1, d), S] += r * (1 - pdet)
            A[_blk(j, 1, min(d + 1, 2)), S] += r * pdet
            A[IDX_CUM, S] += r * ps * CM.DET_SYMP
            A[IS, IS] -= gs; A[IA, IS] += gs
            A[IA, IA] -= ga; A[R, IA] += ga
            A[R, R] -= om; A[_blk(min(j + 1, 3), 0, d), R] += om
    return A


def dose_matrix(take, take_M):
    """Linear map of cohort_india_infnum_maternal._apply_vaccine_dose (coverage 1)."""
    J = np.eye(NC)
    tracks = [np.arange(6)] + [np.arange(_MV0 + k * 6, _MV0 + (k + 1) * 6) for k in range(3)]
    for k in range(3):                                   # M -> track0 -> track1 -> track2 (track2 stays)
        src, dst = tracks[k], tracks[k + 1]
        J[src, src] = 1 - take_M; J[dst, src] = take_M
    for j in range(3):                                   # order j -> j+1 for every phase/det; order 3 stays
        for ph in range(4):
            for d in range(3):
                s, t = _blk(j, ph, d), _blk(j + 1, ph, d)
                J[s, s] = 1 - take; J[t, s] = take
    return J


class _Prop:
    """Exact propagation of the piecewise-constant linear cohort system, caching expm(A h).

    dk07: generalised from dk04's two regimes (one switch at 12 months) to len(switches) + 1 regimes; regime r holds
    on [switches[r-1], switches[r]). dk07 passes three generators (<6 m, 6-11 m, 12 m+) and T_SWITCHES."""
    def __init__(self, As, switches=T_SWITCHES):
        self.A = tuple(As); self.sw = tuple(float(s) for s in switches); self.cache = {}
        assert len(self.A) == len(self.sw) + 1 and list(self.sw) == sorted(self.sw)

    def E(self, regime, h):
        key = (regime, h)
        if key not in self.cache:
            self.cache[key] = sl.expm(self.A[regime] * h)
        return self.cache[key]

    def regime_of(self, t0, t1):
        """dk07: the regime of the step [t0, t1] if it lies wholly in one (t0 >= switch -> later regime, t1 <= switch
        -> earlier regime, as dk04), else None."""
        r = int(np.searchsorted(self.sw, t0, side='right'))  # number of switches <= t0
        return r if (r == len(self.sw) or t1 <= self.sw[r]) else None

    def step(self, t0, t1):
        """dk07: the propagator over [t0, t1], split exactly at every switch strictly inside it."""
        pts = [t0] + [s for s in self.sw if t0 < s < t1] + [t1]
        M = None
        for a, b in zip(pts[:-1], pts[1:]):
            Eab = self.E(self.regime_of(a, b), b - a)
            M = Eab if M is None else Eab @ M
        return M

    def powers(self, regime, h, k):
        """[E, E^2, ..., E^k] stacked as (k*NC, NC), E = expm(A h)."""
        key = ('pow', regime, h, k)
        if key not in self.cache:
            E = self.E(regime, h); P = [E]
            for _ in range(k - 1):
                P.append(E @ P[-1])
            self.cache[key] = np.concatenate(P, axis=0)
        return self.cache[key]

    def run(self, y0, t_grid, block=4):
        """y on t_grid (t_grid[0] is the time of y0). Uniform grid (linspace): the steps wholly in one regime are taken
        `block` at a time with stacked powers of one expm; a step that straddles a switch is split there (dk07: any
        number of switches)."""
        n = len(t_grid)
        out = np.empty((NC, n)); out[:, 0] = y0
        h = (t_grid[-1] - t_grid[0]) / (n - 1)
        i = 1
        while i < n:
            regime = self.regime_of(t_grid[i - 1], t_grid[i])
            if regime is None:
                out[:, i] = self.step(t_grid[i - 1], t_grid[i]) @ out[:, i - 1]; i += 1; continue
            j = i                                              # steps i..j-1 all in this regime
            while j < n and j - i < block and self.regime_of(t_grid[j - 1], t_grid[j]) == regime:
                j += 1
            k = j - i
            out[:, i:j] = (self.powers(regime, h, block)[:k * NC] @ out[:, i - 1]).reshape(k, NC).T
            i = j
        return out


def cohort_grid(max_age_months, n_eval, dose_ages_days=None):
    """The reference's t grid(s): list of (t_eval, apply_dose_after) segments and the concatenated t.

    dk07: the output grid stays the reference's, so the likelihood's np.interp calls see the same ages as dk04; the age
    switches are handled inside _Prop (a step that straddles one is split exactly there), not by the grid. Any number
    of switches and doses can interleave: doses (42/70/98 d) fall before the 6-month switch here."""
    t_final = max_age_months * 30.4375
    if not dose_ages_days:
        return [(np.linspace(0, t_final, n_eval), False)]
    segs = []; t_prev = 0.0
    boundaries = sorted(dose_ages_days) + [t_final]
    for i, tb in enumerate(boundaries):
        n_this = max(int(n_eval * (tb - t_prev) / t_final), 5)
        segs.append((np.linspace(t_prev, tb, n_this), i < len(dose_ages_days)))
        t_prev = tb
    return segs


def simulate_cohort_fast(prop, max_age_months, n_eval, J=None, dose_ages_days=None):
    """dk07: prop carries the regimes and switch times (_Prop), so dose segments and age switches combine freely."""
    y = np.zeros(NC); y[0] = 1.0
    ts, ys = [], []
    for t_eval, dose_after in cohort_grid(max_age_months, n_eval, dose_ages_days if J is not None else None):
        Y = prop.run(y, t_eval)
        start = 1 if ts else 0
        ts.append(t_eval[start:]); ys.append(Y[:, start:])
        y = Y[:, -1]
        if dose_after:
            y = J @ y
    return np.concatenate(ts), np.concatenate(ys, axis=1)


_P0_IDX = np.r_[np.arange(6), [_blk(j, ph, 0) for j in range(4) for ph in range(4)]]
_P1_IDX = np.array([_blk(j, ph, 1) for j in range(4) for ph in range(4)])
_P2_IDX = np.array([_blk(j, ph, 2) for j in range(4) for ph in range(4)])

# ---------------------------------------------------------------------------------------------------------------------
# Likelihood (same terms as B._composite_logL_core / composite_logL)
# ---------------------------------------------------------------------------------------------------------------------
_FI = np.asarray(B.FIRSTINF, float)
_EV = _FI[:, 1] == 1
_EDGES = np.array([B.bin_edges_for_age(a) for a in _FI[_EV, 0]])
_CENS_A = _FI[~_EV, 0]
_CENS_AGES = np.asarray(B.CENS_AGES, float)
_IR_LABEL = {'<6 m': 0, '6-11 m': 1, '12-23 m': 2}


BIN_BAND = (0, 1, 2, 2, 2)                             # dk07: symptom band of each population age bin (ode_model_age)
assert AGE_BIN_LABELS == ['<6m', '6-11m', '12-23m', '24-35m', '36m+'] and AGE_BIN_WIDTHS_DAYS[:2] == [182.625, 182.625]


def model_predict_fast(x, phase1='eq'):
    p, pso = B.params_from_vec(x)
    if phase1 == 'eq':
        foi_eq, Y = solve_equilibrium(p)
    else:
        # 'integrate': the reference's own settings (BDF, max_step 10 d); 'lsoda': the same 60-year solution, tighter
        # rtol, no step cap (~30 ms; agrees with the reference's FOI to ~1e-8 where that run is well conditioned)
        if phase1 == 'integrate':
            sol = integrate_age(p)
        else:
            try:
                sol = integrate_age(p, max_fev=20_000, method='LSODA', rtol=1e-10, max_step=np.inf)
            except _Budget:
                sol = integrate_age(p)
        Y = sol.y[:, -1].reshape(N_AGE_BINS, N_STATE)
        foi_eq = N_CONTACTS * p.base_beta * (Y[:, IDX_IS].sum() + 0.1 * Y[:, IDX_IA].sum()) / Y.sum()
    n_a = Y.sum(axis=1)
    # dk07: each age bin's incidence (all infection orders) times its band's P(symptomatic) (Alicia's exp57 run.py):
    # <6 m -> p_symp_lt6, 6-11 m -> p_symp_6_11, 12-23 m, 24-35 m and 36 m+ -> p_symp_12plus.
    ps_bin = np.array([pso[BIN_BAND[a]] for a in range(N_AGE_BINS)])
    inc = foi_eq * (Y[:, IDX_S] * p.sigma[None]).sum(axis=1) / n_a * ps_bin
    ir = inc * (365.25 / 12.0) * 100 * B.DET_SYMP
    return p, pso, foi_eq, ir, Y


def composite_logL(x, phase1='eq', return_parts=False):
    """Fast B.composite_logL: returns (joint, nh, ve_y1, nan) or the same -1e6 sentinels."""
    x = np.asarray(x, float)
    T = float(x[-1]); xm = x[:-1]
    prior_T = -0.5 * ((T - B.PRIOR_MEAN) / B.PRIOR_SD) ** 2
    sent = (-1e6, -1e6, float('nan'), float('nan'))
    try:
        p, pso, foi, ir, Y = model_predict_fast(xm, phase1)
    except NoEndemic:
        return sent if not return_parts else (sent, dict(reason='no_endemic'))
    except Exception:
        return sent if not return_parts else (sent, dict(reason='exception'))
    ll = 0.0
    for b in B.IR_BINS:
        cases, PT = B.IR_DATA[b]
        lam = ir[_IR_LABEL[b]] / 100.0 * PT
        if lam <= 0:
            return sent if not return_parts else (sent, dict(reason='lam<=0'))
        ll += cases * np.log(lam) - lam

    sigma = p.sigma; rate_M = p.rate_M
    # dk07: one generator per symptom band; the det_asymp step (old=True) starts with the 12 m+ band
    prop = _Prop([cohort_generator(foi, sigma, rate_M, pso[0], False),
                  cohort_generator(foi, sigma, rate_M, pso[1], False),
                  cohort_generator(foi, sigma, rate_M, pso[2], True)], T_SWITCHES)
    t, Yc = simulate_cohort_fast(prop, 40, 600)
    age_m = t / 30.4375
    p0 = Yc[_P0_IDX].sum(axis=0); p1 = Yc[_P1_IDX].sum(axis=0); p2 = Yc[_P2_IDX].sum(axis=0)
    d1 = np.interp(_CENS_AGES, age_m, p1); d2 = np.interp(_CENS_AGES, age_m, p2)
    s1 = float((d1 + d2).sum()); s2 = float(d2.sum())
    repeat_frac = s2 / s1 if s1 > 0 else 0.0
    p_rep = min(max(repeat_frac, 1e-6), 1 - 1e-6)
    ll += B.REPEAT_OBS * np.log(p_rep) + (B.REPEAT_N - B.REPEAT_OBS) * np.log(1 - p_rep)
    s_lo = np.interp(_EDGES[:, 0], age_m, p0); s_hi = np.interp(_EDGES[:, 1], age_m, p0)
    ll += float(np.log(np.maximum(s_lo - s_hi, B.EPS)).sum())
    ll += float(np.log(np.maximum(np.interp(_CENS_A, age_m, p0), B.EPS)).sum())
    nh = float(ll)

    # VE anchor: rate_window without / with doses (course-take shim)
    t_u, Yu = simulate_cohort_fast(prop, B.MAX_AGE_MONTHS, 600)
    am = t_u / 30.4375
    u = np.interp(B.TN_HI_M, am, Yu[IDX_CUM]) - np.interp(B.TN_LO_M, am, Yu[IDX_CUM])
    mean_d = 6 / rate_M
    p_U, feasible, _ = MC.solve_p_U(T, B.SHIM.m, mean_d, B.SHIM.schedule)
    if not feasible:
        return sent if not return_parts else (sent, dict(reason='take_unreachable'))
    J = dose_matrix(p_U, B.SHIM.m * p_U)
    t_v, Yv = simulate_cohort_fast(prop, B.MAX_AGE_MONTHS, 600, J=J, dose_ages_days=B.SHIM.schedule)
    am = t_v / 30.4375
    v = np.interp(B.TN_HI_M, am, Yv[IDX_CUM]) - np.interp(B.TN_LO_M, am, Yv[IDX_CUM])
    ve = 1.0 - v / u if u > 0 else float('nan')
    ve_ll = -0.5 * ((ve - B.VE_TARGET_TN) / B.VE_SIGMA_TN) ** 2 if np.isfinite(ve) else -1e6
    out = (nh + ve_ll + prior_T, nh, ve, float('nan'))
    if return_parts:
        return out, dict(reason='ok', foi=foi, ir=ir, repeat_frac=repeat_frac, Y=Y)
    return out


def loglik_x(x, phase1='eq'):
    x = np.asarray(x, float)
    if np.any(x < LO) or np.any(x > HI):
        return -np.inf
    try:
        v = float(composite_logL(x, phase1)[0])
    except Exception:
        return -np.inf
    return v if np.isfinite(v) and v > -1e5 else -np.inf
