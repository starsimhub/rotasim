"""dk07 structural check of the age-binned likelihood (model/fast.py), before any fit.

    uv run python check_structure.py

1. Phase 2 (cohort). At 5 feasible points with unequal band probabilities, the closed-form cohort
   (fast.simulate_cohort_fast: matrix exponentials, three regimes) is compared with a direct integration of the
   73-state cohort right-hand side, written here from Alicia's age_binned rhs_cohort
   (../../experiments/102_india_bangladesh_maternal_vaccine_interaction/cohort_india_maternal.py) and not from
   fast.cohort_generator: solve_ivp (DOP853, rtol 1e-12, atol 1e-14), split at the band switches (6 and 12 months)
   and at the doses, with the doses applied by the reference's own cohort_india_infnum_maternal._apply_vaccine_dose.
   Three runs per point, as the likelihood: 40 months unvaccinated, 26 months unvaccinated, 26 months with the three
   doses (42/70/98 days). Pass: max |difference| over every state and output age < 1e-7.
2. Phase 1 (population incidence by age). At the same points: the endemic force of infection does not depend on the
   symptom probabilities, and each age bin's symptomatic incidence equals its all-infection incidence times its own
   band's probability only (<6 m: lt6; 6-11 m: 6_11; 12-23 m, 24-35 m, 36 m+: 12plus). Each band probability is
   then changed alone: only the bins of that band may move. Pass: relative error < 1e-12, other bins unchanged.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "model"))
import constants as B  # noqa: E402
import fast as F  # noqa: E402
import maternal_common as MC  # noqa: E402
import cohort_india_infnum_maternal as CM  # noqa: E402

MONTH = 30.4375
TOL_COHORT, TOL_PHASE1 = 1e-7, 1e-12


def p_symp_band(age_m, ps):
    """Alicia's p_symp_of_age_months (exp57 cohort_model.py; exp102 cohort_india_maternal.py)."""
    return ps[0] if age_m < 6 else (ps[1] if age_m < 12 else ps[2])


def rhs(t, y, foi, sigma, rate_M, ps_age):
    """The 73-state cohort RHS with P(symptomatic) = ps_age for every order (her age_binned rhs_cohort, with the
    vaccinated-while-maternal tracks of exp102). ps_age is held constant on a segment (segments split at switches)."""
    age_m = t / MONTH
    pdet = ps_age * CM.DET_SYMP + (1 - ps_age) * CM.det_asymp_of_age_months(age_m)
    gs, ga, om = 1 / CM.DUR_SYMP_DAYS, 1 / CM.DUR_ASYMP_DAYS, 1 / CM.WANING_MEAN_DAYS
    dy = np.zeros(CM.N_COHORT_STATE)
    M = y[CM.IDX_MAT]
    dy[0] = -rate_M * M[0]
    dy[1:6] = rate_M * M[:-1] - rate_M * M[1:]
    for k in range(CM.N_MV_TRACKS):
        lo = CM.N_COHORT_STATE_NOMV + k * CM.N_MAT_STAGES
        Mv = y[lo:lo + 6]
        dy[lo] = -rate_M * Mv[0]
        dy[lo + 1:lo + 6] = rate_M * Mv[:-1] - rate_M * Mv[1:]
        dy[CM._block(k + 1, 0, 0)] += rate_M * Mv[-1]
    new_tot = 0.0
    for j in range(4):
        for d in range(3):
            S, IS, IA, R = (y[CM._block(j, ph, d)] for ph in range(4))
            new = foi * sigma[j] * S
            new_tot += new
            dy[CM._block(j, 0, d)] -= new
            dy[CM._block(j, 1, d)] += new * (1 - pdet)
            dy[CM._block(j, 1, min(d + 1, 2))] += new * pdet
            dy[CM._block(j, 1, d)] -= gs * IS
            dy[CM._block(j, 2, d)] += gs * IS - ga * IA
            dy[CM._block(j, 3, d)] += ga * IA - om * R
    for d in range(3):
        R0, R1, R2, R3 = (y[CM._block(j, 3, d)] for j in range(4))
        dy[CM._block(1, 0, d)] += om * R0
        dy[CM._block(2, 0, d)] += om * R1
        dy[CM._block(3, 0, d)] += om * (R2 + R3)
    dy[CM._block(0, 0, 0)] += rate_M * M[-1]
    dy[CM.IDX_CUM_SYMP] = new_tot * ps_age * CM.DET_SYMP
    return dy


def integrate(t_out, foi, sigma, rate_M, ps, max_age_months, doses=(), p_U=None, m=None):
    """State at t_out by solve_ivp, split at the band switches and doses; at a dose time the pre-dose state."""
    t_final = max_age_months * MONTH
    cuts = sorted(set([0.0, 6 * MONTH, 12 * MONTH, t_final] + list(doses)))
    cuts = [c for c in cuts if c <= t_final]
    y = np.zeros(CM.N_COHORT_STATE); y[0] = 1.0
    out = np.full((CM.N_COHORT_STATE, len(t_out)), np.nan)
    for a, b in zip(cuts[:-1], cuts[1:]):
        ps_age = p_symp_band(0.5 * (a + b) / MONTH, ps)
        sol = solve_ivp(rhs, (a, b), y, args=(foi, sigma, rate_M, ps_age), method="DOP853", rtol=1e-12, atol=1e-14,
                        dense_output=True)
        assert sol.success, sol.message
        sel = ((t_out > a) | ((a == 0.0) & (t_out == 0.0))) & (t_out <= b)
        out[:, sel] = sol.sol(t_out[sel])
        y = sol.y[:, -1]
        if b in doses:
            y = CM._apply_vaccine_dose(y, 1.0, p_U, m * p_U)
    assert np.isfinite(out).all()
    return out


def feasible_points(n, rng):
    pts = []
    while len(pts) < n:
        x = B.LO + rng.random(len(B.LO)) * (B.HI - B.LO)
        ps = x[5:8]
        if np.ptp(ps) < 0.3:                                 # clearly unequal bands
            continue
        if F.composite_logL(x)[0] > -1e5:
            pts.append(x)
    return pts


def check_phase1(x):
    xm = x[:-1]
    p, pso, foi, ir, Y = F.model_predict_fast(xm)
    x1 = xm.copy(); x1[5:8] = 1.0
    _, _, foi1, ir_all, Y1 = F.model_predict_fast(x1)        # all-infection incidence x DET_SYMP (P(symptomatic) = 1)
    # independent all-infection incidence from the equilibrium state
    inc_all = foi * (Y[:, np.arange(22)[F.IDX_S]] * p.sigma[None]).sum(axis=1) / Y.sum(axis=1)
    ir_hand = inc_all * (365.25 / 12) * 100 * B.DET_SYMP * np.array([pso[0], pso[1], pso[2], pso[2], pso[2]])
    err = dict(foi=abs(foi1 / foi - 1), Y=float(np.abs(Y1 - Y).max()),
               ir_hand=float(np.max(np.abs(ir / ir_hand - 1))),
               ir_ratio=float(np.max(np.abs(ir / ir_all - np.array([pso[0], pso[1], pso[2], pso[2], pso[2]])))))
    moved = {}
    for k, bins in zip(range(3), [(0,), (1,), (2, 3, 4)]):
        xk = xm.copy(); xk[5 + k] = 0.5 * xk[5 + k] + 0.25
        irk = F.model_predict_fast(xk)[3]
        changed = tuple(int(a) for a in np.flatnonzero(np.abs(irk - ir) > TOL_PHASE1 * np.abs(ir)))
        moved[B.PARAM_NAMES[5 + k]] = (changed, changed == bins)
    return err, moved


def check_cohort(x):
    xm, T = x[:-1], float(x[-1])
    p, pso, foi, ir, Y = F.model_predict_fast(xm)
    sig, rM = p.sigma, p.rate_M
    prop = F._Prop([F.cohort_generator(foi, sig, rM, pso[0], False), F.cohort_generator(foi, sig, rM, pso[1], False),
                    F.cohort_generator(foi, sig, rM, pso[2], True)], F.T_SWITCHES)
    errs = {}
    t, Yc = F.simulate_cohort_fast(prop, 40, 600)
    errs["40 m unvaccinated"] = float(np.abs(Yc - integrate(t, foi, sig, rM, pso, 40)).max())
    t, Yc = F.simulate_cohort_fast(prop, B.MAX_AGE_MONTHS, 600)
    errs["26 m unvaccinated"] = float(np.abs(Yc - integrate(t, foi, sig, rM, pso, B.MAX_AGE_MONTHS)).max())
    p_U, ok, _ = MC.solve_p_U(T, B.SHIM.m, 6 / rM, B.SHIM.schedule)
    assert ok
    J = F.dose_matrix(p_U, B.SHIM.m * p_U)
    t, Yc = F.simulate_cohort_fast(prop, B.MAX_AGE_MONTHS, 600, J=J, dose_ages_days=B.SHIM.schedule)
    Yr = integrate(t, foi, sig, rM, pso, B.MAX_AGE_MONTHS, doses=tuple(B.SHIM.schedule), p_U=p_U, m=B.SHIM.m)
    errs["26 m vaccinated"] = float(np.abs(Yc - Yr).max())
    return errs


def main():
    rng = np.random.default_rng(7)
    ok = True
    for i, x in enumerate(feasible_points(5, rng)):
        print(f"point {i}: p_symp lt6/6_11/12plus = {x[5]:.3f}/{x[6]:.3f}/{x[7]:.3f}, "
              f"logL {F.composite_logL(x)[0]:.2f}")
        errs = check_cohort(x)
        for k, v in errs.items():
            print(f"  cohort {k:18s} max |fast - solve_ivp| = {v:.2e}")
            ok &= v < TOL_COHORT
        err, moved = check_phase1(x)
        print(f"  phase 1: foi rel change with p_symp {err['foi']:.1e}, state {err['Y']:.1e}; "
              f"ir vs hand rel err {err['ir_hand']:.1e}; ir/ir_all - band p {err['ir_ratio']:.1e}")
        ok &= max(err.values()) < TOL_PHASE1
        for name, (changed, right) in moved.items():
            print(f"  phase 1: changing {name:14s} moves bins {changed} ({'ok' if right else 'WRONG'})")
            ok &= right
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
