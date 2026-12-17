"""dk05 structural checks of the new maternal-stage infection flows (the neutral check, mat_inf_protect = 1, cannot see
them). At 5 feasible points with mat_inf_protect < 1:

  (a) Phase 1. A loop-written population RHS (exp55's rhs_age plus the dk05 flows, written here independently of
      fast._K_parts) is integrated for 300 years from exp55's seeded state (Radau, rtol 1e-10), longer (to 3,000) where the
      damped oscillation has not settled by then. Its force of infection
      must match fast.solve_equilibrium within 1e-6 relative; the age-bin proportions and the symptomatic incidence by
      age (computed here from the integrated state's flows) are reported against model_predict_fast as well.
  (b) Phase 2. The reference cohort RHS (cohort_india_infnum_maternal.rhs_cohort) plus the dk05 flows, written here
      independently of fast.cohort_generator, is integrated with solve_ivp (DOP853, rtol 1e-12) on the same segments,
      split at age 12 months, with the reference's own dose function (_apply_vaccine_dose) between segments. It must
      match simulate_cohort_fast on the output grid within 1e-7 (max abs over all 73 states), both unvaccinated
      (40 months) and vaccinated (26 months, the VE run, which fills the vaccinated-while-maternal tracks).

    uv run python check_structure.py
"""
from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "model"))
import target as T  # noqa: E402
import fast as F  # noqa: E402
import constants as B  # noqa: E402
import maternal_common as MC  # noqa: E402
import cohort_india_infnum_maternal as CM  # noqa: E402
from ode_model import N_CONTACTS, N_MAT_STAGES, IDX_M, IDX_S, IDX_IS, IDX_IA, IDX_R  # noqa: E402
from ode_model_age import N_AGE_BINS, AGE_EXIT_RATE, initial_state_age  # noqa: E402

TOL_FOI, TOL_COHORT = 1e-6, 1e-7


# ---- (a) phase 1 -------------------------------------------------------------------------------------------------
def rhs_age_dk05(t, y_flat, p):
    """exp55 rhs_age with infection during the maternal stages: M_i -> IS_0 at foi (1 - mat_inf_protect) sigma_0."""
    Y = y_flat.reshape(N_AGE_BINS, 22)
    N = Y.sum()
    foi = N_CONTACTS * p.base_beta * (Y[:, IDX_IS].sum() + 0.1 * Y[:, IDX_IA].sum()) / max(N, 1e-9)
    qm = foi * (1.0 - p.mat_inf_protect) * p.sigma[0]
    dY = np.zeros_like(Y)
    births = p.birth_rate * N
    for a in range(N_AGE_BINS):
        M = Y[a, IDX_M]; S = Y[a, IDX_S]; IS = Y[a, IDX_IS]; IA = Y[a, IDX_IA]; R = Y[a, IDX_R]
        dM = np.zeros(N_MAT_STAGES)
        dM[0] = (births if a == 0 else 0.0) - p.rate_M * M[0]
        for i in range(1, N_MAT_STAGES):
            dM[i] = p.rate_M * M[i - 1] - p.rate_M * M[i]
        dM -= qm * M                                                   # maternal-stage infection out ...
        dS = np.zeros(4)
        dS[0] = p.rate_M * M[-1] - foi * p.sigma[0] * S[0]
        dS[1] = p.omega_R * R[0] - foi * p.sigma[1] * S[1]
        dS[2] = p.omega_R * R[1] - foi * p.sigma[2] * S[2]
        dS[3] = p.omega_R * (R[2] + R[3]) - foi * p.sigma[3] * S[3]
        dIS = foi * p.sigma * S - p.gamma_s * IS
        dIS[0] += qm * M.sum()                                         # ... into the first infection course
        dIA = p.gamma_s * IS - p.gamma_a * IA
        dR = p.gamma_a * IA - p.omega_R * R
        dY[a, IDX_M] = dM; dY[a, IDX_S] = dS; dY[a, IDX_IS] = dIS; dY[a, IDX_IA] = dIA; dY[a, IDX_R] = dR
    for a in range(N_AGE_BINS - 1):
        flow = AGE_EXIT_RATE[a] * Y[a]
        dY[a] -= flow; dY[a + 1] += flow
    dY -= p.death_rate * Y
    return dY.ravel()


def symp_ir_from_state(Y, p, pso):
    """Symptomatic incidence per 100 person-months by age bin, from the flows of rhs_age_dk05 at state Y."""
    N = Y.sum()
    foi = N_CONTACTS * p.base_beta * (Y[:, IDX_IS].sum() + 0.1 * Y[:, IDX_IA].sum()) / N
    out = []
    for a in range(N_AGE_BINS):
        rate = sum(foi * p.sigma[j] * Y[a, IDX_S][j] * pso[min(j, 2)] for j in range(4))
        rate += foi * (1.0 - p.mat_inf_protect) * p.sigma[0] * Y[a, IDX_M].sum() * pso[0] * (1.0 - p.mat_symp_reduce)
        out.append(rate / Y[a].sum() * (365.25 / 12.0) * 100 * B.DET_SYMP)
    return np.array(out)


def check_phase1(xm):
    p, pso = B.params_from_vec(xm)
    lam_eq, Yeq = F.solve_equilibrium(p)
    _, _, _, ir_fast, _ = F.model_predict_fast(xm)
    foi_of = lambda y: N_CONTACTS * p.base_beta * (y.reshape(N_AGE_BINS, 22)[:, IDX_IS].sum()
                                                   + 0.1 * y.reshape(N_AGE_BINS, 22)[:, IDX_IA].sum()) / y.sum()
    # 300 years from the seeded state; where the damped oscillation has not settled (low-FOI points: 10-year drift
    # > 1e-8), continue in 300-year chunks (state renormalised to sum 1 each chunk) up to 3,000 years.
    y, years, chunk = initial_state_age(40_000), 0, 300 * 365.25
    while True:
        sol = solve_ivp(rhs_age_dk05, (0, chunk), y, args=(p,), method="Radau", rtol=1e-10,
                        atol=1e-8 * y.sum() / 40_000, t_eval=[chunk - 10 * 365.25, chunk])
        years += 300
        lam_a, lam_b = foi_of(sol.y[:, 0]), foi_of(sol.y[:, 1])
        y = sol.y[:, 1] / sol.y[:, 1].sum()
        if abs(lam_b / lam_a - 1) < 1e-8 or years >= 3000:
            break
    Y300 = y.reshape(N_AGE_BINS, 22)
    return dict(lam_eq=lam_eq, rel_foi=abs(lam_b / lam_eq - 1), drift_10y=abs(lam_b / lam_a - 1), years=years,
                max_dprop=float(np.abs(Y300 / Y300.sum() - Yeq).max()),
                rel_ir=float(np.abs(symp_ir_from_state(Y300, p, pso) / ir_fast[:N_AGE_BINS] - 1).max()),
                mat_share=float((1 - p.mat_inf_protect) * Yeq[:, IDX_M].sum()
                                / ((1 - p.mat_inf_protect) * Yeq[:, IDX_M].sum() + (p.sigma * Yeq[:, IDX_S]).sum())))


# ---- (b) phase 2 -------------------------------------------------------------------------------------------------
def rhs_cohort_dk05(t, y, cp, mip, msr):
    """Reference rhs_cohort plus maternal-stage infection (unvaccinated stages -> order 0; vaccinated-while-maternal
    track k -> order k+1), detection and cum_symp as for an ordinary infection from a det-0 susceptible."""
    dy = CM.rhs_cohort(t, y, cp)
    da = CM.det_asymp_of_age_months(t / 30.4375)
    tracks = [(0, 0)] + [(CM.N_COHORT_STATE_NOMV + k * N_MAT_STAGES, min(k + 1, 3)) for k in range(CM.N_MV_TRACKS)]
    for lo, jo in tracks:
        ps = cp.p_symp_order[min(jo, 2)] * (1.0 - msr)
        pdet = ps * CM.DET_SYMP + (1 - ps) * da
        new = cp.foi * (1.0 - mip) * cp.sigma[jo] * y[lo:lo + N_MAT_STAGES]
        tot = new.sum()
        dy[lo:lo + N_MAT_STAGES] -= new
        dy[CM._block(jo, 1, 0)] += tot * (1 - pdet)
        dy[CM._block(jo, 1, 1)] += tot * pdet
        dy[CM.IDX_CUM_SYMP] += tot * ps * CM.DET_SYMP
    return dy


def integrate_cohort(cp, mip, msr, max_age, n_eval, dose=None):
    """solve_ivp on the reference's segments; each segment split at age 12 months; reference dose jumps between."""
    segs = F.cohort_grid(max_age, n_eval, B.SHIM.schedule if dose else None)
    y = np.zeros(CM.N_COHORT_STATE); y[0] = 1.0
    ts, ys = [], []
    for t_eval, dose_after in segs:
        t0, t1 = t_eval[0], t_eval[-1]
        pieces = [(t0, F.T_SWITCH), (F.T_SWITCH, t1)] if t0 < F.T_SWITCH < t1 else [(t0, t1)]
        Yseg = np.empty((CM.N_COHORT_STATE, len(t_eval))); yy = y
        for a, b in pieces:
            m = (t_eval >= a) & (t_eval <= b)
            sol = solve_ivp(rhs_cohort_dk05, (a, b), yy, args=(cp, mip, msr), method="DOP853",
                            rtol=1e-12, atol=1e-14, t_eval=t_eval[m], dense_output=True)
            Yseg[:, m] = sol.y; yy = sol.sol(b)
        start = 1 if ts else 0
        ts.append(t_eval[start:]); ys.append(Yseg[:, start:])
        y = Yseg[:, -1]
        if dose_after:
            y = CM._apply_vaccine_dose(y, 1.0, dose[0], dose[1])
    return np.concatenate(ts), np.concatenate(ys, axis=1)


def check_phase2(x):
    xm, take = x[:-1], float(x[-1])
    p, pso = B.params_from_vec(xm)
    lam, _ = F.solve_equilibrium(p)
    cp = CM.CohortParams(lam, p.sigma, p.mat_mean_duration, pso)
    mk = dict(mat_inf_protect=p.mat_inf_protect, mat_symp_reduce=p.mat_symp_reduce)
    prop = F._Prop(F.cohort_generator(lam, p.sigma, p.rate_M, pso, False, **mk),
                   F.cohort_generator(lam, p.sigma, p.rate_M, pso, True, **mk))
    t_f, Y_f = F.simulate_cohort_fast(prop, 40, 600)
    t_i, Y_i = integrate_cohort(cp, p.mat_inf_protect, p.mat_symp_reduce, 40, 600)
    assert np.array_equal(t_f, t_i)
    d_unvax = float(np.abs(Y_f - Y_i).max())
    p_U, feasible, _ = MC.solve_p_U(take, B.SHIM.m, 6 / p.rate_M, B.SHIM.schedule)
    assert feasible
    J = F.dose_matrix(p_U, B.SHIM.m * p_U)
    t_f, Y_f = F.simulate_cohort_fast(prop, B.MAX_AGE_MONTHS, 600, J=J, dose_ages_days=B.SHIM.schedule)
    t_i, Y_i = integrate_cohort(cp, p.mat_inf_protect, p.mat_symp_reduce, B.MAX_AGE_MONTHS, 600,
                                dose=(p_U, B.SHIM.m * p_U))
    assert np.array_equal(t_f, t_i)
    d_vax = float(np.abs(Y_f - Y_i).max())
    mv_peak = float(Y_f[F._MV0:F._MV0 + 18].sum(axis=0).max())
    return dict(d_unvax=d_unvax, d_vax=d_vax, mv_peak=mv_peak)


def pick_points(n=5, seed=505):
    """Feasible points with mat_inf_protect in [0, 0.6] and maternal mean 30-300 days, so the new flows matter."""
    rng = np.random.default_rng(seed)
    i_md, i_mip = T.NAMES.index("log_maternal_mean_days"), T.NAMES.index("mat_inf_protect")
    pts = []
    while len(pts) < n:
        x = T.to_x(rng.random(T.D))
        x[i_md] = rng.uniform(np.log(30.0), np.log(300.0))
        x[i_mip] = rng.uniform(0.0, 0.6)
        if np.isfinite(T.loglik_x(x)):
            pts.append(x)
    return pts


def main():
    ok = True
    hdr = (f"{'pt':>2} {'mat_d':>6} {'mip':>5} {'msr':>5} {'lam_eq':>9} {'mat_share':>9} | {'relFOI':>8} {'drift10y':>8} "
           f"{'max_dprop':>9} {'relIR':>8} {'yrs':>5} | {'d_unvax':>8} {'d_vax':>8} {'MVpeak':>7}")
    print(hdr); print("-" * len(hdr))
    for k, x in enumerate(pick_points()):
        t0 = time.time()
        a = check_phase1(x[:-1]); b = check_phase2(x)
        d = dict(zip(T.NAMES, x))
        print(f"{k:>2} {np.exp(d['log_maternal_mean_days']):6.0f} {d['mat_inf_protect']:5.2f} {d['mat_symp_reduce']:5.2f} "
              f"{a['lam_eq']:9.2e} {a['mat_share']:9.3f} | {a['rel_foi']:8.1e} {a['drift_10y']:8.1e} "
              f"{a['max_dprop']:9.1e} {a['rel_ir']:8.1e} {a['years']:5d} | {b['d_unvax']:8.1e} {b['d_vax']:8.1e} {b['mv_peak']:7.3f}"
              f"   ({time.time() - t0:.0f} s)", flush=True)
        ok &= a["rel_foi"] < TOL_FOI and b["d_unvax"] < TOL_COHORT and b["d_vax"] < TOL_COHORT
    print("mat_share: share of all infections (population, equilibrium) that occur in the maternal stages; "
          "MVpeak: peak mass on the vaccinated-while-maternal tracks in the VE run.")
    print("PASS" if ok else "FAIL", f"(phase 1: relFOI < {TOL_FOI}; phase 2: d_unvax, d_vax < {TOL_COHORT})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
