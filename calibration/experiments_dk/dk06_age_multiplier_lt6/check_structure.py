"""dk06 structural check: the closed-form three-regime cohort equals a direct integration of the cohort ODE, and the
multiplier moves phase-1 incidence in the '<6 m' bin only.

    uv run python check_structure.py

1. At 5 feasible random points with symp_mult_lt6 != 1 (0.05, 0.3, 0.6, 1.5, 2.0; the last two hit the cap at 1 for
   large p_symp), integrate the reference cohort right-hand side (cohort_india_infnum_maternal.rhs_cohort, not the
   generator fast.py builds) with solve_ivp, Radau, rtol 1e-12, atol 1e-14. The system is stiff at high force of
   infection, so Radau gets a Jacobian: the RHS is linear in y, and its matrix is probed from rhs_cohort itself with
   unit vectors (checked against a random y); the solution is still that of rhs_cohort. P(symptomatic) is min(1, p x mult) before
   6 months; the integration restarts at 6 and 12 months and at the doses (the reference's own dose map,
   _apply_vaccine_dose). Compare with simulate_cohort_fast on its output grid, for the three cohort runs the
   likelihood makes (unvaccinated 40 months; unvaccinated and vaccinated 26 months).
2. At the same points, phase-1 incidence with the multiplier against the same point with multiplier 1: every bin but
   '<6 m' must be unchanged.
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
import cohort_india_infnum_maternal as CM  # noqa: E402
import maternal_common as MC  # noqa: E402

TOL_COHORT = 1e-7
MULTS = [0.05, 0.3, 0.6, 1.5, 2.0]   # not 0: no '<6 m' cases, so the Poisson term (5 observed) is -inf
K_MULT = B.NAMES.index("symp_mult_lt6")
T6 = B.T_LT6_DAYS
SWITCHES = (T6, 12 * 30.4375)


def rhs_age(t, y, cp_lt6, cp):
    """The reference cohort RHS, with P(symptomatic) by order switched to the under-6-month values before 6 months."""
    return CM.rhs_cohort(t, y, cp_lt6 if t < T6 else cp)


def probe_jacobian(t, cp_lt6, cp):
    """The matrix of the (linear) reference RHS at age t, column by column; checked on a random state."""
    A = np.column_stack([rhs_age(t, e, cp_lt6, cp) for e in np.eye(F.NC)])
    y = np.random.default_rng(0).random(F.NC)
    assert np.allclose(A @ y, rhs_age(t, y, cp_lt6, cp), rtol=1e-13, atol=1e-15)
    return A


def integrate(y0, t_grid, cp_lt6, cp):
    """y on t_grid (t_grid[0] is the time of y0), restarting the integrator at every switch inside the grid."""
    t0, t1 = t_grid[0], t_grid[-1]
    cuts = [t0] + [s for s in SWITCHES if t0 < s < t1] + [t1]
    out = np.full((F.NC, len(t_grid)), np.nan)
    y = np.asarray(y0, float)
    for a, b in zip(cuts[:-1], cuts[1:]):
        jac = probe_jacobian(0.5 * (a + b), cp_lt6, cp)         # constant within a piece
        sol = solve_ivp(rhs_age, (a, b), y, args=(cp_lt6, cp), method="Radau", jac=jac, rtol=1e-12, atol=1e-14,
                        dense_output=True)
        assert sol.success, sol.message
        m = (t_grid >= a) & (t_grid <= b)
        out[:, m] = sol.sol(t_grid[m])
        y = sol.y[:, -1]
    assert not np.isnan(out).any()
    return out


def reference_cohort(max_age_months, n_eval, cp_lt6, cp, dose=None):
    """The fast code's output grid (cohort_grid), filled by direct integration; dose = (take, take_M) or None."""
    y = CM._y0(); ts, ys = [], []
    segs = F.cohort_grid(max_age_months, n_eval, B.SHIM.schedule if dose else None)
    for t_eval, dose_after in segs:
        Y = integrate(y, t_eval, cp_lt6, cp)
        start = 1 if ts else 0
        ts.append(t_eval[start:]); ys.append(Y[:, start:])
        y = Y[:, -1]
        if dose_after:
            y = CM._apply_vaccine_dose(y, 1.0, dose[0], dose[1])
    return np.concatenate(ts), np.concatenate(ys, axis=1)


def feasible_points(rng, n, max_draws=10_000):
    pts = []
    for _ in range(max_draws):
        if len(pts) == n:
            break
        x = B.LO + rng.random(len(B.NAMES)) * (B.HI - B.LO)
        x[K_MULT] = MULTS[len(pts)]
        if np.isfinite(F.loglik_x(x)):
            pts.append(x)
    assert len(pts) == n, "too few feasible points"
    return pts


def main():
    rng = np.random.default_rng(6)
    worst_cohort, worst_other_bins, ok = 0.0, 0.0, True
    print(f"{'mult':>5} {'p_symp (order 1-3+)':>22} {'capped':>6} {'max|d| 40m':>11} {'26m unvax':>10} {'26m vax':>10} "
          f"{'ir <6m ratio':>12} {'max rel d ir other bins':>23}")
    for x in feasible_points(rng, len(MULTS)):
        xm, T = x[:-1], float(x[-1])
        p, (pso, pso_lt6), foi, ir, _ = F.model_predict_fast(xm)
        cp = CM.CohortParams(foi, p.sigma, p.mat_mean_duration, pso)
        cp_lt6 = CM.CohortParams(foi, p.sigma, p.mat_mean_duration, pso_lt6)
        prop = F.make_prop(foi, p.sigma, p.rate_M, pso, pso_lt6)
        p_U, feas, _ = MC.solve_p_U(T, B.SHIM.m, 6 / p.rate_M, B.SHIM.schedule)
        assert feas
        J = F.dose_matrix(p_U, B.SHIM.m * p_U)
        runs = [((40, 600), {}, None), ((B.MAX_AGE_MONTHS, 600), {}, None),
                ((B.MAX_AGE_MONTHS, 600), dict(J=J, dose_ages_days=B.SHIM.schedule), (p_U, B.SHIM.m * p_U))]
        diffs = []
        for (ma, ne), kw, dose in runs:
            t_f, Y_f = F.simulate_cohort_fast(prop, ma, ne, **kw)
            t_r, Y_r = reference_cohort(ma, ne, cp_lt6, cp, dose)
            assert np.array_equal(t_f, t_r)
            diffs.append(float(np.abs(Y_f - Y_r).max()))
        # phase 1: the same point with multiplier 1
        x1 = xm.copy(); x1[K_MULT] = 1.0
        _, _, foi1, ir1, _ = F.model_predict_fast(x1)
        assert foi1 == foi
        rel_other = float(np.max(np.abs(ir[1:] - ir1[1:]) / np.abs(ir1[1:])))
        ratio = ir[0] / ir1[0]
        capped = any(a * xm[K_MULT] > 1 for a in pso)
        print(f"{xm[K_MULT]:5.2f} {' '.join(f'{a:.3f}' for a in pso):>22} {str(capped):>6} {diffs[0]:11.2e} "
              f"{diffs[1]:10.2e} {diffs[2]:10.2e} {ratio:12.4f} {rel_other:23.2e}")
        worst_cohort = max(worst_cohort, *diffs); worst_other_bins = max(worst_other_bins, rel_other)
        ok &= max(diffs) < TOL_COHORT and rel_other == 0.0 and (capped or abs(ratio - xm[K_MULT]) < 1e-12)
    print(f"\ncohort: max |closed form - solve_ivp| over states, grid and runs = {worst_cohort:.2e} (tol {TOL_COHORT:g})")
    print(f"phase 1: max relative change in the 6-11 m, 12-23 m, 24-35 m and 36 m+ bins = {worst_other_bins:.2e}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
