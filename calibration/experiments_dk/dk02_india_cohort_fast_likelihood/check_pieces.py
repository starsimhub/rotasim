"""Unit checks: generator and dose matrix against the reference functions; per-output parity at the exp148 fits."""
import time
import numpy as np
import fast as F
from ref import B, fit_points
import cohort_india_infnum_maternal as CM
from ode_model_age import N_AGE_BINS
from ode_model import N_STATE, IDX_S, N_CONTACTS, IDX_IS, IDX_IA

xs = fit_points()
x = xs[0]; p, pso = B.params_from_vec(x[:-1])
cp = CM.CohortParams(0.01234, p.sigma, p.mat_mean_duration, pso)
for old, t in ((False, 100.0), (True, 400.0)):
    Aref = np.column_stack([CM.rhs_cohort(t, e, cp) for e in np.eye(F.NC)])
    A = F.cohort_generator(0.01234, p.sigma, p.rate_M, pso, old)
    print('generator old=%s max|diff| %.2e' % (old, np.abs(A - Aref).max()))
Jref = np.column_stack([CM._apply_vaccine_dose(e, 1.0, 0.37, 0.43 * 0.37) for e in np.eye(F.NC)])
print('dose matrix max|diff| %.2e' % np.abs(F.dose_matrix(0.37, 0.43 * 0.37) - Jref).max())

for x in xs:
    B.SHIM.T = x[-1]
    pred = B.model_predict(x[:-1])
    _, pso_, foi, ir, Y = F.model_predict_fast(x[:-1])
    print('foi ref %.10g fast %.10g rel %.2e' % (pred['foi_eq'], foi, foi / pred['foi_eq'] - 1))
    irr = np.array(list(pred['ir_symp'].values()))
    print('  IR rel diff', np.round(ir[:4] / irr - 1, 9))
    r = B.composite_logL(x); t0 = time.perf_counter(); f = F.composite_logL(x); dt = time.perf_counter() - t0
    print('  logL ref %.8f fast %.8f diff %.2e ; ve ref %.8f fast %.8f ; %.1f ms' % (r[0], f[0], f[0] - r[0], r[2], f[2], dt * 1e3))
    f2 = F.composite_logL(x, phase1='integrate')
    print('  fast phase2 + integrated phase1: diff %.2e' % (f2[0] - r[0]))
