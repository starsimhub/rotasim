"""Times the fast likelihood and its parts (one core)."""
import time, cProfile, pstats, io
import numpy as np
import fast as F
from ref import B, fit_points, LO, HI
xs = fit_points(); x = xs[0]
def tm(f, n=200):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1e3
p, pso = B.params_from_vec(x[:-1])
print('params_from_vec (quad)  %.3f ms' % tm(lambda: B.params_from_vec(x[:-1])))
print('phase1 equilibrium      %.3f ms' % tm(lambda: F.solve_equilibrium(p)))
foi, Y = F.solve_equilibrium(p)
mk = lambda: F._Prop(F.cohort_generator(foi, p.sigma, p.rate_M, pso, False), F.cohort_generator(foi, p.sigma, p.rate_M, pso, True))
print('build generators        %.3f ms' % tm(mk))
print('cohort 40m (incl expm)  %.3f ms' % tm(lambda: F.simulate_cohort_fast(mk(), 40, 600)))
print('total composite_logL    %.3f ms' % tm(lambda: F.composite_logL(x)))
rng = np.random.default_rng(0); X = LO + rng.random((300, len(LO))) * (HI - LO)
t = time.perf_counter(); [F.composite_logL(xx) for xx in X]; print('mean over 300 prior draws %.3f ms' % ((time.perf_counter() - t) / 300 * 1e3))
pr = cProfile.Profile(); pr.enable(); [F.composite_logL(x) for _ in range(50)]; pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(15); print(s.getvalue()[:3500])
t = time.perf_counter(); sol = F.integrate_age(p); print('vectorised 60-y integration (diagnostic) %.0f ms, nfev %d' % ((time.perf_counter() - t) * 1e3, sol.nfev))
