"""Times one reference evaluation, split by phase."""
import time, cProfile, pstats, io
import numpy as np
from ref import B, fit_points, ref_loglik
from ode_model_age import simulate_age
xs = fit_points()
for x in xs:
    t = time.perf_counter(); v = B.composite_logL(x); print('logL', v, f'{time.perf_counter()-t:.3f}s')
x = xs[0]
p, pso = B.params_from_vec(x[:-1]); B.SHIM.T = x[-1]
T = {}
t = time.perf_counter(); p, pso = B.params_from_vec(x[:-1]); T['params (quad)'] = time.perf_counter() - t
t = time.perf_counter(); sol = simulate_age(p, n_agents=40_000, years=60, n_eval=400); T['phase1 simulate_age'] = time.perf_counter() - t
print('phase1 nfev', sol.nfev, 'njev', sol.njev, 'nlu', sol.nlu)
pred = B.model_predict(x[:-1])
cp = B.CohortParams(foi_eq=pred['foi_eq'], sigma=pred['sigma'], mat_mean_duration_days=pred['mat_mean_duration'], p_symp_order=pred['p_symp_order'])
t = time.perf_counter(); sc = B.simulate_cohort(cp, max_age_months=40, n_eval=600); T['phase2 cohort 40m'] = time.perf_counter() - t
print('phase2 nfev', sc.nfev)
t = time.perf_counter(); B.rate_window(cp, False, 6, 24); T['VE window no dose'] = time.perf_counter() - t
t = time.perf_counter(); B.rate_window(cp, True, 6, 24); T['VE window dose'] = time.perf_counter() - t
t = time.perf_counter(); B._composite_logL_raw(x); T['total'] = time.perf_counter() - t
for k, v in T.items(): print(f'{k:24s} {v*1000:8.1f} ms')
pr = cProfile.Profile(); pr.enable(); B.composite_logL(x); pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(25); print(s.getvalue()[:5000])
