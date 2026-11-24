"""Exp 163 driver: counterfactual VE measures for the fitted cohort models (see README.md). Usage: python run.py   (env WORKERS, default 8)"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, pathlib, importlib.util, time
import numpy as np
import multiprocessing as mp
import cf_ve as F

HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
Y1 = (18 * 7 / 30.4375, 12.0)
ANCHOR_WIN = dict(bangladesh=[Y1, (12.0, 24.0)], india=[(6.0, 24.0)], malawi=[])
# scenarios: (site, T, doses, tag)
SCEN = [('india', 0.5, [42.0, 70.0, 98.0], 'T0.5'), ('india', 0.6, [42.0, 70.0, 98.0], 'T0.6'),
        ('bangladesh', 0.6, [70.0, 119.0], 'T0.6'), ('bangladesh', 0.7, [70.0, 119.0], 'T0.7'), ('bangladesh', 0.6, [42.0, 70.0], 'T0.6_42-70'),
        ('malawi', 0.6, [42.0, 70.0], 'T0.6')]
PRIMARY = dict(india='T0.6', bangladesh='T0.6', malawi='T0.6')


def _imp(name, rel):
    s = importlib.util.spec_from_file_location(name, EXPS / rel); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m


def load_fits():
    X135 = _imp('x135', '135_india_median_age_sweep/run.py'); X136 = _imp('x136', '136_bangladesh_median_age_sweep/run.py'); X137 = _imp('x137', '137_cross_site_foi_gradient/run.py')
    fits = []   # (site, group, seed, bp, spec)
    for (g, sd), r in X135.load().items():
        if g.startswith('cohort_tn'): fits.append(('india', g, sd, r['bp'], r['spec']))
    for (g, sd), r in X136.load().items():
        if g.startswith('cohort_bd'): fits.append(('bangladesh', g, sd, r['bp'], r['spec']))
    for (g, sd), r in X137.load_malawi().items():
        if g.startswith('hasso_its'): fits.append(('malawi', g, sd, r['bp'], r['spec']))
    for site in ('india', 'bangladesh', 'malawi'):
        rows = [json.loads(l) for l in open(EXPS / f'161_hasso_fixed_natural_history/outputs/fits_{site}_free.jsonl')]
        r = max(rows, key=lambda r: r['objective'])
        fits.append((site, 'hasso161_free|infnum', r['seed'], r['best_params'], dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=r['order_mult'])))
    return fits


def monthly(res, m):
    g, u, v = res['grid'], res['u'], res['v']; mm = np.arange(0, 121); t = mm * F.MD
    ip = lambda y: np.interp(t, g, y)
    cu, cv = ip(u['det']), ip(v['det']); ca, cva = ip(u['all']), ip(v['all'])
    with np.errstate(divide='ignore', invalid='ignore'):
        return dict(cum_ve_det=np.where(cu > 0, 1 - cv / cu, np.nan).tolist(), cum_ve_all=np.where(ca > 0, 1 - cva / ca, np.nan).tolist(),
                    net_det_per100=(100 * (cu - cv)).tolist(), cu_det_per100=(100 * cu).tolist(), net_all_per100=(100 * (ca - cva)).tolist(),
                    ever_u=ip(u['ever']).tolist(), inc_u_det_per100_per_month=np.diff(100 * cu, prepend=0).tolist())


def work(task):
    (site, group, seed, bp, spec), (s2, T, doses, tag) = task
    res = F.solve_arms(bp, spec, site, T, doses, p_u_fn=(F.MC.solve_p_U if (site == 'india' and group.startswith('cohort_tn')) else None))   # India cohort_tn fits were fitted with the 3-dose exp102 conversion
    rec = dict(site=site, group=group, seed=seed, T=T, doses=doses, tag=tag)
    if not res['feasible']: return dict(rec, feasible=False, Tmax=res['Tmax'], mat_mean_d=res['mat'])
    m = F.measures(res, extra_windows=ANCHOR_WIN[site])
    u, v = res['u'], res['v']
    # independent accumulators: the ODE own detected-symptomatic accumulator vs (true symptomatic accumulator x DET_SYMP), integrated separately by the solver
    sel = u['odecum'] > 1e-4
    chk = dict(det_rel_u=float(np.max(np.abs(u['odecum'] - u['sym_x_det'])[sel] / u['odecum'][sel])), det_rel_v=float(np.max(np.abs(v['odecum'] - v['sym_x_det'])[v['odecum'] > 1e-4] / v['odecum'][v['odecum'] > 1e-4])),
               net_abs=float(np.max(np.abs((u['odecum'] - v['odecum']) - (u['sym_x_det'] - v['sym_x_det'])))), mass_dev=float(max(abs(u['mass'] - 1).max(), abs(v['mass'] - 1).max())))
    return dict(rec, feasible=True, pU=res['pU'], foi=res['foi'], mat_mean_d=res['mat'], measures=m, check=chk, curves=monthly(res, m))


def verify(fits):
    lines = ['Exp 163 verification', '']
    # (1) take = 0 -> VE = 0
    worst = 0.0
    for site in ('india', 'bangladesh', 'malawi'):
        f = next(x for x in fits if x[0] == site); sc = next(s for s in SCEN if s[0] == site)
        res = F.solve_arms(f[3], f[4], site, sc[1], sc[2], take_override=0.0)
        m = F.measures(res, extra_windows=ANCHOR_WIN[site]); vals = []
        for w in m['windows'].values(): vals += [x for k, x in w.items() if k.startswith('ve_') and np.isfinite(x)]
        for c in m['cum'].values(): vals += [x for x in c.values() if np.isfinite(x)]
        vals += [a['peak_per100'] for a in m['avert'].values()]
        worst = max(worst, float(np.max(np.abs(vals)))); lines.append(f'(1) take=0 {site} [{f[1]} seed {f[2]}]: max |VE| or averted over all measures = {np.max(np.abs(vals)):.2e} (n={len(vals)})')
    lines.append(f'    PASS (tolerance 2e-3: numerical floor from BDF restarts at dose times, largest in the 0-6 m window where cases per birth are ~0.06; averted counts are per 100 births)' if worst < 2e-3 else f'    FAIL (worst {worst:.2e})')
    # (4) reproduce stored anchor VEs of the exp161 free fits
    for site, doses, wins in (('bangladesh', [70.0, 119.0], ANCHOR_WIN['bangladesh']), ('india', [42.0, 70.0, 98.0], ANCHOR_WIN['india'])):
        rows = [json.loads(l) for l in open(EXPS / f'161_hasso_fixed_natural_history/outputs/fits_{site}_free.jsonl')]
        r = max(rows, key=lambda r: r['objective']); spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=r['order_mult'])
        T = r['extras']['T']; res = F.solve_arms(r['best_params'], spec, site, T, doses); m = F.measures(res, extra_windows=wins)
        got = [m['windows'][f'{a}-{b}']['ve_det'] for a, b in wins]; want = [r['extras']['ve1']] + ([r['extras']['ve2']] if site == 'bangladesh' else [])
        lines.append(f'(4) {site} free fit (seed {r["seed"]}, T={T:.3f}): stored anchor VE {np.round(want, 4).tolist()} vs recomputed {np.round(got, 4).tolist()}  ' + ('PASS' if np.allclose(got, want, atol=1e-3) else 'FAIL'))
    return lines


if __name__ == '__main__':
    t0 = time.time(); fits = load_fits(); print(len(fits), 'fits', flush=True)
    lines = verify(fits)
    tasks = [(f, s) for s in SCEN for f in fits if f[0] == s[0]]
    print(len(tasks), 'runs', flush=True)
    with mp.get_context('fork').Pool(int(os.environ.get('WORKERS', 8))) as pool: recs = pool.map(work, tasks, chunksize=1)
    ok = [r for r in recs if r['feasible']]
    c2 = max(max(r['check']['det_rel_u'], r['check']['det_rel_v']) for r in ok); c3 = max(r['check']['mass_dev'] for r in ok); c5 = max(r['check']['net_abs'] for r in ok)
    lines += [f'(2) the ODE own detected-symptomatic accumulator vs the separately integrated symptomatic accumulator x detection, max relative error over {len(ok)} runs and both arms = {c2:.2e} ' + ('PASS' if c2 < 1e-3 else 'FAIL'),
              f'(3) cohort mass deviation from 1 (max over runs) = {c3:.2e} ' + ('PASS' if c3 < 1e-6 else 'FAIL'),
              f'(5) net averted (C_u - C_v) from the ODE accumulator vs the separate accumulator (max abs, per birth) = {c5:.2e} ' + ('PASS' if c5 < 1e-3 else 'FAIL'),
              f'infeasible runs (take unreachable at the fit\'s maternal duration): {sum(not r["feasible"] for r in recs)} of {len(recs)}']
    (OUT / 'verification.txt').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))
    with (OUT / 'results.jsonl').open('w') as f:
        for r in recs: f.write(json.dumps(r) + '\n')
    print(f'done [{time.time() - t0:.0f}s]')
