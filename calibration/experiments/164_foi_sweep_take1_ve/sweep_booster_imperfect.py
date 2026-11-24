"""Exp 164 addendum 2: booster on top of an IMPERFECT primary series. Primary series at each site's own take (India cohort fit T 0.70, exp102 3-dose conversion; Bangladesh and Malawi pinned 0.6), booster per-dose take 1. (Addendum 1, sweep_booster.py, had every dose at take 1.) Original docstring: booster ceiling by transmission intensity. Same framework as sweep.py (immunity parameters fixed at each fit, base_beta swept, equal FOI in both arms, per-dose take 1), with one extra dose (booster) at BOOST_DAY after the primary schedule, also take 1. Compares primary-only vs primary + booster VE per birth, cumulative VE and the increment. A taking dose advances the infection-order counter (leaky), so with take 1 the booster moves a child who took two primary doses from order 2 to order 3 (sus_r3). Usage: MTAKE=<0.43|1> TAG=<m043|m1> BOOST_DAY=<274|183> python sweep_booster.py"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'   # before numpy: otherwise BLAS threads oversubscribe the pool
import json, numpy as np, time
import multiprocessing as mp
import sweep as S
F = S.F
TPRIM = dict(india=0.70, bangladesh=0.6, malawi=0.6)
BOOST_DAY = float(os.environ.get('BOOST_DAY', 274.0)); BTAG = os.environ.get('BTAG', 'b9')


def work(task):
    (site, g, sd, bp, spec), mult = task
    b = dict(bp); b['log_base_beta'] = bp['log_base_beta'] + np.log(mult); rec = dict(site=site, group=g, mult=float(mult))
    out = {}
    T = TPRIM[site]; pfn = F.MC.solve_p_U if site == 'india' else None
    for name, ex in (('prim', None), ('boost', [(BOOST_DAY, 1.0)])):
        res = F.solve_arms(b, spec, site, T, S.DOSES[site], p_u_fn=pfn, extra_doses=ex)
        if not res['feasible'] or res['foi'] < 1e-5: return dict(rec, ok=False)
        m = F.measures(res, windows=S.FINEW)
        out[name] = dict(pU=res['pU'], win=[m['windows'][f'{a}-{c}']['ve_det'] for a, c in S.FINEW], cum=[m['cum'][t]['det'] for t in range(1, 121)],
                         net120=m['avert']['det']['final_per100'], foi=res['foi'])
    p_ = F.make_params(b, *F.RATES[site])
    return dict(rec, ok=True, foi=out['prim']['foi'], R0=float(S.r0_ngm(p_)), prim=out['prim'], boost=out['boost'])


if __name__ == '__main__':
    t0 = time.time(); fits = S.pick(); tasks = [(f, m) for f in fits for m in S.MULT]
    with mp.get_context('fork').Pool(int(os.environ.get('WORKERS', 4))) as pool: recs = pool.map(work, tasks, chunksize=1)
    with (S.OUT / f'boosterP_{BTAG}_{S.TAG}.jsonl').open('w') as f:
        for r in recs: f.write(json.dumps(r) + '\n')
    print(sum(r['ok'] for r in recs), 'ok of', len(recs), f'[{time.time() - t0:.0f}s]')
