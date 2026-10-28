"""Exp 106: history-dependent booster at MCV1 coverage. Booster prob by doses received d (d = n: completed primary series):
  blind   : MCV1 for every child (exp105)
  series  : MCV1 for children with the full primary series (d = n), 0 otherwise  [AK's example: 80% primary, 90% MCV -> 72% boosted]
  anydose : MCV1 for children with >= 1 primary dose, 0 for d = 0
Same ridges/primary coverage/take as exp105; booster take 0.85. Serial; one process per site group (arg: malawi | india). Resumable."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, time, importlib.util
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; E103 = EXPS / '103_population_impact_booster_maternal_ridges'
sys.path.insert(0, str(HERE))
import pop_model_hist as PM
sys.path.insert(0, str(E103))
_s = importlib.util.spec_from_file_location('exp103_run', E103 / 'run.py'); R0 = importlib.util.module_from_spec(_s); _s.loader.exec_module(R0)
MCV = json.load(open(EXPS / '105_booster_at_mcv_coverage/outputs/mcv1_used.json'))['mcv1']
PRIMARY = {'malawi': [0.664, 0.89], 'india_tn': [0.664, 0.85], 'india_nair': [0.664, 0.85], 'india_chaud': [0.664, 0.85]}
BT = 0.85; TIMINGS = ['6mo', '9mo']; SCEN = ['blind', 'series', 'anydose']


def bcov_vec(scen, n, mcv):
    v = np.zeros(n + 1)
    if scen == 'blind': v[:] = mcv
    elif scen == 'series': v[n] = mcv
    elif scen == 'anydose': v[1:] = mcv
    return v


def run_one(ridge, timing, cov, T, scen):
    p = R0.make_params(ridge['bp'], ridge['birth'], ridge['death'], 1.0)
    lay = PM.Layout(ridge['doses'], timing); n = lay.n_doses
    pU = 0.0 if cov == 0.0 else PM.course_to_per_dose(T, R0.M_FIX, p.mat_mean_duration, ridge['doses'])
    if pU is None: return dict(infeasible=True)
    bc = 0.0 if scen is None else bcov_vec(scen, n, ridge['mcv'])
    sol, vp = PM.simulate(lay, p, pU, R0.M_FIX * pU, cov, pb=0.0 if scen is None else BT, pMb=0.0 if scen is None else R0.M_FIX * BT, booster_coverage=bc)
    s = PM.summarize(sol, vp, ridge['spec'])
    return dict(n=s['n'], pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp'], cond=[float(c) for c in vp.cond])


if __name__ == '__main__':
    group = sys.argv[1]; sites = ['malawi'] if group == 'malawi' else [s for s in PRIMARY if s != 'malawi']
    Rg = {k: v for k, v in R0.load_ridges().items() if k[0] in sites}
    raw = HERE / f'outputs/raw_{group}.jsonl'
    done = {(r['kind'], r['site'], r['seed'], r['timing'], r['cov'], r['scen']) for r in map(json.loads, raw.open())} if raw.exists() else set()
    tasks = []
    for (site, seed), r in Rg.items():
        r = dict(r, mcv=MCV[site]); T = round(r['T_fit'], 6)
        for t in TIMINGS:
            tasks.append(('ref', site, seed, t, 0.0, 0.0, 'none', r))
            for cov in PRIMARY[site]:
                tasks.append(('boost', site, seed, t, cov, T, 'none', r))
                for sc in SCEN: tasks.append(('boost', site, seed, t, cov, T, sc, r))
    todo = [t for t in tasks if (t[0], t[1], t[2], t[3], t[4], t[6]) not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done', flush=True); t0 = time.time()
    with raw.open('a') as f:
        for i, (kind, site, seed, timing, cov, T, sc, r) in enumerate(todo):
            rec = dict(kind=kind, site=site, seed=seed, timing=timing, cov=cov, T=T, scen=sc, mcv=r['mcv'])
            rec.update(run_one(r, timing, cov, T, None if sc == 'none' else sc))
            f.write(json.dumps(rec) + '\n'); f.flush()
            if i % 20 == 0: print(f'  {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
