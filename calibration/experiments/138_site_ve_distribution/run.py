"""Exp 138: <2 y symptomatic VE, no booster and blind 9-month booster (booster take 0.85), at each fit's own fitted FOI (x1), by site. Primary coverage 0.85.
(a) 'common': course take 0.7 for every fit (read from exp137 and exp135 outputs by analyze.py; nothing new run). (b) 'fitted': each fit at its own fitted course take (this script):
India cohort TN age_binned (exp102, fitted take); India Hasso + TN anchor, four structures (exp132, fitted take); Bangladesh cohort free-take fits (exp102 bd_*_freetake, fitted take; age_binned and infnum);
Malawi: exp116 infnum+age (order-2 multiplier 0.75, 1.0) and exp127 ITS-anchored Hasso agebinned/infnum, whose course take is pinned at 0.6, not fitted.
Site settings: India 3-dose 6/10/14 wk, births 16 / deaths 7, MCV1 0.97; Bangladesh 2-dose 6/10 wk, 19/6, MCV1 0.96; Malawi 2-dose 6/10 wk, 35/8, MCV1 0.89. Resumable; spawn pool (WORKERS env); BLAS pinned to 1."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, time, importlib.util
import numpy as np
import multiprocessing as mp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)


def _imp(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


X137 = _imp('exp137_run', EXPS / '137_cross_site_foi_gradient/run.py'); PM = X137.PM; R0 = X137.R0
BT = 0.85; COV = 0.85
SITES = dict(india=dict(doses=[42.0, 70.0, 98.0], birth=16, death=7, mcv1=0.97), bangladesh=dict(doses=[42.0, 70.0], birth=19, death=6, mcv1=0.96), malawi=dict(doses=[42.0, 70.0], birth=35, death=8, mcv1=0.89))


def load():
    out = {}
    for (site, grp, sd), r in X137.load_malawi().items() if False else []: pass
    for (g, sd), r in X137.load_malawi().items(): out[('malawi', g, sd)] = dict(bp=r['bp'], spec=r['spec'], T=0.6, T_src='pinned')
    E102 = EXPS / '102_india_bangladesh_maternal_vaccine_interaction/outputs'
    for m, f in (('age_binned', 'bd_age_binned_freetake'), ('infnum', 'bd_infnum_freetake')):
        for l in open(E102 / f'seed_runs_{f}.jsonl'):
            r = json.loads(l); bp = r['best_params']
            if m == 'age_binned': spec = dict(p_age={'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'], '12plus': bp['p_symp_age_12plus']}, order_mult=[1.0, 1.0, 1.0])
            else: spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
            out[('bangladesh', f'cohort_bd_free|{m}', r['seed'])] = dict(bp=bp, spec=spec, T=r['course_take'], T_src='fitted')
    for (site, seed), r in R0.load_ridges().items():
        if site == 'india_tn': out[('india', 'cohort_tn|age_binned', seed)] = dict(bp=r['bp'], spec=r['spec'], T=float(r['T_fit']), T_src='fitted')
    for m in ('infage', 'agebinned', 'infnum', 'mono'):
        for l in open(EXPS / f'132_india_hasso_tn_anchor/outputs/fits_india_{m}_tn.jsonl'):
            r = json.loads(l); out[('india', f'hasso_tn|{m}', r['seed'])] = dict(bp=r['best_params'], spec=dict(p_age=r['p_symp_age'], order_mult=r['order_mult']), T=r['course_take'], T_src='fitted')
    return out


def bcov_vec(scen, n, mcv1):
    v = np.zeros(n + 1)
    if scen == 'blind': v[:] = mcv1
    return v


def _run(task):
    site, grp, seed, scen, ridge = task; S = SITES[site]
    p = R0.make_params(ridge['bp'], S['birth'], S['death'], 1.0); lay = PM.Layout(S['doses'], '9mo'); n = lay.n_doses
    rec = dict(site=site, grp=grp, seed=seed, scen=scen, T=ridge['T'], T_src=ridge['T_src'], mat_mean_d=p.mat_mean_duration)
    if scen == 'ref':
        sol, vp = PM.simulate(lay, p, 0.0, 0.0, 0.0); rec.update(X137.ages(sol, vp, ridge['spec']))
    else:
        pU = PM.course_to_per_dose(ridge['T'], R0.M_FIX, p.mat_mean_duration, S['doses'])
        if pU is None: rec['infeasible'] = True; return rec
        rec['pU'] = pU; boost = scen == 'blind'
        sol, vp = PM.simulate(lay, p, pU, R0.M_FIX * pU, COV, pb=BT if boost else 0.0, pMb=R0.M_FIX * BT if boost else 0.0, booster_coverage=bcov_vec(scen, n, S['mcv1']) if boost else 0.0)
    s = PM.summarize(sol, vp, ridge['spec']); rec.update(n=s['n'], pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp']); return rec


def key(d): return (d['site'], d['grp'], d['seed'], d['scen'])


if __name__ == '__main__':
    raw = OUT / 'raw_results.jsonl'; Rg = load()
    tasks = [(s, g, sd, sc, r) for (s, g, sd), r in Rg.items() for sc in ('ref', 'none', 'blind')]
    done = {key(json.loads(l)) for l in raw.open()} if raw.exists() else set()
    todo = [t for t in tasks if (t[0], t[1], t[2], t[3]) not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', mp.cpu_count()))) as pool, raw.open('a') as f:
        for i, res in enumerate(pool.imap_unordered(_run, todo, chunksize=1)):
            f.write(json.dumps(res) + '\n'); f.flush()
    print(f'Done in {time.time() - t0:.0f}s')
