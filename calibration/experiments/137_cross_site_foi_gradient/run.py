"""Exp 137: cross-site comparison of the FOI gradient of VE. Primary coverage 0.85, course take 0.7, no booster and blind 9-month booster (booster take 0.85), <2 y symptomatic VE against median age of first infection (FOI multiplier 0.25-4, natural history fixed).
India: reuse exp135 (same settings). New runs here for Bangladesh (exp102 cohort age_binned/infnum + exp124 Hasso; exp136 settings, MCV1 0.96, 2-dose, births 19 / deaths 6) and Malawi (exp116 infnum+age ve-mode fits with order-2 multiplier 0.75 and 1.0, plus the exp127 ITS-anchored Hasso agebinned and infnum fits; 2-dose 6/10 wk, births 35 / deaths 8, MCV1 0.89).
Resumable; spawn pool (WORKERS env); BLAS pinned to 1.  Usage: python run.py [smoke]"""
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


X136 = _imp('exp136_run', EXPS / '136_bangladesh_median_age_sweep/run.py'); PM = X136.PM; R0 = X136.R0; ages = X136.ages
FOIS = X136.FOIS; BT = 0.85; COV = 0.85; T = 0.7
SITES = {'bangladesh': dict(doses=[42.0, 70.0], birth=19, death=6, mcv1=0.96), 'malawi': dict(doses=[42.0, 70.0], birth=35, death=8, mcv1=0.89)}


def load_malawi():
    out = {}
    for l in open(EXPS / '116_malawi_order2_profile_wide_beta/outputs/profile_ve.jsonl'):
        r = json.loads(l)
        if r['symp_r2'] in (0.75, 1.0):
            out[(f"infnum+age r2={r['symp_r2']}", r['seed'])] = dict(bp=r['best_params'], spec=dict(p_age=r['p_symp_age'], order_mult=r['order_mult']))
    for m in ('agebinned', 'infnum'):
        for l in open(EXPS / f'127_malawi_hasso_its_anchor/outputs/fits_malawi_{m}_its.jsonl'):
            r = json.loads(l); out[(f'hasso_its|{m}', r['seed'])] = dict(bp=r['best_params'], spec=dict(p_age=r['p_symp_age'], order_mult=r['order_mult']))
    return out


def load():
    out = {}
    for (g, sd), r in X136.load().items(): out[('bangladesh', g, sd)] = r
    for (g, sd), r in load_malawi().items(): out[('malawi', g, sd)] = r
    return out


def bcov_vec(scen, n, mcv1):
    v = np.zeros(n + 1)
    if scen == 'blind': v[:] = mcv1
    return v


def _run(task):
    kind, site, grp, seed, foi, scen, ridge = task; S = SITES[site]
    p = R0.make_params(ridge['bp'], S['birth'], S['death'], foi); lay = PM.Layout(S['doses'], '9mo'); n = lay.n_doses
    rec = dict(kind=kind, site=site, grp=grp, seed=seed, foi=foi, timing='9mo', cov=COV if kind == 'boost' else 0.0, T=T if kind == 'boost' else 0.0, scen=scen, mat_mean_d=p.mat_mean_duration)
    if kind == 'ref':
        sol, vp = PM.simulate(lay, p, 0.0, 0.0, 0.0); rec.update(ages(sol, vp, ridge['spec']))
        s = PM.summarize(sol, vp, ridge['spec']); rec.update(n=s['n'], pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp']); return rec
    pU = PM.course_to_per_dose(T, R0.M_FIX, p.mat_mean_duration, S['doses'])
    if pU is None: rec['infeasible'] = True; return rec
    rec['pU'] = pU; boost = scen != 'none'
    sol, vp = PM.simulate(lay, p, pU, R0.M_FIX * pU, COV, pb=BT if boost else 0.0, pMb=R0.M_FIX * BT if boost else 0.0, booster_coverage=bcov_vec(scen, n, S['mcv1']) if boost else 0.0)
    s = PM.summarize(sol, vp, ridge['spec']); rec.update(n=s['n'], pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp']); return rec


def key(d): return (d['kind'], d['site'], d['grp'], d['seed'], round(d['foi'], 4), d['scen'])


def build(Rg):
    tasks = []
    for (site, grp, seed), r in Rg.items():
        for foi in FOIS + ([0.1, 0.07, 0.05] if site == 'malawi' else []):  # lower multipliers added for Malawi: its fitted base_beta is 3-4x the cohort fits, so x0.25 only reaches ~9 months
            tasks.append(('ref', site, grp, seed, foi, 'none', r))
            for sc in ('none', 'blind'): tasks.append(('boost', site, grp, seed, foi, sc, r))
    return tasks


if __name__ == '__main__':
    smoke = len(sys.argv) > 1 and sys.argv[1] == 'smoke'
    raw = OUT / ('raw_smoke.jsonl' if smoke else 'raw_results.jsonl'); Rg = load(); tasks = build(Rg)
    if smoke: tasks = [t for t in tasks if t[1] == 'malawi'][:6]
    done = {key(json.loads(l)) for l in raw.open()} if raw.exists() else set()
    todo = [t for t in tasks if key(dict(kind=t[0], site=t[1], grp=t[2], seed=t[3], foi=t[4], scen=t[5])) not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', mp.cpu_count()))) as pool, raw.open('a') as f:
        for i, res in enumerate(pool.imap_unordered(_run, todo, chunksize=1)):
            f.write(json.dumps(res) + '\n'); f.flush()
            if (i + 1) % 100 == 0 or i + 1 == len(todo): print(f'  {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
