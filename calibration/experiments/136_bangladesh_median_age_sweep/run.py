"""Exp 136: Bangladesh version of exp135. Primary coverage 1.0 (trial setting; no post-rollout population data), MCV1 0.96 (WUENIC 2024-2026), 2-dose 6/10 wk, births 19 / deaths 6, course take 0.7/0.8. Ridges: exp102 Bangladesh cohort fits (age_binned and infnum, m=0.43, PROVIDE two-window VE anchor, 6 seeds each) and exp124 Hasso Bangladesh fits (agebinned, infnum, 2 seeds; unanchored, infnum seeds unconverged).
(Exp 135 docstring follows.) Exp 135: as exp134 but primary coverage 0.85/0.92, course take 0.7/0.8 and a wider FOI grid; the unvaccinated reference also records median age (months) of first infection, of all infections and of symptomatic cases, so results can be plotted against median age rather than the FOI multiplier.
(Exp 134 docstring follows.) Exp 134 (copy of exp130 machinery): FOI sweep with natural history fixed. base_beta x FOI multiplier 0.25-2 on India ridges (Hasso agebinned, Hasso infnum, cohort TN age_binned); take 0.5/0.6; primary 0.664; boosters 6/9 mo. Exp 130 docstring follows:
Exp 130: India impact and booster grid (exp126/exp106 machinery) on the cohort-selected ridges (exp102 India TN and Nair age_binned fits, VE-constrained, fitted course take)
against the exp124 Hasso India fits (four structures, shape only). Site settings as exp103/106: 3-dose 6/10/14 wk, births 16 / deaths 7 per 1,000, primary coverage 0.664 and 0.85,
MCV1 0.97, booster take 0.85 (single dose, 6 or 9 months), m = 0.43. Takes: common pins 0.5 and 0.6 for every ridge, plus each exp102 ridge's own fitted take.
Resumable; spawn pool (WORKERS env); BLAS pinned to 1.  Usage: python run.py [smoke]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, time, importlib.util
import numpy as np
import multiprocessing as mp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
E103 = EXPS / '103_population_impact_booster_maternal_ridges'; E106 = EXPS / '106_history_dependent_booster'
sys.path.insert(0, str(E106)); sys.path.insert(0, str(E103))
import pop_model_hist as PM
_s = importlib.util.spec_from_file_location('exp103_run', E103 / 'run.py'); R0 = importlib.util.module_from_spec(_s); _s.loader.exec_module(R0)
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
MCV1 = 0.96; BT = 0.85; DOSES = [42.0, 70.0]; BIRTH, DEATH = 19, 6
TAKES = [0.4, 0.5, 0.6, 0.7, 0.8]; FOIS = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]; COVS = [1.0]; BCOVS = [1.0]; SCEN = ['blind', 'series']; BTAKES = [0.5, 0.6]


def load():
    """Ridges: exp102 Bangladesh cohort fits (age_binned and infnum, m=0.43, 6 seeds each) and exp124 Hasso Bangladesh fits (agebinned, infnum; 2 seeds each)."""
    out = {}
    E102 = EXPS / '102_india_bangladesh_maternal_vaccine_interaction/outputs'
    for m, f in (('age_binned', 'bd_age_binned_m043'), ('infnum', 'bd_infnum_m043')):
        for l in open(E102 / f'seed_runs_{f}.jsonl'):
            r = json.loads(l); bp = r['best_params']
            if m == 'age_binned':
                spec = dict(p_age={'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'], '12plus': bp['p_symp_age_12plus']}, order_mult=[1.0, 1.0, 1.0])
            else:
                spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
            out[(f'cohort_bd|{m}', r['seed'])] = dict(bp=bp, spec=spec, r2=spec['order_mult'][1], logL=r['joint_logL'], T_fit=None)
    for m in ('agebinned', 'infnum'):
        for l in open(EXPS / f'124_hasso_hospital_age_by_site/outputs/fits_bangladesh_{m}_shape.jsonl'):
            r = json.loads(l); out[(f'hasso_shape|{m}', r['seed'])] = dict(bp=r['best_params'], spec=dict(p_age=r['p_symp_age'], order_mult=r['order_mult']), r2=r['order_mult'][1], logL=r['joint_logL'], T_fit=None)
    return out


def ages(sol, vp, spec):
    """Median age (months) of first infections / all infections / symptomatic cases in the final (stationary) state: bin event rates cumulated over age, uniform within a bin; NaN if the median lies in the open 36m+ bin."""
    lay, p = vp.lay, vp.p
    Y = sol.y[:, -1].reshape(lay.nb, lay.L)
    S = {}; labs = list(lay.fine_labels) + list(lay.coarse_labels)
    for (kind, b, d), i in lay.index.items():
        key = b if kind == 'f' else lay.n_fine + b
        S[key] = S.get(key, 0) + Y[i, lay.sS]
    IS_t = Y[:, lay.sIS].sum(); IA_t = Y[:, lay.sIA].sum(); N_t = Y.sum()
    foi = PM.N_CONTACTS * p.base_beta * (IS_t + 0.1 * IA_t) / N_t
    widths = list(lay.fine_widths) + list(lay.coarse_widths[:-1]); edges = np.concatenate([[0.0], np.cumsum(widths)])
    out = {}
    rf, ra, rs = [], [], []
    for k in range(len(labs)):
        inf = foi * p.sigma * S[k]
        rf.append(inf[0]); ra.append(inf.sum()); rs.append(float((inf * PM.p_symp_matrix(PM.age_group(labs[k]), spec)).sum()))
    for name, rate in (('first', rf), ('all', ra), ('symp', rs)):
        rate = np.array(rate); tot = rate.sum(); cum = np.cumsum(rate) / tot; med = float('nan')
        for k in range(len(widths)):
            lo = cum[k - 1] if k else 0.0
            if cum[k] >= 0.5:
                med = (edges[k] + (0.5 - lo) / (cum[k] - lo) * widths[k]) / 30.4375; break
        out['med_' + name] = med; out['frac36_' + name] = float(1 - cum[len(widths) - 1])
    return out


def bcov_vec(scen, n, cov):
    v = np.zeros(n + 1)
    if scen == 'primcov': v[:] = cov
    elif scen == 'blind': v[:] = MCV1
    elif scen == 'anydose': v[1:] = MCV1
    elif scen == 'series': v[n] = MCV1
    return v


def _run(task):
    kind, grp, seed, foi, timing, cov, T, scen, ridge = task
    p = R0.make_params(ridge['bp'], BIRTH, DEATH, foi); lay = PM.Layout(DOSES, timing); n = lay.n_doses
    rec = dict(kind=kind, site='bangladesh', grp=grp, seed=seed, foi=foi, timing=timing, cov=cov, T=T, scen=scen, r2=ridge['r2'], mat_mean_d=p.mat_mean_duration)
    if kind == 'ref':
        _sol, _vp = PM.simulate(lay, p, 0.0, 0.0, 0.0)
        rec.update(ages(_sol, _vp, ridge['spec']))
    pU = 0.0 if cov == 0.0 else PM.course_to_per_dose(T, R0.M_FIX, p.mat_mean_duration, DOSES)
    if pU is None: rec['infeasible'] = True; return rec
    rec['pU'] = pU; boost = scen != 'none'
    sol, vp = PM.simulate(lay, p, pU, R0.M_FIX * pU, cov, pb=BT if boost else 0.0, pMb=R0.M_FIX * BT if boost else 0.0,
                          booster_coverage=bcov_vec(scen, n, cov) if boost else 0.0)
    s = PM.summarize(sol, vp, ridge['spec']); rec.update(n=s['n'], pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp'])
    return rec


def key(d): return (d['kind'], d['grp'], d['seed'], round(d['foi'], 4), d['timing'], round(d['cov'], 4), round(d['T'], 6), d['scen'])


def takes_of(ridge): return [0.65, 0.7, 0.8]  # 0.65 added after the first pass: the Hasso Bangladesh fits (maternal duration 108-212 d) cannot reach course take above 0.68-0.73


def build(Rg):
    tasks = []
    for (grp, seed), r in Rg.items():
        for foi in FOIS:
            for timing in ('6mo', '9mo'): tasks.append(('ref', grp, seed, foi, timing, 0.0, 0.0, 'none', r))
            for cov in BCOVS:
                for T in takes_of(r):
                    for timing in ('6mo', '9mo'):
                        tasks.append(('boost', grp, seed, foi, timing, cov, T, 'none', r))
                        for sc in SCEN: tasks.append(('boost', grp, seed, foi, timing, cov, T, sc, r))
    return tasks


if __name__ == '__main__':
    smoke = len(sys.argv) > 1 and sys.argv[1] == 'smoke'
    raw = OUT / ('raw_smoke.jsonl' if smoke else 'raw_results.jsonl'); Rg = load()
    tasks = build(Rg)
    if smoke: tasks = [t for t in tasks if t[1] == 'cohort_bd|infnum'][:10]
    done = {key(json.loads(l)) for l in raw.open()} if raw.exists() else set()
    todo = [t for t in tasks if key(dict(kind=t[0], grp=t[1], seed=t[2], foi=t[3], timing=t[4], cov=t[5], T=t[6], scen=t[7])) not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', mp.cpu_count()))) as pool, raw.open('a') as f:
        for i, res in enumerate(pool.imap_unordered(_run, todo, chunksize=1)):
            f.write(json.dumps(res) + '\n'); f.flush()
            if (i + 1) % 200 == 0 or i + 1 == len(todo): print(f'  {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
