"""Exp 131: does the dependence of the booster increment on natural-infection immunity differ between a 6-month and a 9-month booster?
Exp129's one-at-a-time grid (same 8 base fits, same parameter grids) with the booster given at 6 and at 9 months, rules blind and series, primary coverage 0.664, MCV1 0.89, booster take BT.
Outputs per setting: <2y symptomatic VE increment and 6-23 m all-infection increment, by timing and rule. (Shape logL is not recomputed; see exp129.) Usage: python run.py [smoke]   env WORKERS (default 10). Resumable."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
os.environ['HASSO_COUNTRY'] = 'malawi'
import sys, pathlib, json, time, importlib.util
import numpy as np
import multiprocessing as mp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
E103 = EXPS / '103_population_impact_booster_maternal_ridges'; E106 = EXPS / '106_history_dependent_booster'
sys.path.insert(0, str(E106)); sys.path.insert(0, str(E103)); sys.path.insert(0, str(HERE))
import pop_model_hist as PM
_s = importlib.util.spec_from_file_location('exp103_run', E103 / 'run.py'); R0 = importlib.util.module_from_spec(_s); _s.loader.exec_module(R0)
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
MCV1 = 0.89; DOSES = [42.0, 70.0]; BIRTH, DEATH = 35, 8; M = R0.M_FIX; T0, BT0 = 0.6, 0.85
GRIDS = {'sus_after_1': [0.2, 0.4, 0.6, 0.8, 1.0], 'sus_r2': [0.0, 0.25, 0.5, 0.75, 1.0], 'sus_r3': [0.0, 0.1, 0.25, 0.5],
         'titer_scale': [0.5, 0.75, 1.0, 1.5, 2.0], 'T': [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 'BT': [0.5, 0.7, 0.85, 0.95]}
NATURAL = ('sus_after_1', 'sus_r2', 'sus_r3', 'titer_scale')


def load_bases():
    out = {}
    for src, path, seed in (('hasso_its', EXPS / '127_malawi_hasso_its_anchor/outputs/fits_malawi_{m}_its.jsonl', 211),
                            ('detailed_ve', EXPS / '114_malawi_model_comparison_wide_beta/outputs/fits_{m}_ve.jsonl', 31)):
        for m in ('infage', 'agebinned', 'infnum', 'mono'):
            for l in open(str(path).format(m=m)):
                r = json.loads(l)
                if r['seed'] == seed: out[f'{src}|{m}'] = dict(model=m, bp=r['best_params'], spec=dict(p_age=r['p_symp_age'], order_mult=r['order_mult']))
    return out


def bcov(scen, n, cov):
    v = np.zeros(n + 1)
    if scen == 'blind': v[:] = MCV1
    elif scen == 'series': v[n] = MCV1
    return v


def ve(r, ref, oc, idx):
    ir, iru, pct = np.array(r[oc]), np.array(ref[oc]), np.array(r['pct']); w = pct[idx] / pct[idx].sum()
    return 1 - float(w @ ir[idx]) / float(w @ iru[idx])


def sim(p, spec, timing, cov, T, scen, BT):
    lay = PM.Layout(DOSES, timing); n = lay.n_doses
    pU = 0.0 if cov == 0.0 else PM.course_to_per_dose(T, M, p.mat_mean_duration, DOSES)
    if pU is None: return None
    boost = scen != 'none'
    sol, vp = PM.simulate(lay, p, pU, M * pU, cov, pb=BT if boost else 0.0, pMb=M * BT if boost else 0.0, booster_coverage=bcov(scen, n, cov) if boost else 0.0)
    return PM.summarize(sol, vp, spec)


def _run(task):
    base_id, base, param, value = task
    bp = dict(base['bp']); T, BT = T0, BT0
    if param == 'titer_scale': bp['log_titer_median'] = bp['log_titer_median'] + float(np.log(value))
    elif param == 'T': T = value
    elif param == 'BT': BT = value
    else: bp[param] = value
    rec = dict(base=base_id, model=base['model'], param=param, value=value)
    try:
        p = R0.make_params(bp, BIRTH, DEATH, 1.0); spec = base['spec']; rec['mat_mean_d'] = p.mat_mean_duration
        if sim(p, spec, '6mo', MCV1, T, 'none', BT) is None: rec['infeasible'] = True; return rec
        for tm in ('6mo', '9mo'):
            ref = sim(p, spec, tm, 0.0, T, 'none', BT); no = sim(p, spec, tm, 0.664, T, 'none', BT)
            rec[f've0_2y_{tm}'] = ve(no, ref, 'ir_symp', [0, 1, 2])
            for sc in ('blind', 'series'):
                bb = sim(p, spec, tm, 0.664, T, sc, BT)
                rec[f'inc_sym2y_{tm}_{sc}'] = ve(bb, ref, 'ir_symp', [0, 1, 2]) - rec[f've0_2y_{tm}']
                rec[f'inc_all623_{tm}_{sc}'] = ve(bb, ref, 'ir_all', [1, 2]) - ve(no, ref, 'ir_all', [1, 2])
    except Exception as e:
        rec['error'] = repr(e)
    return rec


if __name__ == '__main__':
    smoke = len(sys.argv) > 1 and sys.argv[1] == 'smoke'
    raw = OUT / ('raw_smoke.jsonl' if smoke else 'raw_results.jsonl'); bases = load_bases()
    tasks = [(bid, b, prm, v) for bid, b in bases.items() for prm, g in GRIDS.items() for v in g]
    if smoke: tasks = [t for t in tasks if t[0] == 'hasso_its|infnum' and t[2] == 'sus_after_1'][:2]
    key = lambda d: (d['base'], d['param'], d['value'])
    done = {key(json.loads(l)) for l in raw.open()} if raw.exists() else set()
    todo = [t for t in tasks if (t[0], t[2], t[3]) not in done]; print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', 10))) as pool, raw.open('a') as f:
        for i, res in enumerate(pool.imap_unordered(_run, todo, chunksize=1)):
            f.write(json.dumps(res) + '\n'); f.flush()
            if (i + 1) % 20 == 0 or i + 1 == len(todo): print(f'  {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
