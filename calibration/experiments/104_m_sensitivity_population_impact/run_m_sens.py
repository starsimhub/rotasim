"""Exp 104: sensitivity of impact and booster results to the maternal-track take ratio m (no refit).
Ridges are the exp101/102 fits at m = 0.43; here m is changed in the population model only, with the per-dose p_U re-solved
so the COURSE take is unchanged (so m moves take only among infants still maternally immune at dose time). Booster pMb = m * btake.
Resumable; spawn-safe. Usage: python run_m_sens.py [smoke]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time
import multiprocessing as mp
import sys, pathlib, importlib.util
HERE = pathlib.Path(__file__).resolve().parent; E103 = HERE.parent / '103_population_impact_booster_maternal_ridges'
sys.path.insert(0, str(E103))
import pop_model as PM
_spec = importlib.util.spec_from_file_location('exp103_run', E103 / 'run.py')
R0 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(R0)   # plain `import run` can hit another module named run

MS = [0.25, 0.43, 0.70, 1.0]
SENS_TAKES = [0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 0.98]
BT = 0.85


def _run(task):
    kind, site, seed, foi, cov, T, btake, m, ridge = task
    p = R0.make_params(ridge['bp'], ridge['birth'], ridge['death'], foi)
    lay = PM.Layout(ridge['doses'], '6mo')
    rec = dict(kind=kind, site=site, seed=seed, foi=foi, cov=cov, T=T, btake=btake, m=m, mat_mean_d=p.mat_mean_duration)
    if cov == 0.0:
        pU = 0.0
    else:
        pU = PM.course_to_per_dose(T, m, p.mat_mean_duration, ridge['doses'])
        if pU is None:
            rec['infeasible'] = True
            return rec
    rec['pU'] = pU
    sol, vp = PM.simulate(lay, p, pU, m * pU, cov, pb=btake, pMb=m * btake, booster_coverage=cov if btake > 0 else 0.0)
    s = PM.summarize(sol, vp, ridge['spec'])
    rec.update(n=s['n'], pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp'])
    return rec


def build(Rg, smoke=False):
    tasks = []
    for (site, seed), r in Rg.items():
        c = R0.SITES[site]; Tfit = round(r['T_fit'], 6)
        for foi in (1.0, 0.7):
            tasks.append(('ref', site, seed, foi, 0.0, 0.0, 0.0, 0.0, r))
        for m in MS:
            for foi in (1.0, 0.7):
                for cov in c['covs']:
                    for T in sorted(set(SENS_TAKES + ([Tfit] if site != 'malawi' else []))):
                        tasks.append(('impact', site, seed, foi, cov, T, 0.0, m, r))
            for cov in c['covs']:
                tasks.append(('boost', site, seed, 1.0, cov, Tfit, 0.0, m, r))
                tasks.append(('boost', site, seed, 1.0, cov, Tfit, BT, m, r))
    if smoke:
        tasks = [t for t in tasks if t[2] == 1 or t[0] == 'ref'][:12]
    return tasks


def key(d):
    return (d['kind'], d['site'], d['seed'], round(d['foi'], 4), round(d['cov'], 4), round(d['T'], 6), round(d['btake'], 4), round(d['m'], 4))


if __name__ == '__main__':
    smoke = len(sys.argv) > 1 and sys.argv[1] == 'smoke'
    OUT = HERE / 'outputs'; raw = OUT / ('m_sens_smoke.jsonl' if smoke else 'm_sens_raw.jsonl')
    Rg = R0.load_ridges()
    tasks = build(Rg, smoke)
    done = {key(json.loads(l)) for l in raw.open()} if raw.exists() else set()
    tk = lambda t: key(dict(kind=t[0], site=t[1], seed=t[2], foi=t[3], cov=t[4], T=t[5], btake=t[6], m=t[7]))
    todo = [t for t in tasks if tk(t) not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', mp.cpu_count()))) as pool, raw.open('a') as f:
        for i, res in enumerate(pool.imap_unordered(_run, todo, chunksize=1)):
            f.write(json.dumps(res) + '\n'); f.flush()
            if (i + 1) % 200 == 0 or i + 1 == len(todo):
                print(f'  {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
