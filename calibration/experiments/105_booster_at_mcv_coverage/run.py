"""Exp 105: booster impact with booster coverage = WUENIC MCV1 (MMR proxy) for Malawi and India, on the exp101/102 ridges (m = 0.43).
Booster is dose-history-blind, applied to all children reaching 6 or 9 mo at coverage MCV1 (2024 observed), single dose, take in
{0.75, 0.85, 0.95}. Primary coverage and course take as in exp103 (Malawi 0.664/0.89, take 0.6; India 0.664/0.85, each seed's fitted take).
Reference = same layout at coverage 0. Serial (local). Resumable. Usage: python run.py"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, time, importlib.util
import pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; E103 = HERE.parent / '103_population_impact_booster_maternal_ridges'
sys.path.insert(0, str(E103))
import pop_model as PM
_s = importlib.util.spec_from_file_location('exp103_run', E103 / 'run.py'); R0 = importlib.util.module_from_spec(_s); _s.loader.exec_module(R0)

MCV = pathlib.Path.home() / ('Library/CloudStorage/OneDrive-Bill&MelindaGatesFoundation/IRV/IPM - Rota 2025 (Rafael + Kyra)/'
                              '1 - Data Gathering/Coverage/2024_WUENIC_MCV_coverage_prepped_for_R_model.csv')
YEAR = '2024'
ISO = {'malawi': 'MWI', 'india_tn': 'IND', 'india_nair': 'IND', 'india_chaud': 'IND'}
PRIMARY = {'malawi': [0.664, 0.89], 'india_tn': [0.664, 0.85], 'india_nair': [0.664, 0.85], 'india_chaud': [0.664, 0.85]}
BTAKES = [0.75, 0.85, 0.95]; TIMINGS = ['6mo', '9mo']


def mcv1():
    d = pd.read_csv(MCV).set_index('ctry'); return {k: float(d.loc[v, YEAR]) / 100 for k, v in ISO.items()}


def run_one(ridge, timing, cov, T, btake, bcov):
    p = R0.make_params(ridge['bp'], ridge['birth'], ridge['death'], 1.0)
    lay = PM.Layout(ridge['doses'], timing)
    pU = 0.0 if cov == 0.0 else PM.course_to_per_dose(T, R0.M_FIX, p.mat_mean_duration, ridge['doses'])
    if pU is None:
        return dict(infeasible=True)
    sol, vp = PM.simulate(lay, p, pU, R0.M_FIX * pU, cov, pb=btake, pMb=R0.M_FIX * btake, booster_coverage=bcov)
    s = PM.summarize(sol, vp, ridge['spec'])
    return dict(n=s['n'], pct=s['pct'], ir_all=s['ir_all'], ir_symp=s['ir_symp'])


if __name__ == '__main__':
    cov_mcv = mcv1(); json.dump(dict(year=YEAR, mcv1=cov_mcv, source=str(MCV)), open(HERE / 'outputs/mcv1_used.json', 'w'), indent=1)
    print('MCV1', YEAR, cov_mcv, flush=True)
    Rg = R0.load_ridges(); raw = HERE / 'outputs/raw_results.jsonl'
    done = {(r['kind'], r['site'], r['seed'], r['timing'], r['cov'], r['btake'], r['bcov']) for r in map(json.loads, raw.open())} if raw.exists() else set()
    tasks = []
    for (site, seed), r in Rg.items():
        T = round(r['T_fit'], 6)
        for t in TIMINGS:
            tasks.append(('ref', site, seed, t, 0.0, 0.0, 0.0, 0.0, r))
            for cov in PRIMARY[site]:
                tasks.append(('boost', site, seed, t, cov, T, 0.0, 0.0, r))
                for bt in BTAKES:
                    tasks.append(('boost', site, seed, t, cov, T, bt, cov_mcv[site], r))
    t0 = time.time(); todo = [t for t in tasks if (t[0], t[1], t[2], t[3], t[4], t[6], t[7]) not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done', flush=True)
    with raw.open('a') as f:
        for i, (kind, site, seed, timing, cov, T, bt, bc, r) in enumerate(todo):
            rec = dict(kind=kind, site=site, seed=seed, timing=timing, cov=cov, T=T, btake=bt, bcov=bc); rec.update(run_one(r, timing, cov, T, bt, bc))
            f.write(json.dumps(rec) + '\n'); f.flush()
            if i % 20 == 0: print(f'  {i + 1}/{len(todo)} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
