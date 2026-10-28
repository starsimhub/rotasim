"""Exp 107: what limits Malawi VE -- take or natural protection? Counterfactual on the exp101 infnum+age ridge (6 seeds, m = 0.43, 2-dose 6/10 wk, no booster).
Same course take, different natural-protection settings:
  orig     : fitted symptom order multipliers and susceptibility (exp103 base)
  m2half   : order-2 symptom multiplier = min(fitted, 0.5), order-3+ unchanged
  m2zero   : order-2 and order-3+ symptom multipliers = 0 (the first-infection-only limit; = fitted for the 4 'take-limited' seeds)
  susstrong: orig symptoms, but sus_after_1 = min(fitted, 0.3), sus_r2 = min(fitted, 0.1), sus_r3 = min(fitted, 0.1) (stronger protection against re-infection)
Symptom multipliers act only in post-processing (summarize), so orig/m2half/m2zero share one simulation; susstrong re-simulates.
These are counterfactuals: they no longer fit the MAL-ED natural history, and VE is a ratio within each scenario (reference = same scenario, coverage 0).
Serial, resumable. Usage: python run.py"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, time, importlib.util, copy
HERE = pathlib.Path(__file__).resolve().parent; E103 = HERE.parent / '103_population_impact_booster_maternal_ridges'
sys.path.insert(0, str(E103))
import pop_model as PM
_s = importlib.util.spec_from_file_location('exp103_run', E103 / 'run.py'); R0 = importlib.util.module_from_spec(_s); _s.loader.exec_module(R0)
TAKES = [0.5, 0.6, 0.7, 0.75]; COVS = [0.664, 0.89]; FOIS = [1.0, 0.7]
SPECS = {'orig': lambda om: list(om), 'm2half': lambda om: [om[0], min(om[1], 0.5), om[2]], 'm2zero': lambda om: [om[0], 0.0, 0.0]}


def sim(ridge, foi, cov, T, sus_strong):
    bp = dict(ridge['bp'])
    if sus_strong:
        bp['sus_after_1'] = min(bp['sus_after_1'], 0.3); bp['sus_r2'] = min(bp['sus_r2'], 0.1); bp['sus_r3'] = min(bp['sus_r3'], 0.1)
    p = R0.make_params(bp, ridge['birth'], ridge['death'], foi); lay = PM.Layout(ridge['doses'], '6mo')
    pU = 0.0 if cov == 0.0 else PM.course_to_per_dose(T, R0.M_FIX, p.mat_mean_duration, ridge['doses'])
    if pU is None: return None
    return PM.simulate(lay, p, pU, R0.M_FIX * pU, cov)


if __name__ == '__main__':
    Rg = {k: v for k, v in R0.load_ridges().items() if k[0] == 'malawi'}
    raw = HERE / 'outputs/raw_results.jsonl'
    done = {(r['seed'], r['scen'], r['foi'], r['cov'], r['T']) for r in map(json.loads, raw.open())} if raw.exists() else set()
    t0 = time.time(); n = 0
    with raw.open('a') as f:
        for (site, seed), r in Rg.items():
            for foi in FOIS:
                for sus_strong in (False, True):
                    ref = sim(r, foi, 0.0, 0.0, sus_strong)
                    for cov in COVS:
                        for T in TAKES:
                            names = ['susstrong'] if sus_strong else list(SPECS)
                            if all((seed, s, foi, cov, T) in done for s in names): continue
                            out = sim(r, foi, cov, T, sus_strong)
                            if out is None:
                                for s in names: f.write(json.dumps(dict(seed=seed, scen=s, foi=foi, cov=cov, T=T, infeasible=True)) + '\n')
                                continue
                            for s in names:
                                om = r['spec']['order_mult']; spec = dict(p_age=r['spec']['p_age'], order_mult=(SPECS[s](om) if s in SPECS else om))
                                a = PM.summarize(out[0], out[1], spec); b = PM.summarize(ref[0], ref[1], spec)
                                f.write(json.dumps(dict(seed=seed, scen=s, foi=foi, cov=cov, T=T, pct=a['pct'], ir_all=a['ir_all'], ir_symp=a['ir_symp'],
                                                        ref_ir_all=b['ir_all'], ref_ir_symp=b['ir_symp'], order_mult=spec['order_mult'])) + '\n')
                            f.flush(); n += 1
                            if n % 10 == 0: print(f'  {n} sims [{time.time() - t0:.0f}s]', flush=True)
    print(f'Done in {time.time() - t0:.0f}s')
