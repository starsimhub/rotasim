"""Exp 122 (part A): split the logL of the stored best cohort fits (Bangladesh exp89, both structures; same corrected likelihood) into
its terms - symptomatic IR in 3 age bins, repeat fraction, first-infection survival - to see where age_binned's advantage over infnum comes from."""
import sys, json, pathlib, importlib.util, os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; E89 = HERE.parent / '89_bangladesh_visit_binned_survival'
def load(name, f):
    s = importlib.util.spec_from_file_location(name, f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def terms(W, x):
    pred = W.model_predict(x); ir = {}; ll_ir = 0.0
    for b in W.IR_BINS:
        label = {'<6 m': '<6m', '6-11 m': '6-11m', '12-23 m': '12-23m'}[b]; cases, PT = W.IR_DATA[b]; lam = pred['ir_symp'][label] / 100.0 * PT
        ir[b] = cases * np.log(lam) - lam; ll_ir += ir[b]
    p_rep = min(max(pred['repeat_frac'], 1e-6), 1 - 1e-6)
    ll_rep = W.REPEAT_OBS * np.log(p_rep) + (W.REPEAT_N - W.REPEAT_OBS) * np.log(1 - p_rep)
    age_m, p0 = pred['age_m'], pred['p0']; ll_s = 0.0
    for a, ev in W.FIRSTINF:
        if ev == 1:
            lo, hi = W.bin_edges_for_age(a); ll_s += np.log(max(np.interp(lo, age_m, p0) - np.interp(hi, age_m, p0), W.EPS))
        else: ll_s += np.log(max(np.interp(a, age_m, p0), W.EPS))
    return dict(ir=ll_ir, ir_bins=ir, rep=float(ll_rep), surv=float(ll_s), total=float(ll_ir + ll_rep + ll_s), repeat_frac=pred['repeat_frac'], ir_pred=pred['ir_symp'])
out = {}
for m in ('age_binned', 'infnum'):
    W = load(f'w_{m}', E89 / f'run_one_seed_{m}.py')
    rows = [json.loads(l) for l in open(E89 / f'outputs/seed_runs_{m}.jsonl')]; best = max(rows, key=lambda r: r['best_logL'])
    x = np.array([best['best_params'][n] for n in W.PARAM_NAMES]); t = terms(W, x)
    chk = W.composite_logL(x); out[m] = dict(t, stored=best['best_logL'], recomputed=float(chk), seed=best['seed'], IR_DATA={b: list(v) for b, v in W.IR_DATA.items()}, repeat=[W.REPEAT_OBS, W.REPEAT_N], n_firstinf=len(W.FIRSTINF))
    print(m, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[m].items() if k not in ('ir_bins', 'ir_pred', 'IR_DATA')}, flush=True)
json.dump(out, open(HERE / 'outputs/bangladesh_term_decomposition.json', 'w'), indent=1)
a, i = out['age_binned'], out['infnum']
print('\nGap (age_binned - infnum): IR %+.2f | repeat %+.2f | survival %+.2f | total %+.2f' % (a['ir'] - i['ir'], a['rep'] - i['rep'], a['surv'] - i['surv'], a['total'] - i['total']))
print('IR per bin gap:', {b: round(a['ir_bins'][b] - i['ir_bins'][b], 2) for b in a['ir_bins']})
print('IR predicted (per 100 child-months):', {m: {k: round(v, 2) for k, v in out[m]['ir_pred'].items()} for m in out}); print('IR data:', a['IR_DATA'])
