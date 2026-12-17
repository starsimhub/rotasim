"""Exp 185 stage 1: score the 28 exp184 profile fits against the Ecuador age data (no refits). For each fit: rescale base_beta (one factor) so the model's 2-week RV-diarrhea proportion in <1 equals the data's incl. incidental detection; then compare the 1-4 and 5+ groups and the asymptomatic detection among non-diarrhea controls. Output outputs/stage1_scores.csv. Env: WORKERS (default 8)."""
import os, sys, json, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[_v] = '1'
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
_sp = importlib.util.spec_from_file_location('run177', EXPS / '177_mexico_city_booster_headroom/run.py'); R = importlib.util.module_from_spec(_sp); sys.modules['run177'] = R; _sp.loader.exec_module(R)
PM = R.PM; NAMES = ['log_base_beta', 'sus_after_1', 'sus_r2', 'sus_r3', 'log_titer_median', 'titer_gsd', 'titer_half_life_days', 'hill_slope', 'maternal_efficacy', 'p_symp_order1', 'p_symp_order2', 'p_symp_order3plus']
# data (aggregates; see data/): 2-week RV-positive diarrhea proportion (%), its 95% interval, all-cause diarrhea (%), asymptomatic detection among non-diarrhea community controls (prev %, eff_n)
D = dict(g=['<1', '1-4y', '5+y'], rvd=[3.2, 1.3, 0.2], lo=[1.9, 0.9, 0.1], hi=[5.4, 2.0, 0.3], dia=[10.5, 9.6, 0.8], ctl=[10.1, 3.7, 3.6], eff=[28, 78, 502])
SENS = float(os.environ.get('ASYM_SENS', 1.0))   # EIA sensitivity for asymptomatic / low-shedding infection relative to PCR (1 = as the model counts them)
GROUPS = [[0, 1], [2, 3], [4]]   # model canonical bins per data group: <1 = <6m + 6-11m; 1-4 = 12-23m + 24-35m (ages 1-3; 3-4 y fall in 36m+); 5+ = 36m+


def bin_stats(y, vp, spec):
    lay, p = vp.lay, vp.p; Y = y.reshape(lay.nb, lay.L); blocks, labels = [], []
    for b in range(lay.n_fine): blocks.append(sum(Y[lay.index[('f', b, d)]] for d in range(b + 1))); labels.append(lay.fine_labels[b])
    for c in range(lay.n_coarse):
        ds = range(lay.n_doses + 1) if (c == 0 and lay.carry_d) else [0]; blocks.append(sum(Y[lay.index[('c', c, d)]] for d in ds)); labels.append(lay.coarse_labels[c])
    IS_t = sum(b[lay.sIS].sum() for b in blocks); IA_t = sum(b[lay.sIA].sum() for b in blocks); N_t = sum(b.sum() for b in blocks); foi = PM.N_CONTACTS * p.base_beta * (IS_t + 0.1 * IA_t) / N_t
    rows = []
    for lab, bk in zip(labels, blocks):
        n = bk.sum(); pv = PM.p_symp_matrix(PM.age_group(lab), spec); inc = foi * p.sigma * bk[lay.sS] / n
        rows.append(dict(lab=lab, n=n, sym_inc=float((inc * pv).sum()), all_inc=float(inc.sum()), det=float((bk[lay.sIS].sum() + bk[lay.sIA].sum()) / n), sym_pt=float((bk[lay.sIS] * pv).sum() / n)))
    nf = lay.n_fine; fine = rows[:nf]; rest = rows[nf:]
    def agg(rs):
        n = sum(r['n'] for r in rs); return {k: sum(r[k] * r['n'] for r in rs) / n for k in ('sym_inc', 'all_inc', 'det', 'sym_pt')} | dict(n=n)
    out = [agg(fine), agg(rest[:2])] + [agg([r]) for r in rest[2:]]
    return out


def model_groups(ridge, lb):
    S = dict(R.SITES['india']); lay = PM.Layout(S['doses'], '9mo'); rg = dict(bp=dict(ridge['bp'], log_base_beta=lb), spec=ridge['spec'])
    y, vp = R.steady(rg, S, lay, 1.0, 0.0); B = bin_stats(y, vp, ridge['spec']); out = []
    for g, ids in enumerate(GROUPS):
        n = sum(B[i]['n'] for i in ids); a = lambda k: sum(B[i][k] * B[i]['n'] for i in ids) / n; dia = D['dia'][g] / 100
        sym2w = a('sym_inc') * 14.0; asym = SENS * max(a('det') - a('sym_pt'), 0.0) / (1 - dia)       # 2-week symptomatic proportion; detection among non-diarrhea people
        rvd = sym2w + max(dia - sym2w, 0) * asym                                                  # RV-positive diarrhea: attributable plus incidental detection among other-cause diarrhea
        out.append(dict(sym2w=sym2w, asym=asym, rvd=rvd, det=a('det'), all_inc=a('all_inc') * 365.25, sym_inc=a('sym_inc') * 365.25))
    return out


def score_fit(task):
    k, rec = task; bp = dict(zip(NAMES, rec['x'][:12])); spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']]); ridge = dict(bp=bp, spec=spec)
    tgt = D['rvd'][0] / 100; lb0 = bp['log_base_beta']
    def f(lb):
        try: return (np.log(max(model_groups(ridge, lb)[0]['rvd'], 1e-9)) - np.log(tgt)) ** 2
        except Exception: return 1e3   # failed ODE solve at an extreme beta
    res = minimize_scalar(f, bounds=(lb0 - 2.0, lb0 + 1.5), method='bounded', options=dict(xatol=0.02)); G = model_groups(ridge, res.x)
    sd = [np.log(h / l) / 3.92 for l, h in zip(D['lo'], D['hi'])]; ll_rvd = [-0.5 * ((np.log(max(G[g]['rvd'], 1e-9)) - np.log(D['rvd'][g] / 100)) / sd[g]) ** 2 for g in range(3)]
    ll_ctl = []
    for g in range(3):
        p = min(max(G[g]['asym'], 1e-6), 1 - 1e-6); n = D['eff'][g]; kk = D['ctl'][g] / 100 * n; ll_ctl.append(kk * np.log(p) + (n - kk) * np.log(1 - p))
    ll_ctl = [l - (D['ctl'][g] / 100 * D['eff'][g] * np.log(D['ctl'][g] / 100) + (D['eff'][g] - D['ctl'][g] / 100 * D['eff'][g]) * np.log(1 - D['ctl'][g] / 100)) for g, l in enumerate(ll_ctl)]   # relative to the saturated fit
    row = dict(param=rec['param'], value=rec['value'], cohort_logp=rec['logp'], beta_rescale_log=res.x - lb0, ll_rvd_lt1=ll_rvd[0], ll_rvd_1to4=ll_rvd[1], ll_rvd_5p=ll_rvd[2], ll_ctl_lt1=ll_ctl[0], ll_ctl_1to4=ll_ctl[1], ll_ctl_5p=ll_ctl[2], ll_new=sum(ll_rvd) + sum(ll_ctl))
    for g, nm in enumerate(['lt1', '1to4', '5p']):
        row.update({f'rvd_{nm}': G[g]['rvd'] * 100, f'asym_{nm}': G[g]['asym'] * 100, f'det_{nm}': G[g]['det'] * 100, f'symshare_{nm}': G[g]['sym2w'] / (G[g]['sym2w'] + G[g]['asym'] * (1 - D['dia'][g] / 100)), f'sym_inc_{nm}': G[g]['sym_inc'], f'all_inc_{nm}': G[g]['all_inc']})
    row['inf_ratio_lt1_5p'] = G[0]['det'] / G[2]['det']; row.update({k2: rec['x'][i] for i, k2 in enumerate(NAMES)}); return row


if __name__ == '__main__':
    import multiprocessing as mp, time
    F = [json.loads(l) for l in open(EXPS / '184_india_profile_likelihood_booster_ve/outputs/profile_fits.jsonl')]; t0 = time.time()
    if os.environ.get('ONE'): print(score_fit((0, F[int(os.environ['ONE'])])), time.time() - t0); sys.exit()
    with mp.get_context('spawn').Pool(int(os.environ.get('WORKERS', 8))) as pool: rows = pool.map(score_fit, list(enumerate(F)), chunksize=1)
    T = pd.DataFrame(rows); T.to_csv(HERE / ('outputs/stage1_scores.csv' if SENS == 1.0 else f'outputs/stage1_scores_sens{SENS}.csv'), index=False); print(f'done {time.time() - t0:.0f}s'); print(T[['param', 'value', 'cohort_logp', 'll_new', 'll_rvd_5p', 'll_ctl_5p', 'symshare_5p', 'inf_ratio_lt1_5p']].round(3).to_string())
