"""Exp 142: (1) reduction in all-infection incidence vs symptomatic incidence (<2 y) after vaccine introduction, to ask whether the model's symptomatic VE needs a symptom-blocking
vaccine effect (the model has none: the vaccine only reduces susceptibility via course take, and symptom probability depends on age and infection order). (2) simulated age distribution of
infections before introduction and ~5 y after. Fits and site settings as exp138 (all of its fits). Start from each fit's unvaccinated steady state (60 y, FOI constant, no secular decline),
introduce the 2/3-dose primary series at coverage 0.85 (and in a second scenario also the blind 9-month booster, take 0.85, MCV1 coverage) and integrate 6 y; the unvaccinated counterfactual
is integrated alongside. Common take 0.7 and each fit's fitted take. Snapshots every 0.5 y. Resumable; WORKERS env; BLAS pinned to 1."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, time, importlib.util
import numpy as np
import multiprocessing as mp
from scipy.integrate import solve_ivp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)


def _imp(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


X138 = _imp('exp138_run', EXPS / '138_site_ve_distribution/run.py'); PM = X138.PM; R0 = X138.R0; SITES = X138.SITES
COV = 0.85; BT = 0.85; YEARS = 6.0; TEVAL = np.arange(0.5, YEARS + 1e-9, 0.5) * 365.25


def bins(y, vp, spec):
    """Per-bin (fine bins, then coarse bins) population and per-capita infection / symptomatic incidence (per day), dose-collapsed."""
    lay, p = vp.lay, vp.p; Y = y.reshape(lay.nb, lay.L); blocks, labels, widths = [], [], []
    for b in range(lay.n_fine):
        blocks.append(sum(Y[lay.index[('f', b, d)]] for d in range(b + 1))); labels.append(lay.fine_labels[b]); widths.append(lay.fine_widths[b] / PM.MONTH_DAYS)
    for c in range(lay.n_coarse):
        ds = range(lay.n_doses + 1) if (c == 0 and lay.carry_d) else [0]
        blocks.append(sum(Y[lay.index[('c', c, d)]] for d in ds)); labels.append(lay.coarse_labels[c])
        widths.append(lay.coarse_widths[c] / PM.MONTH_DAYS if lay.coarse_widths[c] is not None else None)
    IS_t = sum(bk[lay.sIS].sum() for bk in blocks); IA_t = sum(bk[lay.sIA].sum() for bk in blocks); N_t = sum(bk.sum() for bk in blocks)
    foi = PM.N_CONTACTS * p.base_beta * (IS_t + 0.1 * IA_t) / N_t
    n, ia, isy = [], [], []
    for lab, bk in zip(labels, blocks):
        n_a = bk.sum(); inc = foi * p.sigma * bk[lay.sS] / n_a
        n.append(float(n_a)); ia.append(float(inc.sum())); isy.append(float((inc * PM.p_symp_matrix(PM.age_group(lab), spec)).sum()))
    return dict(labels=labels, widths=widths, n=n, inf=ia, symp=isy)


def _run(task):
    site, grp, seed, tmode, scen, ridge = task; S = SITES[site]
    p = R0.make_params(ridge['bp'], S['birth'], S['death'], 1.0); lay = PM.Layout(S['doses'], '9mo'); nd = lay.n_doses
    T = 0.7 if tmode == 'common' else ridge['T']
    rec = dict(site=site, grp=grp, seed=seed, tmode=tmode, scen=scen, T=T, T_src=ridge['T_src'] if tmode == 'fitted' else 'common')
    vp0 = PM.VaxCfg(lay, p, 0.0, 0.0, 0.0)
    y0 = solve_ivp(PM.rhs, (0, 60 * 365.25), PM.initial_state(lay), args=(vp0,), method='BDF', t_eval=[60 * 365.25], rtol=1e-8, atol=1e-6, max_step=10.0).y[:, -1]
    if scen == 'unvax': vp = vp0
    else:
        pU = PM.course_to_per_dose(T, R0.M_FIX, p.mat_mean_duration, S['doses'])
        if pU is None: rec['infeasible'] = True; return rec
        boost = scen == 'boost'
        vp = PM.VaxCfg(lay, p, pU, R0.M_FIX * pU, COV, pb=BT if boost else 0.0, pMb=R0.M_FIX * BT if boost else 0.0, booster_coverage=X138.bcov_vec('blind', nd, S['mcv1']) if boost else 0.0)
    sol = solve_ivp(PM.rhs, (0, YEARS * 365.25), y0, args=(vp,), method='BDF', t_eval=TEVAL, rtol=1e-8, atol=1e-6, max_step=10.0)
    rec['pre'] = bins(y0, vp0, ridge['spec']); rec['t_years'] = (TEVAL / 365.25).tolist()
    rec['post'] = [bins(sol.y[:, i], vp, ridge['spec']) for i in range(sol.y.shape[1])]
    return rec


def key(d): return (d['site'], d['grp'], d['seed'], d['tmode'], d['scen'])


if __name__ == '__main__':
    raw = OUT / 'raw_results.jsonl'; Rg = X138.load(); tasks = []
    for (s, g, sd), r in Rg.items():
        tasks.append((s, g, sd, 'common', 'unvax', r))
        for tm in ('common', 'fitted'):
            for sc in ('primary', 'boost'): tasks.append((s, g, sd, tm, sc, r))
    done = {key(json.loads(l)) for l in raw.open()} if raw.exists() else set()
    todo = [t for t in tasks if t[:5] not in done]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} done; running {len(todo)}', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(processes=int(os.environ.get('WORKERS', mp.cpu_count()))) as pool, raw.open('a') as f:
        for res in pool.imap_unordered(_run, todo, chunksize=1):
            f.write(json.dumps(res) + '\n'); f.flush()
    print(f'Done in {time.time() - t0:.0f}s')
