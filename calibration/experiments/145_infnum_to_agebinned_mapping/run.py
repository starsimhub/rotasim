"""Exp 145: work backwards from the literature infnum parameters to ballpark age_binned parameters. Literature (AK): susceptibility after 1/2/3 infections 0.61/0.48/0.33 (sigma = [1, .61, .48, .33]),
P(symptomatic | infection) by order 0.30 / 0.28 / 0.18 (4th+ 0.21; the model's 3rd+ shares one value, 0.18 used; 0.21 as a sensitivity), maternal protection ~180 d.
For a grid of forces of infection the cohort ODE (exp101 `simulate_cohort`, unvaccinated, 0-60 m) gives infections by age and order; the implied age_binned weight for an age group is the
infection-weighted mean symptom probability, w_group = sum_k I_k * p_k / sum_k I_k (I_k = infections of order k in the group), and the reinfection share by age is sum_{k>=2} I_k / sum_k I_k.
Fitted age_binned weights (exp102 cohort fits, Bangladesh and India) are shown for comparison at each fit's own FOI (equilibrium FOI of its population model, as exp106 summarize)."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, json, importlib.util
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(EXPS / '101_malawi_maternal_vaccine_interaction'))
import cohort_model_infnum_age_maternal as C


def _imp(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


SIG_LIT = np.array([1.0, 0.61, 0.48, 0.33]); P_LIT = [0.30, 0.28, 0.18]
EDGES = [0, 6, 12, 24, 36, 60]; GROUPS = [('<6m', 0, 6), ('6-11m', 6, 12), ('12plus', 12, 60)]


def infections(foi_day, sigma, p_order, mat_d):
    """-> t (days), hazard-flow array [4, n] of new infections per day per child by prior-infection count j (orders 1, 2, 3, 4+)."""
    cp = C.CohortParams(foi_eq=foi_day, sigma=sigma, mat_mean_duration_days=mat_d, p_symp_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=list(p_order))
    sol = C.simulate_cohort(cp, max_age_months=60.0, n_eval=1500)
    flows = np.array([foi_day * sigma[j] * sum(sol.y[C._block(j, 0, d)] for d in range(C.N_DET)) for j in range(4)])
    return sol.t / 30.4375, flows


def summarize(foi_day, sigma, p_order, mat_d, p4=None):
    t, f = infections(foi_day, sigma, p_order, mat_d); pk = np.array([p_order[0], p_order[1], p_order[2], p_order[2] if p4 is None else p4])
    out = dict(foi_per_year=foi_day * 365.25)
    def integ(lo, hi):
        m = (t >= lo) & (t <= hi); return np.array([np.trapz(f[j][m], t[m]) * 30.4375 for j in range(4)])   # infections per child by order within [lo, hi] months
    out['inf_year1'] = float(integ(0, 12).sum()); out['inf_year2'] = float(integ(12, 24).sum())
    for name, lo, hi in GROUPS:
        I = integ(lo, hi); out[f'w_{name}'] = float((I * pk).sum() / I.sum())
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        I = integ(lo, hi); out[f'reinf_{lo}_{hi}'] = float(I[1:].sum() / I.sum()); out[f'inf_per_child_year_{lo}_{hi}'] = float(I.sum() / ((hi - lo) / 12))
    return out


def fitted_foi():
    """Equilibrium FOI (per day) and fitted age_binned weights for the exp138 age_binned winners (Bangladesh/India cohort) and Malawi infnum+age r2=1.0."""
    X138 = _imp('exp138_run', EXPS / '138_site_ve_distribution/run.py'); PM = X138.PM; R0 = X138.R0; S = X138.SITES; rows = []
    for (site, grp, seed), r in X138.load().items():
        if (site, grp) not in (('bangladesh', 'cohort_bd_free|age_binned'), ('india', 'cohort_tn|age_binned'), ('malawi', 'infnum+age r2=1.0')): continue
        p = R0.make_params(r['bp'], S[site]['birth'], S[site]['death'], 1.0); lay = PM.Layout(S[site]['doses'], '9mo'); sol, vp = PM.simulate(lay, p, 0.0, 0.0, 0.0)
        Y = sol.y[:, -1].reshape(lay.nb, lay.L); blocks = []
        for b in range(lay.n_fine): blocks.append(sum(Y[lay.index[('f', b, d)]] for d in range(b + 1)))
        for c in range(lay.n_coarse): blocks.append(sum(Y[lay.index[('c', c, d)]] for d in (range(lay.n_doses + 1) if (c == 0 and lay.carry_d) else [0])))
        IS = sum(bk[lay.sIS].sum() for bk in blocks); IA = sum(bk[lay.sIA].sum() for bk in blocks); N = sum(bk.sum() for bk in blocks)
        foi = PM.N_CONTACTS * p.base_beta * (IS + 0.1 * IA) / N
        pa = r['spec']['p_age']; rows.append(dict(site=site, grp=grp, seed=seed, foi_day=float(foi), mat=float(p.mat_mean_duration), sigma=[float(x) for x in p.sigma], w=[pa['<6m'], pa['6-11m'], pa['12plus']], om=r['spec']['order_mult']))
    return rows


if __name__ == '__main__':
    res = dict(grid=[], fitted=[])
    for mat in (180.0, 30.0):
        for foi_y in np.exp(np.linspace(np.log(0.2), np.log(8.0), 24)):
            r = summarize(foi_y / 365.25, SIG_LIT, P_LIT, mat); r['mat_d'] = mat; r['p4'] = 'p3'; res['grid'].append(r)
    for foi_y in np.exp(np.linspace(np.log(0.2), np.log(8.0), 24)):
        r = summarize(foi_y / 365.25, SIG_LIT, P_LIT, 180.0, p4=0.21); r['mat_d'] = 180.0; r['p4'] = 0.21; res['grid'].append(r)
    for f in fitted_foi():
        r = summarize(f['foi_day'], SIG_LIT, P_LIT, 180.0); r2 = summarize(f['foi_day'], np.array(f['sigma']), [1.0, 1.0, 1.0], f['mat']); f['lit'] = r
        f['own'] = r2; res['fitted'].append(f)
    (OUT / 'results.json').write_text(json.dumps(res)); print('done', len(res['grid']), len(res['fitted']))
