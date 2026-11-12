"""Exp 143: relative susceptibility to SYMPTOMATIC rotavirus by infection number and age for the winning age-binned fits: sigma_k x P(symptomatic | age group, order k).
sigma = [1, s1, s1*r2, s1*r2*r3] for the 1st, 2nd, 3rd and 4th+ infection (ode_model.sigma_from_params); P(symp) = age weight x order multiplier (pop_model_hist.p_symp_matrix).
Fits as exp138: Bangladesh cohort age_binned (exp102 free take), India cohort age_binned (exp102 TN), plus Malawi infnum+age r2=1.0 (exp116) as the Malawi winner with age terms.
Maternal protection (which lowers infant susceptibility separately from sigma) is NOT included."""
import importlib.util, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location('exp138_run', HERE.parent / '138_site_ve_distribution/run.py'); X = importlib.util.module_from_spec(s); s.loader.exec_module(X)
R = X.load(); AG = ['<6m', '6-11m', '12plus']; AL = ['<6 m', '6-11 m', '12+ m']
PANELS = [('bangladesh', 'cohort_bd_free|age_binned', 'Bangladesh: cohort age_binned (6 seeds)'), ('india', 'cohort_tn|age_binned', 'India: cohort age_binned (6 seeds)'),
          ('malawi', 'infnum+age r2=1.0', 'Malawi: infnum+age, r2 = 1.0 (3 seeds)')]
rows = []
for (site, grp, seed), r in R.items():
    if (site, grp) not in [(a, b) for a, b, _ in PANELS]: continue
    bp = r['bp']; s1 = bp['sus_after_1']; sig = np.array([1.0, s1, s1 * bp['sus_r2'], s1 * bp['sus_r2'] * bp['sus_r3']])
    pa, om = r['spec']['p_age'], r['spec']['order_mult']; omv = np.array([om[0], om[1], om[2], om[2]])
    for k in range(4):
        for a, al in zip(AG, AL): rows.append(dict(site=site, grp=grp, seed=seed, infection=['1st', '2nd', '3rd', '4th+'][k], age=al, sigma=sig[k], p_symp=pa[a] * omv[k], rel_symp_susc=sig[k] * pa[a] * omv[k]))
D = pd.DataFrame(rows); D.to_csv(HERE / 'outputs/symptomatic_susceptibility.csv', index=False)
INF = ['1st', '2nd', '3rd', '4th+']; COL = ['C0', 'C1', 'C2']
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True); L = []
for a, (site, grp, title) in zip(ax, PANELS):
    d = D[(D.site == site) & (D.grp == grp)]; w = 0.26
    for j, al in enumerate(AL):
        q = d[d.age == al]; med = [q[q.infection == i].rel_symp_susc.median() for i in INF]; x = np.arange(4) + (j - 1) * w
        a.bar(x, med, w, color=COL[j], alpha=0.75, label=al)
        for i, inf in enumerate(INF): a.scatter(np.full((q.infection == inf).sum(), x[i]) + np.random.default_rng(0).uniform(-0.05, 0.05, (q.infection == inf).sum()), q[q.infection == inf].rel_symp_susc, color='k', s=8, zorder=3)
        L.append(f'{title} | age {al}: ' + ', '.join(f"{inf} {m:.3f}" for inf, m in zip(INF, med)))
    a.set_xticks(range(4)); a.set_xticklabels(['1st infection', '2nd', '3rd', '4th+']); a.set_title(title, fontsize=10); a.grid(alpha=0.25, axis='y')
ax[0].set_ylabel('susceptibility x P(symptomatic | infection)\n(1st infection = 1 x age weight)'); ax[0].legend(title='age at infection', fontsize=8)
fig.suptitle('Relative susceptibility to symptomatic rotavirus by infection number and age. Bars: median over seeds; dots: individual seeds. Maternal protection not included.', fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(HERE / 'figures/symptomatic_susceptibility_by_order_age.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
d = D.groupby(['site', 'infection']).sigma.agg(['min', 'median', 'max']).round(3); print(d.to_string())
