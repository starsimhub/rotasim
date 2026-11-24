"""VE vs simulated force of infection per site, from exp137 outputs (no new runs). Solid = cohort/surveillance fits, dashed = Hasso hospital-curve fits; band = range across fits and seeds."""
import pathlib, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
d = pd.read_csv(HERE.parent / 'experiments/137_cross_site_foi_gradient/outputs/cross_site_ve.csv')
d['fam'] = np.where(d.grp.str.startswith('hasso'), 'Hasso curve fits', np.where(d.site == 'malawi', 'QEH surveillance fits', 'cohort fits'))
COL = {'bangladesh': '#303A44', 'india': '#F85C02', 'malawi': '#1a9e8a'}; NAME = {'bangladesh': 'Bangladesh', 'india': 'India', 'malawi': 'Malawi'}
fig, ax = plt.subplots(2, 2, figsize=(12.5, 7.4), sharey=True)
for j, (scen, ttl) in enumerate((('none', 'Primary series only'), ('blind', 'With blind 9-month booster'))):
    for site in COL:
        for fam, ls in (('cohort fits', '-'), ('QEH surveillance fits', '-'), ('Hasso curve fits', '--')):
            s = d[(d.site == site) & (d.fam == fam) & (d.scen == scen)]
            if s.empty: continue
            g = s.groupby('foi').agg(ve=('ve', 'median'), lo=('ve', 'min'), hi=('ve', 'max'), age=('med_first', 'median')).reset_index()
            lab = f'{NAME[site]}, {fam}'
            ax[0, j].plot(g.foi, g.ve, ls, color=COL[site], lw=2, label=lab); ax[0, j].fill_between(g.foi, g.lo, g.hi, color=COL[site], alpha=.12 if ls == '-' else .06, lw=0)
            gg = g[g.age <= 36]; ax[1, j].plot(gg.age, gg.ve, ls, color=COL[site], lw=2)
    ax[0, j].set_xscale('log'); ax[0, j].axvline(1, color='k', lw=.8, ls=':'); ax[0, j].set_title(ttl, fontsize=12)
    ax[0, j].set_xlabel('force-of-infection multiplier (1 = each fit\'s own FOI)'); ax[1, j].set_xlabel('median age of first infection, unvaccinated (months)')
    for a in ax[:, j]: a.grid(alpha=.25); a.set_ylim(0, 105)
ax[0, 0].set_ylabel('under-2 symptomatic VE (%)'); ax[1, 0].set_ylabel('under-2 symptomatic VE (%)')
ax[0, 0].annotate('fitted FOI', (1, 4), (1.12, 4), fontsize=9)
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, fontsize=9, frameon=False)
fig.suptitle('Predicted VE across simulated force of infection (coverage 0.85, course take 0.7, natural history fixed)', fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 0.96)); fig.savefig(HERE / 'foi_ve_by_site.png', dpi=150)
print(d.groupby(['site', 'fam']).foi.agg(['min', 'max']))
