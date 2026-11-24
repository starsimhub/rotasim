"""Exp 163 figures and tables from outputs/results.jsonl"""
import json, pathlib, collections
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / 'outputs'; FIG = HERE / 'figures'; FIG.mkdir(exist_ok=True)
PRIMARY = dict(india='T0.6', bangladesh='T0.6', malawi='T0.6')
recs = [json.loads(l) for l in open(OUT / 'results.jsonl')]
COL = {'cohort_tn|age_binned': '#1b6ca8', 'cohort_bd|age_binned': '#1b6ca8', 'cohort_bd|infnum': '#2a9d8f', 'hasso_its|agebinned': '#1b6ca8', 'hasso_its|infnum': '#2a9d8f', 'hasso161_free|infnum': '#d1495b'}
WIN = ['0-6', '6-12', '12-18', '18-24', '24-36', '36-60', '60-120']; MID = [3, 9, 15, 21, 30, 48, 90]
nanmed = lambda a: np.nanmedian(np.array(a, float), axis=0)


def groups(site, tag):
    d = collections.defaultdict(list)
    for r in recs:
        if r['site'] == site and r['tag'] == tag and r['feasible']: d[r['group']].append(r)
    return d


rows = []
for site in ('india', 'bangladesh', 'malawi'):
    g = groups(site, PRIMARY[site]); fig, ax = plt.subplots(2, 2, figsize=(13, 9)); mm = np.arange(0, 121)
    for grp, rs in g.items():
        c = COL[grp]; lab = f'{grp} (n={len(rs)})'
        # A window VE per birth (o), b1 (x), b2 (+)
        for key, mk, ls in (('ve_det', 'o', '-'), ('ve_det_b1', 'x', '--'), ('ve_det_b2', '+', ':')):
            y = np.array([[r['measures']['windows'][w][key] for w in WIN] for r in rs], float)
            ax[0, 0].plot(MID, np.nanmedian(y, 0), ls=ls, marker=mk, color=c, label=lab if key == 've_det' else None)
        # B cumulative VE
        for key, ls in (('cum_ve_det', '-'), ('cum_ve_all', '--')):
            y = np.array([r['curves'][key] for r in rs], float)
            ax[0, 1].plot(mm, np.nanmedian(y, 0), color=c, ls=ls, label=f'{grp}: {"symptomatic" if "det" in key else "all infections"}')
        # C net averted
        y = np.array([r['curves']['net_det_per100'] for r in rs], float); ax[1, 0].plot(mm, np.median(y, 0), color=c, label=lab)
        for r in rs: ax[1, 0].plot(mm, r['curves']['net_det_per100'], color=c, alpha=0.15, lw=0.8)
        # D ever infected + incidence
        ye = np.array([r['curves']['ever_u'] for r in rs], float); ax[1, 1].plot(mm, np.median(ye, 0), color=c, label=lab)
        yi = np.array([r['curves']['inc_u_det_per100_per_month'] for r in rs], float); ax[1, 1].plot(mm, np.median(yi, 0) / 10, color=c, ls=':')
        for r in rs:
            m = r['measures']; rows.append(dict(site=site, tag=r['tag'], group=grp, seed=r['seed'], pU=r['pU'], foi=r['foi'], mat=r['mat_mean_d'],
                                                 **{f'win_{w}': m['windows'][w]['ve_det'] for w in WIN}, **{f'b1_{w}': m['windows'][w]['ve_det_b1'] for w in WIN}, **{f'b2_{w}': m['windows'][w]['ve_det_b2'] for w in WIN},
                                                 **{f'cum_det_{t}': m['cum'][str(t)]['det'] for t in (6, 12, 24, 36, 60, 120)}, **{f'cum_all_{t}': m['cum'][str(t)]['all'] for t in (12, 24, 60)},
                                                 net_det_peak=m['avert']['det']['peak_per100'], net_det_peak_age=m['avert']['det']['peak_age_m'], net_det_120=m['avert']['det']['final_per100'], net_det_retained=m['avert']['det']['retained'],
                                                 net_all_peak=m['avert']['all']['peak_per100'], net_all_120=m['avert']['all']['final_per100'], unvax_cum_det_60=m['avert']['det']['cu60_per100']))
    ax[0, 0].set(title='A. VE by age window: per birth (o, solid),\nper susceptible person-time b1 (x, dashed), risk among susceptible at start b2 (+, dotted)', xlabel='age (months, window midpoint)', ylabel='VE (detected symptomatic)')
    ax[0, 0].axhline(0, c='grey', lw=0.5); ax[0, 0].legend(fontsize=7); ax[0, 0].set_ylim(-0.4, 1.0)
    ax[0, 1].set(title='B. Cumulative VE to age t (symptomatic solid, all infections dashed)', xlabel='age (months)', ylabel='1 - C_v(t)/C_u(t)'); ax[0, 1].axhline(0, c='grey', lw=0.5); ax[0, 1].set_ylim(-0.4, 1.0); ax[0, 1].legend(fontsize=6)
    ax[1, 0].set(title='C. Net symptomatic cases averted per 100 births (C_u - C_v)', xlabel='age (months)', ylabel='per 100 births'); ax[1, 0].legend(fontsize=7)
    ax[1, 1].set(title='D. Unvaccinated arm: fraction ever naturally infected (solid);\nsymptomatic incidence per 100 births per month / 10 (dotted)', xlabel='age (months)', ylabel='fraction / scaled incidence'); ax[1, 1].set_xlim(0, 60); ax[1, 1].legend(fontsize=7)
    for a in ax.ravel(): a.tick_params(labelsize=8); a.title.set_fontsize(8.5)
    fig.suptitle(f'Exp 163 {site}: counterfactual VE (cohort model, same FOI both arms, primary scenario {PRIMARY[site]})', fontsize=11); fig.tight_layout(); fig.savefig(FIG / f'cf_ve_{site}.png', dpi=130); plt.close(fig)

import csv
with open(OUT / 'summary_primary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
# aggregated medians (min-max) across seeds, all tags
agg = []
for key in sorted({(r['site'], r['tag'], r['group']) for r in recs}):
    rs = [r for r in recs if (r['site'], r['tag'], r['group']) == key]; feas = [r for r in rs if r['feasible']]
    line = dict(site=key[0], tag=key[1], group=key[2], n=len(rs), feasible=len(feas))
    if feas:
        for lab, f_ in (('win', lambda m, w: m['windows'][w]['ve_det']), ('b1', lambda m, w: m['windows'][w]['ve_det_b1']), ('b2', lambda m, w: m['windows'][w]['ve_det_b2'])):
            for wn in WIN:
                v = [f_(r['measures'], wn) for r in feas]; line[f'{lab}_{wn}'] = f'{np.nanmedian(v):.2f} ({np.nanmin(v):.2f} to {np.nanmax(v):.2f})' if np.isfinite(v).any() else 'nan'
        for t in (6, 12, 24, 36, 60, 120):
            v = [r['measures']['cum'][str(t)]['det'] for r in feas]; line[f'cum_det_{t}'] = f'{np.median(v):.2f} ({np.min(v):.2f} to {np.max(v):.2f})'
        for k in ('peak_per100', 'peak_age_m', 'final_per100', 'retained', 'cu60_per100'):
            v = [r['measures']['avert']['det'][k] for r in feas]; line[f'det_{k}'] = f'{np.nanmedian(v):.2f} ({np.nanmin(v):.2f} to {np.nanmax(v):.2f})'
        for lab, k in (('all_peak', 'peak_per100'), ('all_final', 'final_per100')):
            v = [r['measures']['avert']['all'][k] for r in feas]; line[lab] = f'{np.median(v):.1f}'
        for t in (12, 24, 60):
            v = [r['measures']['cum'][str(t)]['all'] for r in feas]; line[f'cum_all_{t}'] = f'{np.median(v):.2f}'
            v = [r['measures']['cum'][str(t)]['sev'] for r in feas]; line[f'cum_sev_{t}_ext'] = f'{np.median(v):.2f}'
        line['pU'] = f'{np.median([r["pU"] for r in feas]):.2f}'; line['foi_per_day'] = f'{np.median([r["foi"] for r in feas]):.4f}'; line['mat_d'] = f'{np.median([r["mat_mean_d"] for r in feas]):.0f}'
        line['ever_inf_u_by_12m'] = f'{np.median([r["curves"]["ever_u"][12] for r in feas]):.2f}'; line['ever_inf_u_by_24m'] = f'{np.median([r["curves"]["ever_u"][24] for r in feas]):.2f}'
    agg.append(line)
cols = sorted({k for l in agg for k in l}, key=lambda k: (k not in ('site', 'tag', 'group', 'n', 'feasible'), k))
with open(OUT / 'summary_all.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(agg)
print('written', len(rows), len(agg))
