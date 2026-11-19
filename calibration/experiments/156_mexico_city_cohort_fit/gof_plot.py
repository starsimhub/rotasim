"""Exp 156 goodness-of-fit figure for the Mexico City cohort fits (datM.Rdata from the Lewnard et al. reanalysis, not verified to be the original Velazquez dataset) (reads outputs/gof_<model>_<prior>.json from gof_one.py; observed quantities from mexico_city_gap_times.csv)."""
import json, pathlib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; D = pd.read_csv(HERE / 'mexico_city_gap_times.csv'); D['start'] = D.age - D.dt
G = {(m, p): json.load(open(HERE / f'outputs/gof_{m}_{p}.json')) for m in ('infnum', 'agebinned') for p in ('prior', 'noprior')}
grid = np.array(G[('infnum', 'prior')]['grid']); L = []; log = lambda s: (print(s), L.append(s))
def km(t, ev, t0=0.0):
    keep = t >= t0; t, ev = t[keep], ev[keep]; ts = np.sort(np.unique(t[ev == 1])); S = 1.0; out = []
    for x in ts: S *= 1 - ((t == x) & (ev == 1)).sum() / (t >= x).sum(); out.append(S)
    return np.r_[t0, ts], np.r_[1.0, out]
wil = lambda k, n: (lambda p, z: ((p + z * z / (2 * n)) / (1 + z * z / n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n), (p + z * z / (2 * n)) / (1 + z * z / n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)))(k / n, 1.96)
fig, ax = plt.subplots(2, 3, figsize=(17, 9.5)); sty = {('prior'): ('C0', '-', 'with literature priors'), ('noprior'): ('C3', '--', 'no priors')}
a = ax[0, 0]; f = D[D.num == 0]; t, S = km(f.age.values, f.infect.values); a.step(t, 1 - S, where='post', color='k', label='observed (Kaplan-Meier)')
for p in ('prior', 'noprior'): a.plot(grid, G[('infnum', p)]['first_cdf'], color=sty[p][0], ls=sty[p][1], label=sty[p][2])
a.set_xlim(0, 731); a.set_xlabel('age (days)'); a.set_ylabel('cumulative probability of first infection'); a.legend(fontsize=8); a.set_title('first infection (timing is the same for infnum and age_binned)')
a = ax[0, 1]; cols = {1: 'C0', 2: 'C2', 3: 'C1'}
for j in (1, 2, 3):
    r = D[(D.num == j) if j < 3 else (D.num >= 3)]; r = r[r.dt >= 60]; t, S = km(r.dt.values, r.infect.values, 60.0); a.step(t, 1 - S, where='post', color=cols[j], lw=1.6, label=f'{j if j < 3 else "3+"} prior (n={len(r)} intervals)')
    for p in ('prior', 'noprior'): a.plot(grid, G[('infnum', p)]['repeat_cdf'][str(j)], color=cols[j], ls=sty[p][1], alpha=0.5 if p == 'noprior' else 1.0, lw=1)
a.set_xlim(60, 600); a.set_xlabel('days since previous infection'); a.set_ylabel('probability of next infection (given >= 60 d)'); a.legend(fontsize=8); a.set_title('repeat infection (step: observed; solid: with priors; dashed: no priors)')
inf = D[D.infect == 1]; a = ax[0, 2]; ords = [0, 1, 2, 3]; obs = [(inf[inf.num == o].D.sum(), (inf.num == o).sum()) if o < 3 else (inf[inf.num >= 3].D.sum(), (inf.num >= 3).sum()) for o in ords]
ph = np.array([k / n for k, n in obs]); ci = np.array([wil(k, n) for k, n in obs]); xs = np.arange(4)
a.errorbar(xs, ph, yerr=[ph - ci[:, 0], ci[:, 1] - ph], fmt='ks', capsize=4, label='observed (Wilson 95% CI)')
for k, (m, p, c, mk, off) in enumerate((('infnum', 'prior', 'C0', 'o', -0.15), ('infnum', 'noprior', 'C3', 'o', -0.05), ('agebinned', 'prior', 'C0', '^', 0.05), ('agebinned', 'noprior', 'C3', '^', 0.15))):
    v = G[(m, p)]['sim_dia_by_order']; a.scatter(xs + off, [v[0], v[1], v[2], np.average(v[3:], weights=[1, 1]) if len(v) > 3 else v[3]], color=c, marker=mk, s=40, zorder=3, label=f'{m}, {"priors" if p == "prior" else "no priors"}')
a.set_xticks(xs); a.set_xticklabels(['1st', '2nd', '3rd', '4th+']); a.set_xlabel('infection order'); a.set_ylabel('P(diarrhea | infection)'); a.set_ylim(0, 0.6); a.legend(fontsize=7); a.set_title('diarrhea by infection order (age_binned has no order term)')
ab = [(0, 182.625), (182.625, 365.25), (365.25, 731.0)]; names = ['<6 m', '6-11 m', '12-23 m']; a = ax[1, 0]
oa = [(inf[(inf.age > lo) & (inf.age <= hi)].D.sum(), ((inf.age > lo) & (inf.age <= hi)).sum()) for lo, hi in ab]; ph = np.array([k / n for k, n in oa]); ci = np.array([wil(k, n) for k, n in oa]); xs = np.arange(3)
a.errorbar(xs, ph, yerr=[ph - ci[:, 0], ci[:, 1] - ph], fmt='ks', capsize=4, label='observed')
for (m, p, c, mk, off) in (('infnum', 'prior', 'C0', 'o', -0.15), ('infnum', 'noprior', 'C3', 'o', -0.05), ('agebinned', 'prior', 'C0', '^', 0.05), ('agebinned', 'noprior', 'C3', '^', 0.15)): a.scatter(xs + off, G[(m, p)]['sim_dia_by_age'], color=c, marker=mk, s=40, zorder=3)
a.set_xticks(xs); a.set_xticklabels(names); a.set_ylabel('P(diarrhea | infection)'); a.set_ylim(0, 0.7); a.set_xlabel('age at infection'); a.set_title('diarrhea by age at infection (circles infnum, triangles age_binned)')
pt = np.array([np.sum(np.clip(np.minimum(D.age, hi) - np.maximum(D.start, lo), 0, None)) for lo, hi in ab]) / 30.4375
oi = np.array([((inf.age > lo) & (inf.age <= hi)).sum() for lo, hi in ab]); od = np.array([inf[(inf.age > lo) & (inf.age <= hi)].D.sum() for lo, hi in ab])
for k, (ttl, o, key) in enumerate((('infections per 100 child-months', oi, 'sim_inf_per100cm'), ('diarrhea episodes per 100 child-months', od, 'sim_dia_per100cm'))):
    a = ax[1, 1 + k]; rate = 100 * o / pt; err = 100 * 1.96 * np.sqrt(np.maximum(o, 1)) / pt; a.errorbar(xs, rate, yerr=err, fmt='ks', capsize=4, label='observed (Poisson 95% CI)')
    for (m, p, c, mk, off) in (('infnum', 'prior', 'C0', 'o', -0.15), ('infnum', 'noprior', 'C3', 'o', -0.05), ('agebinned', 'prior', 'C0', '^', 0.05), ('agebinned', 'noprior', 'C3', '^', 0.15)):
        a.scatter(xs + off, G[(m, p)][key], color=c, marker=mk, s=40, zorder=3)
    a.set_xticks(xs); a.set_xticklabels(names); a.set_xlabel('age'); a.set_ylabel(ttl); a.set_title(ttl + ' by age'); a.legend(fontsize=8)
    log(f'{ttl}: observed {np.round(rate, 2).tolist()} (events {o.tolist()}, child-months {np.round(pt).astype(int).tolist()}); ' + '; '.join(f'{m} {p}: {np.round(G[(m, p)][key], 2).tolist()}' for m in ('infnum', 'agebinned') for p in ('prior', 'noprior')))
log(f'diarrhea fraction by order (observed {[f"{k}/{n}" for k, n in obs]} = {np.round(np.array([k / n for k, n in obs]), 3).tolist()}): ' + '; '.join(f'{m} {p}: {np.round(G[(m, p)]["sim_dia_by_order"][:4], 3).tolist()}' for m in ('infnum', 'agebinned') for p in ('prior', 'noprior')))
log(f'diarrhea fraction by age at infection (observed {[f"{k}/{n}" for k, n in oa]} = {np.round(np.array([k / n for k, n in oa]), 3).tolist()}): ' + '; '.join(f'{m} {p}: {np.round(G[(m, p)]["sim_dia_by_age"], 3).tolist()}' for m in ('infnum', 'agebinned') for p in ('prior', 'noprior')))
log(f'repeat fraction (infections that are 2nd or later): observed {(inf.num >= 1).mean():.3f}; ' + '; '.join(f'{p}: {G[("infnum", p)]["sim_repeat_fraction"]:.3f}' for p in ('prior', 'noprior')))
log('seeds used (highest objective of n seeds): ' + '; '.join(f'{m} {p}: seed {G[(m, p)]["seed"]} of {G[(m, p)]["n_seeds"]}, loglik {G[(m, p)]["loglik"]:.1f}' for m in ('infnum', 'agebinned') for p in ('prior', 'noprior')))
t, S = km(f.age.values, f.infect.values); log('first-infection CDF at 180/365/600 days: observed ' + str([round(1 - float(S[np.searchsorted(t, d_, side="right") - 1]), 3) for d_ in (180, 365, 600)]) + '; model with priors ' + str([round(float(np.interp(d_, grid, G[('infnum', 'prior')]['first_cdf'])), 3) for d_ in (180, 365, 600)]) + '; no priors ' + str([round(float(np.interp(d_, grid, G[('infnum', 'noprior')]['first_cdf'])), 3) for d_ in (180, 365, 600)]))
fig.suptitle('Mexico City cohort (datM.Rdata, Lewnard et al. reanalysis; 200 children): goodness of fit of the infnum and age_binned fits', y=1.0); plt.tight_layout(); plt.savefig(HERE / 'figures/gof_mexico.png', dpi=130, bbox_inches='tight'); (HERE / 'outputs/gof_analysis.txt').write_text('\n'.join(L))
