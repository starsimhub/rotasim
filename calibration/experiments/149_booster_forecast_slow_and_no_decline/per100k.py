"""Exp 149 add-on: booster-attributable cases averted as incidence per 100,000 children aged 0-1 (same ages as the IRV case counts), on common y axes.
Annual cases averted (year t) = vaccine-free cases(t) x (VE with booster - VE primary only)(t) [as exp140/149]; per 100k = that / population ages 0+1 in year t (IRV pop.csv, outputs/pop_ages_0_1.csv) x 1e5.
'Per 100,000 child-years' over a window = total cases averted / total ages-0-1 population-years x 1e5.
Vaccine-free cases: fast = IRV forecast file; slow = 2022 value x (1-0.0145)^(t-2022); none = 2022 value held constant. These are applied to case COUNTS, so the per-capita vaccine-free rate also moves with the population."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E140 = HERE.parent / '140_booster_forecast_rollout_series'
YEARS = list(range(2022, 2051)); ISO = dict(malawi='MWI', bangladesh='BGD', india='IND'); SITES = [('malawi', 'Malawi'), ('bangladesh', 'Bangladesh'), ('india', 'India')]
FC = pd.read_csv(HERE / 'outputs/forecast_scn_smooth_vx_free_cases.csv'); FC.columns = [str(c) for c in FC.columns]
POP = pd.read_csv(HERE / 'outputs/pop_ages_0_1.csv'); pop = {s: np.array([POP[POP.cntry == ISO[s]][str(y)].sum() for y in YEARS]) for s in ISO}
fc_fast = {s: np.array([FC[FC.cntry == ISO[s]][str(y)].sum() for y in YEARS]) for s in ISO}; fc22 = {s: fc_fast[s][0] for s in ISO}
FCS = {'fast': fc_fast, 'slow': {s: fc22[s] * (1 - 0.0145) ** (np.array(YEARS) - 2022) for s in ISO}, 'none': {s: np.full(len(YEARS), fc22[s]) for s in ISO}}
FAM = lambda g: 'Hasso-curve fits' if g.startswith('hasso') else 'cohort / surveillance fits'; FAMS = ('cohort / surveillance fits', 'Hasso-curve fits')


def dves(path, mode):
    RAW = [json.loads(l) for l in open(path)]; burn = {(r['site'], r['grp'], r['seed'], r['mode']): r['inc0'] for r in RAW if r.get('kind') == 'burnin'}; yr = {}
    for r in RAW:
        if r.get('kind') == 'year' and r['mode'] == mode: yr.setdefault((r['site'], r['grp'], r['seed']), {}).setdefault(r['scen'], {})[r['year']] = r['inc_lt2']
    out = []
    for k, d in yr.items():
        U = np.array([d['U'][y] for y in YEARS]); P = np.array([d['P'][y] for y in YEARS]); valid = U >= 0.05 * burn[(*k, mode)]; rec = dict(site=k[0], fam=FAM(k[1]))
        for tb in (2035, 2040):
            B = np.array([d[f'B{tb}'][y] if y >= tb else np.nan for y in YEARS]); rec[tb] = np.where(valid & np.isfinite(B), (1 - B / np.maximum(U, 1e-12)) - (1 - P / np.maximum(U, 1e-12)), np.nan)
        out.append(rec)
    return out


S = {'fast': dves(E140 / 'outputs/raw_results.jsonl', 'B'), 'slow': dves(HERE / 'outputs/raw_slow.jsonl', 'B'), 'none': dves(HERE / 'outputs/raw_none.jsonl', 'A')}
TL = dict(fast='fast forecast (exp140, mode B)', slow='slow -1.45%/yr (mode B)', none='no decline (case counts constant)'); SC = {'malawi': 'C0', 'bangladesh': 'C1', 'india': 'C2'}
fig, ax = plt.subplots(3, 2, figsize=(13, 11), sharex=True, sharey=True); Y = np.array(YEARS); L = ['annual booster-attributable cases averted per 100,000 children aged 0-1 (median over fits; year 2036 / 2045 / 2050 for a 2035 start, 2041 / 2045 / 2050 for a 2040 start), and vaccine-free incidence per 100k in 2022 / 2035 / 2050']
for i, sc in enumerate(('fast', 'slow', 'none')):
    for j, tb in enumerate((2035, 2040)):
        a = ax[i, j]
        for s, sl in SITES:
            for fam, ls in zip(FAMS, ('-', '--')):
                sel = [r for r in S[sc] if r['site'] == s and r['fam'] == fam]
                if not sel: continue
                A = np.array([r[tb] for r in sel]) * FCS[sc][s][None, :] / pop[s][None, :] * 1e5; med = np.nanmedian(A, 0)
                a.plot(Y, med, ls, color=SC[s], label=f'{sl}, {fam}'); a.fill_between(Y, np.nanmin(A, 0), np.nanmax(A, 0), color=SC[s], alpha=0.08)
                y0 = tb + 1; L.append(f'{TL[sc]} | booster {tb} | {sl} | {fam} (n={len(sel)}): {med[YEARS.index(y0)]:.0f} / {med[YEARS.index(2045)]:.0f} / {med[YEARS.index(2050)]:.0f}')
        a.set_title(f'{TL[sc]}, booster from {tb}', fontsize=9); a.grid(alpha=0.25); a.axvline(tb, color='k', lw=0.5, ls=':')
        if j == 0: a.set_ylabel('booster-attributable cases averted\nper 100,000 children aged 0-1 per year')
        if i == 2: a.set_xlabel('year')
ax[0, 0].legend(fontsize=6.5); ax[0, 0].set_xlim(2034, 2050)
fig.suptitle('Annual booster-attributable cases averted per 100,000 children aged 0-1 (common y axis); solid = cohort / surveillance fits, dashed = Hasso-curve fits; band = range across fits', fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.savefig(HERE / 'figures/cases_averted_per100k_over_time.png', dpi=130); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for j, tb in enumerate((2035, 2040)):
    pos = 0; ticks = []; tl = []
    for sc in ('fast', 'slow', 'none'):
        for i, (s, sl) in enumerate(SITES):
            for f, fam in enumerate(FAMS):
                sel = [r for r in S[sc] if r['site'] == s and r['fam'] == fam]
                if not sel: continue
                m = np.array([YEARS.index(y) for y in YEARS if y >= tb]); v = np.array([np.nansum(np.nan_to_num(r[tb][m]) * FCS[sc][s][m]) / pop[s][m].sum() * 1e5 for r in sel]); x = pos + i * 2.2 + f * 0.9
                ax[j].bar(x, np.median(v), width=0.8, color=SC[s], alpha=0.85 if f == 0 else 0.4, hatch=None if f == 0 else '//'); ax[j].errorbar(x, np.median(v), yerr=[[np.median(v) - v.min()], [v.max() - np.median(v)]], color='k', capsize=2, lw=0.8)
                L.append(f'average per 100,000 child-years, {tb}-2050 | {TL[sc]} | {sl} | {fam}: {np.median(v):.0f} (range {v.min():.0f}-{v.max():.0f})')
        ticks.append(pos + 2.2); tl.append(TL[sc].split(' (')[0]); pos += 8
    ax[j].set_xticks(ticks); ax[j].set_xticklabels(tl, fontsize=8); ax[j].set_title(f'booster from {tb}: average cases averted per 100,000 children aged 0-1 per year, {tb}-2050', fontsize=9); ax[j].grid(alpha=0.25, axis='y')
ax[0].set_ylabel('cases averted per 100,000 child-years (ages 0-1)')
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color=SC[s], label=sl) for s, sl in SITES] + [Patch(facecolor='gray', alpha=0.4, hatch='//', label='Hasso-curve fits (hatched)')], fontsize=7)
fig.suptitle('Booster-attributable cases averted per 100,000 child-years (ages 0-1), averaged over the booster years to 2050; common y axis', fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(HERE / 'figures/cases_averted_per100k_average.png', dpi=130); plt.close()
L += ['', 'vaccine-free incidence per 100,000 children aged 0-1 (2022 / 2035 / 2050): ']
for sc in ('fast', 'slow', 'none'):
    for s, sl in SITES: L.append(f'{TL[sc]} | {sl}: ' + ' / '.join(f'{1e5 * FCS[sc][s][YEARS.index(y)] / pop[s][YEARS.index(y)]:.0f}' for y in (2022, 2035, 2050)))
(HERE / 'outputs/per100k.txt').write_text('\n'.join(L)); print('\n'.join(L))


# ---- cumulative cases averted per 100,000 total population (all ages) ----
PT = pd.read_csv(HERE / 'outputs/pop_total_all_ages.csv'); poptot = {s: np.array([PT[PT.cntry == ISO[s]][str(y)].sum() for y in YEARS]) for s in ISO}
L2 = ['', 'cumulative booster-attributable cases averted (ages 0-1 cases) from the booster start to 2050, per 100,000 total population (all ages; denominator = mean total population over the booster years); median [range] over fits']
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for j, tb in enumerate((2035, 2040)):
    pos = 0; ticks = []; tl = []; m = np.array([YEARS.index(y) for y in YEARS if y >= tb])
    for sc in ('fast', 'slow', 'none'):
        for i, (s, sl) in enumerate(SITES):
            for f, fam in enumerate(FAMS):
                sel = [r for r in S[sc] if r['site'] == s and r['fam'] == fam]
                if not sel: continue
                v = np.array([np.nansum(np.nan_to_num(r[tb][m]) * FCS[sc][s][m]) / poptot[s][m].mean() * 1e5 for r in sel]); x = pos + i * 2.2 + f * 0.9
                ax[j].bar(x, np.median(v), width=0.8, color=SC[s], alpha=0.85 if f == 0 else 0.4, hatch=None if f == 0 else '//'); ax[j].errorbar(x, np.median(v), yerr=[[np.median(v) - v.min()], [v.max() - np.median(v)]], color='k', capsize=2, lw=0.8)
                L2.append(f'booster {tb} | {TL[sc]} | {sl} | {fam}: {np.median(v):.0f} [{v.min():.0f}-{v.max():.0f}] per 100,000 population')
        ticks.append(pos + 2.2); tl.append(TL[sc].split(' (')[0]); pos += 8
    ax[j].set_xticks(ticks); ax[j].set_xticklabels(tl, fontsize=8); ax[j].set_title(f'booster from {tb}: cumulative cases averted {tb}-2050', fontsize=9); ax[j].grid(alpha=0.25, axis='y')
ax[0].set_ylabel('cumulative cases averted per 100,000 population (all ages)')
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color=SC[s], label=sl) for s, sl in SITES] + [Patch(facecolor='gray', alpha=0.4, hatch='//', label='Hasso-curve fits (hatched)')], fontsize=7)
fig.suptitle('Cumulative booster-attributable cases averted per 100,000 total population, by burden trajectory; common y axis; bars = median over fits, whiskers = range', fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(HERE / 'figures/cases_averted_cumulative_per100k_population.png', dpi=130); plt.close()
(HERE / 'outputs/per100k.txt').write_text(open(HERE / 'outputs/per100k.txt').read() + '\n'.join(L2)); print('\n'.join(L2))
