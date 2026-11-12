"""Exp 149: booster impact over time under the slow (-1.45%/yr) and no-decline burden trajectories (sites, fits and rollout as exp140), compared with exp140's forecast-following (fast) scenario.
Cases averted by the booster = vaccine-free cases (ages 0-1, IRV 2022 values from scn_smooth_vx_free_cases.csv, carried forward at the scenario rate: -1.45%/yr slow, 0 none; the exp140 forecast itself for 'fast')
x (VE with booster - VE primary only), accumulated from the booster start year; years where unvaccinated incidence has fallen below 5% of 2022 are excluded as in exp140. Slow: mode B (model incidence follows the rate) is the headline, mode A shown for comparison."""
import json, pathlib, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E140 = HERE.parent / '140_booster_forecast_rollout_series'
YEARS = list(range(2022, 2051)); ISO = dict(malawi='MWI', bangladesh='BGD', india='IND'); SITES = [('malawi', 'Malawi'), ('bangladesh', 'Bangladesh'), ('india', 'India')]
FC = pd.read_csv(HERE / 'outputs/forecast_scn_smooth_vx_free_cases.csv'); FC.columns = [str(c) for c in FC.columns]
fc22 = {s: float(FC[FC.cntry == ISO[s]]['2022'].sum()) for s in ISO}; fc_fast = {s: np.array([FC[FC.cntry == ISO[s]][str(y)].sum() for y in YEARS]) for s in ISO}
FAM = lambda g: 'Hasso-curve fits' if g.startswith('hasso') else 'cohort / surveillance fits'; FAMS = ('cohort / surveillance fits', 'Hasso-curve fits')
SC = {'P': ('primary only', 'k'), 'B2035': ('booster 2035', 'C0'), 'B2040': ('booster 2040', 'C3')}


def build(path, fc):
    RAW = [json.loads(l) for l in open(path)]; burn = {(r['site'], r['grp'], r['seed'], r['mode']): r for r in RAW if r.get('kind') == 'burnin'}; yr = {}
    for r in RAW:
        if r.get('kind') == 'year': yr.setdefault((r['site'], r['grp'], r['seed'], r['mode']), {}).setdefault(r['scen'], {})[r['year']] = r
    rows = []
    for k, d in yr.items():
        site, grp, seed, mode = k; inc0 = burn[k]['inc0']; U = np.array([d['U'][y]['inc_lt2'] for y in YEARS]); P = np.array([d['P'][y]['inc_lt2'] for y in YEARS]); valid = U >= 0.05 * inc0
        rec = dict(site=site, grp=grp, seed=seed, mode=mode, fam=FAM(grp), U=U / inc0, VE_P=np.where(valid, 1 - P / np.maximum(U, 1e-12), np.nan), valid=valid)
        for tb in (2035, 2040):
            B = np.full(len(YEARS), np.nan)
            for i, y in enumerate(YEARS):
                if y >= tb: B[i] = d[f'B{tb}'][y]['inc_lt2']
            rec[f'VE_B{tb}'] = np.where(valid & np.isfinite(B), 1 - B / np.maximum(U, 1e-12), np.nan)
            dve = np.where(valid & np.isfinite(B), (1 - B / np.maximum(U, 1e-12)) - (1 - P / np.maximum(U, 1e-12)), np.nan); rec[f'dVE{tb}'] = dve
            rec[f'cum{tb}'] = np.nancumsum(np.where(np.isfinite(dve), dve * fc[site], 0.0))
        rows.append(rec)
    return rows


slow_fc = {s: fc22[s] * (1 - 0.0145) ** (np.array(YEARS) - 2022) for s in ISO}; none_fc = {s: np.full(len(YEARS), fc22[s]) for s in ISO}
S = {'slow B': build(HERE / 'outputs/raw_slow.jsonl', slow_fc), 'none': build(HERE / 'outputs/raw_none.jsonl', none_fc), 'fast B (exp140)': build(E140 / 'outputs/raw_results.jsonl', fc_fast)}
S['slow A'] = [r for r in S['slow B'] if r['mode'] == 'A']; S['slow B'] = [r for r in S['slow B'] if r['mode'] == 'B']; S['fast B (exp140)'] = [r for r in S['fast B (exp140)'] if r['mode'] == 'B']
FCS = {'slow B': slow_fc, 'slow A': slow_fc, 'none': none_fc, 'fast B (exp140)': fc_fast}


def band(sel, key): A = np.array([r[key] for r in sel]); return np.nanmedian(A, 0), np.nanmin(A, 0), np.nanmax(A, 0)


def tfig(name, title, path):
    rows = S[name]; fig, ax = plt.subplots(3, 3, figsize=(16, 11)); Y = np.array(YEARS)
    for i, (s, sl) in enumerate(SITES):
        for fam in FAMS:
            sel = [r for r in rows if r['site'] == s and r['fam'] == fam]
            if not sel: continue
            ls = '-' if fam == FAMS[0] else '--'
            med, lo, hi = band(sel, 'U'); ax[i, 0].plot(Y, med, ls, color='C2', label=f'model unvaccinated, {fam}'); ax[i, 0].fill_between(Y, lo, hi, color='C2', alpha=0.12)
            for sc, (lab, c) in SC.items():
                key = {'P': 'VE_P', 'B2035': 'VE_B2035', 'B2040': 'VE_B2040'}[sc]; med, lo, hi = band(sel, key); ax[i, 1].plot(Y, 100 * med, ls, color=c, label=f'{lab}, {fam}'); ax[i, 1].fill_between(Y, 100 * lo, 100 * hi, color=c, alpha=0.10)
            for tb, c in ((2035, 'C0'), (2040, 'C3')):
                med, lo, hi = band(sel, f'cum{tb}'); ax[i, 2].plot(Y, med / 1e3, ls, color=c, label=f'booster {tb}, {fam}'); ax[i, 2].fill_between(Y, lo / 1e3, hi / 1e3, color=c, alpha=0.10)
        ax[i, 0].plot(Y, FCS[name][s] / FCS[name][s][0], 'k:', lw=2, label='assumed vaccine-free burden')
        for j in range(3): ax[i, j].grid(alpha=0.25); ax[i, j].set_xlim(2022, 2050)
        ax[i, 0].set_ylabel(f'{sl}\nincidence index (2022 = 1)'); ax[i, 1].set_ylabel('<2y symptomatic VE (%)'); ax[i, 2].set_ylabel('cumulative booster-attributable\ncases averted (thousands)')
        for a in ax[i, :2]: a.axvline(2035, color='C0', lw=0.5, ls=':'); a.axvline(2040, color='C3', lw=0.5, ls=':')
    ax[0, 0].set_title('Vaccine-free incidence: model vs assumed burden', fontsize=10); ax[0, 1].set_title('VE with and without booster (median, range across fits)', fontsize=10); ax[0, 2].set_title('Cumulative cases averted by the booster', fontsize=10)
    ax[0, 0].legend(fontsize=6.5); ax[0, 1].legend(fontsize=5.5, ncol=2, loc='lower left'); ax[0, 2].legend(fontsize=6)
    fig.suptitle(title + '\nprimary rollout per the IRV coverage series; booster (blind, 9 months, take 0.85) from 2035 or 2040; course take 0.7; solid = cohort / surveillance fits, dashed = Hasso-curve fits', fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(path, dpi=120); plt.close()


tfig('slow B', 'Slow decline (-1.45%/yr), mode B: transmission falls so unvaccinated incidence follows the rate', HERE / 'figures/booster_over_time_slow_modeB.png')
tfig('none', 'No decline: transmission and burden constant', HERE / 'figures/booster_over_time_no_decline.png')
# comparison of cumulative cases averted by 2050
SCN = [('fast B (exp140)', 'fast (forecast: -7.66%/-4.29%)', 'C1'), ('slow B', 'slow (-1.45%/yr)', 'C0'), ('none', 'no decline', 'C3')]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8)); L = []
for i, (s, sl) in enumerate(SITES):
    pos = 0; ticks = []; tl = []
    for tb in (2035, 2040):
        for k, (nm, lab, c) in enumerate(SCN):
            for f, fam in enumerate(FAMS):
                sel = [r for r in S[nm] if r['site'] == s and r['fam'] == fam]
                if not sel: continue
                v = np.array([r[f'cum{tb}'][-1] for r in sel]) / 1e3; x = pos + k * 2.2 + f * 0.9
                ax[i].bar(x, np.median(v), width=0.8, color=c, alpha=0.85 if f == 0 else 0.4, hatch=None if f == 0 else '//', label=lab if (tb == 2035 and f == 0) else None)
                ax[i].errorbar(x, np.median(v), yerr=[[np.median(v) - v.min()], [v.max() - np.median(v)]], color='k', capsize=2, lw=0.8); ax[i].scatter(np.full(len(v), x), v, s=8, color='k', zorder=3)
                L.append(f'{sl} | booster {tb} | {lab} | {fam} (n={len(v)}): cumulative averted by 2050 {np.median(v):.0f}k (range {v.min():.0f}-{v.max():.0f}k)')
        ticks.append(pos + 2.2); tl.append(f'booster {tb}'); pos += 8
    ax[i].set_xticks(ticks); ax[i].set_xticklabels(tl); ax[i].set_title(sl); ax[i].set_ylabel('cases averted by 2050 (thousands)'); ax[i].grid(alpha=0.25, axis='y')
ax[0].legend(fontsize=7)
fig.suptitle('Cumulative booster-attributable cases averted by 2050 (<2y), by burden trajectory; solid = cohort / surveillance fits, hatched = Hasso-curve fits', fontsize=9)
plt.tight_layout(); plt.savefig(HERE / 'figures/cumulative_cases_averted_by_scenario.png', dpi=130); plt.close()
for nm in ('slow B', 'slow A', 'none', 'fast B (exp140)'):
    L += ['', f'=== {nm.upper()} ===']
    for s, sl in SITES:
        for fam in FAMS:
            sel = [r for r in S[nm] if r['site'] == s and r['fam'] == fam]
            if not sel: continue
            at = lambda key, y: np.array([r[key][YEARS.index(y)] for r in sel]); m = lambda a: 100 * np.nanmedian(a)
            L.append(f'{sl} | {fam} (n={len(sel)}): VE primary 2022/2035/2045 {m(at("VE_P", 2022)):.0f}/{m(at("VE_P", 2035)):.0f}/{m(at("VE_P", 2045)):.0f}; booster-2035 VE 2036/2045 {m(at("VE_B2035", 2036)):.0f}/{m(at("VE_B2035", 2045)):.0f}; booster-2040 VE 2041/2045 {m(at("VE_B2040", 2041)):.0f}/{m(at("VE_B2040", 2045)):.0f}; '
                     f'increment 2036(2035 start) {m(at("dVE2035", 2036)):.0f}, 2041(2040 start) {m(at("dVE2040", 2041)):.0f}, 2050 (2035 start) {m(at("dVE2035", 2050)):.0f}')
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
