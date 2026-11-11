"""Exp 140 (exp139 with the actual primary rollout series from the IRV WUENIC ROTAC file): <2 y symptomatic VE and booster impact over time, 2022-2050, Malawi / Bangladesh / India, booster from 2035 or 2040.
Mode A: base_beta falls at the group-median annual rate of the IRV vaccine-free burden scenario. Mode B: base_beta falls exponentially at the constant rate fitted so the unvaccinated model's <2 y symptomatic incidence follows that annual rate.
Absolute cases averted = forecast vaccine-free cases (scn_smooth_vx_free_cases.csv, ages 0-1) x (VE with booster - VE primary only), mode B only (model incidence follows the forecast there)."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
FC = pd.read_csv(HERE / 'outputs/forecast_scn_smooth_vx_free_cases.csv'); FC.columns = [str(c) for c in FC.columns]
YEARS = list(range(2022, 2051)); ISO = dict(malawi='MWI', bangladesh='BGD', india='IND')
fc = {s: np.array([FC[FC.cntry == ISO[s]][str(y)].sum() for y in YEARS]) for s in ISO}
FAM = lambda g: 'Hasso-curve fits' if g.startswith('hasso') else 'cohort / surveillance fits'
FCOL = {'cohort / surveillance fits': '-', 'Hasso-curve fits': '--'}
SC = {'P': ('primary only', 'k'), 'B2035': ('booster 2035', 'C0'), 'B2040': ('booster 2040', 'C3')}
burn = {(r['site'], r['grp'], r['seed'], r['mode']): r for r in RAW if r.get('kind') == 'burnin'}
yr = {}
for r in RAW:
    if r.get('kind') == 'year': yr.setdefault((r['site'], r['grp'], r['seed'], r['mode']), {}).setdefault(r['scen'], {})[r['year']] = r
rows = []
for k, d in yr.items():
    site, grp, seed, mode = k; inc0 = burn[k]['inc0']
    U = np.array([d['U'][y]['inc_lt2'] for y in YEARS]); mf = np.array([d['U'][y]['med_first'] for y in YEARS])
    P = np.array([d['P'][y]['inc_lt2'] for y in YEARS])
    valid = U >= 0.05 * inc0
    rec = dict(site=site, grp=grp, seed=seed, mode=mode, fam=FAM(grp), U=U / inc0, mf=mf, valid=valid, VE_P=np.where(valid, 1 - P / np.maximum(U, 1e-12), np.nan), P=P, Uraw=U)
    for tb in (2035, 2040):
        B = np.full(len(YEARS), np.nan); 
        for i, y in enumerate(YEARS):
            if y >= tb: B[i] = d[f'B{tb}'][y]['inc_lt2']
        rec[f'VE_B{tb}'] = np.where(valid & np.isfinite(B), 1 - B / np.maximum(U, 1e-12), np.nan); rec[f'B{tb}'] = B
        dve = np.where(valid & np.isfinite(B), (1 - B / np.maximum(U, 1e-12)) - (1 - P / np.maximum(U, 1e-12)), np.nan)
        rec[f'dVE{tb}'] = dve
        # cumulative booster-attributable cases averted (forecast cases x change in VE), years with a valid ratio
        rec[f'cum{tb}'] = np.nancumsum(np.where(np.isfinite(dve), dve * fc[site], 0.0))
    rec['last_valid'] = int(np.array(YEARS)[valid].max()) if valid.any() else None
    rows.append(rec)
SITES = [('malawi', 'Malawi (-4.29%/yr)'), ('bangladesh', 'Bangladesh (-7.66%/yr)'), ('india', 'India (-7.66%/yr)')]
FAMS = ('cohort / surveillance fits', 'Hasso-curve fits')


def band(sel, key):
    A = np.array([r[key] for r in sel]); return np.nanmedian(A, 0), np.nanmin(A, 0), np.nanmax(A, 0)


def figure(mode, path):
    fig, ax = plt.subplots(3, 4, figsize=(21, 11.5)); Y = np.array(YEARS)
    for i, (s, sl) in enumerate(SITES):
        for fam in FAMS:
            sel = [r for r in rows if r['site'] == s and r['mode'] == mode and r['fam'] == fam]
            if not sel: continue
            ls = FCOL[fam]
            med, lo, hi = band(sel, 'U'); ax[i, 0].plot(Y, med, ls, color='C2', label=f'model, unvaccinated, {fam}'); ax[i, 0].fill_between(Y, lo, hi, color='C2', alpha=0.12)
            for sc, (lab, c) in SC.items():
                key = {'P': 'VE_P', 'B2035': 'VE_B2035', 'B2040': 'VE_B2040'}[sc]; med, lo, hi = band(sel, key)
                ax[i, 1].plot(Y, 100 * med, ls, color=c, label=f'{lab}, {fam}' if True else None); ax[i, 1].fill_between(Y, 100 * lo, 100 * hi, color=c, alpha=0.10)
            for tb, c in ((2035, 'C0'), (2040, 'C3')):
                med, lo, hi = band(sel, f'dVE{tb}'); ax[i, 2].plot(Y, 100 * med, ls, color=c); ax[i, 2].fill_between(Y, 100 * lo, 100 * hi, color=c, alpha=0.10)
                if mode == 'B':
                    med, lo, hi = band(sel, f'cum{tb}'); ax[i, 3].plot(Y, med / 1e3, ls, color=c, label=f'booster {tb}, {fam}'); ax[i, 3].fill_between(Y, lo / 1e3, hi / 1e3, color=c, alpha=0.10)
        ax[i, 0].plot(Y, fc[s] / fc[s][0], 'k:', lw=2, label='IRV vaccine-free forecast (annual-rate scenario)')
        for j in range(4): ax[i, j].grid(alpha=0.25); ax[i, j].set_xlim(2022, 2050)
        ax[i, 0].set_ylabel(f'{sl}\nincidence index (2022 = 1)'); ax[i, 1].set_ylabel('<2y symptomatic VE (%)'); ax[i, 2].set_ylabel('booster increment (points)')
        ax[i, 3].set_ylabel('cumulative booster-attributable\ncases averted (thousands)')
        if mode == 'A': ax[i, 3].text(0.5, 0.5, 'not shown: model incidence falls below\nthe forecast in mode A', transform=ax[i, 3].transAxes, ha='center', fontsize=8, color='gray')
        for a in ax[i, :2]: a.axvline(2035, color='C0', lw=0.5, ls=':'); a.axvline(2040, color='C3', lw=0.5, ls=':')
    ax[0, 0].set_title('Vaccine-free incidence: model vs forecast', fontsize=10); ax[0, 1].set_title('VE with and without booster (median, range across fits)', fontsize=10)
    ax[0, 2].set_title('Booster increment (booster minus primary only)', fontsize=10); ax[0, 3].set_title('Cumulative cases averted by the booster (forecast cases x change in VE)', fontsize=10)
    ax[0, 0].legend(fontsize=6.5); ax[0, 1].legend(fontsize=5.5, ncol=2, loc='lower left'); ax[0, 3].legend(fontsize=6) if mode == 'B' else None
    ttl = {'A': 'Mode A: base_beta falls at the forecast annual rate (applied to transmissibility)', 'B': 'Mode B: base_beta falls so the unvaccinated incidence follows the forecast annual rate'}[mode]
    fig.suptitle(f'{ttl}; primary rollout per the IRV coverage series (Malawi 2012, India ramp 2016-22, Bangladesh 2028);\nbooster (blind, 9 months, take 0.85) from 2035 or 2040; course take 0.7; solid = cohort / surveillance fits, dashed = Hasso-curve fits; VE shown while unvaccinated incidence >= 5% of 2022', fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.97)); plt.savefig(path, dpi=120); plt.close()


for m in 'AB': figure(m, HERE / f'figures/booster_over_time_mode{m}.png')
# cumulative by 2050, mode B
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), sharey=False); L = []
for i, (s, sl) in enumerate(SITES):
    for k, tb in enumerate((2035, 2040)):
        for f, fam in enumerate(FAMS):
            sel = [r for r in rows if r['site'] == s and r['mode'] == 'B' and r['fam'] == fam]
            if not sel: continue
            v = np.array([r[f'cum{tb}'][-1] for r in sel]) / 1e3; x = k * 2.6 + f * 1.0
            ax[i].bar(x, np.median(v), width=0.9, color='C0' if tb == 2035 else 'C3', alpha=0.35 if f else 0.8, hatch='//' if f else None)
            ax[i].errorbar(x, np.median(v), yerr=[[np.median(v) - v.min()], [v.max() - np.median(v)]], color='k', capsize=3, lw=1)
            ax[i].scatter(np.full(len(v), x), v, s=10, color='k', zorder=3)
            L.append(f'{sl} | booster {tb} | {fam} (n={len(v)}): cumulative averted by 2050 {np.median(v):.0f}k (range {v.min():.0f}-{v.max():.0f}k); forecast vx-free cases {tb}-2050: {fc[s][[y >= tb for y in YEARS]].sum() / 1e3:.0f}k')
    ax[i].set_xticks([0.5, 3.1]); ax[i].set_xticklabels(['booster 2035', 'booster 2040']); ax[i].set_title(sl, fontsize=10); ax[i].set_ylabel('cases averted by 2050 (thousands)'); ax[i].grid(alpha=0.25, axis='y')
fig.suptitle('Mode B: cumulative booster-attributable cases averted by 2050 (<2y, forecast cases x change in VE); solid = cohort / surveillance fits, hatched = Hasso-curve fits', fontsize=9)
plt.tight_layout(); plt.savefig(HERE / 'figures/cumulative_cases_averted_2050.png', dpi=130); plt.close()
# text summary
for m in 'AB':
    L += ['', f'=== MODE {m} ===']
    for s, sl in SITES:
        for fam in FAMS:
            sel = [r for r in rows if r['site'] == s and r['mode'] == m and r['fam'] == fam]
            if not sel: continue
            def at(key, y): return np.array([r[key][YEARS.index(y)] for r in sel])
            lv = [r['last_valid'] for r in sel]
            L.append(f'{sl} | {fam} (n={len(sel)}): VE primary 2022/2035/2045 median {100 * np.nanmedian(at("VE_P", 2022)):.0f}/{100 * np.nanmedian(at("VE_P", 2035)):.0f}/{100 * np.nanmedian(at("VE_P", 2045)):.0f}; '
                     f'booster-2035 VE 2036/2045 {100 * np.nanmedian(at("VE_B2035", 2036)):.0f}/{100 * np.nanmedian(at("VE_B2035", 2045)):.0f}; booster-2040 VE 2041/2045 {100 * np.nanmedian(at("VE_B2040", 2041)):.0f}/{100 * np.nanmedian(at("VE_B2040", 2045)):.0f}; '
                     f'increment 2036(2035 start) {100 * np.nanmedian(at("dVE2035", 2036)):.0f}, 2041(2040 start) {100 * np.nanmedian(at("dVE2040", 2041)):.0f}; '
                     f'median first infection 2022/2035/2050 {np.nanmedian(at("mf", 2022)):.1f}/{np.nanmedian(at("mf", 2035)):.1f}/{np.nanmedian(at("mf", 2050)):.1f}; last year with U>=5% of 2022: median {np.median(lv):.0f} (range {min(lv)}-{max(lv)}); incidence index 2035/2050 {np.nanmedian(at("U", 2035)):.2f}/{np.nanmedian(at("U", 2050)):.2f} (forecast {fc[s][YEARS.index(2035)] / fc[s][0]:.2f}/{fc[s][-1] / fc[s][0]:.2f})')
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
