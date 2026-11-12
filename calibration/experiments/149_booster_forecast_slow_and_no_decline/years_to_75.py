"""Years until primary-only <2 y symptomatic VE first reaches 75% (no booster), by site and burden trajectory. VE_P(year) = 1 - primary-only / unvaccinated <2 y symptomatic incidence at mid-year (exp140 definition; years where the
unvaccinated incidence is below 5% of its 2022 value are masked). Per fit: first calendar year with VE >= 0.75 (annual resolution, no interpolation); also the year the median-over-fits curve first reaches it. Years counted from 2022 (start
of the projection) and, for Bangladesh, from the 2028 introduction."""
import json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; E140 = HERE.parent / '140_booster_forecast_rollout_series'
YEARS = list(range(2022, 2051)); SITES = ['malawi', 'bangladesh', 'india']
FAM = lambda g: 'Hasso-curve fits' if g.startswith('hasso') else 'cohort / surveillance fits'; FAMS = ('cohort / surveillance fits', 'Hasso-curve fits')


def curves(path, mode):
    raw = [json.loads(l) for l in open(path)]; burn = {(r['site'], r['grp'], r['seed'], r['mode']): r['inc0'] for r in raw if r.get('kind') == 'burnin'}; yr = {}
    for r in raw:
        if r.get('kind') == 'year' and r['mode'] == mode and r['scen'] in ('U', 'P'): yr.setdefault((r['site'], r['grp'], r['seed']), {}).setdefault(r['scen'], {})[r['year']] = r['inc_lt2']
    out = []
    for k, d in yr.items():
        inc0 = burn[(*k, mode)]; U = np.array([d['U'][y] for y in YEARS]); P = np.array([d['P'][y] for y in YEARS]); valid = U >= 0.05 * inc0
        out.append((k, np.where(valid, 1 - P / np.maximum(U, 1e-12), np.nan)))
    return out


SCEN = [('fast forecast (exp140, mode B)', E140 / 'outputs/raw_results.jsonl', 'B'), ('slow -1.45%/yr (mode B)', HERE / 'outputs/raw_slow.jsonl', 'B'), ('no decline', HERE / 'outputs/raw_none.jsonl', 'A')]
L = ['first calendar year primary-only VE >= 75% (years from 2022 in brackets; Bangladesh also years from the 2028 introduction); per-fit range, number of fits that reach it by 2050, and the median-curve year']
for nm, path, mode in SCEN:
    L += ['', f'=== {nm} ===']; C = curves(path, mode)
    for s in SITES:
        for fam in FAMS:
            sel = [(k, v) for k, v in C if k[0] == s and FAM(k[1]) == fam]
            if not sel: continue
            first = []
            for k, v in sel:
                hit = np.where(v >= 0.75)[0]; first.append(YEARS[hit[0]] if len(hit) else None)
            reached = [y for y in first if y is not None]; med = np.nanmedian(np.array([v for _, v in sel]), 0); hm = np.where(med >= 0.75)[0]; my = YEARS[hm[0]] if len(hm) else None
            mx = np.nanmax(np.array([v for _, v in sel]), 0)
            txt = (f'{len(reached)}/{len(sel)} fits reach 75% by 2050' + (f'; first year per fit {min(reached)}-{max(reached)} (median {int(np.median(reached))}), i.e. {min(reached) - 2022}-{max(reached) - 2022} years from 2022' + (f' ({min(reached) - 2028}-{max(reached) - 2028} from 2028)' if s == 'bangladesh' else '') if reached else '') +
                   f'; median-curve year {my if my else "never"}' + (f' ({my - 2022} y)' if my else '') + f'; highest VE any fit in 2050 {100 * np.nanmax(mx[-5:]):.0f}%, median curve 2050 {100 * med[-1]:.0f}%')
            L.append(f'{s:10s} | {fam:27s} | {txt}')
(HERE / 'outputs/years_to_75.txt').write_text('\n'.join(L)); print('\n'.join(L))
