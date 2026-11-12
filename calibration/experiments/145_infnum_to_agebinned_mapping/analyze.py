"""Exp 145: figure and tables from results.json (literature infnum -> implied age_binned weights and reinfection share by age)."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; R = json.load(open(HERE / 'outputs/results.json'))
g = lambda mat, p4: sorted([r for r in R['grid'] if r['mat_d'] == mat and r['p4'] == p4], key=lambda r: r['foi_per_year'])
G180, G30, G21 = g(180.0, 'p3'), g(30.0, 'p3'), g(180.0, 0.21)
SITES = {'bangladesh': 'C0', 'india': 'C1', 'malawi': 'C2'}
fit = {s: [f for f in R['fitted'] if f['site'] == s] for s in SITES}
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
x = [r['foi_per_year'] for r in G180]
for k, (nm, c) in enumerate((('<6m', 'C0'), ('6-11m', 'C1'), ('12plus', 'C2'))):
    ax[0].plot(x, [r[f'w_{nm}'] for r in G180], color=c, label=f'literature-implied weight, {nm.replace("plus", "+ m").replace("m", " m") if False else nm}')
    for s, mk in (('bangladesh', 's'), ('india', '^')):
        F = fit[s]; ax[0].scatter([f['foi_day'] * 365.25 for f in F], [f['w'][k] for f in F], marker=mk, facecolor='none', edgecolor=c, s=40)
ax[0].set_xscale('log'); ax[0].set_xlabel('force of infection (per year)'); ax[0].set_ylabel('age_binned weight = P(symptomatic | infection, age)'); ax[0].legend(fontsize=8)
ax[0].set_title('Implied age_binned weights from literature infnum\n(lines) vs fitted cohort age_binned (squares Bangladesh, triangles India)', fontsize=9); ax[0].grid(alpha=0.25)
for key, c in (('reinf_0_6', 'C0'), ('reinf_6_12', 'C1'), ('reinf_12_24', 'C2'), ('reinf_24_36', 'C3')): ax[1].plot(x, [r[key] for r in G180], color=c, label=key.replace('reinf_', '').replace('_', '-') + ' m')
for s, c in SITES.items(): ax[1].axvline(np.median([f['foi_day'] * 365.25 for f in fit[s]]), color=c, ls=':', label=f'{s} fitted FOI')
ax[1].set_xscale('log'); ax[1].set_xlabel('force of infection (per year)'); ax[1].set_ylabel('share of infections that are reinfections'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.25)
ax[1].set_title('Reinfection share by age (literature susceptibility, 180 d maternal)', fontsize=9)
ax[2].plot(x, [r['inf_year1'] for r in G180], label='literature sigma, 180 d maternal'); ax[2].plot(x, [r['inf_year1'] for r in G30], '--', label='literature sigma, 30 d maternal')
ax[2].plot(x, [r['inf_year1'] for r in G21], ':', label='4th+ = 0.21 (180 d)')
for s, c in SITES.items(): ax[2].scatter([f['foi_day'] * 365.25 for f in fit[s]], [f['own']['inf_year1'] for f in fit[s]], color=c, s=25, label=f'{s}: fitted model, own sigma / maternal')
ax[2].axhline(1.2, color='k', ls=':', lw=0.8); ax[2].text(0.21, 1.22, 'Gladstone Vellore 1.20 infections/child in year 1', fontsize=7)
ax[2].set_xscale('log'); ax[2].set_xlabel('force of infection (per year)'); ax[2].set_ylabel('infections per child in the first year'); ax[2].legend(fontsize=7); ax[2].grid(alpha=0.25)
ax[2].set_title('Year-1 infections vs FOI', fontsize=9)
fig.suptitle('Exp 145: literature infnum (sigma 1/.61/.48/.33; P(symptomatic) .30/.28/.18) mapped to age_binned weights and reinfection rates by age', fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(HERE / 'figures/infnum_to_agebinned_mapping.png', dpi=130)
L = ['foi/yr | literature-implied w (<6m, 6-11m, 12+m) | reinfection share 0-6/6-12/12-24/24-36 m | infections per child, year 1 / year 2 (mat 180 d)']
for r in G180[::3]: L.append(f"{r['foi_per_year']:.2f} | {r['w_<6m']:.2f} {r['w_6-11m']:.2f} {r['w_12plus']:.2f} | {r['reinf_0_6']:.2f} {r['reinf_6_12']:.2f} {r['reinf_12_24']:.2f} {r['reinf_24_36']:.2f} | {r['inf_year1']:.2f} / {r['inf_year2']:.2f}")
L += ['', 'fitted age_binned winners at their own FOI (median over seeds): fitted weights | literature-implied weights at the same FOI (180 d) | year-1 infections: own fit / literature']
for s in SITES:
    F = fit[s]; L.append(f"{s}: FOI {np.median([f['foi_day'] * 365.25 for f in F]):.2f}/yr | fitted {np.round(np.median([f['w'] for f in F], 0), 2)} | lit-implied {np.round(np.median([[f['lit']['w_<6m'], f['lit']['w_6-11m'], f['lit']['w_12plus']] for f in F], 0), 2)} | {np.median([f['own']['inf_year1'] for f in F]):.2f} / {np.median([f['lit']['inf_year1'] for f in F]):.2f}")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
