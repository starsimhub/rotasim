"""Exp 164 addendum figure: booster ceiling by transmission intensity (take 1 booster; immunity at fitted values). Usage: python plot_booster.py <b9|b6> <m043|m1>"""
import sys, json, pathlib, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
BT, TAG = sys.argv[1], sys.argv[2]; PFX = sys.argv[3] if len(sys.argv) > 3 else 'booster'; HERE = pathlib.Path(__file__).resolve().parent
R = [json.loads(l) for l in open(HERE / f'outputs/{PFX}_{BT}_{TAG}.jsonl')]; SW = {(r['site'], r['group'], round(r['mult'], 6)): r for r in map(json.loads, open(HERE / f'outputs/sweep_{TAG}.jsonl')) if r['ok']}
MID = [m + 1.5 for m in range(0, 118)]; FMAX = 0.1; bm = {'b9': 9, 'b6': 6}[BT]
fits = [('india', 'cohort_tn|age_binned', 'India (cohort age_binned)'), ('bangladesh', 'cohort_bd|age_binned', 'Bangladesh (cohort age_binned)'), ('bangladesh', 'cohort_bd|infnum', 'Bangladesh (cohort infnum)'),
        ('malawi', 'hasso_its|agebinned', 'Malawi (age_binned)'), ('malawi', 'hasso_its|infnum', 'Malawi (infnum)')]
norm = LogNorm(1.5, 120); cm = plt.cm.viridis
fig, ax = plt.subplots(len(fits), 4, figsize=(17, 4.2 * len(fits)), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.55]), sharey='row')
lines = []
for i, (site, g, title) in enumerate(fits):
    rr = sorted([r for r in R if r['site'] == site and r['group'] == g and r['ok'] and r['foi'] <= FMAX], key=lambda r: -r['foi']); handles = []
    for r in rr:
        sw = SW.get((site, g, round(r['mult'], 6))); med = sw['median_age_first_inf_m'] if sw else float('nan'); med_c = 120.0 if not np.isfinite(med) else med
        c = cm(norm(med_c)); fit = abs(r['mult'] - 1) < 1e-9; lw = 3.2 if fit else 1.2; z = 3 if fit else 2
        pw, bw = np.array(r['prim']['win']), np.array(r['boost']['win']); pc, bc = np.array(r['prim']['cum']), np.array(r['boost']['cum'])
        ax[i, 0].plot(MID, bw, '-', color=c, lw=lw, zorder=z); ax[i, 1].plot(MID, bw - pw, '-', color=c, lw=lw, zorder=z); ax[i, 2].plot([0] + list(range(1, 121)), [0] + list(bc), '-', color=c, lw=lw, zorder=z)
        handles.append(plt.Line2D([], [], color=c, lw=lw, label=f"R0 {r['R0']:.0f}, median {'>120' if not np.isfinite(med) else f'{med:.0f}' if med >= 10 else f'{med:.1f}'} mo" + (' (fitted)' if fit else '')))
        if fit: lines.append((title, r['foi'], r['R0'], med, pc[23], bc[23], pc[59], bc[59], pc[119], bc[119]))
    ax[i, 3].axis('off'); ax[i, 3].legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 0.95), fontsize=7, frameon=False, title='approx. R0, median age\nat first infection', title_fontsize=8)
    ax[i, 0].set_ylabel(f'{title}\nVE (detected symptomatic)')
    for j in range(3):
        ax[i, j].set_xlim(0, 120); ax[i, j].set_xticks(range(0, 121, 12)); ax[i, j].tick_params(labelsize=8); ax[i, j].grid(alpha=0.25); ax[i, j].set_xlabel('age (months)')
        ax[i, j].axvline(bm, color='gray', lw=0.8, ls=':'); ax[i, j].set_ylim(-0.2, 1.0) if j != 1 else ax[i, j].set_ylim(-0.1, 0.6)
        if i == 0: ax[i, j].set_title(['VE per birth, primary + booster (3-month window)', 'Increase in window VE from the booster', 'Cumulative VE from birth, primary + booster'][j], fontsize=10)
mt = '0.43 x take 1' if TAG == 'm043' else 'take 1'
fig.suptitle((f'Booster on an imperfect primary series by transmission intensity: primary at pinned/fitted take (India 0.70, Bangladesh and Malawi 0.6; maternal rule {mt}) + {bm}-month booster take 1; dotted line = booster age' if PFX == 'boosterP' else f'Booster ceiling by transmission intensity: primary + {bm}-month booster, every dose take 1 (maternally protected infants {mt}), immunity at fitted values; dotted line = booster age'), fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(HERE / f'figures/{PFX}_{BT}_{TAG}.png', dpi=130)
print('title | FOI | R0 | median | cum24 prim/boost | cum60 | cum120')
for l in lines: print(f'{l[0]} | {l[1]:.4f} | {l[2]:.0f} | {l[3]:.1f} | {l[4]:.2f}/{l[5]:.2f} | {l[6]:.2f}/{l[7]:.2f} | {l[8]:.2f}/{l[9]:.2f}')
