"""Exp 164 figure: direct VE over age by transmission intensity at per-dose take 1. Linear month axis (step per age window); lines coloured by median age at first infection of the unvaccinated cohort, legend gives approximate R0 (NGM of the base ODE) and median age. Overlay: dashed black = fitted transmission at the pinned course take 0.6; red dash-dot = fitted course take where take was a fitted parameter (India exp102 cohort_tn, T 0.70; Bangladesh exp102 free-take fits, own parameters) (outputs/pinned_take.jsonl); markers = site VE anchors with 95% CI (window VE per birth; hollow = population-level). Usage: python plot.py <m043|m1>"""
import sys, json, pathlib, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
TAG = sys.argv[1] if len(sys.argv) > 1 else 'm1'
HERE = pathlib.Path(__file__).resolve().parent; R = [json.loads(l) for l in open(HERE / f'outputs/sweep_{TAG}.jsonl')]
W = [(m, m + 3) for m in range(0, 118)]; MID = [a + 1.5 for a, b in W]; FMAX = 0.1
fits = [('india', 'cohort_tn|age_binned', 'India (cohort age_binned)'), ('bangladesh', 'cohort_bd|age_binned', 'Bangladesh (cohort age_binned)'), ('bangladesh', 'cohort_bd|infnum', 'Bangladesh (cohort infnum)'),
        ('malawi', 'hasso_its|agebinned', 'Malawi (age_binned)'), ('malawi', 'hasso_its|infnum', 'Malawi (infnum)')]
PIN = {(r['site'], r['group']): r for r in map(json.loads, open(HERE / 'outputs/pinned_take.jsonl'))}
FIT = {(r['site'], r['group']): r for r in map(json.loads, open(HERE / 'outputs/fitted_take.jsonl')) if r['kind'] == 'fitted_take'}
RED = '#c0392b'
MAD = {(r['site'], r['group']): r for r in map(json.loads, open(HERE / 'outputs/fitted_take.jsonl')) if r['kind'] == 'madhi_schedule_pinned'}
ORG = '#e67e22'
# (label, lo_m, hi_m, VE, lo95, hi95, hollow)
ANCH = dict(bangladesh=[('PROVIDE y1', 18 * 7 / 30.4375, 12, 0.507, 0.329, 0.638, False), ('PROVIDE y2', 12, 24, 0.244, -0.125, 0.492, False)],
            india=[('own TN, Rotavac', 6, 23, 0.355, 0.355 - 1.96 * 0.036, 0.355 + 1.96 * 0.036, False)],
            malawi=[('Madhi 2010 (<12 m assumed)', 4, 12, 0.494, 0.192, 0.683, False), ('ITS <1 y population-level', 4, 12, 0.37, 0.25, 0.47, True)])
OBS_MED = dict(bangladesh='MAL-ED Bangladesh: KM median age at first\n DETECTED infection 12.1 mo (detection is partial)', india='MAL-ED India: median not reached\n(65 events / 243 children)')
norm = LogNorm(1.5, 120); cm = plt.cm.viridis
fig, ax = plt.subplots(len(fits), 4, figsize=(17, 4.2 * len(fits)), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.55]), sharey='row')
mt = '0.43 x take 1' if TAG == 'm043' else 'take 1 (same as other infants)'
for i, (site, g, title) in enumerate(fits):
    rr = sorted([r for r in R if r['site'] == site and r['group'] == g and r['ok'] and r['foi'] <= FMAX], key=lambda r: -r['foi']); handles = []
    for r in rr:
        med = r['median_age_first_inf_m']; med_c = 120.0 if not np.isfinite(med) else med; c = cm(norm(med_c)); fit = abs(r['mult'] - 1) < 1e-9; lw = 3.2 if fit else 1.2; z = 3 if fit else 2
        w = r['measures']['windows']; k = [f'{a}-{b}' for a, b in W]
        for j, key in enumerate(('ve_det', 've_det_b2')):
            y = [w[x][key] for x in k]; ax[i, j].plot(MID, y, '-', color=c, lw=lw, zorder=z)
        cu = r['measures']['cum']; T = list(range(1, 121)); ax[i, 2].plot([0] + T, [0] + [cu[str(t)]['det'] for t in T], '-', color=c, lw=lw, zorder=z)
        lab = f"R0 {r['R0']:.0f}, median {'>120' if not np.isfinite(med) else f'{med:.0f}' if med >= 10 else f'{med:.1f}'} mo" + (' (fitted)' if fit else '')
        handles.append(plt.Line2D([], [], color=c, lw=lw, label=lab))
    if (site, g) in PIN:
        pm = PIN[(site, g)]['measures']; yy = [pm['windows'][x]['ve_det'] for x in k]; ax[i, 0].plot(MID, yy, '--', color='k', lw=2.2, zorder=4)
        ax[i, 1].plot(MID, [pm['windows'][x]['ve_det_b2'] for x in k], '--', color='k', lw=2.2, zorder=4)
        ax[i, 2].plot([0] + list(range(1, 121)), [0] + [pm['cum'][str(t)]['det'] for t in range(1, 121)], '--', color='k', lw=2.2, zorder=4)
        handles.append(plt.Line2D([], [], color='k', ls='--', lw=2.2, label=f"fitted R0, pinned course take 0.6\n(per-dose {PIN[(site, g)]['pU']:.2f})"))
    if (site, g) in MAD:
        mm = MAD[(site, g)]['measures']
        for j, key in enumerate(('ve_det', 've_det_b2')): ax[i, j].plot(MID, [mm['windows'][x][key] for x in k], ':', color=ORG, lw=2.4, zorder=5)
        ax[i, 2].plot([0] + list(range(1, 121)), [0] + [mm['cum'][str(t)]['det'] for t in range(1, 121)], ':', color=ORG, lw=2.4, zorder=5)
        handles.append(plt.Line2D([], [], color=ORG, ls=':', lw=2.4, label=f"Madhi trial schedule 42/70/98 d, pinned take 0.6\n(per-dose {MAD[(site, g)]['pU']:.2f}); model default is 42/70 d"))
    if (site, g) in FIT:
        fm = FIT[(site, g)]['measures']; ax[i, 0].plot(MID, [fm['windows'][x]['ve_det'] for x in k], '-.', color=RED, lw=2.2, zorder=5)
        ax[i, 1].plot(MID, [fm['windows'][x]['ve_det_b2'] for x in k], '-.', color=RED, lw=2.2, zorder=5)
        ax[i, 2].plot([0] + list(range(1, 121)), [0] + [fm['cum'][str(t)]['det'] for t in range(1, 121)], '-.', color=RED, lw=2.2, zorder=5)
        own = ' (free-take fit, own parameters)' if site == 'bangladesh' else ''
        handles.append(plt.Line2D([], [], color=RED, ls='-.', lw=2.2, label=f"fitted course take {FIT[(site, g)]['T']:.2f}{own}\n(per-dose {FIT[(site, g)]['pU']:.2f})"))
    for (lab, lo, hi, ve, l95, h95, hol) in ANCH.get(site, []):
        ax[i, 0].errorbar([(lo + hi) / 2], [ve], yerr=[[ve - l95], [h95 - ve]], xerr=[[(hi - lo) / 2], [(hi - lo) / 2]], fmt='s', ms=6, color='k', mfc='white' if hol else 'k', capsize=3, lw=1.3, zorder=6)
        handles.append(plt.Line2D([], [], color='k', marker='s', mfc='white' if hol else 'k', ls='', label=f'{lab}: {ve:.2f}'))
    if site in OBS_MED: ax[i, 3].text(0.0, 1.0, OBS_MED[site], transform=ax[i, 3].transAxes, fontsize=7, va='top')
    ax[i, 3].axis('off'); ax[i, 3].legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 0.88), fontsize=7, frameon=False, title='approx. R0, median age\nat first infection', title_fontsize=8)
    ax[i, 0].set_ylabel(f'{title}\nVE (detected symptomatic)')
    for j in range(3):
        ax[i, j].set_xlim(0, 120); ax[i, j].set_xticks([0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120]); ax[i, j].tick_params(labelsize=8); ax[i, j].set_ylim(-0.2, 1.0); ax[i, j].grid(alpha=0.25); ax[i, j].set_xlabel('age (months)')
        if i == 0: ax[i, j].set_title(['VE per birth in sliding 3-month window', 'VE per child susceptible at window start (b2), 3-month window', 'Cumulative VE from birth to age'][j], fontsize=10)
fig.suptitle(f'Direct VE by age across transmission intensity; per-dose take 1; maternally protected infants {mt}; immunity parameters fixed at each fit', fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(HERE / f'figures/ve_by_foi_{TAG}.png', dpi=130); print('saved', TAG)
