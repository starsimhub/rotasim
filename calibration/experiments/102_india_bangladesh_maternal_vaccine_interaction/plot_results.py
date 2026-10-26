"""Exp 102 figure: India course take / VE vs anchors, and Bangladesh VE (Year 1, Year 2) vs exp94."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXP = HERE.parent
L = lambda p: [json.loads(l) for l in open(p)]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))

# Panel 1: India fitted course take vs anchor VE (take must be >= VE) and seroresponse
sites = [('tn', 'TN\n(35.5%)', .355, .036), ('nair', 'Nair\n(54%)', .54, .054), ('chaud', 'Chaudhary\n(66% / 35%)', None, None)]
for i, (k, lab, t, s) in enumerate(sites):
    R = L(HERE / f'outputs/seed_runs_india_{k}_m043.jsonl')
    ax[0].scatter([i] * len(R), [r['course_take'] for r in R], color='C1', alpha=.8,
                  label='fitted course take' if i == 0 else None)
    if t: ax[0].errorbar(i + .2, t, yerr=1.96 * s, fmt='s', color='k', ms=4, label='anchor VE (95% CI)' if i == 0 else None)
ax[0].axhspan(.24, .35, color='C0', alpha=.15, label='measured IgA seroresponse\n(Rotavac 24%, Rotasiil 35%; 3 doses)')
ax[0].axhline(.5, color='gray', ls=':', lw=1)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([s[1] for s in sites]); ax[0].set_ylim(0, 1)
ax[0].set_ylabel('course take / VE'); ax[0].set_title('India: fitted course take (prior N(0.5, 0.25))', fontsize=10)
ax[0].legend(fontsize=7, loc='lower right')

# Panel 2: Chaudhary model VE by age window vs data
R = L(HERE / 'outputs/seed_runs_india_chaud_m043.jsonl')
for r in R: ax[1].plot([0, 1], r['ve'], 'o-', color='C1', alpha=.6)
ax[1].errorbar([0, 1], [.66, .35], yerr=[[.66 - .43, .35 + .05], [.80 - .66, .60 - .35]], fmt='ks', ms=5, capsize=3, label='Chaudhary (complete series)')
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(['3.7-11 m', '12-23 m']); ax[1].set_xlim(-.4, 1.4); ax[1].set_ylim(-.1, 1)
ax[1].set_ylabel('VE'); ax[1].set_title('India Chaudhary: model has no age gradient', fontsize=10); ax[1].legend(fontsize=7)

# Panel 3: Bangladesh VE Y1/Y2 new vs exp94 vs target
for j, (m, c) in enumerate([('age_binned', 'C2'), ('infnum', 'C3')]):
    new = L(HERE / f'outputs/seed_runs_bd_{m}_m043.jsonl'); old = L(EXP / f'94_bangladesh_take_pin_revision/outputs/seed_runs_{m}.jsonl')
    for yi, key in enumerate(['ve_y1', 've_y2']):
        x = yi * 3 + j * 1.2
        ax[2].scatter([x - .25] * 6, [r[key] for r in old], color='gray', alpha=.5, label='exp94 (old mechanism)' if (j, yi) == (0, 0) else None)
        ax[2].scatter([x + .25] * 6, [r[key] for r in new], color=c, alpha=.8, label=f'{m} (maternal tracks)' if yi == 0 else None)
for yi, (t, s) in enumerate([(.507, .0788), (.244, .1574)]):
    ax[2].errorbar(yi * 3 + 1.9, t, yerr=1.96 * s, fmt='ks', ms=4, capsize=3, label='target (95% CI)' if yi == 0 else None)
ax[2].set_xlim(-.8, 6); ax[2].set_xticks([.6, 3.6]); ax[2].set_xticklabels(['Year 1\n(target 0.507)', 'Year 2\n(target 0.244)'])
ax[2].set_ylabel('VE'); ax[2].set_title('Bangladesh: Year-1 VE falls short at course take 0.6', fontsize=10); ax[2].legend(fontsize=7, loc='upper right')
plt.tight_layout(); plt.savefig(HERE / 'figures/site_refits.png', dpi=130)
