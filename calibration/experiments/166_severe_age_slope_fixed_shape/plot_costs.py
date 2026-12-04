"""Exp 166: cost of each fixed age slope relative to the free infage fit, by site; Bangladesh cost split into case-age curve vs VE anchor.
Usage: python plot_costs.py   (reads outputs/fits_<site>_<variant>.jsonl, writes figures/cost_vs_free.png and outputs/cost_table.csv)"""
import json, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
SITES = ['india', 'malawi', 'bangladesh', 'guatemala']
VARIANTS = ['vfirst', 'mfirst', 'vsteep']
LABEL = dict(vfirst='Vellore first infection (RR 0.86)', mfirst='Mexico City first infection (RR 0.56)', vsteep='Vellore second infection (RR 0.38)')
COL = dict(vfirst='#4C78A8', mfirst='#F58518', vsteep='#B279A2')
THRESH = 3.0  # half the chi-square 95% point, 2 df


def best(site, variant):
    rows = [json.loads(l) for l in open(HERE / 'outputs' / f'fits_{site}_{variant}.jsonl')]
    return max(rows, key=lambda r: r['objective'])


cost, split = {}, {}
for s in SITES:
    ref = best(s, 'free')
    for v in VARIANTS:
        r = best(s, v)
        cost[(s, v)] = ref['objective'] - r['objective']
        case = ref['scale'] * ref['nh_logL'] - r['scale'] * r['nh_logL']
        ve = (ref['joint'] - ref['nh_logL']) - (r['joint'] - r['nh_logL'])
        split[(s, v)] = (case, ve)

(HERE / 'figures').mkdir(exist_ok=True)
with open(HERE / 'outputs' / 'cost_table.csv', 'w') as f:
    f.write('site,variant,total_cost,case_age_cost,ve_anchor_cost\n')
    for s in SITES:
        for v in VARIANTS:
            f.write(f'{s},{v},{cost[(s, v)]:.3f},{split[(s, v)][0]:.3f},{split[(s, v)][1]:.3f}\n')

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1.5, 1]))
w = 0.26
for j, v in enumerate(VARIANTS):
    xs = [i + (j - 1) * w for i in range(len(SITES))]
    a1.bar(xs, [cost[(s, v)] for s in SITES], w, color=COL[v], label=LABEL[v])
a1.axhline(THRESH, color='#333', ls='--', lw=1, label='Acceptance threshold (3.0)')
a1.set_ylim(0, 66)
a1.set_xticks(range(len(SITES))); a1.set_xticklabels([s.capitalize() for s in SITES])
a1.set_ylabel('Cost vs free age fit (log-likelihood units)')
a1.set_title('Only the shallow Vellore slope fits, and only at some sites', loc='left', fontsize=12)
a1.legend(frameon=False, fontsize=9, loc='upper left')
for sp in ('top', 'right'): a1.spines[sp].set_visible(False)

xs = range(len(VARIANTS))
case = [split[('bangladesh', v)][0] for v in VARIANTS]; ve = [split[('bangladesh', v)][1] for v in VARIANTS]
a2.bar(xs, case, 0.55, color='#4C78A8', label='Case-age curve')
a2.bar(xs, ve, 0.55, bottom=case, color='#E45756', label='VE anchor')
a2.set_xticks(list(xs)); a2.set_xticklabels(['Vellore\nfirst', 'Mexico City\nfirst', 'Vellore\nsecond'])
a2.set_ylabel('Cost (log-likelihood units)')
a2.set_title('Bangladesh: cost is almost all case-age', loc='left', fontsize=12)
a2.legend(frameon=False, fontsize=9, loc='upper left')
for sp in ('top', 'right'): a2.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / 'figures' / 'cost_vs_free.png', dpi=150)
print('wrote figures/cost_vs_free.png and outputs/cost_table.csv')
