"""Exp 99 figure: constrained vs unconstrained infnum (exp96/97) and age_binned."""
import json, pathlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
EXP = HERE.parent
load = lambda p: [json.loads(l) for l in open(p)]
shape = load(HERE / 'outputs/seed_runs_shape.jsonl')
ve = load(HERE / 'outputs/seed_runs_ve.jsonl')
u_inf = load(EXP / '96_malawi_surveillance_anchor/outputs/seed_runs_infnum.jsonl')
u_age = load(EXP / '96_malawi_surveillance_anchor/outputs/seed_runs_age_binned.jsonl')
v_inf = load(EXP / '97_malawi_ve_constrained/outputs/seed_runs_infnum.jsonl')
v_age = load(EXP / '97_malawi_ve_constrained/outputs/seed_runs_age_binned.jsonl')

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
groups = [('infnum\nexp96', [d['best_logL'] for d in u_inf], 'C0'),
          ('infnum\nmonotone\n(exp99)', [d['nh_logL'] for d in shape], 'C3'),
          ('age_binned\nexp96', [d['best_logL'] for d in u_age], 'C2')]
for i, (lab, v, c) in enumerate(groups):
    ax[0].scatter([i] * len(v), v, color=c, alpha=.7)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([g[0] for g in groups])
ax[0].set_ylabel('shape logL (higher = better)'); ax[0].set_title('Natural-history fit, 6 seeds each')

groups = [('infnum\nexp97', [d['ve'] for d in v_inf], 'C0'),
          ('infnum\nmonotone\n(exp99)', [d['ve'] for d in ve], 'C3'),
          ('age_binned\nexp97', [d['ve'] for d in v_age], 'C2')]
for i, (lab, v, c) in enumerate(groups):
    ax[1].scatter([i] * len(v), v, color=c, alpha=.7)
ax[1].axhspan(.494 - .125, .494 + .125, color='gray', alpha=.2); ax[1].axhline(.494, color='gray')
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([g[0] for g in groups])
ax[1].set_ylabel('VE achieved'); ax[1].set_title('VE-constrained fit vs Madhi 49.4% ± 12.5%')

for d in ve:
    ax[2].plot([1, 2, 3], d['p_symp_order'], 'o-', alpha=.6, label=f"seed {d['seed']}")
ax[2].set_xticks([1, 2, 3]); ax[2].set_xticklabels(['1', '2', '3+'])
ax[2].set_xlabel('infection order'); ax[2].set_ylabel('P(symptomatic)')
ax[2].set_title('Fitted P(symp) by order, ve mode'); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(HERE / 'figures/constraint_cost_and_ve.png', dpi=130)
