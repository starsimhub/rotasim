"""Exp 100 figure: shape logL and VE across Malawi models, and achieved VE vs fitted maternal duration."""
import json, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / '54_india_ode_approximation'))
from ode_model import ODEParams
L = lambda p: [json.loads(l) for l in open(EXP / p)]


def mat_mean(bp):
    return ODEParams(base_beta=1.0, sus_after_1=bp['sus_after_1'], sus_r2=bp['sus_r2'], sus_r3=bp['sus_r3'],
                     maternal_titer_median=float(np.exp(bp['log_titer_median'])), maternal_titer_gsd=bp['titer_gsd'],
                     maternal_titer_half_life_days=bp['titer_half_life_days'], maternal_hill_slope=bp['hill_slope'],
                     maternal_immunity_efficacy=bp['maternal_efficacy'], birth_rate_per_1000=35,
                     death_rate_per_1000=8).mat_mean_duration


shape = [('infnum\nexp96', [d['best_logL'] for d in L('96_malawi_surveillance_anchor/outputs/seed_runs_infnum.jsonl')], 'C0'),
         ('infnum\nmonotone\nexp99', [d['nh_logL'] for d in L('99_malawi_infnum_monotone_symp/outputs/seed_runs_shape.jsonl')], 'C3'),
         ('infnum\n+age\nexp100', [d['nh_logL'] for d in L('100_malawi_infnum_age_symptom/outputs/seed_runs_shape.jsonl')], 'C1'),
         ('age_binned\nexp96', [d['best_logL'] for d in L('96_malawi_surveillance_anchor/outputs/seed_runs_age_binned.jsonl')], 'C2')]
ve = [('infnum\nexp97', L('97_malawi_ve_constrained/outputs/seed_runs_infnum.jsonl'), 'C0'),
      ('infnum\nmonotone\nexp99', L('99_malawi_infnum_monotone_symp/outputs/seed_runs_ve.jsonl'), 'C3'),
      ('infnum\n+age\nexp100', L('100_malawi_infnum_age_symptom/outputs/seed_runs_ve.jsonl'), 'C1'),
      ('age_binned\nexp97', L('97_malawi_ve_constrained/outputs/seed_runs_age_binned.jsonl'), 'C2')]

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for i, (lab, v, c) in enumerate(shape):
    ax[0].scatter([i] * len(v), v, color=c, alpha=.7)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels([s[0] for s in shape], fontsize=8)
ax[0].set_ylabel('shape logL (higher = better)'); ax[0].set_title('Natural-history fit, 6 seeds each')
for i, (lab, rs, c) in enumerate(ve):
    ax[1].scatter([i] * len(rs), [r['ve'] for r in rs], color=c, alpha=.7)
ax[1].axhspan(.494 - .125, .494 + .125, color='gray', alpha=.2); ax[1].axhline(.494, color='gray')
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([s[0] for s in ve], fontsize=8)
ax[1].set_ylabel('VE achieved'); ax[1].set_title('VE-constrained fit vs Madhi 49.4% ± 12.5%')
for lab, rs, c in ve:
    ax[2].scatter([mat_mean(r['best_params']) for r in rs], [r['ve'] for r in rs], color=c, alpha=.7, label=lab.replace('\n', ' '))
ax[2].axhspan(.494 - .125, .494 + .125, color='gray', alpha=.2)
ax[2].set_xlabel('fitted mean maternal-immunity duration (days)'); ax[2].set_ylabel('VE achieved')
ax[2].set_title('Achieved VE vs fitted maternal duration'); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(HERE / 'figures/maternal_duration_and_ve.png', dpi=130)
