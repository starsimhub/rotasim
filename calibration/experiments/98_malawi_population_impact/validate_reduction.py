"""Check: the 2-dose vax model at coverage=0 must reproduce the unvaccinated
age-structured model (ode_model_age.py) all-infection IR by age bin."""
import sys, pathlib, json
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(HERE.parents[0] / '55_india_age_structured_ode'))
sys.path.insert(0, str(HERE))
from ode_model import ODEParams
import ode_model_age as base
import ode_model_age_vax2dose as vax

r = json.loads(open(HERE.parents[0] / '97_malawi_ve_constrained' / 'outputs' / 'seed_runs_infnum.jsonl').readline())
bp = r['best_params']
p = ODEParams(base_beta=np.exp(bp['log_base_beta']), sus_after_1=bp['sus_after_1'], sus_r2=bp['sus_r2'],
              sus_r3=bp['sus_r3'], maternal_titer_median=np.exp(bp['log_titer_median']),
              maternal_titer_gsd=bp['titer_gsd'], maternal_titer_half_life_days=bp['titer_half_life_days'],
              maternal_hill_slope=bp['hill_slope'], maternal_immunity_efficacy=bp['maternal_efficacy'],
              birth_rate_per_1000=35, death_rate_per_1000=8)
spec = ('infnum', [bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])

u = base.summarize_by_age(base.simulate_age(p, n_agents=40_000, years=60, n_eval=400), p)
v = vax.aggregate_to_coarse(vax.summarize_by_age_vax(vax.simulate_age_vax(p, take=0.6, coverage_last=0.0), p, spec))
print(f"{'bin':8s} {'unvax model':>12s} {'vax model @cov=0':>17s} {'rel diff':>10s}")
for a, b in zip(u, v):
    print(f"{b['age_bin']:8s} {a['ir_all_per_100pm']:12.5f} {b['ir_all_per_100pm']:17.5f} "
          f"{(b['ir_all_per_100pm'] / a['ir_all_per_100pm'] - 1):+10.2e}")
