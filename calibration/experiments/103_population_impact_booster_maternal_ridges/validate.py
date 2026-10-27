"""Exp 103 validation: (1) reduces to the old models when the maternal mechanism is off (p_M = 0, per-dose take as before);
(2) mass balance; (3) cohort-consistency of direct VE at tiny coverage; run: python validate.py"""
import json, sys, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
sys.path.insert(0, str(HERE))
import pop_model as PM
from ode_model import ODEParams


def params(bp, birth, death, foi=1.0):
    return ODEParams(base_beta=np.exp(bp['log_base_beta']) * foi, sus_after_1=bp['sus_after_1'], sus_r2=bp['sus_r2'], sus_r3=bp['sus_r3'],
                     maternal_titer_median=np.exp(bp['log_titer_median']), maternal_titer_gsd=bp['titer_gsd'],
                     maternal_titer_half_life_days=bp['titer_half_life_days'], maternal_hill_slope=bp['hill_slope'],
                     maternal_immunity_efficacy=bp['maternal_efficacy'], birth_rate_per_1000=birth, death_rate_per_1000=death)


def rel(a, b): return float(np.max(np.abs(np.array(a) / np.array(b) - 1)))


if __name__ == '__main__':
    # (1a) Malawi: exp98 infnum raw result, take 0.6 per dose, cov 0.89, FOI 1.0
    seeds = [json.loads(l) for l in open(EXPS / '97_malawi_ve_constrained/outputs/seed_runs_infnum.jsonl')]
    r = seeds[0]; bp = r['best_params']
    old = [json.loads(l) for l in open(EXPS / '98_malawi_population_impact/outputs/raw_results.jsonl')]
    o = next(d for d in old if d['model'] == 'infnum' and d['seed'] == r['seed'] and d['foi_scale'] == 1.0 and d['coverage'] == 0.89 and abs(d['take'] - 0.6) < 1e-9)
    lay = PM.Layout([42.0, 70.0]); p = params(bp, 35, 8)
    spec = dict(p_age={'<6m': 1, '6-11m': 1, '12plus': 1}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
    sol, vp = PM.simulate(lay, p, pU=0.6, pM=0.0, coverage=0.89)
    s = PM.summarize(sol, vp, spec)
    print('(1a) Malawi vs exp98: max rel diff ir_all %.2e  ir_symp %.2e' % (rel(s['ir_all'], o['ir_all']), rel(s['ir_symp'], o['ir_symp'])))
    # (1b) India: exp87 booster_raw (exp85 ridge)
    seeds = [json.loads(l) for l in open(EXPS / '85_india_ve_constrained_nair_take06/outputs/seed_runs.jsonl')]
    r = seeds[0]; p = params(r['best_params'], 16, 7); lay6 = PM.Layout([42.0, 70.0, 98.0], '6mo'); lay9 = PM.Layout([42.0, 70.0, 98.0], '9mo')
    ob = [json.loads(l) for l in open(EXPS / '87_india_impact_under_exp85_ridge/outputs/booster_raw.jsonl')]
    spec_i = dict(p_age={'<6m': 1, '6-11m': 1, '12plus': 1}, order_mult=[1, 1, 1])
    for timing, ly in (('6mo', lay6), ('9mo', lay9)):
        o = next(d for d in ob if d['seed'] == r['seed'] and d['timing'] == timing and d['coverage'] == 0.664 and abs(d['booster_take'] - 0.85) < 1e-9)
        sol, vp = PM.simulate(ly, p, pU=0.6, pM=0.0, coverage=0.664, pb=0.85, pMb=0.0, booster_coverage=0.664)
        s = PM.summarize(sol, vp, spec_i)
        print(f'(1b) India booster {timing} vs exp87: max rel diff ir_all %.2e' % rel(s['ir_all'], o['ir']))
    # (2) mass balance with maternal mechanism on: d(sum y)/dt = births - deaths
    r = [json.loads(l) for l in open(EXPS / '101_malawi_maternal_vaccine_interaction/outputs/seed_runs_infage_ve_m043.jsonl')][0]
    p = params(r['best_params'], 35, 8); lay = PM.Layout([42.0, 70.0])
    pU = PM.course_to_per_dose(0.6, 0.43, p.mat_mean_duration, [42.0, 70.0])
    vp = PM.VaxCfg(lay, p, pU, 0.43 * pU, 0.89, 0.85, 0.43 * 0.85, 0.89)
    y = PM.initial_state(lay) * 1.0
    y = y * np.random.default_rng(0).uniform(0.5, 1.5, y.size)
    d = PM.rhs(0.0, y, vp)
    print('(2) mass balance residual: %.2e (births-deaths = %.3f, sum rhs = %.3f)' % (abs(d.sum() - (p.birth_rate - p.death_rate) * y.sum()), (p.birth_rate - p.death_rate) * y.sum(), d.sum()))
    print('    ODEParams maternal mean %.2f d vs fit jsonl %.2f d; solved p_U %.3f vs jsonl %.3f' % (p.mat_mean_duration, r['mat_mean_d'], pU, r['p_U']))
    # (3) direct-VE consistency: tiny fraction eps fully vaccinated (cond = [eps, 1, ...]); pop VE(window)/eps ~ cohort direct VE
    eps = 0.01
    sp = dict(p_age=r['p_symp_age'], order_mult=r['order_mult'])
    sol0, vp0 = PM.simulate(lay, p, pU, 0.43 * pU, 0.0); s0 = PM.summarize(sol0, vp0, sp)
    sol1, vp1 = PM.simulate(lay, p, pU, 0.43 * pU, 0.0, cond=[eps, 1.0]); s1 = PM.summarize(sol1, vp1, sp)
    w = np.array(s0['pct'])[[1, 2]]; w = w / w.sum()
    ve = 1 - np.dot(w, np.array(s1['ir_symp'])[[1, 2]]) / np.dot(w, np.array(s0['ir_symp'])[[1, 2]])
    print('(3) Malawi infage seed %s: pop VE(6-23m, symptomatic)/eps = %.3f; cohort-fit VE = %.3f (cohort window/weighting differ)' % (r['seed'], ve / eps, r['ve']))
