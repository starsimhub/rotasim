"""Exp 164: curves at each fit's FITTED course take where the take was a fitted parameter: India exp102 cohort_tn fit (T_fit 0.70 for the sweep's seed) and the exp102 Bangladesh free-take fits (own parameters; best seed per structure). Malawi's take is pinned (0.6), so it has no fitted-take curve. Also the Malawi pinned curve under the Madhi trial schedule (42/70/98 d) for the schedule check. Usage: python fitted_take.py"""
import json, importlib.util, sys, numpy as np
import sweep as S
F = S.F; out = []; EXPS = S.EXPS
X135 = S.R._imp('x135b', '135_india_median_age_sweep/run.py')
for (g, sd), r in X135.load().items():
    if g.startswith('cohort_tn') and sd == 20260817:
        res = F.solve_arms(r['bp'], r['spec'], 'india', float(r['T_fit']), S.DOSES['india'], p_u_fn=F.MC.solve_p_U)   # exp102's 3-dose conversion (reproduces the fit's own VE 0.359)
        out.append(dict(site='india', group=g, kind='fitted_take', T=float(r['T_fit']), pU=res['pU'], foi=res['foi'], measures=F.measures(res, windows=S.FINEW + [(6, 23), (4.14, 12), (12, 24), (4, 12)])))
E102 = EXPS / '102_india_bangladesh_maternal_vaccine_interaction/outputs'
for m in ('age_binned', 'infnum'):
    rows = [json.loads(l) for l in open(E102 / f'seed_runs_bd_{m}_freetake.jsonl')]; r = max(rows, key=lambda r: r['joint_logL']); bp = r['best_params']
    spec = (dict(p_age={'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'], '12plus': bp['p_symp_age_12plus']}, order_mult=[1.0, 1.0, 1.0]) if m == 'age_binned' else
            dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']]))
    res = F.solve_arms(bp, spec, 'bangladesh', float(r['course_take']), S.DOSES['bangladesh'])
    if not res['feasible']: print('infeasible bangladesh', m, r['course_take'], res.get('Tmax')); continue
    out.append(dict(site='bangladesh', group=f'cohort_bd|{m}', kind='fitted_take', T=float(r['course_take']), pU=res['pU'], foi=res['foi'], fit_seed=r['seed'], ve_y1_fit=r['ve_y1'], ve_y2_fit=r['ve_y2'], measures=F.measures(res, windows=S.FINEW + [(6, 23), (4.14, 12), (12, 24), (4, 12)])))
for f in S.pick():   # Malawi under the Madhi 3-dose schedule at the pinned take, for the schedule check only
    if f[0] != 'malawi': continue
    res = F.solve_arms(f[3], f[4], 'malawi', 0.6, [42.0, 70.0, 98.0])
    if res['feasible']: out.append(dict(site='malawi', group=f[1], kind='madhi_schedule_pinned', T=0.6, pU=res['pU'], foi=res['foi'], measures=F.measures(res, windows=S.FINEW + [(6, 23), (4.14, 12), (12, 24), (4, 12)])))
with (S.OUT / 'fitted_take.jsonl').open('w') as fh:
    for r in out: fh.write(json.dumps(r) + '\n')
def ve(r, a, b): w = r['measures']['windows']; return np.mean([w[f'{m}-{m + 3}']['ve_det'] for m in range(int(np.ceil(a)), int(b) - 2)])
for r in out: print(r['site'], r['group'][-9:], r['kind'], 'T %.2f pU %.2f foi %.4f' % (r['T'], r['pU'], r['foi']), '| 4.1-12 %.2f | 12-24 %.2f | 6-23 %.2f' % (ve(r, 4.14, 12), ve(r, 12, 24), ve(r, 6, 23)), r.get('ve_y1_fit'), r.get('ve_y2_fit'))
