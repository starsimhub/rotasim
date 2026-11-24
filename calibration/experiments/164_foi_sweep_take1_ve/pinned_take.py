"""Exp 164: the fitted-transmission curve at each site's pinned course take (0.6; maternal rule m = 0.43) with the same fine windows, for overlay with the anchors. Usage: python pinned_take.py"""
import json, numpy as np
import sweep as S
F = S.F; out = []
for f in S.pick():
    site, g, sd, bp, spec = f
    res = F.solve_arms(bp, spec, site, 0.6, S.DOSES[site], p_u_fn=(F.MC.solve_p_U if site == 'india' else None))   # India cohort_tn: exp102's 3-dose conversion
    if not res['feasible']: print('infeasible', site, g); continue
    out.append(dict(site=site, group=g, pU=res['pU'], foi=res['foi'], measures=F.measures(res, windows=S.FINEW + [(6, 23), (4.14, 12), (12, 24), (4, 12)])))
with (S.OUT / 'pinned_take.jsonl').open('w') as fh:
    for r in out: fh.write(json.dumps(r) + '\n')
print(len(out), 'written', [(r['site'], r['group'][-8:], round(r['pU'], 3)) for r in out])
