"""Exp 179 analysis: median (min-max) under-2 VE in 2036 and 2045 by schedule, pin, m, booster timing, decline; first year at or above 75%. Writes outputs/neonatal_table.csv and neonatal_summary.txt, figures/neonatal_dose.png."""
import json, glob, re, numpy as np, pandas as pd, pathlib
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; rows = []
for f in sorted(glob.glob(str(H / 'outputs/raw_S*.jsonl'))):
    m = re.match(r'raw_(S\d)_([AB])_m([\d.]+?)(_6mo)?\.jsonl', pathlib.Path(f).name); sch, pin, mm, six = m.group(1), m.group(2), float(m.group(3)), bool(m.group(4))
    recs = [json.loads(l) for l in open(f)]; inc = {}
    for r in recs:
        if r['kind'] == 'year': inc[(r['grp'], r['seed'], r['traj'], r['scen'], r['year'])] = r['inc_lt2']
    for (g, sd, tj, sc, yr), v in list(inc.items()):
        if sc in ('P', 'B2035'):
            u = inc[(g, sd, tj, 'U', yr)]; rows.append(dict(sched=sch, pin=pin, m=mm, btime='6mo' if six else '9mo', traj=tj, grp=g, seed=sd, scen=sc, year=yr, ve=1 - v / u))
D = pd.DataFrame(rows); D.to_csv(H / 'outputs/neonatal_ve_by_fit.csv', index=False)
def first75(x): 
    y = x[x.ve >= 0.75].year; return int(y.min()) if len(y) else None
out = []
for (sch, pin, mm, bt, tj, sc), g in D.groupby(['sched', 'pin', 'm', 'btime', 'traj', 'scen']):
    per = {yr: g[g.year == yr].ve for yr in (2036, 2045)}; fy = [first75(h) for _, h in g.groupby(['grp', 'seed'])]
    out.append(dict(sched=sch, pin=pin, m=mm, btime=bt, traj=tj, scen=sc, ve2036=per[2036].median(), lo2036=per[2036].min(), hi2036=per[2036].max(), ve2045=per[2045].median(), n=per[2036].size, ever75=sum(v is not None for v in fy), med_first=float(np.median([v for v in fy if v])) if any(v for v in fy) else None))
T = pd.DataFrame(out); T.to_csv(H / 'outputs/neonatal_table.csv', index=False)
with open(H / 'outputs/neonatal_summary.txt', 'w') as f: f.write(T.round(3).to_string(index=False))
print(T[(T.btime == '9mo') & (T.scen == 'B2035')].round(2).to_string(index=False)); print(); print(T[(T.btime == '9mo') & (T.scen == 'P')].round(2).to_string(index=False))
print(); print(T[(T.btime == '6mo') & (T.scen == 'B2035')].round(2).to_string(index=False))
