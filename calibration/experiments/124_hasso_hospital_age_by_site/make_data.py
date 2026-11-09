"""Exp 124: case-age data from Hasso-Agopsowicz et al. 2019 (CID 69:1071), Appendix Table S2 (pre-vaccine rotavirus hospital admissions, expected
cumulative proportion by age from the paper's log-logistic fits).  Builds per-country n-weighted pooled case-age tables (pseudo-counts = n x proportion)
for Bangladesh (4 datasets), India (3) and Malawi (1), in 9 age bins to 60 months, in the format of the exp120 UK csv."""
import pathlib, re, pandas as pd, numpy as np
HERE = pathlib.Path(__file__).resolve().parent
df = pd.read_csv(HERE / 'hasso2019_tableS2_hospital.csv', dtype=str)
num = lambda s: float(str(s).replace('·', '.').replace('%', '')) / 100.0
AGES = {'2m': 2, '10w': 2.3, '14w': 3.2, '4m': 4, '6m': 6, '9m': 9, '12m': 12, '24m': 24, '36m': 36, '48m': 48, '60m': 60}
EDGES = ['2m', '4m', '6m', '9m', '12m', '24m', '36m', '48m', '60m']
cols = {'Bangladesh': 'Bangladesh', 'India': 'India', 'Malawi': 'Malawi'}
allrows = []
for country in cols:
    sub = df[df['Country'] == country].copy(); sub['n'] = sub['n'].str.replace(',', '').astype(float)
    cum = np.array([[0.0] + [num(r[e]) for e in EDGES] for _, r in sub.iterrows()])      # 0, 2m..60m
    props = np.diff(cum, axis=1); mass = props.sum(axis=1, keepdims=True); props = props / mass   # renormalise within 0-60 m
    w = sub['n'].to_numpy() / sub['n'].sum(); pooled = (w[:, None] * props).sum(axis=0); N = sub['n'].sum()
    lo = [0] + [AGES[e] for e in EDGES[:-1]]; hi = [AGES[e] for e in EDGES]
    out = pd.DataFrame({'age_lo_m': lo, 'age_hi_m': hi, 'negatives': 0, 'positives': np.round(pooled * N).astype(int)})
    out.to_csv(HERE / f'hasso_{country.lower()}_case_age.csv', index=False)
    print(country, 'datasets', len(sub), 'N', int(N), 'median (wk) of datasets', sub['50th pc.'].tolist()); print(out.to_string(index=False))
    for (_, r), p in zip(sub.iterrows(), props): allrows.append(dict(country=country, ref=r['Ref'], n=int(r['n']), median_wk=r['50th pc.'], **{f'p_{lo[i]:g}_{hi[i]:g}m': round(float(p[i]), 4) for i in range(len(p))}))
pd.DataFrame(allrows).to_csv(HERE / 'hasso_per_dataset_proportions.csv', index=False)
