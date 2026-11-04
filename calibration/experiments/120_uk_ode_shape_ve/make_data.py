"""Exp 120: UK pre-vaccine (England & Wales 2008-2012) pooled symptomatic case counts by age bin, in the format of maled_data/malawi_prevax_case_age_dist.csv."""
import pathlib, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; CALIB = HERE.parents[1]
df = pd.read_excel(CALIB / 'UK_prevax_age_2008_2012.xlsx', sheet_name=0, header=0)
df = df.rename(columns={df.columns[0]: 'bin'}).set_index('bin')
edges = [(0, 6), (6, 12), (12, 24), (24, 36), (36, 48), (48, 60)]
out = pd.DataFrame({'age_lo_m': [a for a, b in edges], 'age_hi_m': [b for a, b in edges], 'negatives': 0, 'positives': df.sum(axis=1).to_numpy().astype(int)})
out.to_csv(HERE / 'uk_prevax_case_age_dist.csv', index=False); print(out, out.positives.sum())
