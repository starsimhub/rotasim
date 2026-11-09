"""Exp 124: four symptom structures fitted to country-pooled Hasso 2019 hospital case-age curves (shape mode)."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
rd = lambda p: [json.loads(l) for l in open(p)]
MODELS = ['infage', 'agebinned', 'infnum', 'mono']; COUNTRIES = ['bangladesh', 'india', 'malawi']
L = []; fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, c in zip(ax, COUNTRIES):
    n = pd.read_csv(HERE / f'hasso_{c}_case_age.csv').positives.values.astype(float); N = n.sum()
    sat = float((n[n > 0] * np.log(n[n > 0] / N)).sum())
    L.append(f'--- {c}: N = {N:.0f} pseudo-cases, {len(n)} bins, saturated logL {sat:.2f} ---')
    for i, m in enumerate(MODELS):
        r = rd(HERE / f'outputs/fits_{c}_{m}_shape.jsonl'); ll = [x['joint_logL'] for x in r]
        L.append(f"{m:9s} k={r[0]['n_params']} seeds {[round(v, 2) for v in ll]} (minus saturated {[round(v - sat, 2) for v in ll]}) spread {max(ll) - min(ll):.2f} mat {[round(x['mat_mean_d']) for x in r]} d")
        a.scatter([i, i], [v - sat for v in ll], s=30)
    a.axhline(0, color='k', lw=0.8); a.set_xticks(range(4)); a.set_xticklabels(MODELS)
    a.set_title(f'{c} (N={N:.0f})'); a.set_ylabel('logL minus saturated')
plt.tight_layout(); plt.savefig(HERE / 'figures/hasso_structure_by_country.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
