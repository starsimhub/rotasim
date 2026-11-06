"""Exp 123: icddr,b surveillance: structure comparison in shape mode against the saturated multinomial logL."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
rd = lambda p: [json.loads(l) for l in open(p)]
MODELS = ['infage', 'agebinned', 'infnum', 'mono']; SAT = -917.93
D = pd.read_csv(HERE / 'icddrb_case_age_dist.csv'); print(D.to_string())
F = {m: rd(HERE / f'outputs/fits_{m}_shape.jsonl') for m in MODELS}
L = [f'saturated multinomial logL {SAT}']
for m in MODELS:
    ll = sorted(r['joint_logL'] for r in F[m]); k = F[m][0]['n_params']
    L.append(f"{m:9s} k={k} seeds {[round(v, 2) for v in ll]} best minus saturated {ll[-1]-SAT:+.2f} mat {[round(r['mat_mean_d']) for r in F[m]]} d  wall {[round(r['wall_s']/60) for r in F[m]]} min")
fig, ax = plt.subplots(1, 2, figsize=(10, 4)); x = np.arange(4)
for i, m in enumerate(MODELS): ax[0].scatter([i] * 3, [r['joint_logL'] - SAT for r in F[m]], s=30)
ax[0].axhline(0, color='k', lw=0.8); ax[0].set_xticks(x); ax[0].set_xticklabels(MODELS); ax[0].set_ylabel('logL minus saturated'); ax[0].set_title('3 seeds per structure')
for i, m in enumerate(MODELS): ax[1].scatter([i] * 3, [r['mat_mean_d'] for r in F[m]], s=30)
ax[1].set_xticks(x); ax[1].set_xticklabels(MODELS); ax[1].set_ylabel('mean maternal protection (d)'); ax[1].set_title('maternal duration')
plt.tight_layout(); plt.savefig(HERE / 'figures/structure_comparison.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
