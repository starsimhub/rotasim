"""Exp 125: simulate-and-recover. Data generated from each structure (exp124 Malawi best fit), refitted with all four structures."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
T = json.load(open(HERE / 'outputs/truth.json')); G = ['infage', 'agebinned', 'infnum', 'mono']; K = {'infage': 14, 'agebinned': 12, 'infnum': 12, 'mono': 12}
L = []; fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
for a, ds in zip(ax, ['expected', 'draw']):
    M = np.zeros((4, 4)); L.append(f'===== {ds} tables (N = 806, 9 bins)')
    for i, g in enumerate(G):
        t = T[f'{g}_{ds}']; sat = t['saturated']; res = {f: json.loads(open(HERE / f'outputs/fits_{g}_{ds}_fit-{f}.jsonl').readline()) for f in G}
        L.append(f"generator {g}: logL at truth {t['logL_at_truth']:.2f}, saturated {sat:.2f}, truth minus saturated {t['logL_at_truth'] - sat:+.2f}")
        for j, f in enumerate(G):
            ll = res[f]['joint_logL']; M[i, j] = ll - sat
            L.append(f"   fit {f:9s} logL {ll:9.2f}  minus saturated {ll - sat:+6.2f}  minus truth {ll - t['logL_at_truth']:+6.2f}  AIC {2 * K[f] - 2 * ll:8.1f}  mat {res[f]['mat_mean_d']:.0f} d")
        L.append(f"   best by logL: {max(G, key=lambda f: res[f]['joint_logL'])}; best by AIC: {min(G, key=lambda f: 2 * K[f] - 2 * res[f]['joint_logL'])}")
    im = a.imshow(M, cmap='RdYlGn', vmin=-9, vmax=0)
    for i in range(4):
        for j in range(4): a.text(j, i, f'{M[i, j]:+.1f}', ha='center', va='center', fontsize=9, fontweight='bold' if i == j else None)
    a.set_xticks(range(4)); a.set_xticklabels(G, rotation=30); a.set_yticks(range(4)); a.set_yticklabels(G)
    a.set_xlabel('fitted structure'); a.set_ylabel('generating structure'); a.set_title(f'{ds} table: fit logL minus saturated')
plt.tight_layout(); plt.savefig(HERE / 'figures/recovery_matrix.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L)[:200])
