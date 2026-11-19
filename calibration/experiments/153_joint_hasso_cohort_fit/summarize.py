"""Exp 153 summary: tabulate outputs/fits_*.jsonl and plot shared vs separate-FOI joint fits. Writes outputs/analysis.txt and figures/joint_fit_comparison.png."""
import json, glob, pathlib
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; (HERE / 'figures').mkdir(exist_ok=True)
rows = [json.loads(l) for f in sorted(glob.glob(str(HERE / 'outputs/fits_*.jsonl'))) for l in open(f)]
out = []
out.append('site model variant seed | objective | cohort_composite | hasso_nh(unscaled) x scale | log_prior | take | mat_d | base_beta | base_beta_hasso | sigma | sym')
for r in sorted(rows, key=lambda r: (r['site'], r['model'], r['variant'], r['seed'])):
    out.append(f"{r['site']} {r['model']} {r['variant']} {r['seed']} | {r['objective']:.1f} | {r['cohort_composite']:.1f} | {r['hasso_nh']:.1f} x{r['scale_hasso']:.3f} | {r['log_prior']:.1f} | "
               f"{r['course_take']:.2f} | {r['mat_mean_d']:.0f} | {r['base_beta']:.2f} | {r.get('base_beta_hasso', float('nan')):.2f} | {np.round(r['sigma'], 2).tolist()} | {np.round(r['sym'], 2).tolist()} | {r['wall_s']:.0f}s")
out.append('')
best = {}
for r in rows:
    k = (r['site'], r['model'], r['variant'])
    if k not in best or r['objective'] > best[k]['objective']: best[k] = r
out.append('best-of-2-seeds objective (higher is better) and shared -> sepfoi gain:')
for site in ('bangladesh', 'india'):
    for model in ('agebinned', 'infnum'):
        sh, sp = best[(site, model, 'shared')], best[(site, model, 'sepfoi')]
        out.append(f"{site} {model}: shared {sh['objective']:.1f}  sepfoi {sp['objective']:.1f}  gain {sp['objective'] - sh['objective']:+.1f}"
                   f"  | cohort {sh['cohort_composite']:.1f} -> {sp['cohort_composite']:.1f}  hasso_nh {sh['hasso_nh']:.1f} -> {sp['hasso_nh']:.1f}"
                   f"  | beta_cohort {sp['base_beta']:.2f} beta_hasso {sp['base_beta_hasso']:.2f} (ratio {sp['base_beta_hasso'] / sp['base_beta']:.2f})")
for site in ('bangladesh', 'india'):
    for var in ('shared', 'sepfoi'):
        a, i = best[(site, 'agebinned', var)], best[(site, 'infnum', var)]
        out.append(f"{site} {var}: agebinned {a['objective']:.1f} vs infnum {i['objective']:.1f}  (agebinned - infnum {a['objective'] - i['objective']:+.1f})")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(out) + '\n'); print('\n'.join(out))

fig, ax = plt.subplots(2, 3, figsize=(13, 7))
col = {'shared': '#1f77b4', 'sepfoi': '#d62728'}
for ri, site in enumerate(('bangladesh', 'india')):
    for ci, (key, lab) in enumerate((('objective', 'total objective (with priors)'), ('cohort_composite', 'cohort composite log-lik'), ('hasso_nh', 'Hasso case-age log-lik (unscaled)'))):
        a = ax[ri, ci]
        for xi, model in enumerate(('agebinned', 'infnum')):
            for vi, var in enumerate(('shared', 'sepfoi')):
                ys = [r[key] for r in rows if (r['site'], r['model'], r['variant']) == (site, model, var)]
                a.scatter([xi + (vi - 0.5) * 0.25] * len(ys), ys, color=col[var], s=40, label=var if xi == 0 else None)
        a.set_xticks([0, 1]); a.set_xticklabels(['age_binned', 'infnum']); a.set_xlim(-0.6, 1.6); a.set_title(f'{site}: {lab}', fontsize=9)
        if ri == 0 and ci == 0: a.legend(title='FOI')
fig.suptitle('Exp 153: joint Hasso + cohort fits, shared vs separate base_beta (2 seeds each, higher is better)'); fig.tight_layout()
fig.savefig(HERE / 'figures/joint_fit_comparison.png', dpi=130)
