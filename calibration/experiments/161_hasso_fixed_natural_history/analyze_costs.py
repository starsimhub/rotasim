"""Exp 161: cost of fixing the natural history at published values, per Hasso site (best-of-seeds fixed-variant objective vs best 'free' objective, same setup).
Interim use: if a site has no 'free' fit yet, falls back to its earlier unconstrained fit re-scored? -> NO: prints 'reference pending'. Writes outputs/analysis.txt."""
import json, glob, pathlib, numpy as np
# '*' = cost taken against a provisional reference (earlier unconstrained fit or best other variant), not yet this experiment's own free fit. All costs are differences of DE point fits, i.e. search-limited both ways.
HERE = pathlib.Path(__file__).resolve().parent; THR = {'vellore': (7, 7.03), 'velaz': (3, 3.91), 'gladsig': (3, 3.91)}
rows = {}
OLD = {'india': -1674.67069728187, 'malawi': -1456.4980684282575, 'bangladesh': -1554.3559465256585}   # earlier unconstrained infnum fits of the same setup (exp132/127/141; base_beta bound 3.0 not 6.0, so a lower bound on the free optimum; Bangladesh scaled as exp146)
for f in glob.glob(str(HERE / 'outputs/fits_*_*.jsonl')):
    for l in open(f):
        r = json.loads(l); rows.setdefault((r['country'], r['variant']), []).append(r)
out = ['country variant | seeds | best objective (seed spread) | cost vs free | df, threshold | verdict | sigma after 1/2/3 | P(symp) by order | maternal d | base_beta | extras']
for c in ('india', 'malawi', 'bangladesh', 'guatemala'):
    free_best = max((r['objective'] for r in rows.get((c, 'free'), [])), default=None)
    for v in ('free', 'vellore', 'velaz', 'gladsig'):
        R = rows.get((c, v))
        if not R: continue
        b = max(R, key=lambda r: r['objective']); ob = [r['objective'] for r in R]; lower = False
        if v == 'free': ref = None
        elif free_best is not None: ref = free_best
        else:
            cand = [max(r['objective'] for r in RR) for (cc, vv), RR in rows.items() if cc == c and vv != v] + ([OLD[c]] if c in OLD else [])
            ref = max(cand) if cand else None; lower = ref is not None
        cost = np.nan if ref is None else ref - b['objective']
        if v == 'free': verdict = 'reference'
        elif ref is None: verdict = 'reference pending'
        else:
            df, th = THR[v]
            if lower: verdict = 'large vs earlier unconstrained fit (search-limited; free fit pending)' if cost > th else 'undetermined until free fit lands'
            else: verdict = 'REJECTED' if cost > th + 1 else 'borderline' if cost > th - 1 else 'not rejected'
        ex = {k: (round(x, 3) if isinstance(x, float) else x) for k, x in b['extras'].items()}
        out.append(f"{c} {v} | {len(R)} | {b['objective']:.2f} ({min(ob):.2f} to {max(ob):.2f}) | {cost:.2f}{'*' if lower else ''} | {THR.get(v, ('-', '-'))} | {verdict} | {np.round(b['sigma'][1:], 2).tolist()} | {np.round(b['order_mult'], 2).tolist()} | {b['mat_mean_d']:.0f} | {b['base_beta']:.3f} | {ex}")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(out) + '\n'); print('\n'.join(out))
