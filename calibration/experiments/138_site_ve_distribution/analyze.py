"""Exp 138: <2 y symptomatic VE (no booster, blind 9-month booster, increment) at each fit's own FOI (x1), by site and fit family, primary coverage 0.85.
Figure 1: common course take 0.7 (data from exp137, which includes India from exp135). Figure 2: each fit at its own fitted course take (this experiment's runs; Malawi take pinned at 0.6)."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
IDX = [0, 1, 2]
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
REF = {(r['site'], r['grp'], r['seed']): r for r in RAW if r['scen'] == 'ref'}
rows = []
for r in RAW:
    if r['scen'] == 'ref' or r.get('infeasible'): continue
    ref = REF[(r['site'], r['grp'], r['seed'])]; ir, iru, pct = np.array(r['ir_symp']), np.array(ref['ir_symp']), np.array(r['pct']); w = pct[IDX] / pct[IDX].sum()
    rows.append(dict(site=r['site'], grp=r['grp'], seed=r['seed'], scen=r['scen'], T=r['T'], T_src=r['T_src'], med_first=ref['med_first'], ve=100 * (1 - float(w @ ir[IDX]) / float(w @ iru[IDX]))))
fit = pd.DataFrame(rows)
com = pd.read_csv(EXPS / '137_cross_site_foi_gradient/outputs/cross_site_ve.csv'); com = com[(com.foi == 1.0) & com.scen.isin(['none', 'blind'])].copy()
com['T'] = 0.7
FAM = lambda g: 'Hasso-curve fits' if g.startswith('hasso') else 'cohort / surveillance fits'
STRUCT = lambda g: 'infnum' if 'infnum' in g else ('mono' if 'mono' in g else ('infage' if 'infage' in g else 'age-binned'))
MK = {'age-binned': 'o', 'infnum': 's', 'infage': '^', 'mono': 'D'}
FC = {'cohort / surveillance fits': 'C0', 'Hasso-curve fits': 'C1'}


def table(d):
    w = d.pivot_table(index=['site', 'grp', 'seed'], columns='scen', values='ve').reset_index(); w['inc'] = w['blind'] - w['none']
    w = w.merge(d.groupby(['site', 'grp', 'seed'])['med_first'].first().reset_index(), on=['site', 'grp', 'seed'])
    if 'T' in d: w = w.merge(d.groupby(['site', 'grp', 'seed'])['T'].first().reset_index().rename(columns={'T': 'take'}), on=['site', 'grp', 'seed'])
    return w


_c = table(com); _c = _c[_c.grp.map(lambda g: not g.startswith('hasso'))].groupby('site').med_first.median().sort_values()
SITES = [(s_, {'bangladesh': 'Bangladesh', 'india': 'India', 'malawi': 'Malawi'}[s_]) for s_ in _c.index]
def figure(d, title, path, note, show_take=False):
    w = table(d); fig, ax = plt.subplots(1, 3, figsize=(19, 5.8), sharey=False); L = []
    for j, (col, lab) in enumerate((('none', 'No booster'), ('blind', 'Blind 9-month booster (take 0.85)'), ('inc', 'Booster increment (points)'))):
        a = ax[j]; pos = 0; ticks = []; tl = []
        for s, sl in SITES:
            ws = w[w.site == s]; xs = []
            for k, fam in enumerate(('cohort / surveillance fits', 'Hasso-curve fits')):
                q = ws[ws.grp.map(FAM) == fam]
                if q.empty: pos += 1; continue
                x = pos + k * 1.1; xs.append(x)
                if len(q) >= 3: a.boxplot(q[col], positions=[x], widths=0.55, showfliers=False, boxprops=dict(color=FC[fam]), medianprops=dict(color=FC[fam]), whiskerprops=dict(color=FC[fam]), capprops=dict(color=FC[fam]))
                for st, qq in q.groupby(q.grp.map(STRUCT)):
                    a.scatter(x + np.random.default_rng(0).uniform(-0.15, 0.15, len(qq)), qq[col], marker=MK[st], s=22, color=FC[fam], alpha=0.8, label=f'{fam}, {st}' if (s == 'malawi' or True) else None)
                if show_take:
                    lo, hi = q['take'].min(), q['take'].max(); a.text(x, 0.99, 'take\n' + f"{lo:.2f}" + (f"-{hi:.2f}" if hi - lo > 0.005 else '') + ('†' if s == 'malawi' else ''), transform=a.get_xaxis_transform(), ha='center', va='top', fontsize=7, color=FC[fam], bbox=dict(fc='white', ec='none', alpha=0.7, pad=1))
                if j == 0: L.append(f'{sl} | {fam}: n={len(q)} no-booster {q["none"].min():.1f}-{q["none"].max():.1f} (median {q["none"].median():.1f}); blind {q["blind"].min():.1f}-{q["blind"].max():.1f} (median {q["blind"].median():.1f}); increment {q["inc"].min():.1f}-{q["inc"].max():.1f} (median {q["inc"].median():.1f})')
            mf = ' | '.join(f"{'cohort' if fam.startswith('cohort') else 'Hasso'} {ws[ws.grp.map(FAM) == fam].med_first.median():.1f}" for fam in ('cohort / surveillance fits', 'Hasso-curve fits') if (ws.grp.map(FAM) == fam).any())
            ticks.append(np.mean(xs) if xs else pos); tl.append(f'{sl}\n1st infection (mo):\n{mf}'); pos += 3.6
        y0, y1 = a.get_ylim(); a.set_ylim(y0, y1 + 0.16 * (y1 - y0)) if show_take else None
        a.set_xticks(ticks); a.set_xticklabels(tl); a.set_title(lab, fontsize=10); a.grid(alpha=0.25, axis='y'); a.set_ylabel('<2y symptomatic VE (%)' if j < 2 else 'increment (points)')
    h, l = ax[0].get_legend_handles_labels(); u = dict(zip(l, h))
    fig.legend(u.values(), u.keys(), loc='lower center', bbox_to_anchor=(0.5, 0.025), ncol=3, fontsize=7); fig.suptitle(title, fontsize=10); fig.text(0.5, 0.004, note, ha='center', fontsize=7)
    plt.tight_layout(rect=(0, 0.13, 1, 0.95)); plt.savefig(path, dpi=130); plt.close(); return L


L1 = figure(com, 'Predicted <2y symptomatic VE at each fit own FOI (x1), primary coverage 0.85, COMMON course take 0.7', HERE / 'figures/site_ve_common_take.png',
            'Each marker is one fit (seed); boxes where n >= 3. Sites ordered by median age of first infection of the cohort / surveillance fits. Bangladesh Hasso: only infnum seed 111 can reach take 0.7. MCV1 (blind booster): India 0.97, Bangladesh 0.96, Malawi 0.89.')
L2 = figure(fit, 'Predicted <2y symptomatic VE at each fit own FOI (x1), primary coverage 0.85, each fit at its OWN FITTED course take', HERE / 'figures/site_ve_fitted_take.png',
            'Fitted take is noted under each group († Malawi take is pinned at 0.6, not fitted). Sites ordered by median age of first infection of the cohort / surveillance fits. No Hasso-curve Bangladesh fits (take not fitted).', show_take=True)
w2 = table(fit).merge(fit.groupby(['site', 'grp', 'seed'])['T'].first().reset_index(), on=['site', 'grp', 'seed'])
L = ['=== COMMON TAKE 0.7 (cov 0.85, FOI x1) ==='] + L1 + ['', '=== FITTED TAKE (cov 0.85, FOI x1) ==='] + L2 + ['', 'take range by family: '] + [f'{s} {f}: {g['T'].min():.2f}-{g['T'].max():.2f}' for (s, f), g in w2.assign(f=w2.grp.map(FAM)).groupby(['site', 'f'])]
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); w2.to_csv(HERE / 'outputs/fitted_take_ve.csv', index=False); table(com).to_csv(HERE / 'outputs/common_take_ve.csv', index=False); print('\n'.join(L))
