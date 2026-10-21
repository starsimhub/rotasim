"""Exp 98 analysis: VE by age bin (all-infection and symptomatic) vs the
same-structure coverage-0 reference; <2y pop-weighted VE figure (AK's
preferred style: one panel per coverage, median line + seed range); and
the herd-inclusive age-shift test against Malawi's real positive-case
age proportions."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OUT_DIR = HERE / 'outputs'; FIG_DIR = HERE / 'figures'; FIG_DIR.mkdir(exist_ok=True)

BINS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']
LT2Y = [0, 1, 2]
BEST_TAKE = 0.6
REAL_PROP = {'pre': np.array([442, 665, 310, 32, 2]) / 1451, 'post': np.array([116, 513, 448, 56, 14]) / 1147}

raw = [json.loads(l) for l in open(OUT_DIR / 'raw_results.jsonl')]
ref = {(d['model'], d['seed'], d['foi_scale']): d for d in raw if d['coverage'] == 0.0}
rows = []
for d in raw:
    if d['coverage'] == 0.0:
        continue
    u = ref[(d['model'], d['seed'], d['foi_scale'])]
    out = dict(model=d['model'], seed=d['seed'], foi_scale=d['foi_scale'], coverage=d['coverage'], take=d['take'])
    n = np.array(d['n'])
    for kind in ('all', 'symp'):
        v, r = np.array(d[f'ir_{kind}']), np.array(u[f'ir_{kind}'])
        for i, b in enumerate(BINS):
            out[f've_{kind}_{b}'] = 1 - v[i] / r[i]
        w = n[LT2Y] / n[LT2Y].sum()
        out[f've_{kind}_lt2y'] = 1 - np.dot(w, v[LT2Y]) / np.dot(w, r[LT2Y])
        wa = n / n.sum()
        out[f've_{kind}_all_ages'] = 1 - np.dot(wa, v) / np.dot(wa, r)
    cases_v = np.array(d['ir_symp']) * n; cases_r = np.array(u['ir_symp']) * np.array(u['n'])
    for i, b in enumerate(BINS):
        out[f'prop_post_{b}'] = cases_v[i] / cases_v.sum()
        out[f'prop_pre_{b}'] = cases_r[i] / cases_r.sum()
    rows.append(out)
df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / 'impact_results.csv', index=False)

# ---- Table: VE at the Malawi-realistic point (take 0.6, coverage 0.89, FOI x1.0) ----
pt = df[(df['take'] == BEST_TAKE) & (df['coverage'] == 0.89) & (df['foi_scale'] == 1.0)]
print("=== VE at take=0.6, coverage=0.89, FOI x1.0: median [min, max] across 6 seeds ===")
for m in ['infnum', 'age_binned']:
    s = pt[pt['model'] == m]
    print(f"\n--- {m} ---")
    for kind in ('symp', 'all'):
        cells = []
        for b in BINS + ['lt2y', 'all_ages']:
            c = s[f've_{kind}_{b}']
            cells.append(f"{b}={c.median()*100:.0f}[{c.min()*100:.0f},{c.max()*100:.0f}]")
        print(f"  {kind:4s}: " + "  ".join(cells))

# ---- Required take for 75% <2y symptomatic VE, per seed ----
print("\n=== Required take for 75% <2y symptomatic VE (FOI x1.0) ===")
for m in ['infnum', 'age_binned']:
    for cov in sorted(df['coverage'].unique()):
        reqs = []
        for seed in sorted(df['seed'].unique()):
            s = df[(df['model'] == m) & (df['coverage'] == cov) & (df['foi_scale'] == 1.0) & (df['seed'] == seed)].sort_values('take')
            ve, tk = s['ve_symp_lt2y'].values, s['take'].values
            reqs.append('n/r' if ve.max() < 0.75 else f"{np.interp(0.75, ve, tk):.2f}")
        print(f"  {m:10s} cov={cov:<5}: " + ", ".join(reqs))

# ---- Figure 1: <2y symptomatic VE vs take, one panel per coverage, FOI x1.0 ----
covs = sorted(df['coverage'].unique())
fig, axes = plt.subplots(1, len(covs), figsize=(19, 5.2), sharey=True)
for ax, cov in zip(axes, covs):
    for m, c, ls in [('infnum', 'tab:orange', '-'), ('age_binned', 'tab:blue', '--')]:
        s = df[(df['model'] == m) & (df['coverage'] == cov) & (df['foi_scale'] == 1.0)]
        agg = s.groupby('take')['ve_symp_lt2y'].agg(['median', 'min', 'max'])
        ax.plot(agg.index, agg['median'] * 100, 'o' + ls, color=c, ms=4, label=f'{m} median')
        ax.fill_between(agg.index, agg['min'] * 100, agg['max'] * 100, color=c, alpha=0.15)
    ax.axhline(75, color='black', ls=':', lw=1.2, label='75% target')
    ax.axvline(BEST_TAKE, color='gray', ls='--', lw=1.3, label=f'take={BEST_TAKE} (assumed)')
    ax.set_title(f"coverage={cov}" + (" (Malawi real)" if cov == 0.89 else ""))
    ax.set_xlabel('take')
axes[0].set_ylabel('<2y (pop-weighted) symptomatic VE (%)')
axes[0].legend(fontsize=8, loc='upper left')
plt.suptitle('Exp 98 — Malawi population-level <2y symptomatic VE vs take, Rotarix 2-dose @ 6/10wk, FOI x1.0\n'
             '(solid/dashed = median across 6 ridge seeds; shading = min/max)', y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / 've_lt2y_by_coverage.png', dpi=150, bbox_inches='tight')

# ---- Figure 2: herd-inclusive age-shift test ----
fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(BINS)); wdt = 0.27
ax.bar(x - wdt, (REAL_PROP['post'] - REAL_PROP['pre']) * 100, wdt, color='black', label='Malawi real (positive cases)')
for k, (m, c) in enumerate([('infnum', 'tab:orange'), ('age_binned', 'tab:blue')]):
    s = pt[pt['model'] == m]
    med = np.array([(s[f'prop_post_{b}'] - s[f'prop_pre_{b}']).median() * 100 for b in BINS])
    lo = np.array([(s[f'prop_post_{b}'] - s[f'prop_pre_{b}']).min() * 100 for b in BINS])
    hi = np.array([(s[f'prop_post_{b}'] - s[f'prop_pre_{b}']).max() * 100 for b in BINS])
    ax.bar(x + k * wdt, med, wdt, color=c, yerr=[med - lo, hi - med], capsize=3, label=f'{m} model (seed range)')
ax.axhline(0, color='gray', lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(BINS)
ax.set_ylabel('Change in share of symptomatic cases, pre→post (pct points)')
ax.set_title('Exp 98 — Post-vaccine age shift, herd-inclusive population model\n'
             '(coverage 0.89, take 0.6, FOI x1.0) vs Malawi real')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / 'age_shift_population_model.png', dpi=150, bbox_inches='tight')

print("\n=== Age-shift (pct-pt change in symptomatic case share), take 0.6 / cov 0.89 / FOI x1.0 ===")
print(f"  real      : " + "  ".join(f"{b}={(REAL_PROP['post'][i]-REAL_PROP['pre'][i])*100:+.1f}" for i, b in enumerate(BINS)))
for m in ['infnum', 'age_binned']:
    s = pt[pt['model'] == m]
    print(f"  {m:10s}: " + "  ".join(f"{b}={(s[f'prop_post_{b}'] - s[f'prop_pre_{b}']).median()*100:+.1f}" for b in BINS))
    print(f"  {'':10s}  pre shares: " + "  ".join(f"{b}={s[f'prop_pre_{b}'].median()*100:.1f}" for b in BINS))
