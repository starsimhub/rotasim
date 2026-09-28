"""Diagnostic figure: exp71's best-seed fit (the genuine, confirmed optimum)
vs. real MAL-ED India data -- IR-by-age and the age-at-first-detection
survival curve, so the Q25 miss AK is worried about is directly visible
alongside the rest of the fit (not just described in numbers).
"""
import sys, pathlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
EXP57 = HERE.parents[0] / '57_india_ode_direct_fit'
sys.path.insert(0, str(EXP57.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(EXP57.parents[0] / '55_india_age_structured_ode'))
sys.path.insert(0, str(EXP57))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('exp57_run', str(EXP57 / 'run.py'))
exp57 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(exp57)

seeds = [json.loads(l) for l in open(HERE / 'outputs' / 'seed_runs.jsonl')]
best = max(seeds, key=lambda s: s['best_logL'])
x = [best['best_params'][k] for k in exp57.PARAM_NAMES]
pred = exp57.model_predict(x)


def km_survival(firstinf):
    """Standard Kaplan-Meier product-limit estimator from the real individual-
    level (age_event_months, event_observed) data -- the actual empirical
    curve the model's S(age) is trying to match, not just the Q25 summary."""
    times = firstinf[:, 0]; events = firstinf[:, 1]
    order = np.argsort(times)
    times = times[order]; events = events[order]
    n = len(times); at_risk = n; surv = 1.0
    km_t = [0.0]; km_s = [1.0]
    i = 0
    while i < n:
        t = times[i]; d = 0; c = 0; j = i
        while j < n and times[j] == t:
            if events[j] == 1:
                d += 1
            else:
                c += 1
            j += 1
        if d > 0:
            surv *= (1 - d / at_risk)
            km_t.append(t); km_s.append(surv)
        at_risk -= (d + c)
        i = j
    return np.array(km_t), np.array(km_s)


km_t, km_s = km_survival(exp57.FIRSTINF)

IR_BINS = ['<6 m', '6-11 m', '12-23 m']
labels = ['<6m', '6-11m', '12-23m']
real_ir = [exp57.IR_DATA[b][0] / exp57.IR_DATA[b][1] * 100 for b in IR_BINS]
model_ir = [pred['ir_symp'][l] for l in labels]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

ax = axes[0]
xpos = np.arange(len(labels))
ax.bar(xpos - 0.18, real_ir, width=0.36, color='gray', label='MAL-ED data')
ax.bar(xpos + 0.18, model_ir, width=0.36, color='tab:blue', label=f"exp71 best fit (seed {best['seed']})")
ax.set_xticks(xpos); ax.set_xticklabels(labels)
ax.set_ylabel('Symptomatic IR (per 100 person-months)')
ax.set_title('IR by age: fits well')
ax.legend()
for i, (r, m) in enumerate(zip(real_ir, model_ir)):
    ax.annotate(f'{m:.2f}\n(data {r:.2f})', (xpos[i] + 0.18, m), ha='center', va='bottom', fontsize=8)

ax = axes[1]
S = pred['S']
ax.step(km_t, km_s, where='post', color='gray', lw=2, label='MAL-ED data (Kaplan-Meier)')
ax.plot(exp57.GRID, S, '-', color='tab:blue', lw=2, label='exp71 best fit')
ax.axhline(0.75, color='gray', ls=':', lw=1)
ax.axvline(15.1, color='red', ls='--', lw=1.5, label='real Q25 = 15.1mo')
below = np.where(S <= 0.75)[0]
model_q25 = float(exp57.GRID[below[0]]) if len(below) else float('nan')
ax.axvline(model_q25, color='tab:blue', ls='--', lw=1.5, label=f'model Q25 = {model_q25:.0f}mo')
ax.set_xlabel('Age (months)')
ax.set_ylabel('P(not yet detected)')
ax.set_title(f'Age at first detection: model tracks data through ~10-12mo,\nthen overshoots Q25 by {model_q25-15.1:.0f}mo')
ax.legend(fontsize=9)
ax.set_xlim(0, 36)

plt.suptitle(f"Exp 71 best fit (logL={best['best_logL']:.2f}) vs. real MAL-ED India data\n"
             "IR-by-age looks good; the survival curve shows exactly where the fit is wrong", y=1.02)
plt.tight_layout()
FIG_DIR = HERE / 'figures'
FIG_DIR.mkdir(exist_ok=True)
plt.savefig(FIG_DIR / 'best_fit_vs_data.png', dpi=140, bbox_inches='tight')
print(f"Saved figures/best_fit_vs_data.png (model Q25={model_q25:.1f}mo vs real 15.1mo)")
print(f"IR-by-age: model={[round(m,3) for m in model_ir]}  real={[round(r,3) for r in real_ir]}")
