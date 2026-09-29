import sys, pathlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_one_seed as w

seeds = [json.loads(l) for l in open(HERE / 'outputs' / 'seed_runs.jsonl')]
best = max(seeds, key=lambda s: s['best_logL'])
x = [best['best_params'][k] for k in w.exp57.PARAM_NAMES]
pred = w.model_predict_binned(x)


def km_survival(firstinf):
    times = firstinf[:, 0]; events = firstinf[:, 1]
    order = np.argsort(times); times = times[order]; events = events[order]
    n = len(times); at_risk = n; surv = 1.0
    km_t = [0.0]; km_s = [1.0]; i = 0
    while i < n:
        t = times[i]; d = 0; c = 0; j = i
        while j < n and times[j] == t:
            if events[j] == 1:
                d += 1
            else:
                c += 1
            j += 1
        if d > 0:
            surv *= (1 - d / at_risk); km_t.append(t); km_s.append(surv)
        at_risk -= (d + c); i = j
    return np.array(km_t), np.array(km_s)


km_t, km_s = km_survival(w.exp57.FIRSTINF)
q25 = float(np.interp(0.75, pred['p0'][::-1], pred['age_m'][::-1]))

IR_BINS = ['<6 m', '6-11 m', '12-23 m']
IR_LABELS = ['<6m', '6-11m', '12-23m']
real_ir = [w.exp57.IR_DATA[b][0] / w.exp57.IR_DATA[b][1] * 100 for b in IR_BINS]
model_ir = [pred['ir_symp'][l] for l in IR_LABELS]
real_rf = w.exp57.REPEAT_OBS / w.exp57.REPEAT_N

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

ax = axes[0]
xpos = np.arange(len(IR_LABELS))
ax.bar(xpos - 0.18, real_ir, width=0.36, color='gray', label='MAL-ED data')
ax.bar(xpos + 0.18, model_ir, width=0.36, color='tab:blue',
       label=f"exp74 best fit (seed {best['seed']})")
ax.set_xticks(xpos); ax.set_xticklabels(IR_LABELS)
ax.set_ylabel('Symptomatic IR (per 100 person-months)')
ax.set_title(f"IR by age (repeat_frac: model={pred['repeat_frac']:.3f} vs real {real_rf:.3f})")
ax.legend()
for i, (rv, mv) in enumerate(zip(real_ir, model_ir)):
    ax.annotate(f'{mv:.2f}\n(data {rv:.2f})', (xpos[i] + 0.18, mv), ha='center', va='bottom', fontsize=8)

ax = axes[1]
ax.step(km_t, km_s, where='post', color='gray', lw=2, label='MAL-ED data (Kaplan-Meier)')
ax.plot(pred['age_m'], pred['p0'], '-', color='tab:blue', lw=2,
         label=f"exp74 best fit (seed {best['seed']})")
ax.axhline(0.75, color='gray', ls=':', lw=1)
ax.axvline(15.1, color='red', ls='--', lw=1.5, label='real Q25 = 15.1mo')
ax.axvline(q25, color='tab:blue', ls='--', lw=1.5, label=f'exp74 Q25 = {q25:.1f}mo')
ax.axvline(12.0, color='green', ls=':', lw=1, alpha=0.7, label='monthly->quarterly switch')
ax.set_xlabel('Age (months)'); ax.set_ylabel('P(not yet detected)')
ax.set_title('Age at first detection')
ax.legend(fontsize=9)
ax.set_xlim(0, 36)

plt.suptitle(f"Exp 74 (current standing model): fit vs. real MAL-ED India data (logL={best['best_logL']:.2f})", y=1.02)
plt.tight_layout()
FIG_DIR = HERE / 'figures'; FIG_DIR.mkdir(exist_ok=True)
plt.savefig(FIG_DIR / 'binned_fit_vs_data.png', dpi=140, bbox_inches='tight')
print(f"Saved figures/binned_fit_vs_data.png (Q25={q25:.1f}mo vs real 15.1mo)")
print(f"IR-by-age: model={[round(v,3) for v in model_ir]}  real={[round(v,3) for v in real_ir]}")
