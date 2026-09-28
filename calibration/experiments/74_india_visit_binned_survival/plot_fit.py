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

fig, ax = plt.subplots(figsize=(8, 6))
ax.step(km_t, km_s, where='post', color='gray', lw=2, label='MAL-ED data (Kaplan-Meier)')
ax.plot(pred['age_m'], pred['p0'], '-', color='tab:blue', lw=2,
         label=f"exp74 best fit (seed {best['seed']}, visit-binned likelihood)")
ax.axhline(0.75, color='gray', ls=':', lw=1)
ax.axvline(15.1, color='red', ls='--', lw=1.5, label='real Q25 = 15.1mo')
ax.axvline(q25, color='tab:blue', ls='--', lw=1.5, label=f'exp74 Q25 = {q25:.1f}mo')
ax.axvline(12.0, color='green', ls=':', lw=1, alpha=0.7, label='monthly->quarterly switch')
ax.set_xlabel('Age (months)'); ax.set_ylabel('P(not yet detected)')
ax.set_title(f"Exp 74: visit-binned survival likelihood, best fit (logL={best['best_logL']:.2f})")
ax.legend(fontsize=9)
ax.set_xlim(0, 36)
plt.tight_layout()
FIG_DIR = HERE / 'figures'; FIG_DIR.mkdir(exist_ok=True)
plt.savefig(FIG_DIR / 'binned_fit_vs_data.png', dpi=140, bbox_inches='tight')
print(f"Saved figures/binned_fit_vs_data.png (Q25={q25:.1f}mo vs real 15.1mo)")
