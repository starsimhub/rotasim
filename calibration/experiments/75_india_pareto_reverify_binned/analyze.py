import json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
FIG_DIR = HERE / 'figures'; FIG_DIR.mkdir(exist_ok=True)

PARAM_NAMES = ['log_base_beta', 'sus_after_1', 'sus_r2', 'sus_r3',
               'log_titer_median', 'titer_gsd', 'titer_half_life_days', 'hill_slope',
               'maternal_efficacy', 'p_symp_age_0_6', 'p_symp_age_6_11', 'p_symp_age_12plus']

REAL_M6, REAL_611, REAL_1223, REAL_RF, REAL_Q25 = 0.396, 1.706, 0.609, 0.1385, 15.1


def load(name):
    rows = []
    for l in open(HERE / 'outputs' / f'{name}_raw.jsonl'):
        d = json.loads(l)
        row = dict(target=d['target'], achieved_6m=d['achieved']['ir_symp']['<6m'],
                   achieved_611m=d['achieved']['ir_symp']['6-11m'],
                   achieved_1223m=d['achieved']['ir_symp']['12-23m'],
                   repeat_frac=d['achieved']['repeat_frac'], q25=d['achieved']['q25'])
        row.update(d['best_params'])
        rows.append(row)
    return pd.DataFrame(rows).sort_values('target').reset_index(drop=True)


df_m6 = load('m6')
df_rf = load('repeatfrac')
df_m6.to_csv(HERE / 'outputs' / 'm6_summary.csv', index=False)
df_rf.to_csv(HERE / 'outputs' / 'repeatfrac_summary.csv', index=False)

print("=== m6 sweep (re-verifies exp69) ===")
print(df_m6[['target', 'achieved_6m', 'achieved_611m', 'achieved_1223m', 'repeat_frac', 'q25']].round(3).to_string(index=False))
print("\n=== repeatfrac sweep (re-verifies exp70 Sweep B) ===")
print(df_rf[['target', 'achieved_6m', 'achieved_611m', 'achieved_1223m', 'repeat_frac', 'q25']].round(3).to_string(index=False))

# ---- Figure 1: m6 sweep frontier (mirrors exp69) ----
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(df_m6['achieved_6m'], df_m6['achieved_611m'], 'o-', color='tab:blue')
ax.plot(REAL_M6, REAL_611, '*', color='red', markersize=20, zorder=5)
ax.set_xlabel('Achieved <6m IR'); ax.set_ylabel('Achieved 6-11m IR')
ax.set_title("Exp 75 Sweep A (re-verify exp69):\n<6m/6-11m frontier under corrected likelihood")
plt.tight_layout()
plt.savefig(FIG_DIR / 'm6_frontier.png', dpi=140, bbox_inches='tight')

# ---- Figure 2: repeatfrac sweep, IR + Q25 vs target (mirrors exp70 + new Q25 panel) ----
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
for ax, (col, ylabel, real_y) in zip(axes, [
        ('achieved_6m', 'IR <6m', REAL_M6), ('achieved_611m', 'IR 6-11m', REAL_611),
        ('achieved_1223m', 'IR 12-23m', REAL_1223), ('q25', 'Q25 (months)', REAL_Q25)]):
    ax.plot(df_rf['target'], df_rf[col], 'o-', color='tab:purple')
    ax.axvline(REAL_RF, color='red', ls='--', lw=1, alpha=0.7)
    ax.axhline(real_y, color='red', ls=':', lw=1, alpha=0.7)
    ax.set_xlabel('target repeat_frac'); ax.set_ylabel(ylabel)
plt.suptitle("Exp 75 Sweep B (re-verify exp70 Sweep B): IR-by-age AND Q25 vs. pinned repeat_frac\n"
             "(red dashed = real repeat_frac; red dotted = real value on each y-axis)", y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / 'repeatfrac_sweep_with_q25.png', dpi=140, bbox_inches='tight')

print("\nSaved figures/m6_frontier.png and figures/repeatfrac_sweep_with_q25.png")
