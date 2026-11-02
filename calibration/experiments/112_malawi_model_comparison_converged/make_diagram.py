"""Exp 112: diagram of the Malawi model structure and parameters being fitted/tested (exp101/110/111/112)."""
import pathlib
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = pathlib.Path(__file__).resolve().parent
FIT, FIX, PROF, VAX = '#dbe9f6', '#eeeeee', '#fde0b8', '#dff0d8'
fig, ax = plt.subplots(figsize=(16, 12)); ax.set_xlim(0, 16); ax.set_ylim(0, 12); ax.axis('off')
def box(x, y, w, h, txt, fc, fs=9, bold=False, ec='k'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal')
def arr(x0, y0, x1, y1, txt=None, tx=0, ty=0.17, fs=8, ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=12, lw=1.1, ls=ls, connectionstyle=f'arc3,rad={rad}'))
    if txt: ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, txt, ha='center', fontsize=fs)
def head(y, txt): ax.text(0.15, y, txt, fontsize=12, fontweight='bold')

# ---------- A: transmission and natural history ----------
head(11.65, 'A. Transmission and natural history (ODE, age-structured; fitted to Malawi case-age distribution)')
box(0.2, 10.2, 1.9, 0.9, 'Births', FIX); box(2.6, 10.1, 2.7, 1.1, 'M: maternally protected\n6-stage Erlang chain\nmean duration ≈ 90–105 d', FIT, 8.5)
arr(2.1, 10.65, 2.6, 10.65)
box(5.9, 10.2, 1.5, 0.9, 'S₀\nσ₀ = 1', FIX); arr(5.3, 10.65, 5.9, 10.65, 'rate_M', ty=0.1)
box(8.0, 10.2, 1.5, 0.9, 'IS\nsymptomatic phase\nrel. trans 1, 5 d', FIX, 7.5); box(10.0, 10.2, 1.5, 0.9, 'IA\nasymptomatic phase\nrel. trans 0.1, 8 d', FIX, 7.5)
box(12.0, 10.2, 1.4, 0.9, 'R\nrecovered, protected\nmean 91 d', FIX, 7.5)
arr(7.4, 10.65, 8.0, 10.65, 'λσ', ty=0.12); arr(9.5, 10.65, 10.0, 10.65); arr(11.5, 10.65, 12.0, 10.65)
box(13.9, 10.2, 1.9, 0.9, 'S₁, S₂, S₃₊\nσ₁ = sus_after_1\nσ₂ = σ₁·sus_r2\nσ₃ = σ₂·sus_r3', FIT, 7.5)
arr(13.4, 10.65, 13.9, 10.65); ax.annotate('', xy=(8.75, 10.15), xytext=(14.85, 10.15), arrowprops=dict(arrowstyle='-|>', lw=1.0, ls='--', connectionstyle='arc3,rad=-0.1'))
ax.text(11.8, 9.5, 're-exposure of S₁₊ at rate λσⱼ starts infection j+1 (R wanes into S₁₊ after ~91 d)', fontsize=8, ha='center')
ax.text(2.6, 9.85, 'vaccinated-while-maternal infants exit M into S₁ / S₂ (panel C)', fontsize=7.5, style='italic')
ax.text(0.2, 9.2, 'λ(t) = 7 · base_beta · (IS + 0.1·IA)/N   |   fitted (blue): base_beta, sus_after_1, sus_r2, sus_r3, maternal titer median / gsd / half-life / Hill slope / efficacy (→ duration of M)   |   fixed (grey): durations, contacts, births/deaths',
        fontsize=8, style='italic')

# ---------- B: symptom layer ----------
head(8.85, 'B. Symptom layer (observation only; reweights infections, does not change transmission): P(symptomatic | infection of order k, age a)')
box(0.2, 7.0, 7.3, 1.5, 'infnum+age (infage, 14 params; the working model)\nP = p_age(a) × mult_k,   mult = [1, symp_r2, symp_r2·symp_r3]\np_age: 3 params (<6 m, 6–11 m, 12+ m)\nsymp_r2 is the order-2 multiplier profiled in exp108/110', PROF, 8.5)
box(7.9, 7.0, 7.9, 1.5, 'infnum (12 params; non-monotone)\nP = p_order1, p_order2, p_order3+  (free, no age)\nexp101/112 smoke: fits ~10 logL better than infnum+age, but VE 0.24–0.29, maternal duration ~30 d,\nand order-2 ≫ order-1 (artefact: vaccine then raises first-infection symptoms)', FIT, 8.5)
box(0.2, 5.4, 7.3, 1.3, 'monotone infnum (mono, 12 params)\nP = p_order1 × [1, p_r2, p_r2·p_r3]   (no age; can only decline with order)', FIT, 8.5)
box(7.9, 5.4, 7.9, 1.3, 'age_binned (12 params)\nP = p_age(a) only (3 params), no order dependence', FIT, 8.5)

# ---------- C: vaccine ----------
head(4.9, 'C. Vaccine mechanism (cohort for fitting; population ODE with herd effects for impact)')
box(0.2, 3.1, 4.8, 1.5, 'Primary series: 2 doses (42 d, 70 d)\ncourse take T = 0.6 (fixed) = 1 − ∏(1 − p_dose),\nindependent doses, averaged over maternal\nstatus at dose ages; p_U solved so T is met\n(not a <2 y quantity); max T ≈ 0.75–0.78 at m = 0.43', VAX, 8.3)
box(5.3, 3.1, 4.5, 1.5, 'Per-dose take (probability a dose takes), by maternal status\np_U = per-dose take, unprotected infant (solved)\nm = relative take: p_M = m · p_U in a maternally protected infant\nm = 0.43 (fixed; ROTAHOST proxy; 0.70 in exp109)', VAX, 8.3)
box(10.1, 3.1, 5.7, 1.5, 'A taking dose advances the infection-order counter (leaky, VE ≤ take)\nunprotected taker: S_j → S_j+1 now\nmaternally protected taker: stays in M on track t+1 (t = takes so far),\nexits M into S_min(t,3) instead of S₀', VAX, 8.3)
arr(5.0, 3.85, 5.3, 3.85); arr(9.8, 3.85, 10.1, 3.85)
box(0.2, 1.4, 7.4, 1.4, 'Booster (population model; exp103/105/106/111): single dose at 6 or 9 months,\nbooster take 0.85 (assumed more immunogenic), p_M = m · 0.85', VAX, 8.5)
box(8.0, 1.4, 7.8, 1.4, 'Booster coverage rules at MCV1 = 0.89 (WUENIC 2024):\nblind (all children) · any dose (d ≥ 1) · full series (d = n) · primcov (= primary coverage)\nprimary coverage 0.664 / 0.89, cascade C_j = cov^(1/2^(n−j))', VAX, 8.5)

# ---------- D: targets and legend ----------
head(0.95, 'D. Fit targets and what is being compared')
ax.text(0.2, 0.15, 'Targets: Malawi pre-vaccine case age distribution (QEH Blantyre; natural-history logL)  +  Madhi VE 0.494 ± 0.125 (70 d–12 m; "ve" mode only).    '
        'Exp110 profiled symp_r2 ∈ {0, .25, .5, .75, 1};  exp112 compares the four structures above at converged search effort.', fontsize=8.5, wrap=True)
for i, (c, t) in enumerate([(FIT, 'fitted parameter / structure'), (PROF, 'profiled parameter'), (FIX, 'fixed'), (VAX, 'vaccine assumption')]):
    ax.add_patch(FancyBboxPatch((6.2 + i * 2.5, 0.95), 0.25, 0.25, boxstyle='round,pad=0.01', fc=c, ec='k', lw=0.8)); ax.text(6.55 + i * 2.5, 1.07, t, fontsize=8, va='center')
plt.tight_layout(); plt.savefig(HERE / 'figures/model_diagram.png', dpi=130)
