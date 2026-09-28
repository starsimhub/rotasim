# Exp 73 — India: can risk heterogeneity ("frailty") reproduce the 12-month plateau?

**Question.** exp72 ruled out detection-model misspecification as the cause
of the `Q25` miss: the real Kaplan-Meier curve shows a sharp drop-and-
plateau right at 12 months that a smooth, constant-force-of-infection,
homogeneous-susceptibility cohort model cannot produce, no matter how the
detection constants are tuned. Per AK (2026-09-28): seasonality is an
unlikely explanation (children were enrolled at different calendar times,
so a fixed seasonal FOI should average out across the cohort), and AK's own
separate strain-typing work doesn't show a clear <1y-vs->1y strain split
(though AK is re-checking this), making two-strain a less immediately
attractive first move. **Risk heterogeneity ("frailty") is the more
standard survival-analysis mechanism for exactly this shape**: if some
fraction of the cohort is persistently higher-risk, they get detected early
and leave the risk pool, leaving an increasingly low-risk residual
population whose detection rate looks flat — a textbook frailty-mixture
effect on aggregate survival curves, not a bespoke fix.

**Plan.**
- Same scope as exp72: freeze all 12 transmission/immunity parameters and
  the population-level equilibrium (`foi_eq`, hence IR-by-age too) at
  exp71's confirmed optimum. Detection constants stay at their real/literature
  values (not exp72's fitted detection params, to isolate frailty's effect
  cleanly rather than stacking two speculative mechanisms).
- **2-class discrete frailty mixture** on top of the existing
  order-dependent susceptibility (`sigma`): a fraction `f_hi` of the cohort
  is "high-risk" with per-infection susceptibility multiplied by `RR`
  relative to "low-risk" (fraction `1-f_hi`); the low-risk multiplier is
  solved from a mean-1 constraint (`f_hi*RR + (1-f_hi)*1 = ...` normalized
  so the population-average susceptibility matches the frozen fit exactly,
  isolating heterogeneity's effect from any change in average risk). Only
  2 free parameters: `f_hi` (bounds [0.05, 0.6]) and `RR` (bounds [1.5, 30],
  log-scale search).
- Run `cohort_model.simulate_cohort` ONCE PER CLASS (same `foi_eq`, scaled
  `sigma`), mix each class's detected-count distribution (`p0`/`p1`/`p2`)
  by population weight to get the aggregate survival curve and
  `repeat_frac` — both are now genuine mixtures, not a single homogeneous
  cohort.
- Optimize `{f_hi, RR}` against the real composite likelihood (IR-by-age
  is frozen/constant, included only for comparability; real `repeat_frac`
  and real survival-curve likelihood are what actually drive the fit).

**Success criteria.** If a 2-class frailty split can reproduce the real
curve's sharp-drop-then-plateau shape (visually, and by closing most of the
`Q25` gap), that's a strong, mechanistically well-motivated candidate to
build properly into the full ABM/ODE pipeline. If even a large risk
contrast (high `RR`, extreme `f_hi`) can't produce a plateau flat enough to
match the real data, that argues frailty alone isn't sufficient either, and
would push back toward strain-based heterogeneity or some other structural
change AK's data can help rule in or out.
