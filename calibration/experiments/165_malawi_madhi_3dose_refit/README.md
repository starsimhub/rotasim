# Exp 165 — Malawi refit to the Madhi 2010 anchor on its 3-dose schedule

**Date:** 2026-11-24 (written before the full runs; smoke tests only).

**Question.** The Malawi fits (exp96/97/127) applied the Madhi et al. 2010 efficacy (49.4%, 95% CI 19.2–68.3) to a 2-dose 42/70 d model, but the trial gave vaccine or placebo at 6, 10 and 14 weeks (two-dose arm: two vaccine doses plus one placebo; three-dose arm: three vaccine doses). The exp164 overlay showed that the 3-dose schedule raises 4–12 month VE from 0.33 to 0.56 at the same per-dose take. What does the Malawi natural history look like when it is fitted to Madhi on the schedule the trial used?

**Design.** Same Hasso Malawi case-age curve, parameters, bounds and optimiser as exp127 (`run_one_fit.py` copy; DE popsize 12, 80 iterations; warm starts = the exp124 fits of the same structure; seeds 1501, 1502 are Latin-hypercube seeds, not independent of the warm starts). Structures: age_binned and infnum. Modes:
- **madhi3**: Hasso shape + Gaussian on the direct cohort VE (symptomatic) over 16 weeks (2 weeks after the third dose) to 12 months, with doses at 42/70/98 d, against 0.494 (sigma (0.683 − 0.192)/3.92 = 0.125).
- **madhi3_its**: madhi3 plus the exp127 ITS population anchor (programme 2-dose 42/70 d, coverage 0.89, <12 m VE 0.37, sigma 0.056).
Per-dose take is shared across both anchors: p_U is solved so the 2-dose 42/70 d programme course has take 0.6 (exp127/exp97 pin), and the Madhi arm applies that per-dose take to its three doses; maternally protected infants take m x p_U with m = 0.43. The 3-dose schedule runs in the exp101 cohort module, which has two maternal tracks, so a third dose adds nothing extra for an infant still maternally protected who already took two doses (a second-order effect, about (0.43 p_U)^2).

**Reference and decision rule (fixed before the runs).** References: the exp124 shape-only fits (no VE anchor) and exp127 (ITS only). Report for each fit: Hasso case-age log-likelihood, Madhi VE, ITS VE, maternal duration, sigma, order weights. Cost of anchoring = shape-only log-likelihood minus the fit's case-age log-likelihood; compare with half the chi-square 95% point for the added constraints (1.92 per constraint). The anchor is met if the achieved VE lies within the 95% CI (0.19–0.68 for Madhi; 0.25–0.47 for ITS).

**Caveats.** The Madhi estimate is against severe RVGE and is applied to the model's symptomatic outcome (as in exp97); it pools the 2-dose and 3-dose arms while the fit uses the 3-dose schedule only (the 2-dose arm's weeks were not verified); the Madhi window starts at 16 weeks (exp97 used 10 weeks); point fits; Malawi has no birth-cohort data, so sus_r2/sus_r3 stay weakly identified.
