# Exp 94 — Summary

**Result.** All 12 fits (6 seeds x 2 models) converged cleanly on zebra.
Comparison against exp92 (identical design, `TAKE=0.74`):

| model | take | best nh_logL | cost vs exp89 (no VE anchor, -183.50/-201.52) | sus_after_1 range | sus_r2 range | sus_r3 range |
|---|---|---|---|---|---|---|
| age_binned | 0.74 (exp92) | -183.64 | ~0.14 | 0.848-1.0 | 0.445-0.813 | 0.098-0.926 |
| age_binned | **0.6 (exp94)** | -183.98 | ~0.48 | 0.97-1.0 | **0.316-0.619** | 0.002-0.897 |
| infnum | 0.74 (exp92) | -201.90 | ~0.38 | 1.0-1.0 | 0.181-0.845 | 0.278-0.855 |
| infnum | **0.6 (exp94)** | -201.87 | ~0.35 | 0.977-1.0 | 0.228-0.727 | 0.082-0.904 |

**Observations.**
- **Natural-history fit cost is essentially unchanged** between take=0.6
  and take=0.74 (both ~0.1-0.5 log-units above exp89's unconstrained
  optimum) — the VE targets are satisfiable at either take value without
  meaningfully sacrificing fit to MAL-ED's own incidence/survival data.
- **age_binned shows a real, mechanistically-expected shift**: `sus_r2`
  moves down (0.445-0.813 -> 0.316-0.619) when take drops from 0.74 to
  0.6 — makes sense, since fewer successful doses (lower take) need each
  successful dose to confer MORE protection (lower residual
  susceptibility) to reproduce the same observed VE. The shift is real
  but the ranges still overlap substantially (roughly the lower half of
  exp92's range) — this is NOT the kind of clean, non-overlapping split
  India's exp85 found between its two competing VE anchors (Nair vs.
  AK's TN estimate). Here, the two `TAKE` assumptions are two different
  readings of the SAME kind of evidence (seroconversion vs. a borrowed
  VE-matched value), not two independently-estimated competing VE
  targets — a much milder perturbation, so a milder ridge shift is the
  expected result, not a surprise.
- **infnum shows no clear shift** — `sus_r2`/`sus_r3` ranges for the two
  take values overlap almost completely. infnum's order-keyed p_symp
  apparently has enough flexibility to reproduce the same VE windows
  under either take value without needing a sus_r2/sus_r3 shift the way
  age_binned does.
- `ve_y2` still systematically overshoots its 0.244 target at both take
  values (0.39-0.60 here vs. exp92's 0.32-0.64) — the take revision does
  not resolve this known tension (same shared order-chain limitation
  noted in exp92's SUMMARY).

**Conclusion.** Take=0.6 (justified by three independent Bangladesh
Rotarix seroconversion trials, 56-67% centered ~60% — a more direct,
better-anchored estimate than the borrowed-from-India 0.74) is adopted
as the primary pin going forward. The ridge shift it produces is real
for age_binned but modest, not a decisive relocation — unlike India's
Nair-vs-AK-TN split, Bangladesh's two take choices don't carve out
clearly separate parameter regions. Downstream population-impact/
booster conclusions (exp90/91) are UNLIKELY to change much given this
overlap, but have not yet been re-simulated under this ridge — that's
the natural next check (India's exp87 equivalent), not done in this
experiment.

**Next.** Re-simulate exp90/91's population-impact and booster-dose
analyses under this take=0.6 ridge to confirm the overlap means the
downstream numbers are robust (or, if they move meaningfully, that would
itself be a notable finding given how similar the two ridges look).
