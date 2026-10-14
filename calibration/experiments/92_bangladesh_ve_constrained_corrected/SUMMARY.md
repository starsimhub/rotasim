# Exp 92 — Summary

**Result.** Both fixes (corrected visit-binned survival likelihood,
severity-matched All-RVD target split into Year1/Year2 windows) applied
together. All 12 fits (6 seeds x 2 models) converged.

| model | best nh_logL (this exp) | best logL (exp89, no VE anchor) | cost | ve_y1 (target 0.507) | ve_y2 (target 0.244) |
|---|---|---|---|---|---|
| age_binned | -183.64 | -183.50 | ~0.14 | 0.41-0.52 | 0.32-0.64 |
| infnum | -201.90 | -201.52 | ~0.38 | 0.45-0.46 | 0.46-0.54 |

**Observations.**
- Adding the two-window VE target costs almost nothing in natural-history
  fit quality for either model (<0.5 log-units) — MAL-ED's own
  symptomatic-IR/survival data is **not in meaningful tension** with
  PROVIDE's All-RVD VE targets on their own (without the natural-immunity
  term added in exp93).
- `ve_y1` lands close to its 0.507 target across seeds; `ve_y2` tends to
  land noticeably above its 0.244 target (0.32-0.64 vs. target 0.244,
  within the wide sigma=0.157 but systematically high) — consistent with
  this model's shared order-advancing mechanism not distinguishing
  Year-1 vs Year-2 waning as sharply as PROVIDE's data implies.
- `sus_after_1` stays pinned at/near 1.0 for both models — the VE
  constraint alone (without the natural-immunity term) doesn't pull it
  down; the VE windows are evidently satisfiable mostly through
  `sus_r2`/`sus_r3` movement instead.

**Framing note (important, per conversation with AK 2026-10-14):** this
experiment and exp93 are **sensitivity analyses**, not "corrected"
results relative to exp89. A follow-up direct Cox-model re-analysis of
MAL-ED's own raw Bangladesh data (recurrent-events, Andersen-Gill,
frailty-adjusted) found Bangladesh's own natural-immunity signal is
**inconclusive** (not significant, wide CI spanning both protective and
risk-increasing directions) once properly restricted to Bangladesh only
(an earlier all-8-country pooled version had shown a significant
risk-increasing effect, but that was confounded by cross-country FOI
differences). So we have no independent MAL-ED-internal evidence either
confirming or contradicting PROVIDE's natural-immunity estimate — exp89
(no external anchor) remains the primary baseline; exp92/93 show what
external VE/NI targets would cost if imposed, which is informative in
its own right.

**Next.** Bangladesh's own primary-series `take` pin against real-world
evidence (India's exp79-83 equivalent) — the next planned step in the
Bangladesh arc, independent of this VE/NI-anchor question.
