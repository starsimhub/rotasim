# Exp 77 — India: does exp61's VE-constrained `sus_r2` narrowing survive the likelihood correction?

**Question.** exp61 found that adding a direct-VE Gaussian term (Nair et al.
6-11m test-negative VE, 0.59±0.054, take=0.74 fixed) to the natural-history
composite likelihood narrows `sus_r2` (the order-1→2 transition — the
parameter primary-series vaccine doses actually act on) ~6x, from exp58's
0.009-0.745 span down to 0.401-0.518. That result was computed using the
OLD, mis-specified survival likelihood (1-month bins everywhere) — before
exp74 found and fixed the real visit-interval bug. Per AK: since early-life
(`<18-24mo`) VE/impact predictions are the ones we're most confident about
regardless of the later-age identifiability gaps, it's worth directly
confirming this specific, decision-relevant narrowing result still holds
under the corrected model before treating it as settled.

**Plan.** Exact reproduction of exp61's design (same VE mechanism — Rotavac
3-dose 6/10/14wk, take=0.74 fixed, VE target 0.59±0.054 on symptomatic
6-11m incidence rate-ratio, vax vs. unvax cohort — via exp61's own
vaccine-extended `cohort_model.py`, unchanged) with ONE change: the
natural-history component of the joint likelihood uses exp74's corrected
visit-binned survival term (quarterly bins after 12mo) instead of the old
1-month-everywhere version. IR-by-age and `repeat_frac` terms are
unaffected either way (same as exp74 found). Same 6 seeds as
exp58/61/71/74/75/76 for direct comparability.

**Success criteria.** If `sus_r2` still narrows to a similarly tight range
(~0.1-0.15 span) under the corrected likelihood, exp61's finding is
confirmed robust and the early-life VE/impact confidence claim stands on
solid ground. If it doesn't narrow similarly, that's important to know
before treating any existing VE/impact numbers (exp60-63) as final.
