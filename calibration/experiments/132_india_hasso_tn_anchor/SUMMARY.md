# Exp 132 — India Hasso hospital curve refit with the Tamil Nadu VE anchor (take free)

**Date:** launched 2026-11-10 16:17 UTC on zebra; written 2026-11-10.

**Question.** [Exp124](../124_hasso_hospital_age_by_site/SUMMARY.md) fitted four symptom structures to the pooled Hasso India hospital case-age curve with no vaccine information. [Exp102](../102_india_bangladesh_maternal_vaccine_interaction/SUMMARY.md) fitted age_binned to cohort data with the TN direct-VE anchor (0.355 ± 0.036, 6–23 months, complete 3-dose series) and the course take free. If the Hasso curve is refitted with that same anchor and the same free take, do the structures reach the anchor, at what take, and at what cost to the case-age fit?

**Method.** Exp124's four structures (infage, agebinned, infnum, mono), seeds 301 and 302 (8 fits, `run.py`, 4 shards on zebra, 52–82 min each). Objective: case-age multinomial logL (Hasso pooled India curve) plus a Gaussian VE term (0.355, sd 0.036, 6–24 month window, 3-dose 42/70/98 d) plus a course-take prior N(0.5, 0.25) bounded to [0.28, 0.99] (as the exp121 free-take template). Popsize 25, 150 generations. Starts: Latin hypercube plus the two exp124 India fits of the same structure with take 0.5, so the two seeds are not independent.

**Result.** All four structures reach the anchor (VE 0.356–0.365) at no cost to the case-age fit (shape logL within 0.10 of the best exp124 fit; infnum +0.02, mono 0.00), but at a fitted course take of 0.34–0.39, about half the 0.67–0.73 the exp102 cohort ridges needed for the same anchor.

![Shape logL change, fitted take and maternal duration by structure](figures/tn_anchor_fits.png)

## Observations

1. **Shape cost of the anchor** (shape logL of the anchored fit minus the best exp124 fit; negative = worse): infage −0.10 / −0.07, agebinned −0.04 / +0.01, infnum +0.02 / +0.01, mono 0.00 / 0.00 (seeds 301 / 302). The case-age curve does not resist the anchor.
2. **Fitted take is low and similar across structures:** infage 0.35 / 0.34, agebinned 0.35 / 0.34, infnum 0.39 / 0.39, mono 0.36 / 0.36. The take prior costs 0.1 logL at most (infnum 0.10), so the data and anchor, not the prior, put it there.
3. **VE hit:** 0.363 / 0.356 (infage), 0.365 / 0.358 (agebinned), 0.357 / 0.358 (infnum), 0.358 / 0.358 (mono), against a 0.355 target.
4. **Seeds agree within structure** to 0.01 on take and about 3 days on maternal duration (infnum, mono, agebinned); infage maternal duration 74 / 77 d. Susceptibility parameters differ more between seeds (agebinned `sus_r3` 0.92 / 0.17), so those are not well pinned.
5. **Maternal duration:** infage 74–77 d, agebinned 75–76, mono 101, infnum 48 (the short infnum value matches its non-monotone symptom solution in exp124).
6. **Why the take is low.** Not diagnosed. The likely reason is that the Hasso solutions give a higher VE at a given take than the cohort ridges (the infnum exp124 warm start gave VE 0.47 at take 0.5), so reaching 0.355 needs less take; I have not checked this for the other structures. The impact consequence is in [exp133](../133_india_impact_hasso_tn_anchor/SUMMARY.md).

## Acceptance

Usable as evidence that the Hasso India curve is compatible with the TN anchor for every structure, and that the anchor alone does not discriminate structures (case-age logL differences between structures, 4–12, are unchanged by it). Not usable as a take estimate: it is a fit-implied value that depends on the take prior and on assuming the TN VE applies to the 3-dose series. Conditional on `m = 0.43`; 2 seeds with shared warm starts; pseudo-counts from the smoothed Hasso curve overstate precision.

## Next

- Impact and booster grid on these fits: [exp133](../133_india_impact_hasso_tn_anchor/SUMMARY.md).
- Understand why the take is half the cohort value: fit the cohort model with the Hasso curve, or fix the take at 0.7 in the Hasso fit and see the shape and VE cost.
- Nair anchor variant (0.54 ± 0.054).

## Artifacts

- `run_one_seed_uk.py` (objective), `run_one_fit.py` (one fit), `run.py`, `launch.sh`, `hasso_india_case_age.csv`, `analyze.py`.
- `outputs/fits_india_{infage,mono,agebinned,infnum}_tn.jsonl` (2 fits each), `outputs/analysis.txt`, `outputs/run_shard{0..3}.log`.
- `figures/tn_anchor_fits.png` — shape logL change against exp124, fitted take, maternal duration, by structure.
