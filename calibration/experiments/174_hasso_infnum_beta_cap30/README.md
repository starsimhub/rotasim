# Exp 174 — Hasso `infnum` refit with the `base_beta` cap raised to 30

**Date:** 2026-12-11 (written before any run).

**Question.** [Exp172](../172_hasso_infnum_anchor_refit/SUMMARY.md) raised the `base_beta` upper bound from 3 to 10, and four of its six fits ended at 10 (Malawi wide, India wide and tight, Bangladesh tight), with `sus_r3` near 0. Is the cap limiting those fits, so that the anchor costs and VE shortfalls of exp172 (and so the exp173 forecasts) are partly bound artefacts, or does the likelihood have no improvement beyond the cap?

**Design.** The four capped exp172 fits rerun with the bound at 30 (`run.py`; drivers copied from exp172 with the bound as an environment variable): Malawi wide (ITS plus Madhi, sigmas as exp165), India wide and tight (TN direct VE 0.355 +/- 0.036 and sigma/3), Bangladesh tight (PROVIDE Year 1 and Year 2, sigmas/3); `infnum`, course take fixed at 0.6, m = 0.43; popsize and generations as exp172 (Malawi 12 / 80, India and Bangladesh 25 / 150); new seed 1741; start population = Latin hypercube plus the shape-only fit, the earlier anchored fit and the exp172 fit of the same variant (so the new run begins at the exp172 optimum). Zebra, 40 workers each. The two uncapped exp172 fits (Malawi tight 1.4, Bangladesh wide 4.3) are not rerun.

**Outputs.** For each fit: case-age log-lik and cost against the shape-only fit, anchor VEs, `base_beta`, maternal duration, per-dose take, and the change from the exp172 fit of the same variant.

**Expectation (stated before running, to be checked).** The cap is not what limits the fits: changes in the case-age log-lik are under 1 and in anchor VE under 0.03, and `base_beta` moves to a new higher value without changing the conclusions of exp172 (that the anchor costs more than 1.92 log-lik per constraint at every site except the wide Malawi fit). If a fit improves by more than 2 log-lik or moves an anchor VE by more than 0.05, the exp173 forecasts for that fit need rerunning and the exp172 and exp173 SUMMARYs need a follow-up note (not an edit).

**Caveats.** Point fits, one seed per cell, popsize as before; a beta of 30 may push the ODE solver into stiff territory and slow the fit; the Bangladesh tight fit has a 296-day maternal duration (exp172), which this run does not address.
