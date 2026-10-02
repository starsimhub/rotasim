# Exp 82 — India: joint natural-history + VE refit, take=0.6 fixed, split-the-difference 6-23m target

**Result.** The joint fit converges cleanly and the VE target is hit at
negligible natural-history cost — but the WIDE uncertainty (20-65% CI,
sigma=0.1148) that makes the 0.45 target defensible also makes it nearly
uninformative: `sus_r2` barely narrows relative to the fully unconstrained
fit, and `sus_r3` does not narrow at all (if anything, its observed span
widens). This is the "less exciting but informative" outcome the README
flagged as a real possibility going in, not a failure of the fit.

| | nh_ll cost vs. exp74 | `sus_r2` span | `sus_r2` range | `sus_r3` span |
|---|---|---|---|---|
| exp74 (unconstrained) | — | 0.721 | [0.033, 0.754] | 0.335 |
| exp77 (Nair 6-11m, take=0.74, sigma=0.054) | ~0 | 0.346 | [0.460, 0.806] | 0.388 |
| **exp82 (this, 6-23m, take=0.6, sigma=0.115)** | **~0** | **0.644** | **[0.313, 0.958]** | **0.686** |

`ve_model` lands at 0.38-0.57 across the 6 seeds (median ~0.46), comfortably
inside the 20-65% target band — the fit isn't struggling to hit the target,
it's that the target is loose enough to be satisfied almost anywhere along
the natural-history ridge.

![VE and sus_r2/sus_r3 comparison across exp74/77/82](figures/ve_constrained_ridge_take06.png)

## Observations

1. **`sus_r2` still mechanistically drives VE** (corr = -0.85 across the 6
   seeds, same direction/magnitude ballpark as every prior check in this
   arc) — the WIDE sigma is what limits narrowing, not a change in
   mechanism. `sus_r3` vs. VE correlation is ~0 (-0.04) even under the
   wider 6-23m target window, so `sus_r3`'s widened span isn't because VE
   now depends on it — more likely a side effect of a weaker `sus_r2`-
   `sus_r3` anti-correlation under this fit (-0.41, vs. -0.96 for exp74's
   unconstrained ridge): with the VE constraint pulling less hard on
   `sus_r2` specifically, the two parameters trade off against each other
   less tightly, letting `sus_r3` wander further.
2. **This is a real, decision-relevant finding, not a null result to
   discard:** choosing a defensibly wide VE uncertainty band (because the
   real-world VE evidence genuinely disagrees — AK's 34.9% vs. Nair's 54%)
   costs essentially all the identifiability benefit a tighter target
   would have bought. If tighter identifiability of `sus_r2`/`sus_r3` is
   wanted, the honest path is resolving which real-world VE estimate to
   trust (or formally combining them with a smaller sigma), not widening
   the band to avoid picking.
3. Mechanism, age-binned natural-history likelihood, and dose-based
   vaccine cohort model are all unchanged from exp61/77 — only `take`
   (0.74→0.6) and the VE target/age-band/sigma differ. No new modeling
   bugs; smoke-tested against exp74's seed-0 fit before the full run (see
   conversation — `nh_ll` matched exp74's reported value exactly before
   any optimization).
4. **Operational note:** this ran noticeably slower than exp77 (per-seed
   wall time 1446-2652s vs. exp77's ~486s) — the new `symp_rate_6_23m`
   integrates the cohort model to 26 months instead of exp61/77's 14
   months, roughly doubling the cohort-simulation cost per VE evaluation,
   compounded over thousands of `differential_evolution` evaluations.
   Total wall time for all 6 seeds: ~3h20m (sequential subprocess-per-seed,
   same pattern as exp77, to avoid exp58's documented fd-exhaustion bug).

## Next

Per AK's plan: if this fit looked good, proceed to re-simulate updated-
primary-series/booster impacts under the jointly-fit ridge. Given the
near-null narrowing result here, that re-simulation would use essentially
the SAME ridge breadth as exp74's unconstrained fit (not a meaningfully
tighter one) — worth confirming with AK whether that's still useful to
run (e.g., to confirm the booster/primary-series conclusions are robust
to using this specific VE-anchored parameter set rather than the raw
unconstrained one), or whether to first revisit the VE target itself
(tighter sigma, or picking one of the two real-world estimates as primary
rather than splitting the difference) before the next round of impact
sims.
