# Exp 83 — India: joint natural-history + VE refit, take=0.6, AK's regenerated TN estimate

**Result.** AK's own regenerated TN estimate (35.5%, 95% CI 28.1-42.2%,
6-23m) — trusted over Nair's because of suspected participant
cherry-picking in Nair's design — narrows the natural-history ridge more
than EVERY prior VE constraint in this arc, including Nair's own (exp77).
The fit converges cleanly at negligible natural-history cost and `VE_model`
lands tightly on target across all 6 seeds (0.347-0.364, all within ~0.3σ
of 0.355).

| | nh_ll cost vs. exp74 | `sus_r2` span | `sus_r2` range | `sus_r3` span | `sus_r3` range |
|---|---|---|---|---|---|
| exp74 (unconstrained) | — | 0.721 | [0.033, 0.754] | 0.335 | [0.015, 0.350] |
| exp77 (Nair 6-11m, take=0.74, σ=0.054) | ~0 | 0.346 | [0.460, 0.806] | 0.388 | [0.030, 0.417] |
| exp82 (wide hedge 6-23m, take=0.6, σ=0.115) | ~0 | 0.644 | [0.313, 0.958] | 0.686 | [0.022, 0.708] |
| **exp83 (this, AK's TN 6-23m, take=0.6, σ=0.036)** | **~0** | **0.266** | **[0.689, 0.955]** | **0.222** | **[0.016, 0.238]** |

![VE and sus_r2/sus_r3 comparison across all four fits](figures/ve_constrained_ridge_tn_regenerated.png)

## Observations

1. **Both `sus_r2` AND `sus_r3` narrow substantially here** — unlike every
   prior VE constraint, which only ever touched `sus_r2` (`sus_r3` stayed
   flat or even widened, per exp77/82). This fit's 6 points cluster in a
   genuinely different, much smaller region: high `sus_r2` (0.69-0.96) and
   low `sus_r3` (0.02-0.24) — essentially the opposite corner from where
   Nair's constraint landed (`sus_r2` 0.46-0.81 at moderate `sus_r3`
   0.03-0.42). The `sus_r2`-`sus_r3` anti-correlation here is strong again
   (-0.91, close to exp74's unconstrained -0.96) — the classic ridge
   trade-off, just pinned to a much shorter segment of it.
2. **Why this one narrows and exp82 didn't is the sigma, not the age
   band.** Both exp82 and exp83 target 6-23m with the same mechanism —
   the only real difference is sigma (0.115 vs. 0.036, roughly 3.2x
   tighter) and the central value (0.45 vs. 0.355). A tight, single,
   trusted estimate buys real identifiability; a wide hedge between two
   disagreeing estimates buys almost none (exp82's finding). This
   directly validates the concern flagged in exp82's SUMMARY: resolving
   which real-world VE estimate to trust matters far more than how you
   combine them.
3. **This now gives two seriously different candidate ridges depending on
   which VE evidence is trusted**: exp77's (Nair, `sus_r2` 0.46-0.81) vs.
   exp83's (AK's TN, `sus_r2` 0.69-0.96, `sus_r3` 0.02-0.24). These barely
   overlap. Which one is "right" depends entirely on which VE estimate
   EDGE and AK settle on — this is exactly the open question AK is
   waiting on EDGE's feedback to resolve, not something this experiment
   can adjudicate.
4. **Operational note:** this ran on AK's local laptop for ~2h53m
   (sequential subprocess-per-seed, same as exp82) and visibly degraded
   her workflow for most of a day (slow websites/email, couldn't run even
   a separate local regression analysis). Per AK's explicit direction,
   **all future heavy compute (fits of this class, large sweeps) moves to
   zebra by default**, not local — zebra was confirmed idle (160 cores,
   load average ~0.03) and ready during this run.

## Next

Two things are now gated on the same open question (which VE estimate to
trust): (1) whether to proceed to re-simulating booster/primary-series
impacts under exp83's ridge (a much stronger candidate than exp82's, given
how much more it narrows) or exp77's, or both for comparison; (2) nothing
else should be decided about the "real" `sus_r2`/`sus_r3` range until
EDGE's view on Nair vs. AK's TN design arrives. Per AK: waiting on that
feedback before the next step. When ready, that next step (and any further
fits) should run on zebra, not locally.
