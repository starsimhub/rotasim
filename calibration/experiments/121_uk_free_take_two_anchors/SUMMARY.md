# Exp 121 — UK ODE fits with the course take free and a second VE anchor

**Date:** run 2026-11-05/06; written 2026-11-06.

**Question.** [Exp120](../120_uk_ode_shape_ve/SUMMARY.md) pinned the course take at 0.9 and found only `infage` reached the under-12-month VE (0.85); `agebinned` and `infnum` stalled at 0.70–0.71 because VE tracks the take almost one for one (probe in the exp120 discussion: `agebinned` needs a take of about 0.97). Does that result survive when the take is free, and does a second anchor (VE from 12 months) separate the structures?

**Method.** Exp120's objective, bounds and search effort (popsize 25, up to 150 generations, tol 1e-8, `m = 0.43`, doses at 61/91 d), with the course take a fitted parameter in [0.5, 0.99] and a Gaussian prior N(0.9, 0.05) on it (`run_one_fit.py`). Two variants: `v1` anchors 4–12 month VE at 0.85 ± 0.0434 (as exp120); `v2` adds a 12–24 month VE anchor at 0.54, sigma 0.153 (the paper's 54%, 95% CI 15–75; the 24-month upper edge is my assumption, the paper says "from 12 months"). Four structures × 2 variants × 3 seeds (81–83) = 24 fits on zebra, 42–116 min each, all 150 generations (`run.py`, 4 shards). Initial population: Latin hypercube plus exp120's best `ve` fits of the same structure (with take 0.9); seeds do not share each other's fits.

**Result.** The exp120 conclusion that only `infage` reaches the VE target was a consequence of the 0.9 pin. With the take free, `agebinned` fits to within 1.0 logL of `infage` (`v1`) with VE 0.83 (against 0.85), at a take of 0.97. `infage` is still first (`v1` −5220.74, `v2` −5222.26), then `agebinned` (−5221.73, −5223.47), `infnum` (−5226.17, −5230.01) and `mono` (−5275.02, −5276.25). The 12–24 month anchor does not separate the structures: every structure over-predicts that VE (0.73–0.88 against 0.54).

![Joint logL deficit by structure, fitted course take against the prior, and fitted VE in both windows against the target bands](figures/uk_free_take.png)

## Observations

1. **Free take lifts the two structures that exp120 had failing.** Nh logL, VE and take in `v1`, against exp120 (pinned): `agebinned` VE 0.83 at take 0.967 (exp120 0.71 at 0.9), nh unchanged (−5220.72); `infnum` VE 0.79 at take 0.99 (exp120 0.70), nh −5223.65 against −5240.03 (+16.4); `mono` 0.75 at 0.745 (exp120 0.61), nh +9.8. The nh gains for `infnum` and `mono` show that exp120's pin was also distorting their natural-history fit (it forced a 26 d maternal duration for `infnum`; here 48 d).
2. **`infage` and `agebinned` are close.** Deficit of `agebinned` against `infage`: 0.99 (`v1`), 1.21 (`v2`). The deficit is mostly the take prior (−0.90 and −0.70 for `agebinned`, from a take of 0.96–0.97, 1.4 SD above 0.9; `infage` −0.03 and 0.00) and not the shape (both nh −5220.7). With 2 extra parameters, nh-only AIC puts `agebinned` first: 10467.4 against 10471.4 (`infage`), 10473.3–10474.9 (`infnum`), 10560.7–10561.3 (`mono`). The choice between `infage` and `agebinned` now rests on whether a take of 0.96 is believable (the exp120 pin of 0.9 was exp30's choice, not a measurement).
3. **`infnum` is behind and unconverged.** Deficits 5.4 (`v1`) and 7.8 (`v2`), seeds spreading −5226.2 to −5232.6 (`v1`) and −5230.0 to −5245.5 (`v2`), the take 0.97–0.99 in all six fits (exactly at the 0.99 bound in three). The spread says the search is not converged for this structure; its true best may be closer. I would not read the 5–8 as a firm gap.
4. **`mono` is not competitive** (−54 from the best in both variants) with its take at 0.745, 3 SD below the prior, and maternal duration 136 d.
5. **The second anchor is not met by any structure.** Fitted VE at 12–24 months in `v2`: `infage` 0.785, `agebinned` 0.817, `infnum` 0.82–0.88, `mono` 0.73; the 0.54 target (95% CI 15–75) lies 1.6 SE below `infage`. The `v2` anchor costs 0.8–2.5 logL (`VE2-term`: `infage` −1.28, `agebinned` −1.64, `infnum` −2.45, `mono` −0.79) and `infage` reaches it only partly, by re-balancing (`sus_after_1` 0.27 → 0.55, order-2 multiplier 0.11 → 0.22) and giving up 0.04 on the first window (VE 0.86 → 0.82). The model has no waning, so the 12–24 month VE stays close to the 4–12 month VE; whether waning would close this is untested.
6. **`agebinned` is bound-limited again.** `base_beta` 2.80 (`v1`) and 3.00 (`v2`) against its bound 3.0, as in exp120 (not widened).
7. **Take is only loosely identified.** The prior (SD 0.05) and the bound (0.99) are doing real work: `infage` ends at 0.89–0.91, `agebinned` at 0.96–0.97, `infnum` at 0.97–0.99 and `mono` at 0.745. The `agebinned` and `infnum` takes of 0.96–0.99 are not measured values, they are what the 0.85 VE anchor asks for given each structure's symptom mechanism.

## Acceptance

Usable as evidence that the exp120 UK ranking (only `infage` can reach the VE) came from the 0.9 pin: with a free take `infage` and `agebinned` are indistinguishable on shape and nearly so on joint fit, and `infnum` is plausible but unconverged. Not usable to choose a UK structure, or to say what the true UK course take is. Not usable as a test of waning: the 12–24 month anchor is over-predicted by every structure and the model has no waning. Conditional on `m = 0.43`, the 2+3 month schedule, doses independent given take, and the 24-month edge of the second anchor window.

## Next

- Rerun `infnum` with more search effort (seeds from the best fit, 250 generations) to settle its gap to `infage`.
- Add waning of vaccine protection to the cohort model and refit with the 12–24 month anchor; this is the likeliest explanation for observation 5.
- Test dose dependence in the take (positive correlation between doses would lower the take needed for a given VE).
- Widen the `agebinned` `base_beta` bound.
- Repeat at `m = 0.70`.

## Artifacts

- `run_one_fit.py` — one fit (free take, two variants); `run.py` — shard runner; `launch.sh` — starts the four shards; `analyze.py` — tables and figure.
- `outputs/fits_{infage,mono,agebinned,infnum}_{v1,v2}.jsonl` — 3 fits each; `outputs/analysis.txt` — all numbers quoted; `outputs/run_shard{0..3}.log` — shard logs.
- `figures/uk_free_take.png` — left: joint logL minus the best structure in each variant; middle: fitted course take with the prior band; right: fitted VE in both windows (circles 4–12 months, triangles 12–24 months) with the target bands.
