# Exp 108 — Profile of the Malawi order-2 symptom multiplier (infnum+age, m = 0.43)

**Date:** 2026-10-29 (fits run 2026-10-28 to 2026-10-29 on zebra).

**Question.** [Exp107](../107_malawi_natural_protection_ceiling/SUMMARY.md) found the exp101 two-cluster split in Malawi VE (≈0.59 vs ≈0.38) is driven by one parameter, the order-2 symptom multiplier `symp_r2`
(order-3+ multiplier = `symp_r2 × symp_r3`), and that six seeds suggest it is not identified. Does the likelihood actually constrain it? Fix `symp_r2` at 0, 0.25, 0.5, 0.75, 1.0, refit the other 13 parameters by differential
evolution (exp101 settings), 3 seeds per value, in two modes: `shape` (MAL-ED natural history only) and `ve` (joint with the Madhi VE anchor 0.494 ± 0.125).

**Result.** The likelihood does not constrain `symp_r2`: the best-of-3-seed profile moves by up to 8 (ve) and 12 (shape) log-units across the grid, but the seeds at a single fixed value differ by up to 7 log-units, and the profile is non-monotone (worst at 0.25). The highest values (0.75–1.0) fit at least as well as 0 in both modes:
best joint −4147.5 at 0.75 (ve mode) and shape −4144.5 at 1.0, against −4151.5 at 0 and −4148.9 / −4148.2 for the exp101 free fits. VE is a near-deterministic function of the multiplier (0.59, 0.49, 0.43, 0.38, 0.37 at 0, 0.25, 0.5, 0.75, 1.0), all inside the anchor's 95% band (0.25–0.74).

![Profile of logL (ve and shape modes) and cohort VE over the order-2 symptom multiplier](figures/profile_symp_r2.png)

## Observations

1. **All 30 fits completed** (2 modes × 5 values × 3 seeds, rc=0).
2. **ve mode.** Best logL per value (all three seeds): 0.0 → −4151.5, −4151.5, −4151.7; 0.25 → −4155.6 to −4156.6; 0.5 → −4152.5, −4154.2, −4156.1; 0.75 → −4147.5, −4148.5, −4154.8; 1.0 → −4149.1, −4152.2, −4153.7. VE is 0.59, 0.49, 0.43, 0.38–0.39, 0.37 with almost no spread across seeds at each value.
3. **shape mode.** 0.0 → −4151.2 to −4152.0; 0.25 → −4156.9 to −4159.6; 0.5 → −4151.5 to −4155.2; 0.75 → −4147.4 to −4154.1; 1.0 → −4144.5, −4148.6, −4151.2. The natural-history data alone do not prefer a small multiplier; if anything they prefer a large one.
4. **The optimiser is not converged.** At fixed `symp_r2` the three seeds differ by up to 7 log-units, and fixing `symp_r2 = 1.0` (shape) reaches −4144.5, 3.7 above the exp101 six-seed best of −4148.2 with the parameter free; the ve-mode value at 0.75 (−4147.5) also exceeds the exp101 best (−4148.9).
   So exp101's "best" logL values are not global optima, the shape of the profile (including the dip at 0.25) is partly search noise, and the profile as drawn (best of 3) is a lower bound on the true profile.
5. **The 4-of-6 seed count was not a likelihood weight.** Exp101's observation that four seeds landed at VE ≈ 0.59 and two at ≈ 0.38 reflects where DE converged, not relative support: here the high-multiplier (VE ≈ 0.38) side is the better-fitting one in both modes.
6. **Consequence for Malawi impact.** Malawi VE on this model spans roughly 0.37–0.59 (cohort) depending on `symp_r2`, which carries through to population <2y symptomatic VE of about 34–53% (exp103, exp107). The data used so far do not narrow this.

## Acceptance

Establishes that the order-2 symptom multiplier is practically unidentified from the MAL-ED/Malawi natural-history data plus the single VE anchor, and that the exp101 optimiser did not reach global optima. Malawi impact claims should be quoted as a range (≈34–53% <2y). The profile values are a lower bound (best of 3 seeds); no formal CI is claimed.

## Next

- Rerun the profile with more DE effort (more seeds, polish, or a higher-population search) to see whether the profile becomes monotone or flat once converged, and refit the exp101 comparison between models (infnum+age vs monotone vs age_binned) with the same effort, since model-selection gaps of ~9–12 log-units are comparable to the search noise seen here.
- Find data that bear on second-infection symptom probability (e.g. reinfection symptom fractions by infection order in MAL-ED-like cohorts) to constrain `symp_r2`.
- Repeat at `m = 0.70` ([exp109](../109_malawi_m070_refit/SUMMARY.md) shows the free fits there lose the VE ≈ 0.38 seeds).

## Artifacts

- `run_one_profile.py` — one fit (mode, `symp_r2`, seed); `run.py` — shard orchestrator; `launch_rest.sh` — starts shards 2–3 after the other zebra jobs finish; `analyze.py` — tables and figure.
- `outputs/profile_ve.jsonl`, `outputs/profile_shape.jsonl` (per-fit best parameters, logL, VE, `p_U`, order multipliers), `outputs/analysis.txt` (numbers above), `outputs/run_shard{0..3}.log`.
- `figures/profile_symp_r2.png` — left, ve-mode logL vs fixed multiplier (dots = seeds, line = best of 3, dashed = exp101 free-fit best); middle, shape mode; right, cohort VE vs multiplier with the anchor's 95% band.
