# Exp 144 — Malawi infnum+age profile over `sus_r3` (relative susceptibility, 4th+ vs 3rd infection)

**Date:** run 2026-11-12 on zebra (12 fits, 57–85 min each); written 2026-11-12.

**Question.** The Malawi best fits put the susceptibility ratios `sus_r2` and `sus_r3` at or near 0 (exp116: `sus_r3` ≤ 0.02), which is hard to interpret and far from the literature (σ after 3 infections about 0.33, i.e. `sus_r3` about 0.69). How much logL does the data give up if `sus_r3` is forced to larger values?

**Method.** Exp116's `ve`-mode setup (infnum+age, m = 0.43, `base_beta` bound log 6.0, composite objective with the Madhi VE anchor) with `sus_r3` fixed at 0, 0.05, 0.1, 0.25, 0.5, 1.0; 2 seeds (51, 52) each; warm starts from the exp116 and exp114 fits (`run_one_profile.py`, `run.py`, 4 shards via `launch.sh`).

**Result.** Best joint logL falls from −4141.83 at `sus_r3` = 0 to −4144.73 (0.05), −4145.92 (0.1) and −4150.81 (0.25), then stays flat: −4151.60 (0.5), −4150.32 (1.0). The penalty is about 9–10 logL (2×ΔlogL 17–20) for any `sus_r3` ≥ 0.25, so the data prefer `sus_r3` near 0 but do not distinguish 0.25 from 1.0 (no third-infection immunity beyond `sus_r2`). The literature value of about 0.69 sits on the plateau.

![Profile logL, fitted base_beta and cohort VE against fixed sus_r3](figures/sus_r3_profile.png)

## Observations

1. **Per value, best of 2 seeds (logL, Δ vs 0):** 0.05: −2.89; 0.1: −4.09; 0.25: −8.97; 0.5: −9.77; 1.0: −8.49 (`outputs/analysis.txt`). Seed spread at fixed value is 0.4–1.5. The 0.0 point is the exp116 warm-start solution and both seeds returned it unchanged.
2. **The other susceptibility and symptom parameters barely compensate.** With `sus_r3` forced up, `sus_r2` stays at 0.01–0.23 (0.51 in one fit; 0.15 unforced) and the 3rd-infection symptom multiplier at 0.00–0.10 (0.05 unforced). The 3rd-infection symptom multiplier therefore already carries the "few symptomatic late infections" signal, which is why `sus_r3` costs little once it is above about 0.25: the likelihood is nearly insensitive to it.
3. **Two basins and the `base_beta` bound.** `sus_r3` = 0.05 seed 52 and 0.1 seed 51 sit at `base_beta` 5.90 and 5.98 with `sus_after_1` about 0.2 and maternal duration 135–141 d (cap 6.0), a different regime from the interior fits (`base_beta` 0.4–2.2, `sus_after_1` ≈ 1, maternal 98–107 d). Other fits: 0.25 seed 52 (VE 0.58, both order multipliers ≈ 0) and 1.0 seed 52 (`sus_after_1` 0.10, `sus_r2` 0.51).
4. **Cohort VE barely moves** (0.35–0.37 in 11 of 12 fits; 0.58 in the one outlier), so the Madhi anchor does not constrain `sus_r3`.
5. **Maternal duration** stays 98–146 d across the profile, below the 180 d literature value; that is addressed by the prior-based refits (exp146–148), not here.

## Acceptance

Usable as a bound on how much the Malawi likelihood costs from forcing literature-like `sus_r3` (about 9 logL, indicative only given the composite objective and 2 seeds). Not usable as evidence that `sus_r3` is 0: the plateau and the low 3rd-infection symptom multiplier show it is weakly identified above about 0.25. Conditional on m = 0.43 and the infnum+age structure.

## Next

- Prior-based refits that put the literature values in as priors rather than fixed points: exp146 (Hasso), exp147 (Bangladesh cohort), exp148 (India cohort).
- Profile `sus_r2` jointly with `sus_r3` to see whether the plateau is a ridge in the cumulative product.

## Artifacts

- `run_one_profile.py` (one constrained fit), `run.py` (shard runner), `launch.sh`, `analyze.py`.
- `outputs/profile_ve.jsonl` (12 fits), `outputs/analysis.txt` (all numbers quoted), `outputs/run_shard{0..3}.log`.
- `figures/sus_r3_profile.png` — left: logL against fixed `sus_r3` (black = best of 2; red = `base_beta` > 5); middle: fitted `base_beta`; right: cohort VE with Madhi 95% CI band.
