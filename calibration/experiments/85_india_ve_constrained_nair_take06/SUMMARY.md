# Exp 85 — India: joint refit, Nair's estimate under exp82/83's matched settings (take=0.6, 6-23m)

**Result.** Ran on zebra (first experiment moved there per AK's direction),
all 6 seeds in under 11 minutes total (330-603s/seed vs. 1446-2652s
locally for exp82/83 — zebra's extra cores help a lot on this workload).

Holding `take`/age-band fixed at exp83's settings and swapping only the VE
target (Nair's 0.54±0.054 instead of AK's TN 0.355±0.036) isolates the
VE-estimate variable cleanly:

| | sus_r2 span | sus_r2 range | sus_r3 span | sus_r3 range |
|---|---|---|---|---|
| exp74 (unconstrained) | 0.721 | [0.033, 0.754] | 0.335 | [0.015, 0.350] |
| exp77 (Nair, take=0.74, 6-11m) | 0.346 | [0.460, 0.806] | 0.388 | [0.030, 0.417] |
| exp83 (AK-TN, take=0.6, 6-23m) | 0.266 | [0.689, 0.955] | 0.222 | [0.016, 0.238] |
| **exp85 (Nair, take=0.6, 6-23m)** | **0.249** | **[0.268, 0.517]** | **0.198** | **[0.044, 0.242]** |

![Matched comparison: Nair vs AK-TN at identical take/age-band](figures/ve_constrained_ridge_matched_comparison.png)

## Observations

1. **Both VE estimates narrow the ridge about equally tightly under
   matched settings** (`sus_r2` span 0.249 vs. 0.266; `sus_r3` span 0.198
   vs. 0.222) — confirming exp83's hypothesis: it's the TIGHTNESS of a VE
   estimate that buys identifiability, not which number it is. Neither
   Nair's nor AK's estimate is intrinsically more/less informative here.
2. **But they land in clearly different `sus_r2` regions** (Nair: 0.27-0.52;
   AK-TN: 0.69-0.96 — essentially non-overlapping), while **`sus_r3` ranges
   overlap substantially** (0.044-0.242 vs. 0.016-0.238). So the
   disagreement between the two real-world VE estimates shows up almost
   entirely as disagreement about `sus_r2` (2nd-primary-dose incremental
   protection) — not about `sus_r3`.
3. **Take/age-band ALSO shifts location independently of the VE estimate**:
   comparing exp77 (Nair, take=0.74) to exp85 (Nair, take=0.6) — same VE
   source, different take/band — `sus_r2` ranges also don't overlap much
   (0.46-0.81 vs. 0.27-0.52). So exp83 vs. exp77's original "different
   region" finding was genuinely confounded, as flagged in exp83's
   SUMMARY — part VE-estimate, part take/age-band choice. This experiment
   separates them: the VE-estimate choice (Nair vs. AK-TN) is the bigger
   driver of the `sus_r2` disagreement (0.27-0.52 vs. 0.69-0.96, no overlap)
   than the take/age-band choice alone was (0.46-0.81 vs. 0.27-0.52, which
   also shifted but less drastically).

## Next

The "real" `sus_r2`/`sus_r3` range still depends on which VE estimate is
trusted — unchanged open question, pending EDGE's feedback (per exp83).
What's now cleaner: the disagreement is concentrated in `sus_r2`, so once
that's resolved, `sus_r3` uncertainty is comparatively less consequential
either way. Per AK: next step is the booster dose-independence assumption
test (exp86), completing the planned India arc.
