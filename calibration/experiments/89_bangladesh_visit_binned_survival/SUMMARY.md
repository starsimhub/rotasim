# Exp 89 — Bangladesh: visit-binned survival likelihood (both models) — India's exp74 equivalent

**Result.** The correction (India's exp74 fix, never previously applied to
Bangladesh) moves Bangladesh's fit substantially — `sus_r3`'s range
narrows for both models, especially `infnum` (span roughly halves), and
the upper end of the "weak cumulative protection" ridge comes down. But
the core qualitative finding from exp88 survives: Bangladesh's cumulative
order-3 susceptibility floor remains well above India's, just less
extreme than the uncorrected fit suggested.

| | `sus_r2` span | `sus_r3` span | order-3 cumulative σ range |
|---|---|---|---|
| age_binned OLD (exp64) | 0.495 | 0.583 | 0.096-0.464 |
| **age_binned NEW (exp89)** | 0.438 | **0.363** | **0.012-0.327** |
| infnum OLD (exp65) | 0.262 | 0.748 | 0.011-0.326 |
| **infnum NEW (exp89)** | 0.638 | **0.372** | **0.016-0.191** |
| (for reference) India (exp74) | 0.721 | 0.335 | 0.009-0.058 |

`logL` jumped substantially for both models (age_binned -220→-185,
infnum -238→-202) — expected and not itself meaningful (wider quarterly
bins are mechanically less punishing per event), same pattern India's
exp74 showed. The real signal is in the parameter ranges, not the raw
likelihood level.

## Observations

1. **`infnum`'s `sus_r3` ridge narrowed the most** (span 0.748→0.372,
   essentially halved) and its cumulative-σ ceiling dropped the most
   (0.326→0.191) — `infnum`'s original fit was apparently more sensitive
   to the likelihood mis-specification than `age_binned`'s was.
2. **Bangladesh's floor is still clearly higher than India's** even after
   correction (worst case 0.19-0.33 vs. India's 0.058) — this was never
   purely a likelihood artifact; there's a real, substantial site
   difference surviving the fix. This strengthens (doesn't overturn)
   confidence in exp88's qualitative finding, though the specific
   "ceiling is essentially unreachable even at take=0.98" claim needs
   re-checking under this corrected ridge, since the ridge did move.
3. **Residual fit tension, not yet diagnosed**: both models now undershoot
   the real `repeat_frac` target (0.403) — achieved 0.32-0.37 — a
   moderate miss in the same direction India's exp69-74 arc found and
   partially fixed. Not chased further here (would need a Bangladesh
   equivalent of India's exp75/76 repeat_frac-pin check); flagged as a
   residual uncertainty, not resolved.
4. Q25 (age-at-first-detected-infection) looks reasonably matched: achieved
   5.7-6.4mo across both models vs. a simple empirical ~5.1mo from the raw
   data (not a proper KM estimate, but no gross mismatch like India's
   pre-correction Q25 miss).
5. Ran on zebra, ~5-17 min/seed (12 seed-fits total, both models) —
   confirms the corrected likelihood's cost is comparable to the original.

## Next

Re-run exp88's population-impact sweep using this corrected ridge
(replacing exp64/65's seeds) to check whether the "75% ceiling is
essentially unreachable" finding holds, weakens, or disappears. Separately
flagged, lower priority: a Bangladesh `repeat_frac`-pin diagnostic
(exp75/76 equivalent) if the undershoot turns out to matter for anything
downstream.
