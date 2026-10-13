# Exp 90 — Bangladesh: population impact vs take, corrected ridge (exp88 re-verification)

**Question.** exp88 found Bangladesh's 75% population-impact-VE threshold
essentially unreachable even at take=0.98, using exp64/65's natural-history
fits. exp89 found those fits used a mis-specified survival likelihood
(India's exp74 bug, ported and fixed) and that the correction narrows
`sus_r3`'s range substantially for both models, especially `infnum`
(span roughly halved). Does exp88's "ceiling is essentially unreachable"
finding survive on the corrected ridge, or does it move?

**Design.** Byte-for-byte reuse of exp88's mechanism and grid — only the
ridge source changes: exp89's corrected `seed_runs_age_binned.jsonl` /
`seed_runs_infnum.jsonl` instead of exp64/65's originals. Same take grid
(0.40-0.98), coverage (0.40/0.664/0.85), FOI scales (1.0/0.85/0.7),
demographics (birth=19/death=6), both models.

**Success criteria.** Direct comparison against exp88's required-take-for-
75% table: does the narrower, lower-ceiling-shifted `sus_r3` ridge let
more seeds reach 75%, especially for `infnum` (whose ridge narrowed the
most)?
