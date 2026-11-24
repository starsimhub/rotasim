# Exp 165 — Malawi refit to Madhi 2010 on its 3-dose schedule

**Date:** fits run on zebra 2026-11-24 (8 DE fits, 2 seeds each, 80 iterations, popsize 12). Design and decision rule: `README.md` (fixed before the runs).

**Question.** Does Malawi's natural history change when the Madhi 49.4% anchor is applied on the trial's 6/10/14-week schedule instead of the 2-dose 42/70 d model used in exp96/97/127?

## Results (case-age log-likelihood nh; shape-only reference from exp124)

| Structure | Mode | nh logL | Cost vs shape-only | Madhi VE (CI 0.19–0.68) | ITS VE (CI 0.25–0.47) | Maternal duration (d) | per-dose take p_U |
|---|---|---|---|---|---|---|---|
| age_binned | shape-only (exp124) | −1457.40 | – | – | – | 99.9 | – |
| age_binned | madhi3 | −1457.40 | 0.00 | 0.414 (in CI) | 0.252 (free, edge) | 99 | 0.72 |
| age_binned | madhi3_its | −1457.71 | 0.31 | 0.560 (in CI) | 0.416 (in CI) | 87 | 0.67 |
| infnum | shape-only (exp124) | −1451.10 | – | – | – | 54.3 | – |
| infnum | madhi3 | −1451.11 | 0.01 | 0.585 (in CI) | 0.155 (free, outside) | 56 | 0.50 |
| infnum | madhi3_its | −1452.19 | 1.09 | 0.549 (in CI) | 0.205 (**outside**) | 73 | 0.60 |

Decision rule (1.92 per added constraint; 3.84 for both anchors): every cost is below the threshold, so both anchors are compatible with the Hasso Malawi case-age shape. Seeds agree (madhi3 fits identical across seeds; madhi3_its seeds differ by under 0.01 in logL and 0.001 in VE).

## Observations
1. **age_binned now meets both anchors at negligible cost** (0.31 log-lik). Under the 2-dose model it could not reach Madhi (exp97); on the trial's own 3-dose schedule it reaches 0.56 with ITS 0.42. The earlier "age_binned structurally can't reach Madhi" statement was partly a schedule artifact.
2. **infnum meets Madhi easily but misses the ITS anchor** (0.205 vs CI 0.25–0.47), costing 1.09 log-lik for the best compromise. The shape and the ITS anchor remain in tension for infnum, as in exp127; the 3-dose Madhi anchor does not relieve it. I did not re-run exp127's ITS-only infnum VE here, so I cannot say if the miss is larger or smaller than before.
3. **Structure is not decided by these anchors.** Both structures satisfy Madhi; shape-only infnum remains better by 6.3 log-lik (unchanged by this experiment), but only age_binned satisfies ITS.
4. **Parameters.** Maternal duration 87–99 d (age_binned) and 56–73 d (infnum) stay in the exp124/127 range. age_binned madhi3 and infnum madhi3_its sit at the `base_beta` cap (log 1.0986), and `sus_r3` is near 0 in three of four fits, so those are bound-limited point fits and sus_r2/sus_r3 are weakly identified (no Malawi birth cohort). age_binned madhi3_its differs between seeds in `sus_r3` (0.31 vs 0.44), `hill_slope` and `maternal_efficacy`, so these are not identified by the anchors.

## Caveats
Madhi estimate is against severe RVGE, applied to symptomatic outcome; it pools the 2- and 3-dose arms while the fit uses the 3-dose schedule only; Madhi window starts at 16 weeks and the <12 m assumption is unverified; exp101 cohort has two maternal tracks (third dose negligible for protected infants); point fits, shared per-dose take across anchors (programme course take pinned to 0.6); popsize 12 and warm starts from exp124, so seeds are not independent searches. The infnum seed-2 madhi3_its run logged scipy invalid-value warnings in the solver; the final fit values are finite and match seed 1.

## Artifacts
`README.md`, `run_one_seed_uk.py`, `run_one_fit.py`, `run_queue.sh`, `jobs.txt`, `hasso_malawi_case_age.csv`; `outputs/fits_malawi_{agebinned,infnum}_{madhi3,madhi3_its}.jsonl`, `outputs/run_*.log`.
