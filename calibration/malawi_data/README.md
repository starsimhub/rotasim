# malawi_data — digitized maternal-antibody vs Rotarix response (ROTAHOST)

Source: PLOS Medicine, doi:10.1371/journal.pmed.1004734, Fig 2B and 2D
(Malawi, 84 infants, Rotarix at 6 and 10 weeks; maternal rotavirus IgG at 6 wk
vs post-vaccine IgA at 14 wk). The paper's S1/S2 Data are public XLSX files but
carry only SampleID/IgA/IgG with no infant ID, visit, or age, so the paired
IgG-to-IgA relationship cannot be rebuilt from them. Digitized from the figure
instead (`digitize_pmed1004734_fig2.py`, needs the paper PDF; default
`~/Downloads/journal.pmed.1004734.pdf`).

## Files
- `pmed1004734_fig2b_points.csv` — 84 reconstructed (log10 IgG at 6 wk, log10 IgA
  at 14 wk) points. `placement` column: `detected` / `detected_merged_fragment`
  (36 points above the IgA floor, read individually), `floor_single`
  (individually visible dots at the floor), `floor_chain_allocated` (dots at the
  floor inside overlapping chains; **x-position is allocated across the chain's
  extent, not observed**).
- `pmed1004734_fig2d_group_counts.csv` — seropositive (detectable post-vaccine
  IgA) counts by maternal-IgG group: low (lowest quartile) 14/21, medium 16/42,
  high (highest quartile) 6/21.

## Checks against the paper
- Median IgG of the lowest quartile: 1,675 IU/ml (paper threshold 1,675.8).
- Above-floor points: 36 in Fig 2B and 14+16+6 = 36 in Fig 2D, matching the
  seropositive count in Fig 2A. Fig 2B and 2D give the same per-group counts.
- Odds ratio low vs high: 5.0 from these counts (paper 5.8, CI 1.6–24.2).
- Spearman IgG vs IgA: -0.244 (paper -0.27); depends on the floor-point x-placement.

## Caveats
- "Seroconversion" here means detectable IgA at 14 wk (seropositive), the
  definition that reproduces the paper's counts; the >=20 IU/ml threshold does not.
- Floor-dot x-positions are approximate, so use the group counts (Fig 2D), not
  per-point x, for anything quantitative near the floor.
- Seropositivity is a proxy for vaccine take, not protection from disease.
- One small cohort; the odds-ratio interval is wide. Linked individual data would
  need a request to the MLW Data Governance Committee (not pursued for now).
