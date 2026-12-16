# dk track — notes for the agent

- **Intake:** see `## Intake` in `calibration/CLAUDE.md` (Alicia Kraay's MAL-ED calibration). This track narrows it to
  the India cohort likelihood (exp148/exp180) and the sampler. Dan Klein owns this track; Alicia owns
  `../experiments/`. Never edit her track or push to her branch (`dec_calibration_akraay`).
- **Code copies:** dk01–dk03 are pinned by commit. Each Coiled run records the commit and the SHA-256 of every file
  it shipped (`outputs/*/jobs.jsonl`, `bundle_provenance.json`). They import exp148/54/55/102 code from
  `../experiments/` and each other by path. **From dk04 on, each experiment carries its own copy of the code it runs.**
- **Data:** the MAL-ED files in `calibration/maled_data/` are read at run time and never committed. Coiled bundles
  carry India first-infection data stripped to age and event flag. Until Dan agrees otherwise with Alicia, figures
  show observed MAL-ED data only as aggregates at a few ages, never as per-event curves.
- **Compute:** Coiled (workspace `idm-coiled-idmad-r2`), spot. The storage account comes only from
  `COILED_STORAGE_ACCOUNT`; the container is `20261216-rotasim-smc-slice`. Never write account names, keys or
  dashboard links into files. Mixing quality beats compute cost.
- **Python:** `uv run`; dk01's env (`dk01_india_cohort_smc_slice/pyproject.toml`, Python 3.13) runs the sampler,
  the launcher and the figures. Never use `max_tasks_per_child` in `ProcessPoolExecutor` (it deadlocks on 3.13.3).
