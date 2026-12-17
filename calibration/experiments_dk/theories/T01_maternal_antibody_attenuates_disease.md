# T01 — Maternal antibody softens disease rather than only blocking infection

**Status:** live (weakly supported; not needed once symptoms depend on age)
**Class:** structure
**Explains:** the flat symptomatic incidence by age in the India cohort (share of the incidence rate that falls under
6 months: model about 31%, data 15% on Alicia's targets; dk03 Observation 5, re-triaged in dk04), together with the
maternal parameters piling at their bounds.
**Reasoning:**
1. Infants under 6 months in the Vellore cohort are infected, as monthly stool testing shows (about 7% with a first
   detected infection by 6 months), but few have rotavirus diarrhoea (5 cases in the bin). [data: first_infection_india,
   ir_by_age_symp targets]
2. The model represents maternal immunity as complete protection from infection for a mean duration, the integral of
   the titer curve; infants infected after it ends are as likely to be symptomatic as any first infection.
   [code: `54_india_ode_approximation/ode_model.py` `maternal_mean_duration_days`; dk02 `fast.py` `cohort_generator`]
3. Lengthening maternal protection would lower under-6-month incidence but also delays first infection, which the
   data rule out, so the fit shortens it to the floor of the box (about 25 days). [map: maternal parameters →
   ratio 6–11/<6 +0.3 to +0.44, first infection by 6 m −0.26 to −0.29; dk03 posterior duration 30–62 days]
4. With no age lever on symptoms, the fit makes second infections more symptomatic than first ones (p_symp_order2
   near 1, above p_symp_order1), since second infections are older on average. [map: p_symp_order2 → ratio +0.42 in
   the dk03 posterior]
5. **Prediction:** letting infants be infected during maternal protection with fewer symptoms lengthens the maternal
   duration from about 1 month to several, lowers the share of symptomatic cases under 6 months toward the data,
   brings p_symp_order2 below p_symp_order1, keeps the first-infection fit, and raises the log evidence by more than 3.
**Map:** relies on maternal duration → ratio (+) and → first infection by 6 m (−), and p_symp_order2 → ratio (+).
Predicts the new symptom-reduction parameter trades against p_symp_order1 (direction unchecked).
**Also implies:** a VE-by-age effect downstream: vaccinating infants who would otherwise have mild maternal-period
infections; maternal duration lengthens toward published antibody half-lives (months).
**Model expression:** during maternal protection, infection at a reduced rate (new parameter: protection against
infection) and P(symptomatic) reduced by a factor (new parameter: protection against disease), in both the
population and cohort models.
**Test:** dk05 against dk04 (Bayes factor; posterior predictive incidence by age).
**Refuted if:** log evidence within 1 of dk04, or the symptom-reduction parameter's posterior includes 0 with the
incidence shape unchanged.
**Discriminates from:** T02 (an age effect on symptoms with no maternal link): T02 leaves maternal duration short and
predicts no trade between maternal duration and the under-6 share; T01 predicts both move together.
**Decision relevance:** high. The downstream question is achieved VE by age, and maternal-antibody interference is a
leading explanation of lower VE in high-burden settings.
**Cost:** moderate: a model change in two places and one ~45-minute fit per replicate.
**Proposed belief:** 0.45 — steps 1, 3 and 4 are measured; step 2 is the code; the mechanism is biologically
plausible but untested in this model.
**Belief:** not set
**Evidence:** dk03 lever analysis (2026-12-16); Alicia's sweep: never tried in her track (maternal antibody reduces
only susceptibility in the ABM, `rotasim/immunity.py`).
**Tested by:** dk05_maternal_attenuates_symptoms (2026-12-17); proposed next: dk07 plus dk05's maternal parameters

**Results (2026-12-17):**
- dk05: +2.2 log evidence over dk04. Steps scored:
  - step 3 held: maternal duration lengthens from 14 to 104 days once protection can be partial;
  - the prediction held in direction but not size: under-6 incidence falls from 0.88 to 0.71, against data of 0.40;
  - `p_symp_order2` stays above `p_symp_order1` (0.41 against 0.38);
  - the symptom-reduction parameter is barely informed (contraction 0.03).
- It cannot touch the 6–11-month peak, which carries most of the misfit on the corrected targets (dk04).
- It ties with dk06's generic age multiplier (−281.00 against −280.89), and both trail dk07's age bands by about 5.
