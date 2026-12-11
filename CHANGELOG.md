# Changelog

## v1.1.0
### Changed (pipeline, stages 15-17)
- Directional agreement (R3.9): only features with a signed cohort direction are eligible; exact-zero patient change is neutral; ineligible features get no agreement credit or low-agreement penalty. New output `outputs/agreement_disagreement/directional_agreement_eligibility_audit.csv` and workbook sheets `Agreement_Eligibility`, `Patient_Feature_Agreement`.
- Mixed models (R3.7): mixed-model significance no longer earns score (`score_lmm_fdr` = 0); direction agreement is retained as supportive evidence.
- HRV (R3.11): no HRV-specific credit, penalty or tier override; HRV subgroup results are descriptive context. `HRV_pNN50` and `HRV_MeanNN` are now primary exploratory candidates under common rules.
- Regenerated scorecard, agreement outputs and final workbook. Primary paired statistics are unchanged.
### Added
- `predictive_modeling/` leave-one-patient-out nested modelling package and `predictive_modeling_outputs/`.
### Removed
- Root-level duplicate `20PatientsFinalData.xlsx` and `final_candidate_scorecard.csv`; row-level medication file (not redistributable under MIMIC data-use terms).

## v1.0.0a / v1.0.0
First public releases.

Note: the predictive-modelling candidate sets were locked on the v1.0.0a scorecard, so that scorecard is frozen at `predictive_modeling/locked_inputs/`. Modelling results are unaffected by the R3.7/R3.9/R3.11 rescoring.
