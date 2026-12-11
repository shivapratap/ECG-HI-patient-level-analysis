# Patient-independent ECG HI predictive modeling

This package implements leakage-safe internal modeling of PreHI versus HI in
patients who are completely absent from model development.

## Implemented passes

### Pass 1 — Foundation and preprocessing

- validates the workbook, patient IDs, classes, and conditions;
- locks the 3-, 6-, and 8-feature candidate sets;
- estimates imputation, centering, and scaling parameters from training patients only;
- balances training influence across patients and conditions;
- audits all outer leave-one-patient-out preprocessing folds.

### Pass 2 — Nested patient-disjoint modeling

For each outer fold, one complete patient is held out. Within the remaining
patients:

- deterministic three-fold patient-grouped cross-validation tunes L2 logistic
  regression;
- preprocessing is refitted in every inner training fold;
- the classification threshold is selected from inner out-of-fold predictions;
- the final model is refitted on all outer-training patients;
- predictions are generated only for the unseen patient.

The three locked feature sets are evaluated using individual ECG segments and
patient-condition median summaries.

### Pass 3 — Patient-level evaluation

Pass 3 evaluates only the strict outer-fold predictions produced by Pass 2. It:

- calculates patient-specific segment AUROC;
- reports macro patient AUROC and patient-weighted pooled metrics;
- evaluates within-patient ordering of HI and PreHI summary probabilities;
- creates 95% confidence intervals by resampling complete patients;
- performs paired descriptive comparisons between the locked models;
- summarizes calibration, thresholds, regularization, and coefficient stability;
- exports high-resolution PNG and vector PDF figures.

Segments are never resampled independently during uncertainty estimation.

## Folder layout

Keep all passes in the same project root. Source files are updated in place,
while outputs remain in separate folders.

```text
project_root/
├── data/processed/20PatientsFinalData.xlsx
├── predictive_modeling/locked_inputs/final_candidate_scorecard_v1.0.0a.csv   (frozen v1.0.0a scorecard used to lock candidate sets)
├── predictive_modeling/
│   ├── modeling_config.py
│   ├── preprocessing.py
│   ├── candidate_sets.py
│   ├── nested_cv.py
│   ├── evaluation.py
│   ├── plots.py
│   └── run_predictive_pipeline.py
└── predictive_modeling_outputs/
    ├── pass1_foundation/
    ├── pass2_nested_modeling/
    └── pass3_evaluation/
```

## Run from Spyder

Set Spyder's working directory to `project_root`.

Run Pass 3 after Pass 2 has completed:

```python
%run predictive_modeling/run_predictive_pipeline.py --stage pass3
```

Run Pass 3 with a smaller bootstrap for a quick code check:

```python
%run predictive_modeling/run_predictive_pipeline.py --stage pass3 --bootstrap-iterations 200
```

Run the complete pipeline from the beginning:

```python
%run predictive_modeling/run_predictive_pipeline.py --stage all
```

The default Pass 3 analysis uses 2,000 patient-level bootstrap resamples. This
can be changed explicitly:

```python
%run predictive_modeling/run_predictive_pipeline.py --stage pass3 --bootstrap-iterations 5000
```

## Command-line equivalent

```bash
python predictive_modeling/run_predictive_pipeline.py --stage pass3
```

## Tests

```bash
pytest -q predictive_modeling/tests/test_preprocessing.py predictive_modeling/tests/test_nested_cv.py predictive_modeling/tests/test_evaluation.py
```

The package should report 16 passing tests.

## Main Pass 3 outputs

- `overall_performance_summary.csv`: compact point estimates and primary confidence intervals;
- `bootstrap_metric_intervals.csv`: patient-bootstrap intervals for all main metrics;
- `patient_specific_segment_performance.csv`: one segment-level performance row per patient and model;
- `patient_condition_pair_results.csv`: held-out PreHI and HI probabilities and their within-patient difference;
- `model_comparison_bootstrap.csv`: paired descriptive differences between candidate sets;
- `calibration_bins.csv`: patient-weighted calibration summaries;
- `coefficient_stability.csv`: outer-fold coefficient magnitude and sign consistency;
- `regularization_selection_frequency.csv`: selected C frequencies;
- `threshold_selection_summary.csv`: threshold distribution across outer folds;
- `evaluation_audit.csv`: prediction-integrity checks;
- `primary_performance_for_manuscript.csv`: compact manuscript-facing table;
- `figures/`: PNG and vector PDF figures;
- `pass3_manifest.json`: reproducibility and interpretation metadata.

## Interpretation boundary

The predictions are patient-disjoint, but the candidate features were selected
using the same 20-patient cohort. The results therefore measure internal
patient-independent discrimination conditional on the locked candidate sets.
They are not external validation and do not establish prospective forecasting
of HI onset.
