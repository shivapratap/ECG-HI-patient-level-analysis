"""Configuration for patient-independent ECG HI predictive modeling.

Pass 1 covers data validation and leakage-safe preprocessing audits.
Pass 2 adds nested patient-disjoint logistic-regression modeling.
Pass 3 evaluates strictly out-of-fold predictions with patient-level resampling,
model comparisons, calibration summaries, coefficient stability, and figures.
"""

from __future__ import annotations

from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "20PatientsFinalData.xlsx"
SCORECARD_FILE = PACKAGE_DIR / "locked_inputs" / "final_candidate_scorecard_v1.0.0a.csv"
DATA_SHEET = "20PatientsFinalData"
PASS1_OUTPUT_DIR = PROJECT_ROOT / "predictive_modeling_outputs" / "pass1_foundation"
PASS2_OUTPUT_DIR = PROJECT_ROOT / "predictive_modeling_outputs" / "pass2_nested_modeling"
PASS3_OUTPUT_DIR = PROJECT_ROOT / "predictive_modeling_outputs" / "pass3_evaluation"
# Backward-compatible alias used by the original Pass 1 runner.
OUTPUT_DIR = PASS1_OUTPUT_DIR

PATIENT_ID_COL = "Patient_id"
CLASS_COL = "Class"
CONDITION_COL = "Condition"
CONDITION_STD_COL = "Condition_std"
SEGMENT_COL = "Segment_Number"
EPISODE_COL = "Episode_Label"
ROW_ID_COL = "segment_row_id"

METADATA_COLUMNS = (
    "Sl_No",
    SEGMENT_COL,
    PATIENT_ID_COL,
    CLASS_COL,
    CONDITION_COL,
    EPISODE_COL,
    CONDITION_STD_COL,
    ROW_ID_COL,
)

CLASS_TO_CONDITION = {0: "PreHI", 1: "HI"}
CONDITION_TO_CLASS = {"PreHI": 0, "HI": 1}
CONDITION_ALIASES = {
    "prehi": "PreHI",
    "pre hi": "PreHI",
    "pre-hi": "PreHI",
    "pre_hi": "PreHI",
    "beforehi": "PreHI",
    "before hi": "PreHI",
    "baseline": "PreHI",
    "0": "PreHI",
    "hi": "HI",
    "duringhi": "HI",
    "during hi": "HI",
    "during-hi": "HI",
    "during_hi": "HI",
    "hemodynamic instability": "HI",
    "haemodynamic instability": "HI",
    "1": "HI",
}

# Fold-safe preprocessing.
CENTER_METHOD = "median_of_training_patient_condition_medians"
SCALE_METHOD = "iqr_of_training_patient_condition_medians"
SCALE_EPSILON = 1e-12
MAD_NORMALIZATION_CONSTANT = 1.4826

# Raw weights make each patient-condition cell sum to 0.5. We then normalize
# weights to mean 1 so regularization has a stable numerical interpretation.
PATIENT_TOTAL_RAW_WEIGHT = 1.0
CONDITION_TOTAL_RAW_WEIGHT = 0.5
NORMALIZE_SAMPLE_WEIGHTS_TO_MEAN_ONE = True

# Pass 2 model specification.
ANALYSIS_LEVELS = ("segment", "patient_condition_median")
PRIMARY_ANALYSIS_LEVEL = "patient_condition_median"
LOGISTIC_SOLVER = "lbfgs"
LOGISTIC_PENALTY = "l2"
LOGISTIC_MAX_ITER = 1000
LOGISTIC_TOL = 1e-6
LOGISTIC_FIT_INTERCEPT = True
INNER_GROUPED_N_SPLITS = 3
REGULARIZATION_C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)
TUNING_PRIMARY_METRIC = "macro_patient_auc"
TUNING_TIEBREAKER_METRIC = "macro_patient_log_loss"
THRESHOLD_GRID = tuple(i / 100 for i in range(1, 100))
DEFAULT_THRESHOLD = 0.5

# Pass 3 evaluation specification.
BOOTSTRAP_N_ITERATIONS = 2000
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95
CALIBRATION_BIN_EDGES = tuple(i / 5 for i in range(6))
PASS3_PRIMARY_SEGMENT_METRIC = "macro_patient_auc_mean"
PASS3_PRIMARY_PATIENT_CONDITION_METRIC = "paired_ordering_accuracy"
MODEL_DISPLAY_ORDER = (
    "primary_compact_3",
    "non_hrv_extended_6",
    "rhythm_inclusive_8",
)
MODEL_DISPLAY_LABELS = {
    "primary_compact_3": "Primary compact (3)",
    "non_hrv_extended_6": "Non-HRV extended (6)",
    "rhythm_inclusive_8": "Rhythm-inclusive (8)",
}

RANDOM_SEED = 20260728
PASS1_PIPELINE_VERSION = "pass1_foundation_v1"
PASS2_PIPELINE_VERSION = "pass2_nested_patient_disjoint_v1"
PASS3_PIPELINE_VERSION = "pass3_patient_level_evaluation_v1"
# Backward-compatible alias used by Pass 1 manifest generation.
PIPELINE_VERSION = PASS1_PIPELINE_VERSION
