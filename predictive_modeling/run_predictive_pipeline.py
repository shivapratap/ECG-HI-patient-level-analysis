#!/usr/bin/env python3
"""Run the leakage-safe ECG HI predictive modeling pipeline.

Use ``--stage pass1`` for foundation audits, ``--stage pass2`` for nested
patient-disjoint modeling, ``--stage pass3`` for patient-level evaluation, or
``--stage all`` to run the complete pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR.parent))

from predictive_modeling import modeling_config as config
from predictive_modeling.candidate_sets import (
    CANDIDATE_SETS,
    EXCLUDED_SCORECARD_FEATURES,
    all_candidate_features,
    validate_candidate_sets,
)
from predictive_modeling.preprocessing import (
    PatientConditionRobustPreprocessor,
    aggregate_patient_condition_medians,
    calculate_equal_patient_condition_weights,
    load_and_validate_modeling_data,
    sample_weight_balance_table,
    split_by_held_out_patient,
)
from predictive_modeling.nested_cv import run_nested_patient_disjoint_modeling
from predictive_modeling.evaluation import evaluate_pass2_predictions, load_pass2_tables
from predictive_modeling.plots import create_all_plots


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run leakage-safe ECG HI foundation audits, nested patient-disjoint "
            "modeling, and patient-level evaluation."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("pass1", "pass2", "pass3", "all"),
        default="all",
        help="Pipeline stage to run. Default: all.",
    )
    parser.add_argument("--data-file", type=Path, default=config.DATA_FILE)
    parser.add_argument("--scorecard-file", type=Path, default=config.SCORECARD_FILE)
    parser.add_argument("--sheet-name", default=config.DATA_SHEET)
    parser.add_argument(
        "--pass1-output-dir", type=Path, default=config.PASS1_OUTPUT_DIR
    )
    parser.add_argument(
        "--pass2-output-dir", type=Path, default=config.PASS2_OUTPUT_DIR
    )
    parser.add_argument(
        "--pass3-output-dir", type=Path, default=config.PASS3_OUTPUT_DIR
    )
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=config.BOOTSTRAP_N_ITERATIONS,
        help="Patient-level bootstrap iterations used in Pass 3.",
    )
    return parser.parse_args()


def run_pass1(
    data_file: Path,
    scorecard_file: Path,
    sheet_name: str,
    output_dir: Path,
) -> dict[str, Path]:
    """Execute all Pass 1 audits and return output paths."""
    data_file = data_file.resolve()
    scorecard_file = scorecard_file.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not scorecard_file.exists():
        raise FileNotFoundError(f"Final candidate scorecard not found: {scorecard_file}")
    scorecard = pd.read_csv(scorecard_file)

    features = all_candidate_features()
    validation = load_and_validate_modeling_data(
        data_file=data_file,
        candidate_features=features,
        sheet_name=sheet_name,
    )
    df = validation.data

    candidate_audit = validate_candidate_sets(df.columns, scorecard=scorecard)
    _save_csv(validation.summary, output_dir / "data_validation_summary.csv")
    _save_csv(
        validation.patient_condition_counts,
        output_dir / "patient_condition_counts.csv",
    )
    _save_csv(
        validation.feature_missingness,
        output_dir / "candidate_feature_missingness.csv",
    )
    _save_csv(candidate_audit, output_dir / "candidate_set_audit.csv")

    raw_patient_condition = aggregate_patient_condition_medians(df, features)
    _save_csv(
        raw_patient_condition,
        output_dir / "patient_condition_medians_candidate_features.csv",
    )

    patient_ids = sorted(df[config.PATIENT_ID_COL].astype(str).unique().tolist())
    fold_rows: list[dict] = []
    parameter_frames: list[pd.DataFrame] = []
    weight_frames: list[pd.DataFrame] = []
    oof_frames: list[pd.DataFrame] = []

    for outer_fold, held_out_patient in enumerate(patient_ids, start=1):
        train, test = split_by_held_out_patient(df, held_out_patient)

        preprocessor = PatientConditionRobustPreprocessor(features=features, scale=True)
        preprocessor.fit(
            train.loc[:, list(features)],
            groups=train[config.PATIENT_ID_COL],
            conditions=train[config.CONDITION_STD_COL],
        )

        transformed_train = preprocessor.transform(train.loc[:, list(features)])
        transformed_test = preprocessor.transform(test.loc[:, list(features)])

        train_weights = calculate_equal_patient_condition_weights(train)
        weight_audit = sample_weight_balance_table(train, train_weights)
        weight_audit.insert(0, "outer_fold", outer_fold)
        weight_audit.insert(1, "held_out_patient_id", held_out_patient)
        weight_frames.append(weight_audit)

        params = preprocessor.get_parameter_report()
        params.insert(0, "outer_fold", outer_fold)
        params.insert(1, "held_out_patient_id", held_out_patient)
        params.insert(2, "n_training_patients", preprocessor.n_training_patients_)
        params.insert(
            3,
            "n_training_patient_condition_cells",
            preprocessor.n_training_patient_condition_cells_,
        )
        parameter_frames.append(params)

        metadata_to_keep = [
            config.ROW_ID_COL,
            config.PATIENT_ID_COL,
            config.CLASS_COL,
            config.CONDITION_STD_COL,
        ]
        for optional in (config.SEGMENT_COL, config.EPISODE_COL):
            if optional in test.columns:
                metadata_to_keep.append(optional)
        oof = test.loc[:, metadata_to_keep].copy()
        for feature in features:
            oof[feature] = transformed_test[feature]
        oof.insert(0, "outer_fold", outer_fold)
        oof.insert(1, "held_out_patient_id", held_out_patient)
        oof_frames.append(oof)

        train_pc_counts = train.groupby(
            [config.PATIENT_ID_COL, config.CLASS_COL], observed=True
        ).size()
        normalized_cell_weight_sums = weight_audit["normalized_weight_sum"]
        fold_rows.append(
            {
                "outer_fold": outer_fold,
                "held_out_patient_id": held_out_patient,
                "n_training_patients": train[config.PATIENT_ID_COL].nunique(),
                "n_test_patients": test[config.PATIENT_ID_COL].nunique(),
                "n_training_segments": len(train),
                "n_test_segments": len(test),
                "n_training_PreHI_segments": int((train[config.CLASS_COL] == 0).sum()),
                "n_training_HI_segments": int((train[config.CLASS_COL] == 1).sum()),
                "n_test_PreHI_segments": int((test[config.CLASS_COL] == 0).sum()),
                "n_test_HI_segments": int((test[config.CLASS_COL] == 1).sum()),
                "n_training_patient_condition_cells": preprocessor.n_training_patient_condition_cells_,
                "expected_training_patient_condition_cells": 2
                * train[config.PATIENT_ID_COL].nunique(),
                "minimum_training_patient_condition_segment_count": int(train_pc_counts.min()),
                "maximum_training_patient_condition_segment_count": int(train_pc_counts.max()),
                "training_transform_all_finite": int(
                    np.isfinite(transformed_train.to_numpy()).all()
                ),
                "test_transform_all_finite": int(
                    np.isfinite(transformed_test.to_numpy()).all()
                ),
                "test_missing_values_before_imputation": int(
                    test.loc[:, list(features)].isna().sum().sum()
                ),
                "test_missing_values_after_preprocessing": int(
                    transformed_test.isna().sum().sum()
                ),
                "normalized_weight_mean": float(train_weights.mean()),
                "normalized_patient_condition_weight_sum_min": float(
                    normalized_cell_weight_sums.min()
                ),
                "normalized_patient_condition_weight_sum_max": float(
                    normalized_cell_weight_sums.max()
                ),
                "patient_overlap_count": 0,
                "preprocessor_training_contains_held_out_patient": int(
                    held_out_patient in preprocessor.training_patient_ids_
                ),
                "fold_passed": int(
                    np.isfinite(transformed_train.to_numpy()).all()
                    and np.isfinite(transformed_test.to_numpy()).all()
                    and transformed_test.isna().sum().sum() == 0
                    and held_out_patient not in preprocessor.training_patient_ids_
                    and preprocessor.n_training_patient_condition_cells_
                    == 2 * train[config.PATIENT_ID_COL].nunique()
                    and np.isclose(train_weights.mean(), 1.0)
                ),
            }
        )

    fold_audit = pd.DataFrame(fold_rows)
    scaler_parameters = pd.concat(parameter_frames, ignore_index=True)
    weight_balance = pd.concat(weight_frames, ignore_index=True)
    oof_normalized = pd.concat(oof_frames, ignore_index=True).sort_values(
        config.ROW_ID_COL
    )

    if len(oof_normalized) != len(df):
        raise AssertionError("OOF normalized dataset does not contain exactly one row per segment.")
    if oof_normalized[config.ROW_ID_COL].duplicated().any():
        raise AssertionError("A segment received more than one out-of-fold transformation.")
    if not fold_audit["fold_passed"].eq(1).all():
        bad = fold_audit.loc[fold_audit["fold_passed"] != 1]
        raise AssertionError("One or more preprocessing folds failed:\n" + bad.to_string())

    _save_csv(fold_audit, output_dir / "outer_fold_preprocessing_audit.csv")
    _save_csv(scaler_parameters, output_dir / "outer_fold_scaler_parameters.csv")
    _save_csv(weight_balance, output_dir / "outer_fold_weight_balance_audit.csv")
    _save_csv(
        oof_normalized,
        output_dir / "out_of_fold_normalized_candidate_features.csv",
    )

    excluded_rows = pd.DataFrame(
        [
            {"feature": feature, "exclusion_reason": reason}
            for feature, reason in EXCLUDED_SCORECARD_FEATURES.items()
        ]
    )
    _save_csv(excluded_rows, output_dir / "excluded_scorecard_features.csv")

    manifest = {
        "pipeline_version": config.PIPELINE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_file": str(data_file),
        "data_file_sha256": _sha256(data_file),
        "scorecard_file": str(scorecard_file),
        "scorecard_file_sha256": _sha256(scorecard_file),
        "sheet_name": sheet_name,
        "output_dir": str(output_dir),
        "random_seed_reserved_for_later_passes": config.RANDOM_SEED,
        "n_segments": int(len(df)),
        "n_patients": int(df[config.PATIENT_ID_COL].nunique()),
        "n_outer_preprocessing_folds": int(len(fold_audit)),
        "all_preprocessing_folds_passed": bool(fold_audit["fold_passed"].eq(1).all()),
        "candidate_sets": {
            name: {
                "features": list(candidate_set.features),
                "role": candidate_set.role,
                "includes_hrv": candidate_set.includes_hrv,
            }
            for name, candidate_set in CANDIDATE_SETS.items()
        },
        "preprocessing": {
            "imputation": "training patient-condition median pooled across training patients",
            "center": config.CENTER_METHOD,
            "scale": config.SCALE_METHOD,
            "scale_fallbacks": ["MAD", "standard_deviation", "unit_scale"],
            "test_patient_parameters_used": False,
        },
        "sample_weighting": {
            "raw_patient_total": config.PATIENT_TOTAL_RAW_WEIGHT,
            "raw_condition_total_per_patient": config.CONDITION_TOTAL_RAW_WEIGHT,
            "normalized_to_mean_one": config.NORMALIZE_SAMPLE_WEIGHTS_TO_MEAN_ONE,
        },
        "pass1_scope": (
            "Data validation, locked candidate sets, patient-condition aggregation, "
            "fold-safe imputation/scaling, equal patient-condition weighting, and "
            "20-fold preprocessing leakage audit. No classifier was fitted."
        ),
    }
    manifest_path = output_dir / "pass1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    output_paths = {
        "manifest": manifest_path,
        "data_validation_summary": output_dir / "data_validation_summary.csv",
        "candidate_set_audit": output_dir / "candidate_set_audit.csv",
        "outer_fold_preprocessing_audit": output_dir
        / "outer_fold_preprocessing_audit.csv",
        "outer_fold_scaler_parameters": output_dir
        / "outer_fold_scaler_parameters.csv",
        "outer_fold_weight_balance_audit": output_dir
        / "outer_fold_weight_balance_audit.csv",
        "out_of_fold_normalized_candidate_features": output_dir
        / "out_of_fold_normalized_candidate_features.csv",
    }
    return output_paths


def run_pass2(
    data_file: Path,
    scorecard_file: Path,
    sheet_name: str,
    output_dir: Path,
) -> dict[str, Path]:
    """Execute nested patient-disjoint modeling and save all Pass 2 outputs."""
    data_file = data_file.resolve()
    scorecard_file = scorecard_file.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not scorecard_file.exists():
        raise FileNotFoundError(f"Final candidate scorecard not found: {scorecard_file}")
    scorecard = pd.read_csv(scorecard_file)

    features = all_candidate_features()
    validation = load_and_validate_modeling_data(
        data_file=data_file,
        candidate_features=features,
        sheet_name=sheet_name,
    )
    df = validation.data
    validate_candidate_sets(df.columns, scorecard=scorecard)

    results = run_nested_patient_disjoint_modeling(
        df=df,
        candidate_sets=CANDIDATE_SETS,
        analysis_levels=config.ANALYSIS_LEVELS,
        c_grid=config.REGULARIZATION_C_GRID,
    )

    tables = {
        "outer_fold_predictions_segments": results.segment_predictions,
        "outer_fold_predictions_patient_condition": (
            results.patient_condition_predictions
        ),
        "selected_hyperparameters": results.selected_hyperparameters,
        "inner_tuning_results": results.inner_tuning_results,
        "selected_inner_oof_predictions": results.selected_inner_oof_predictions,
        "outer_model_coefficients": results.outer_model_coefficients,
        "outer_scaler_parameters": results.outer_scaler_parameters,
        "outer_fold_modeling_audit": results.outer_fold_audit,
        "inner_split_leakage_audit": results.inner_split_audit,
    }

    output_paths: dict[str, Path] = {}
    for name, table in tables.items():
        path = output_dir / f"{name}.csv"
        _save_csv(table, path)
        output_paths[name] = path

    manifest = {
        "pipeline_version": config.PASS2_PIPELINE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_file": str(data_file),
        "data_file_sha256": _sha256(data_file),
        "scorecard_file": str(scorecard_file),
        "scorecard_file_sha256": _sha256(scorecard_file),
        "sheet_name": sheet_name,
        "output_dir": str(output_dir),
        "random_seed": config.RANDOM_SEED,
        "n_segments": int(len(df)),
        "n_patients": int(df[config.PATIENT_ID_COL].nunique()),
        "candidate_sets": {
            name: {
                "features": list(item.features),
                "role": item.role,
                "includes_hrv": item.includes_hrv,
            }
            for name, item in CANDIDATE_SETS.items()
        },
        "analysis_levels": list(config.ANALYSIS_LEVELS),
        "outer_validation": "leave_one_complete_patient_out",
        "inner_tuning": (
            f"{config.INNER_GROUPED_N_SPLITS}-fold deterministic patient-grouped "
            "cross-validation within each outer training set"
        ),
        "regularization_grid_C": list(config.REGULARIZATION_C_GRID),
        "classifier": {
            "type": "logistic_regression",
            "penalty": config.LOGISTIC_PENALTY,
            "solver": config.LOGISTIC_SOLVER,
            "max_iter": config.LOGISTIC_MAX_ITER,
            "class_weight": None,
            "sample_weighting": (
                "equal total weight per training patient and equal half-weight "
                "per patient-condition"
            ),
        },
        "preprocessing": {
            "imputation": "training patient-condition median",
            "center": config.CENTER_METHOD,
            "scale": config.SCALE_METHOD,
            "refitted_inside_every_inner_and_outer_training_fold": True,
            "test_patient_parameters_used": False,
        },
        "hyperparameter_selection": {
            "primary_metric": config.TUNING_PRIMARY_METRIC,
            "tie_breaker": config.TUNING_TIEBREAKER_METRIC,
            "final_tie_breaker": "smaller_C",
        },
        "threshold_selection": {
            "source": "selected-model inner OOF predictions only",
            "objective": "patient-condition weighted balanced accuracy",
            "grid": list(config.THRESHOLD_GRID),
        },
        "output_row_counts": {
            name: int(len(table)) for name, table in tables.items()
        },
        "all_outer_folds_passed": bool(
            results.outer_fold_audit["outer_fold_passed"].eq(1).all()
        ),
        "all_inner_splits_passed": bool(
            results.inner_split_audit["inner_fold_passed"].eq(1).all()
        ),
        "interpretation_scope": (
            "Internal patient-disjoint PreHI-versus-HI discrimination using "
            "candidate features selected in the same 20-patient cohort. This is "
            "not external validation and not prospective HI forecasting."
        ),
    }
    manifest_path = output_dir / "pass2_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    output_paths["manifest"] = manifest_path
    return output_paths


def run_pass3(
    pass2_output_dir: Path,
    output_dir: Path,
    bootstrap_iterations: int = config.BOOTSTRAP_N_ITERATIONS,
) -> dict[str, Path]:
    """Evaluate strict Pass 2 outer-fold predictions and create Pass 3 outputs."""
    pass2_output_dir = pass2_output_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"

    tables = load_pass2_tables(pass2_output_dir)
    results = evaluate_pass2_predictions(
        segment_predictions=tables["segment_predictions"],
        patient_condition_predictions=tables["patient_condition_predictions"],
        coefficients=tables["coefficients"],
        selected_hyperparameters=tables["selected_hyperparameters"],
        n_bootstrap_iterations=bootstrap_iterations,
        confidence_level=config.BOOTSTRAP_CONFIDENCE_LEVEL,
        random_seed=config.RANDOM_SEED,
    )

    output_tables = {
        "patient_specific_segment_performance": results.patient_specific_segment_performance,
        "patient_condition_pair_results": results.patient_condition_pair_results,
        "overall_performance_summary": results.overall_performance_summary,
        "bootstrap_metric_intervals": results.bootstrap_metric_intervals,
        "model_comparison_bootstrap": results.model_comparison_bootstrap,
        "calibration_bins": results.calibration_bins,
        "coefficient_stability": results.coefficient_stability,
        "regularization_selection_frequency": results.regularization_selection_frequency,
        "threshold_selection_summary": results.threshold_selection_summary,
        "evaluation_audit": results.evaluation_audit,
    }
    output_paths: dict[str, Path] = {}
    for name, table in output_tables.items():
        path = output_dir / f"{name}.csv"
        _save_csv(table, path)
        output_paths[name] = path

    figure_paths = create_all_plots(results, figures_dir)
    for path in figure_paths:
        output_paths[f"figure::{path.stem}::{path.suffix.lstrip('.')}"] = path

    summary = results.overall_performance_summary
    primary_summary = summary[
        [
            "candidate_set",
            "analysis_level",
            "primary_metric",
            "primary_metric_value",
            "primary_metric_ci_low",
            "primary_metric_ci_high",
        ]
    ].copy()
    _save_csv(primary_summary, output_dir / "primary_performance_for_manuscript.csv")
    output_paths["primary_performance_for_manuscript"] = (
        output_dir / "primary_performance_for_manuscript.csv"
    )

    manifest = {
        "pipeline_version": config.PASS3_PIPELINE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pass2_output_dir": str(pass2_output_dir),
        "output_dir": str(output_dir),
        "random_seed": config.RANDOM_SEED,
        "bootstrap_iterations": int(bootstrap_iterations),
        "bootstrap_confidence_level": config.BOOTSTRAP_CONFIDENCE_LEVEL,
        "bootstrap_resampling_unit": "patient",
        "primary_segment_metric": config.PASS3_PRIMARY_SEGMENT_METRIC,
        "primary_patient_condition_metric": (
            config.PASS3_PRIMARY_PATIENT_CONDITION_METRIC
        ),
        "candidate_sets": list(config.MODEL_DISPLAY_ORDER),
        "input_row_counts": {
            "segment_predictions": int(len(tables["segment_predictions"])),
            "patient_condition_predictions": int(
                len(tables["patient_condition_predictions"])
            ),
            "coefficients": int(len(tables["coefficients"])),
            "selected_hyperparameters": int(
                len(tables["selected_hyperparameters"])
            ),
        },
        "output_row_counts": {
            name: int(len(table)) for name, table in output_tables.items()
        },
        "all_evaluation_audits_passed": bool(
            results.evaluation_audit["passed"].eq(1).all()
        ),
        "figures_created": [str(path) for path in figure_paths],
        "interpretation_scope": (
            "Internal patient-disjoint discrimination conditional on features "
            "selected in the same 20-patient cohort. Patient-bootstrap intervals "
            "quantify internal uncertainty but do not provide external validation."
        ),
    }
    manifest_path = output_dir / "pass3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    output_paths["manifest"] = manifest_path
    return output_paths


def main() -> None:
    args = _parse_args()

    if args.stage in {"pass1", "all"}:
        pass1_paths = run_pass1(
            data_file=args.data_file,
            scorecard_file=args.scorecard_file,
            sheet_name=args.sheet_name,
            output_dir=args.pass1_output_dir,
        )
        print("Pass 1 completed successfully. No classifier was fitted in Pass 1.")
        for name, path in pass1_paths.items():
            print(f"pass1::{name}: {path}")

    if args.stage in {"pass2", "all"}:
        pass2_paths = run_pass2(
            data_file=args.data_file,
            scorecard_file=args.scorecard_file,
            sheet_name=args.sheet_name,
            output_dir=args.pass2_output_dir,
        )
        print("Pass 2 completed successfully: nested patient-disjoint models fitted.")
        for name, path in pass2_paths.items():
            print(f"pass2::{name}: {path}")

    if args.stage in {"pass3", "all"}:
        pass3_paths = run_pass3(
            pass2_output_dir=args.pass2_output_dir,
            output_dir=args.pass3_output_dir,
            bootstrap_iterations=args.bootstrap_iterations,
        )
        print("Pass 3 completed successfully: patient-level evaluation and figures created.")
        for name, path in pass3_paths.items():
            print(f"pass3::{name}: {path}")


if __name__ == "__main__":
    main()
