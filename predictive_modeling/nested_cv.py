"""Nested patient-disjoint logistic-regression modeling.

The outer loop holds out one complete patient. Within each outer training set,
regularization strength and the operating threshold are selected from inner
leave-one-patient-out predictions. Every inner and outer model refits
imputation and robust scaling using training patients only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score

try:
    from . import modeling_config as config
    from .candidate_sets import CandidateSet
    from .preprocessing import (
        PatientConditionRobustPreprocessor,
        aggregate_patient_condition_medians,
        assert_patient_disjoint,
        calculate_equal_patient_condition_weights,
        split_by_held_out_patient,
    )
except ImportError:  # Allows direct script execution from this directory.
    import modeling_config as config
    from candidate_sets import CandidateSet
    from preprocessing import (
        PatientConditionRobustPreprocessor,
        aggregate_patient_condition_medians,
        assert_patient_disjoint,
        calculate_equal_patient_condition_weights,
        split_by_held_out_patient,
    )


@dataclass
class NestedModelingResults:
    """Tabular outputs from the complete Pass 2 nested modeling run."""

    segment_predictions: pd.DataFrame
    patient_condition_predictions: pd.DataFrame
    selected_hyperparameters: pd.DataFrame
    inner_tuning_results: pd.DataFrame
    selected_inner_oof_predictions: pd.DataFrame
    outer_model_coefficients: pd.DataFrame
    outer_scaler_parameters: pd.DataFrame
    outer_fold_audit: pd.DataFrame
    inner_split_audit: pd.DataFrame


@dataclass
class _PreparedInnerFold:
    inner_fold: int
    held_out_patient_id: str
    train_table: pd.DataFrame
    test_table: pd.DataFrame
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    train_weights: np.ndarray
    preprocessor: PatientConditionRobustPreprocessor


def _make_model(C: float) -> LogisticRegression:
    """Construct the fixed L2 logistic-regression estimator."""
    return LogisticRegression(
        C=float(C),
        solver=config.LOGISTIC_SOLVER,
        max_iter=config.LOGISTIC_MAX_ITER,
        tol=config.LOGISTIC_TOL,
        fit_intercept=config.LOGISTIC_FIT_INTERCEPT,
        random_state=config.RANDOM_SEED,
    )


def _positive_probability(model: LogisticRegression, X: pd.DataFrame) -> np.ndarray:
    """Return the modeled probability of class 1 regardless of class ordering."""
    probabilities = model.predict_proba(X)
    matches = np.flatnonzero(model.classes_ == 1)
    if len(matches) != 1:
        raise RuntimeError(f"Expected fitted model classes to include exactly one class 1: {model.classes_}")
    return probabilities[:, int(matches[0])]


def prepare_analysis_table(
    df: pd.DataFrame,
    features: Sequence[str],
    analysis_level: str,
) -> pd.DataFrame:
    """Build the modeling table for one analysis level.

    Segment-level analysis retains every ECG window. Patient-condition analysis
    creates one median feature vector for PreHI and one for HI per patient.
    """
    if analysis_level == "segment":
        keep = [
            config.ROW_ID_COL,
            config.PATIENT_ID_COL,
            config.CLASS_COL,
            config.CONDITION_STD_COL,
        ]
        for optional in (config.SEGMENT_COL, config.EPISODE_COL):
            if optional in df.columns:
                keep.append(optional)
        keep.extend(features)
        return df.loc[:, keep].copy().reset_index(drop=True)

    if analysis_level == "patient_condition_median":
        summary = aggregate_patient_condition_medians(df, features)
        summary = summary.copy()
        summary["summary_row_id"] = (
            summary[config.PATIENT_ID_COL].astype(str)
            + "__"
            + summary[config.CONDITION_STD_COL].astype(str)
        )
        return summary.reset_index(drop=True)

    raise ValueError(
        f"Unknown analysis level {analysis_level!r}. Valid: {config.ANALYSIS_LEVELS}"
    )


def _patient_macro_auc(predictions: pd.DataFrame) -> tuple[float, int]:
    """Average AUROC across held-out patients with both classes available."""
    values: list[float] = []
    for _, sub in predictions.groupby(config.PATIENT_ID_COL, observed=True):
        if sub[config.CLASS_COL].nunique() < 2:
            continue
        values.append(float(roc_auc_score(sub[config.CLASS_COL], sub["probability_HI"])))
    if not values:
        return np.nan, 0
    return float(np.mean(values)), len(values)


def _patient_macro_log_loss(predictions: pd.DataFrame) -> float:
    """Average binary log loss across patients, giving each patient equal weight."""
    values: list[float] = []
    for _, sub in predictions.groupby(config.PATIENT_ID_COL, observed=True):
        values.append(
            float(
                log_loss(
                    sub[config.CLASS_COL].to_numpy(dtype=int),
                    sub["probability_HI"].to_numpy(dtype=float),
                    labels=[0, 1],
                )
            )
        )
    return float(np.mean(values)) if values else np.nan


def _oof_sample_weights(predictions: pd.DataFrame) -> np.ndarray:
    """Return patient-condition balanced weights for an OOF prediction table."""
    required = [config.PATIENT_ID_COL, config.CLASS_COL, config.CONDITION_STD_COL]
    missing = set(required).difference(predictions.columns)
    if missing:
        raise ValueError(f"OOF predictions missing weighting columns: {sorted(missing)}")
    weights = calculate_equal_patient_condition_weights(predictions.loc[:, required])
    return weights.to_numpy(dtype=float)


def weighted_balanced_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    sample_weight: Sequence[float],
) -> float:
    """Balanced accuracy with supplied patient-condition sample weights."""
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    weight = np.asarray(sample_weight, dtype=float)
    if not (len(y) == len(pred) == len(weight)):
        raise ValueError("y_true, y_pred, and sample_weight must have equal length.")

    class_recalls: list[float] = []
    for class_value in (0, 1):
        mask = y == class_value
        denominator = float(weight[mask].sum())
        if denominator <= 0:
            return np.nan
        numerator = float(weight[mask & (pred == class_value)].sum())
        class_recalls.append(numerator / denominator)
    return float(np.mean(class_recalls))


def choose_operating_threshold(predictions: pd.DataFrame) -> tuple[float, float]:
    """Select threshold by weighted balanced accuracy on inner OOF predictions.

    Ties are resolved by choosing the threshold closest to 0.5, then the lower
    threshold. The outer test patient is never involved.
    """
    y = predictions[config.CLASS_COL].to_numpy(dtype=int)
    p = predictions["probability_HI"].to_numpy(dtype=float)
    weights = _oof_sample_weights(predictions)

    rows: list[tuple[float, float]] = []
    for threshold in config.THRESHOLD_GRID:
        score = weighted_balanced_accuracy(y, (p >= threshold).astype(int), weights)
        rows.append((float(threshold), float(score)))

    table = pd.DataFrame(rows, columns=["threshold", "weighted_balanced_accuracy"])
    best_score = float(table["weighted_balanced_accuracy"].max())
    best = table[np.isclose(table["weighted_balanced_accuracy"], best_score)].copy()
    best["distance_from_0_5"] = (best["threshold"] - config.DEFAULT_THRESHOLD).abs()
    best = best.sort_values(["distance_from_0_5", "threshold"], ascending=[True, True])
    return float(best.iloc[0]["threshold"]), best_score


def _evaluate_inner_oof(predictions: pd.DataFrame) -> dict[str, float | int]:
    macro_auc, n_auc_patients = _patient_macro_auc(predictions)
    macro_logloss = _patient_macro_log_loss(predictions)
    weights = _oof_sample_weights(predictions)
    bacc_05 = weighted_balanced_accuracy(
        predictions[config.CLASS_COL].to_numpy(dtype=int),
        (predictions["probability_HI"].to_numpy(dtype=float) >= 0.5).astype(int),
        weights,
    )
    pooled_auc = float(
        roc_auc_score(
            predictions[config.CLASS_COL].to_numpy(dtype=int),
            predictions["probability_HI"].to_numpy(dtype=float),
            sample_weight=weights,
        )
    )
    return {
        "macro_patient_auc": macro_auc,
        "n_patients_contributing_auc": n_auc_patients,
        "macro_patient_log_loss": macro_logloss,
        "patient_condition_weighted_balanced_accuracy_at_0_5": bacc_05,
        "patient_condition_weighted_pooled_auc": pooled_auc,
    }


def _prepare_inner_folds(
    outer_train_raw: pd.DataFrame,
    features: Sequence[str],
    analysis_level: str,
    outer_fold: int,
    outer_held_out_patient: str,
    candidate_set_name: str,
) -> tuple[list[_PreparedInnerFold], list[dict]]:
    """Prepare deterministic patient-grouped inner folds once per model.

    Three-fold grouped validation is used inside each 19-patient outer training
    set. Every patient appears in exactly one inner validation fold, while no
    patient can occur in both inner training and validation data.
    """
    prepared: list[_PreparedInnerFold] = []
    audit_rows: list[dict] = []
    patient_ids = np.asarray(
        sorted(outer_train_raw[config.PATIENT_ID_COL].astype(str).unique().tolist()),
        dtype=object,
    )
    n_splits = min(config.INNER_GROUPED_N_SPLITS, len(patient_ids))
    if n_splits < 2:
        raise ValueError("At least two inner patient groups are required.")

    patient_frame = pd.DataFrame({config.PATIENT_ID_COL: patient_ids})
    splitter = GroupKFold(n_splits=n_splits)

    for inner_fold, (train_patient_idx, validation_patient_idx) in enumerate(
        splitter.split(
            patient_frame,
            groups=patient_frame[config.PATIENT_ID_COL],
        ),
        start=1,
    ):
        inner_train_patients = set(patient_ids[train_patient_idx].astype(str))
        inner_validation_patients = set(
            patient_ids[validation_patient_idx].astype(str)
        )
        overlap = inner_train_patients.intersection(inner_validation_patients)
        if overlap:
            raise AssertionError(f"Inner patient overlap detected: {sorted(overlap)}")

        inner_train_raw = outer_train_raw.loc[
            outer_train_raw[config.PATIENT_ID_COL].astype(str).isin(inner_train_patients)
        ].copy()
        inner_test_raw = outer_train_raw.loc[
            outer_train_raw[config.PATIENT_ID_COL].astype(str).isin(
                inner_validation_patients
            )
        ].copy()
        assert_patient_disjoint(
            inner_train_raw[config.PATIENT_ID_COL].unique(),
            inner_test_raw[config.PATIENT_ID_COL].unique(),
        )
        if outer_held_out_patient in inner_train_patients:
            raise AssertionError("Outer test patient leaked into an inner training fold.")
        if outer_held_out_patient in inner_validation_patients:
            raise AssertionError("Outer test patient leaked into an inner validation fold.")

        inner_train = prepare_analysis_table(inner_train_raw, features, analysis_level)
        inner_test = prepare_analysis_table(inner_test_raw, features, analysis_level)

        preprocessor = PatientConditionRobustPreprocessor(features=features, scale=True)
        preprocessor.fit(
            inner_train.loc[:, list(features)],
            groups=inner_train[config.PATIENT_ID_COL],
            conditions=inner_train[config.CONDITION_STD_COL],
        )
        x_train = preprocessor.transform(inner_train.loc[:, list(features)])
        x_test = preprocessor.transform(inner_test.loc[:, list(features)])
        train_weights = calculate_equal_patient_condition_weights(inner_train)
        validation_label = ";".join(sorted(inner_validation_patients))

        prepared.append(
            _PreparedInnerFold(
                inner_fold=inner_fold,
                held_out_patient_id=validation_label,
                train_table=inner_train,
                test_table=inner_test,
                x_train=x_train,
                x_test=x_test,
                y_train=inner_train[config.CLASS_COL].to_numpy(dtype=int),
                y_test=inner_test[config.CLASS_COL].to_numpy(dtype=int),
                train_weights=train_weights.to_numpy(dtype=float),
                preprocessor=preprocessor,
            )
        )
        audit_rows.append(
            {
                "outer_fold": outer_fold,
                "outer_held_out_patient_id": outer_held_out_patient,
                "candidate_set": candidate_set_name,
                "analysis_level": analysis_level,
                "inner_fold": inner_fold,
                "inner_validation_patient_ids": validation_label,
                "n_inner_training_patients": inner_train[config.PATIENT_ID_COL].nunique(),
                "n_inner_validation_patients": inner_test[config.PATIENT_ID_COL].nunique(),
                "n_inner_training_rows": len(inner_train),
                "n_inner_validation_rows": len(inner_test),
                "inner_patient_overlap_count": len(overlap),
                "outer_patient_present_in_inner_training": 0,
                "outer_patient_present_in_inner_validation": 0,
                "preprocessor_training_contains_any_inner_validation_patient": int(
                    bool(
                        set(preprocessor.training_patient_ids_).intersection(
                            inner_validation_patients
                        )
                    )
                ),
                "n_preprocessor_training_patient_condition_cells": (
                    preprocessor.n_training_patient_condition_cells_
                ),
                "inner_fold_passed": int(
                    not set(preprocessor.training_patient_ids_).intersection(
                        inner_validation_patients
                    )
                    and np.isfinite(x_train.to_numpy()).all()
                    and np.isfinite(x_test.to_numpy()).all()
                    and np.isclose(train_weights.mean(), 1.0)
                ),
            }
        )

    return prepared, audit_rows


def _metadata_for_predictions(table: pd.DataFrame, analysis_level: str) -> pd.DataFrame:
    columns = [config.PATIENT_ID_COL, config.CLASS_COL, config.CONDITION_STD_COL]
    if analysis_level == "segment":
        for column in (config.ROW_ID_COL, config.SEGMENT_COL, config.EPISODE_COL):
            if column in table.columns:
                columns.append(column)
    else:
        for column in ("summary_row_id", "n_segments"):
            if column in table.columns:
                columns.append(column)
    return table.loc[:, columns].copy()


def _tune_one_outer_model(
    outer_train_raw: pd.DataFrame,
    features: Sequence[str],
    analysis_level: str,
    outer_fold: int,
    outer_held_out_patient: str,
    candidate_set_name: str,
    c_grid: Sequence[float],
) -> tuple[
    float,
    float,
    float,
    pd.DataFrame,
    pd.DataFrame,
    list[dict],
]:
    """Tune C and threshold using inner patient-disjoint OOF predictions."""
    prepared_folds, split_audit = _prepare_inner_folds(
        outer_train_raw=outer_train_raw,
        features=features,
        analysis_level=analysis_level,
        outer_fold=outer_fold,
        outer_held_out_patient=outer_held_out_patient,
        candidate_set_name=candidate_set_name,
    )

    tuning_rows: list[dict] = []
    predictions_by_c: dict[float, pd.DataFrame] = {}

    for C in c_grid:
        fold_prediction_frames: list[pd.DataFrame] = []
        for fold in prepared_folds:
            model = _make_model(C)
            model.fit(
                fold.x_train,
                fold.y_train,
                sample_weight=fold.train_weights,
            )
            probabilities = _positive_probability(model, fold.x_test)
            pred = _metadata_for_predictions(fold.test_table, analysis_level)
            pred["inner_fold"] = fold.inner_fold
            pred["inner_held_out_patient_id"] = fold.held_out_patient_id
            pred["probability_HI"] = probabilities
            fold_prediction_frames.append(pred)

        oof = pd.concat(fold_prediction_frames, ignore_index=True)
        expected_rows = len(prepare_analysis_table(outer_train_raw, features, analysis_level))
        if len(oof) != expected_rows:
            raise AssertionError(
                f"Inner OOF row count mismatch: expected {expected_rows}, got {len(oof)}"
            )
        metrics = _evaluate_inner_oof(oof)
        tuning_rows.append(
            {
                "outer_fold": outer_fold,
                "outer_held_out_patient_id": outer_held_out_patient,
                "candidate_set": candidate_set_name,
                "analysis_level": analysis_level,
                "C": float(C),
                **metrics,
            }
        )
        predictions_by_c[float(C)] = oof

    tuning = pd.DataFrame(tuning_rows)
    tuning = tuning.sort_values(
        [
            "macro_patient_auc",
            "macro_patient_log_loss",
            "C",
        ],
        ascending=[False, True, True],
        na_position="last",
    ).reset_index(drop=True)
    selected_C = float(tuning.iloc[0]["C"])
    tuning["selected_C"] = (tuning["C"] == selected_C).astype(int)

    selected_oof = predictions_by_c[selected_C].copy()
    selected_threshold, selected_threshold_bacc = choose_operating_threshold(selected_oof)
    selected_oof.insert(0, "outer_fold", outer_fold)
    selected_oof.insert(1, "outer_held_out_patient_id", outer_held_out_patient)
    selected_oof.insert(2, "candidate_set", candidate_set_name)
    selected_oof.insert(3, "analysis_level", analysis_level)
    selected_oof.insert(4, "selected_C", selected_C)
    selected_oof["selected_threshold"] = selected_threshold
    selected_oof["predicted_class"] = (
        selected_oof["probability_HI"] >= selected_threshold
    ).astype(int)

    best_row = tuning.loc[tuning["selected_C"] == 1].iloc[0]
    return (
        selected_C,
        selected_threshold,
        selected_threshold_bacc,
        tuning,
        selected_oof,
        split_audit,
    )


def run_nested_patient_disjoint_modeling(
    df: pd.DataFrame,
    candidate_sets: Mapping[str, CandidateSet],
    analysis_levels: Sequence[str] = config.ANALYSIS_LEVELS,
    c_grid: Sequence[float] = config.REGULARIZATION_C_GRID,
    outer_patient_ids: Sequence[str] | None = None,
) -> NestedModelingResults:
    """Run nested LOPO modeling for all or a specified subset of outer patients.

    ``outer_patient_ids`` supports resumable batch execution. It changes only
    which outer folds are executed; every requested patient is still held out
    from the complete remaining cohort.
    """
    all_patient_ids = sorted(df[config.PATIENT_ID_COL].astype(str).unique().tolist())
    if outer_patient_ids is None:
        patient_ids = all_patient_ids
    else:
        requested = [str(x) for x in outer_patient_ids]
        unknown = sorted(set(requested).difference(all_patient_ids))
        if unknown:
            raise ValueError(f"Unknown outer patient IDs: {unknown}")
        patient_ids = [pid for pid in all_patient_ids if pid in set(requested)]
        if not patient_ids:
            raise ValueError("No outer patients requested.")
    if len(all_patient_ids) < 4:
        raise ValueError("Nested patient-disjoint modeling requires at least four patients.")

    segment_prediction_frames: list[pd.DataFrame] = []
    summary_prediction_frames: list[pd.DataFrame] = []
    selected_rows: list[dict] = []
    tuning_frames: list[pd.DataFrame] = []
    inner_oof_frames: list[pd.DataFrame] = []
    coefficient_rows: list[dict] = []
    scaler_frames: list[pd.DataFrame] = []
    outer_audit_rows: list[dict] = []
    inner_audit_rows: list[dict] = []

    for outer_held_out in patient_ids:
        outer_fold = all_patient_ids.index(outer_held_out) + 1
        print(
            f"Pass 2 outer fold {outer_fold}/{len(all_patient_ids)}: "
            f"held-out patient {outer_held_out}",
            flush=True,
        )
        outer_train_raw, outer_test_raw = split_by_held_out_patient(df, outer_held_out)
        assert_patient_disjoint(
            outer_train_raw[config.PATIENT_ID_COL].unique(),
            outer_test_raw[config.PATIENT_ID_COL].unique(),
        )

        for candidate_set_name, candidate_set in candidate_sets.items():
            features = candidate_set.features
            for analysis_level in analysis_levels:
                (
                    selected_C,
                    selected_threshold,
                    threshold_inner_bacc,
                    tuning,
                    selected_inner_oof,
                    split_audit,
                ) = _tune_one_outer_model(
                    outer_train_raw=outer_train_raw,
                    features=features,
                    analysis_level=analysis_level,
                    outer_fold=outer_fold,
                    outer_held_out_patient=outer_held_out,
                    candidate_set_name=candidate_set_name,
                    c_grid=c_grid,
                )
                tuning_frames.append(tuning)
                inner_oof_frames.append(selected_inner_oof)
                inner_audit_rows.extend(split_audit)

                outer_train = prepare_analysis_table(
                    outer_train_raw, features, analysis_level
                )
                outer_test = prepare_analysis_table(
                    outer_test_raw, features, analysis_level
                )

                preprocessor = PatientConditionRobustPreprocessor(
                    features=features, scale=True
                )
                preprocessor.fit(
                    outer_train.loc[:, list(features)],
                    groups=outer_train[config.PATIENT_ID_COL],
                    conditions=outer_train[config.CONDITION_STD_COL],
                )
                x_train = preprocessor.transform(outer_train.loc[:, list(features)])
                x_test = preprocessor.transform(outer_test.loc[:, list(features)])
                train_weights = calculate_equal_patient_condition_weights(outer_train)

                model = _make_model(selected_C)
                model.fit(
                    x_train,
                    outer_train[config.CLASS_COL].to_numpy(dtype=int),
                    sample_weight=train_weights.to_numpy(dtype=float),
                )
                probabilities = _positive_probability(model, x_test)

                prediction = _metadata_for_predictions(outer_test, analysis_level)
                prediction.insert(0, "outer_fold", outer_fold)
                prediction.insert(1, "held_out_patient_id", outer_held_out)
                prediction.insert(2, "candidate_set", candidate_set_name)
                prediction.insert(3, "analysis_level", analysis_level)
                prediction.insert(4, "n_model_features", len(features))
                prediction["selected_C"] = selected_C
                prediction["selected_threshold"] = selected_threshold
                prediction["probability_HI"] = probabilities
                prediction["predicted_class"] = (
                    probabilities >= selected_threshold
                ).astype(int)

                if analysis_level == "segment":
                    segment_prediction_frames.append(prediction)
                else:
                    summary_prediction_frames.append(prediction)

                best_tuning = tuning.loc[tuning["selected_C"] == 1].iloc[0]
                selected_rows.append(
                    {
                        "outer_fold": outer_fold,
                        "held_out_patient_id": outer_held_out,
                        "candidate_set": candidate_set_name,
                        "analysis_level": analysis_level,
                        "n_features": len(features),
                        "features": "; ".join(features),
                        "selected_C": selected_C,
                        "selected_threshold": selected_threshold,
                        "inner_macro_patient_auc": best_tuning["macro_patient_auc"],
                        "inner_macro_patient_log_loss": best_tuning[
                            "macro_patient_log_loss"
                        ],
                        "inner_patient_condition_weighted_pooled_auc": best_tuning[
                            "patient_condition_weighted_pooled_auc"
                        ],
                        "inner_threshold_weighted_balanced_accuracy": threshold_inner_bacc,
                    }
                )

                for feature, coefficient in zip(features, model.coef_[0]):
                    coefficient_rows.append(
                        {
                            "outer_fold": outer_fold,
                            "held_out_patient_id": outer_held_out,
                            "candidate_set": candidate_set_name,
                            "analysis_level": analysis_level,
                            "selected_C": selected_C,
                            "feature": feature,
                            "standardized_coefficient": float(coefficient),
                            "standardized_odds_ratio": float(np.exp(coefficient)),
                            "coefficient_direction": (
                                "increase_HI_probability"
                                if coefficient > 0
                                else "decrease_HI_probability"
                                if coefficient < 0
                                else "zero"
                            ),
                        }
                    )
                coefficient_rows.append(
                    {
                        "outer_fold": outer_fold,
                        "held_out_patient_id": outer_held_out,
                        "candidate_set": candidate_set_name,
                        "analysis_level": analysis_level,
                        "selected_C": selected_C,
                        "feature": "__intercept__",
                        "standardized_coefficient": float(model.intercept_[0]),
                        "standardized_odds_ratio": float(np.exp(model.intercept_[0])),
                        "coefficient_direction": "intercept",
                    }
                )

                scaler = preprocessor.get_parameter_report()
                scaler.insert(0, "outer_fold", outer_fold)
                scaler.insert(1, "held_out_patient_id", outer_held_out)
                scaler.insert(2, "candidate_set", candidate_set_name)
                scaler.insert(3, "analysis_level", analysis_level)
                scaler_frames.append(scaler)

                heldout_in_scaler = int(
                    outer_held_out in preprocessor.training_patient_ids_
                )
                outer_audit_rows.append(
                    {
                        "outer_fold": outer_fold,
                        "held_out_patient_id": outer_held_out,
                        "candidate_set": candidate_set_name,
                        "analysis_level": analysis_level,
                        "n_outer_training_patients": outer_train[
                            config.PATIENT_ID_COL
                        ].nunique(),
                        "n_outer_test_patients": outer_test[
                            config.PATIENT_ID_COL
                        ].nunique(),
                        "n_outer_training_rows": len(outer_train),
                        "n_outer_test_rows": len(outer_test),
                        "n_inner_folds": outer_train[
                            config.PATIENT_ID_COL
                        ].nunique(),
                        "selected_C": selected_C,
                        "selected_threshold": selected_threshold,
                        "patient_overlap_count": 0,
                        "held_out_patient_present_in_scaler": heldout_in_scaler,
                        "training_transform_all_finite": int(
                            np.isfinite(x_train.to_numpy()).all()
                        ),
                        "test_transform_all_finite": int(
                            np.isfinite(x_test.to_numpy()).all()
                        ),
                        "training_sample_weight_mean": float(train_weights.mean()),
                        "model_n_iter": int(np.max(model.n_iter_)),
                        "model_converged": int(
                            int(np.max(model.n_iter_)) < config.LOGISTIC_MAX_ITER
                        ),
                        "outer_fold_passed": int(
                            heldout_in_scaler == 0
                            and np.isfinite(x_train.to_numpy()).all()
                            and np.isfinite(x_test.to_numpy()).all()
                            and np.isclose(train_weights.mean(), 1.0)
                            and len(probabilities) == len(outer_test)
                        ),
                    }
                )

    segment_predictions = pd.concat(segment_prediction_frames, ignore_index=True)
    patient_condition_predictions = pd.concat(
        summary_prediction_frames, ignore_index=True
    )
    selected_hyperparameters = pd.DataFrame(selected_rows)
    inner_tuning_results = pd.concat(tuning_frames, ignore_index=True)
    selected_inner_oof_predictions = pd.concat(inner_oof_frames, ignore_index=True)
    outer_model_coefficients = pd.DataFrame(coefficient_rows)
    outer_scaler_parameters = pd.concat(scaler_frames, ignore_index=True)
    outer_fold_audit = pd.DataFrame(outer_audit_rows)
    inner_split_audit = pd.DataFrame(inner_audit_rows)

    modeled_mask = df[config.PATIENT_ID_COL].astype(str).isin(patient_ids)
    expected_segment_rows = int(modeled_mask.sum()) * len(candidate_sets)
    expected_summary_rows = 2 * len(patient_ids) * len(candidate_sets)
    if len(segment_predictions) != expected_segment_rows:
        raise AssertionError(
            f"Expected {expected_segment_rows} segment predictions; got {len(segment_predictions)}"
        )
    if len(patient_condition_predictions) != expected_summary_rows:
        raise AssertionError(
            "Expected "
            f"{expected_summary_rows} patient-condition predictions; "
            f"got {len(patient_condition_predictions)}"
        )
    if not outer_fold_audit["outer_fold_passed"].eq(1).all():
        bad = outer_fold_audit.loc[outer_fold_audit["outer_fold_passed"] != 1]
        raise AssertionError("Outer-fold audit failure:\n" + bad.to_string(index=False))
    if not inner_split_audit["inner_fold_passed"].eq(1).all():
        bad = inner_split_audit.loc[inner_split_audit["inner_fold_passed"] != 1]
        raise AssertionError("Inner-fold audit failure:\n" + bad.to_string(index=False))

    # Every segment receives one prediction per candidate set and only from its
    # own held-out-patient fold.
    segment_key_counts = segment_predictions.groupby(
        [config.ROW_ID_COL, "candidate_set"], observed=True
    ).size()
    if not segment_key_counts.eq(1).all():
        raise AssertionError("A segment did not receive exactly one OOF prediction per model.")
    if not (
        segment_predictions[config.PATIENT_ID_COL].astype(str)
        == segment_predictions["held_out_patient_id"].astype(str)
    ).all():
        raise AssertionError("Segment prediction assigned to the wrong outer held-out patient.")
    if not (
        patient_condition_predictions[config.PATIENT_ID_COL].astype(str)
        == patient_condition_predictions["held_out_patient_id"].astype(str)
    ).all():
        raise AssertionError("Summary prediction assigned to the wrong outer held-out patient.")

    return NestedModelingResults(
        segment_predictions=segment_predictions.sort_values(
            ["candidate_set", "outer_fold", config.ROW_ID_COL]
        ).reset_index(drop=True),
        patient_condition_predictions=patient_condition_predictions.sort_values(
            ["candidate_set", "outer_fold", config.CLASS_COL]
        ).reset_index(drop=True),
        selected_hyperparameters=selected_hyperparameters.sort_values(
            ["candidate_set", "analysis_level", "outer_fold"]
        ).reset_index(drop=True),
        inner_tuning_results=inner_tuning_results.sort_values(
            ["candidate_set", "analysis_level", "outer_fold", "C"]
        ).reset_index(drop=True),
        selected_inner_oof_predictions=selected_inner_oof_predictions.sort_values(
            ["candidate_set", "analysis_level", "outer_fold", config.PATIENT_ID_COL]
        ).reset_index(drop=True),
        outer_model_coefficients=outer_model_coefficients.sort_values(
            ["candidate_set", "analysis_level", "outer_fold", "feature"]
        ).reset_index(drop=True),
        outer_scaler_parameters=outer_scaler_parameters.sort_values(
            ["candidate_set", "analysis_level", "outer_fold", "feature"]
        ).reset_index(drop=True),
        outer_fold_audit=outer_fold_audit.sort_values(
            ["candidate_set", "analysis_level", "outer_fold"]
        ).reset_index(drop=True),
        inner_split_audit=inner_split_audit.sort_values(
            ["candidate_set", "analysis_level", "outer_fold", "inner_fold"]
        ).reset_index(drop=True),
    )


def combine_nested_modeling_results(
    parts: Sequence[NestedModelingResults],
) -> NestedModelingResults:
    """Combine non-overlapping resumable outer-fold batches.

    The function rejects duplicate outer-fold/model rows and duplicate held-out
    predictions so batched execution cannot silently double-count a patient.
    """
    if not parts:
        raise ValueError("At least one nested-modeling result part is required.")

    def _concat(attribute: str) -> pd.DataFrame:
        frames = [getattr(part, attribute) for part in parts]
        return pd.concat(frames, ignore_index=True)

    segment_predictions = _concat("segment_predictions")
    patient_condition_predictions = _concat("patient_condition_predictions")
    selected_hyperparameters = _concat("selected_hyperparameters")
    inner_tuning_results = _concat("inner_tuning_results")
    selected_inner_oof_predictions = _concat("selected_inner_oof_predictions")
    outer_model_coefficients = _concat("outer_model_coefficients")
    outer_scaler_parameters = _concat("outer_scaler_parameters")
    outer_fold_audit = _concat("outer_fold_audit")
    inner_split_audit = _concat("inner_split_audit")

    outer_key = ["outer_fold", "candidate_set", "analysis_level"]
    if selected_hyperparameters.duplicated(outer_key).any():
        raise ValueError("Duplicate outer-fold/model combinations found while combining batches.")

    segment_key = [config.ROW_ID_COL, "candidate_set"]
    if segment_predictions.duplicated(segment_key).any():
        raise ValueError("Duplicate held-out segment predictions found while combining batches.")

    summary_key = ["summary_row_id", "candidate_set"]
    if patient_condition_predictions.duplicated(summary_key).any():
        raise ValueError(
            "Duplicate held-out patient-condition predictions found while combining batches."
        )

    return NestedModelingResults(
        segment_predictions=segment_predictions.sort_values(
            ["candidate_set", "outer_fold", config.ROW_ID_COL]
        ).reset_index(drop=True),
        patient_condition_predictions=patient_condition_predictions.sort_values(
            ["candidate_set", "outer_fold", config.CLASS_COL]
        ).reset_index(drop=True),
        selected_hyperparameters=selected_hyperparameters.sort_values(
            ["candidate_set", "analysis_level", "outer_fold"]
        ).reset_index(drop=True),
        inner_tuning_results=inner_tuning_results.sort_values(
            ["candidate_set", "analysis_level", "outer_fold", "C"]
        ).reset_index(drop=True),
        selected_inner_oof_predictions=selected_inner_oof_predictions.sort_values(
            ["candidate_set", "analysis_level", "outer_fold", config.PATIENT_ID_COL]
        ).reset_index(drop=True),
        outer_model_coefficients=outer_model_coefficients.sort_values(
            ["candidate_set", "analysis_level", "outer_fold", "feature"]
        ).reset_index(drop=True),
        outer_scaler_parameters=outer_scaler_parameters.sort_values(
            ["candidate_set", "analysis_level", "outer_fold", "feature"]
        ).reset_index(drop=True),
        outer_fold_audit=outer_fold_audit.sort_values(
            ["candidate_set", "analysis_level", "outer_fold"]
        ).reset_index(drop=True),
        inner_split_audit=inner_split_audit.sort_values(
            ["candidate_set", "analysis_level", "outer_fold", "inner_fold"]
        ).reset_index(drop=True),
    )
