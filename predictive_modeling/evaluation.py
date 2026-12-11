"""Patient-level evaluation of nested out-of-fold ECG HI predictions.

All uncertainty calculations resample complete patients. Segment rows are never
bootstrapped independently because repeated windows from one patient are not
independent observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

try:
    from . import modeling_config as config
except ImportError:  # direct execution support
    import modeling_config as config


@dataclass
class EvaluationResults:
    """All Pass 3 evaluation tables."""

    patient_specific_segment_performance: pd.DataFrame
    patient_condition_pair_results: pd.DataFrame
    overall_performance_summary: pd.DataFrame
    bootstrap_metric_intervals: pd.DataFrame
    model_comparison_bootstrap: pd.DataFrame
    calibration_bins: pd.DataFrame
    coefficient_stability: pd.DataFrame
    regularization_selection_frequency: pd.DataFrame
    threshold_selection_summary: pd.DataFrame
    evaluation_audit: pd.DataFrame


def _as_clean_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[config.PATIENT_ID_COL] = out[config.PATIENT_ID_COL].astype(str).str.strip()
    out["held_out_patient_id"] = out["held_out_patient_id"].astype(str).str.strip()
    return out


def validate_prediction_tables(
    segment_predictions: pd.DataFrame,
    patient_condition_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Validate strict held-out prediction structure and return an audit table."""
    seg = _as_clean_ids(segment_predictions)
    pc = _as_clean_ids(patient_condition_predictions)

    common_required = {
        "outer_fold",
        "held_out_patient_id",
        "candidate_set",
        "analysis_level",
        config.PATIENT_ID_COL,
        config.CLASS_COL,
        "selected_threshold",
        "probability_HI",
        "predicted_class",
    }
    missing_seg = common_required.difference(seg.columns) | {
        config.ROW_ID_COL
    }.difference(seg.columns)
    missing_pc = common_required.difference(pc.columns) | {
        "summary_row_id"
    }.difference(pc.columns)
    if missing_seg:
        raise ValueError(f"Segment predictions missing columns: {sorted(missing_seg)}")
    if missing_pc:
        raise ValueError(
            f"Patient-condition predictions missing columns: {sorted(missing_pc)}"
        )

    candidate_sets = sorted(set(seg["candidate_set"]).union(pc["candidate_set"]))
    patient_ids = sorted(set(seg[config.PATIENT_ID_COL]))

    checks: list[dict] = []

    def add(check: str, passed: bool, observed, expected) -> None:
        checks.append(
            {
                "check": check,
                "passed": int(bool(passed)),
                "observed": observed,
                "expected": expected,
            }
        )

    add(
        "same_candidate_sets_in_both_tables",
        set(seg["candidate_set"]) == set(pc["candidate_set"]),
        ";".join(sorted(set(seg["candidate_set"]))),
        ";".join(sorted(set(pc["candidate_set"]))),
    )
    add(
        "patient_id_matches_held_out_patient_segments",
        bool((seg[config.PATIENT_ID_COL] == seg["held_out_patient_id"]).all()),
        int((seg[config.PATIENT_ID_COL] != seg["held_out_patient_id"]).sum()),
        0,
    )
    add(
        "patient_id_matches_held_out_patient_summaries",
        bool((pc[config.PATIENT_ID_COL] == pc["held_out_patient_id"]).all()),
        int((pc[config.PATIENT_ID_COL] != pc["held_out_patient_id"]).sum()),
        0,
    )
    add(
        "segment_probabilities_finite_and_bounded",
        bool(
            np.isfinite(seg["probability_HI"]).all()
            and seg["probability_HI"].between(0, 1).all()
        ),
        int((~seg["probability_HI"].between(0, 1)).sum()),
        0,
    )
    add(
        "summary_probabilities_finite_and_bounded",
        bool(
            np.isfinite(pc["probability_HI"]).all()
            and pc["probability_HI"].between(0, 1).all()
        ),
        int((~pc["probability_HI"].between(0, 1)).sum()),
        0,
    )
    seg_duplicate_count = int(
        seg.duplicated([config.ROW_ID_COL, "candidate_set"]).sum()
    )
    add(
        "one_segment_prediction_per_model",
        seg_duplicate_count == 0,
        seg_duplicate_count,
        0,
    )
    pc_duplicate_count = int(pc.duplicated(["summary_row_id", "candidate_set"]).sum())
    add(
        "one_summary_prediction_per_model",
        pc_duplicate_count == 0,
        pc_duplicate_count,
        0,
    )

    expected_summary_rows = len(patient_ids) * 2 * len(candidate_sets)
    add(
        "complete_patient_condition_prediction_grid",
        len(pc) == expected_summary_rows,
        len(pc),
        expected_summary_rows,
    )
    class_counts = pc.groupby(
        ["candidate_set", config.PATIENT_ID_COL], observed=True
    )[config.CLASS_COL].nunique()
    add(
        "each_patient_model_has_both_conditions",
        bool(class_counts.eq(2).all()),
        int((class_counts != 2).sum()),
        0,
    )
    add(
        "predicted_class_matches_fold_threshold_segments",
        bool(
            (
                seg["predicted_class"].astype(int)
                == (seg["probability_HI"] >= seg["selected_threshold"]).astype(int)
            ).all()
        ),
        int(
            (
                seg["predicted_class"].astype(int)
                != (seg["probability_HI"] >= seg["selected_threshold"]).astype(int)
            ).sum()
        ),
        0,
    )
    add(
        "predicted_class_matches_fold_threshold_summaries",
        bool(
            (
                pc["predicted_class"].astype(int)
                == (pc["probability_HI"] >= pc["selected_threshold"]).astype(int)
            ).all()
        ),
        int(
            (
                pc["predicted_class"].astype(int)
                != (pc["probability_HI"] >= pc["selected_threshold"]).astype(int)
            ).sum()
        ),
        0,
    )

    audit = pd.DataFrame(checks)
    if not audit["passed"].eq(1).all():
        bad = audit.loc[audit["passed"] != 1]
        raise AssertionError("Pass 3 prediction audit failed:\n" + bad.to_string(index=False))
    return audit


def equal_patient_condition_metric_weights(df: pd.DataFrame) -> np.ndarray:
    """Give each patient total weight one and each condition half that total."""
    required = {config.PATIENT_ID_COL, config.CLASS_COL}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing weighting columns: {sorted(missing)}")
    counts = df.groupby([config.PATIENT_ID_COL, config.CLASS_COL], observed=True).size()
    keys = pd.MultiIndex.from_frame(df[[config.PATIENT_ID_COL, config.CLASS_COL]])
    row_counts = counts.reindex(keys).to_numpy(dtype=float)
    if np.any(row_counts <= 0):
        raise ValueError("Encountered an empty patient-condition cell.")
    return 1.0 / (2.0 * row_counts)


def _weighted_confusion_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    w = np.asarray(weights, dtype=float)

    def weighted_sum(mask: np.ndarray) -> float:
        return float(w[mask].sum())

    tp = weighted_sum((y == 1) & (pred == 1))
    fn = weighted_sum((y == 1) & (pred == 0))
    tn = weighted_sum((y == 0) & (pred == 0))
    fp = weighted_sum((y == 0) & (pred == 1))
    sensitivity = tp / (tp + fn) if tp + fn > 0 else np.nan
    specificity = tn / (tn + fp) if tn + fp > 0 else np.nan
    accuracy = (tp + tn) / (tp + tn + fp + fn) if w.sum() > 0 else np.nan
    balanced_accuracy = np.nanmean([sensitivity, specificity])
    return {
        "patient_weighted_sensitivity": float(sensitivity),
        "patient_weighted_specificity": float(specificity),
        "patient_weighted_accuracy": float(accuracy),
        "patient_weighted_balanced_accuracy": float(balanced_accuracy),
    }


def _weighted_probability_metrics_arrays(
    y: np.ndarray,
    p: np.ndarray,
    pred: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    """Probability and threshold metrics from explicit patient-level weights."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = np.asarray(pred, dtype=int)
    weights = np.asarray(weights, dtype=float)
    positive = weights > 0
    y = y[positive]
    p = p[positive]
    pred = pred[positive]
    weights = weights[positive]
    metrics = _weighted_confusion_metrics(y, pred, weights)
    metrics.update(
        {
            "patient_weighted_pooled_auc": float(
                roc_auc_score(y, p, sample_weight=weights)
            ),
            "patient_weighted_brier_score": float(
                np.average((p - y) ** 2, weights=weights)
            ),
            "patient_weighted_log_loss": float(
                log_loss(y, p, sample_weight=weights, labels=[0, 1])
            ),
        }
    )
    return metrics


def _weighted_probability_metrics(df: pd.DataFrame) -> dict[str, float]:
    y = df[config.CLASS_COL].to_numpy(dtype=int)
    p = df["probability_HI"].to_numpy(dtype=float)
    pred = df["predicted_class"].to_numpy(dtype=int)
    weights = equal_patient_condition_metric_weights(df)
    return _weighted_probability_metrics_arrays(y, p, pred, weights)


def patient_specific_segment_metrics(segment_predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate one held-out segment-level performance row per patient and model."""
    seg = _as_clean_ids(segment_predictions)
    rows: list[dict] = []
    for (model, patient_id), sub in seg.groupby(
        ["candidate_set", config.PATIENT_ID_COL], observed=True
    ):
        sub = sub.copy()
        y = sub[config.CLASS_COL].to_numpy(dtype=int)
        p = sub["probability_HI"].to_numpy(dtype=float)
        pred = sub["predicted_class"].to_numpy(dtype=int)
        metrics = _weighted_probability_metrics(sub)
        pre_mean = float(sub.loc[sub[config.CLASS_COL] == 0, "probability_HI"].mean())
        hi_mean = float(sub.loc[sub[config.CLASS_COL] == 1, "probability_HI"].mean())
        rows.append(
            {
                "candidate_set": model,
                config.PATIENT_ID_COL: patient_id,
                "outer_fold": int(sub["outer_fold"].iloc[0]),
                "n_segments": int(len(sub)),
                "n_PreHI_segments": int((y == 0).sum()),
                "n_HI_segments": int((y == 1).sum()),
                "patient_auc": float(roc_auc_score(y, p)),
                **metrics,
                "mean_probability_PreHI": pre_mean,
                "mean_probability_HI": hi_mean,
                "mean_probability_delta_HI_minus_PreHI": hi_mean - pre_mean,
                "selected_C": float(sub["selected_C"].iloc[0]),
                "selected_threshold": float(sub["selected_threshold"].iloc[0]),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["candidate_set", "patient_auc", config.PATIENT_ID_COL],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def patient_condition_pair_metrics(
    patient_condition_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Create paired PreHI/HI probability results for every patient and model."""
    pc = _as_clean_ids(patient_condition_predictions)
    rows: list[dict] = []
    for (model, patient_id), sub in pc.groupby(
        ["candidate_set", config.PATIENT_ID_COL], observed=True
    ):
        indexed = sub.set_index(config.CLASS_COL)
        if set(indexed.index.astype(int)) != {0, 1}:
            raise ValueError(f"Missing paired condition for {model}, patient {patient_id}")
        pre = indexed.loc[0]
        hi = indexed.loc[1]
        delta = float(hi["probability_HI"] - pre["probability_HI"])
        rows.append(
            {
                "candidate_set": model,
                config.PATIENT_ID_COL: patient_id,
                "outer_fold": int(pre["outer_fold"]),
                "probability_PreHI_summary": float(pre["probability_HI"]),
                "probability_HI_summary": float(hi["probability_HI"]),
                "probability_delta_HI_minus_PreHI": delta,
                "correct_pair_ordering": int(delta > 0),
                "pair_tie": int(np.isclose(delta, 0.0)),
                "predicted_class_PreHI": int(pre["predicted_class"]),
                "predicted_class_HI": int(hi["predicted_class"]),
                "both_summary_classes_correct": int(
                    int(pre["predicted_class"]) == 0
                    and int(hi["predicted_class"]) == 1
                ),
                "selected_C": float(pre["selected_C"]),
                "selected_threshold": float(pre["selected_threshold"]),
                "n_segments_PreHI": int(pre.get("n_segments", 1)),
                "n_segments_HI": int(hi.get("n_segments", 1)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["candidate_set", "probability_delta_HI_minus_PreHI"],
        ascending=[True, False],
    ).reset_index(drop=True)


def _calibration_ece(calibration_bins: pd.DataFrame) -> float:
    valid = calibration_bins[calibration_bins["weight_sum"] > 0]
    if valid.empty:
        return np.nan
    total = valid["weight_sum"].sum()
    return float(
        (
            valid["weight_sum"]
            * (valid["observed_HI_rate"] - valid["mean_probability_HI"]).abs()
        ).sum()
        / total
    )


def calibration_table(
    segment_predictions: pd.DataFrame,
    patient_condition_predictions: pd.DataFrame,
    bin_edges: Sequence[float] = config.CALIBRATION_BIN_EDGES,
) -> pd.DataFrame:
    """Create patient-weighted equal-width calibration bins."""
    frames = [
        ("segment", _as_clean_ids(segment_predictions)),
        ("patient_condition_median", _as_clean_ids(patient_condition_predictions)),
    ]
    rows: list[dict] = []
    edges = np.asarray(bin_edges, dtype=float)
    for level, table in frames:
        for model, sub in table.groupby("candidate_set", observed=True):
            sub = sub.copy()
            sub["metric_weight"] = equal_patient_condition_metric_weights(sub)
            bin_index = np.digitize(
                sub["probability_HI"].to_numpy(dtype=float), edges[1:-1], right=False
            )
            sub["calibration_bin"] = bin_index
            for idx in range(len(edges) - 1):
                b = sub[sub["calibration_bin"] == idx]
                if b.empty:
                    predicted = np.nan
                    observed = np.nan
                    weight_sum = 0.0
                else:
                    w = b["metric_weight"].to_numpy(dtype=float)
                    predicted = float(np.average(b["probability_HI"], weights=w))
                    observed = float(np.average(b[config.CLASS_COL], weights=w))
                    weight_sum = float(w.sum())
                rows.append(
                    {
                        "candidate_set": model,
                        "analysis_level": level,
                        "calibration_bin": idx + 1,
                        "bin_lower": float(edges[idx]),
                        "bin_upper": float(edges[idx + 1]),
                        "n_rows": int(len(b)),
                        "n_patients": int(b[config.PATIENT_ID_COL].nunique())
                        if not b.empty
                        else 0,
                        "weight_sum": weight_sum,
                        "mean_probability_HI": predicted,
                        "observed_HI_rate": observed,
                    }
                )
    return pd.DataFrame(rows)


def _segment_overall_metrics(
    sub: pd.DataFrame,
    patient_metrics: pd.DataFrame,
    calibration_sub: pd.DataFrame,
) -> dict[str, float | int]:
    weighted = _weighted_probability_metrics(sub)
    aucs = patient_metrics["patient_auc"].to_numpy(dtype=float)
    return {
        "n_patients": int(sub[config.PATIENT_ID_COL].nunique()),
        "n_rows": int(len(sub)),
        "macro_patient_auc_mean": float(np.mean(aucs)),
        "macro_patient_auc_median": float(np.median(aucs)),
        "minimum_patient_auc": float(np.min(aucs)),
        "maximum_patient_auc": float(np.max(aucs)),
        **weighted,
        "patient_weighted_calibration_ece": _calibration_ece(calibration_sub),
    }


def _patient_condition_overall_metrics(
    sub: pd.DataFrame,
    pairs: pd.DataFrame,
    calibration_sub: pd.DataFrame,
) -> dict[str, float | int]:
    weighted = _weighted_probability_metrics(sub)
    deltas = pairs["probability_delta_HI_minus_PreHI"].to_numpy(dtype=float)
    return {
        "n_patients": int(sub[config.PATIENT_ID_COL].nunique()),
        "n_rows": int(len(sub)),
        **weighted,
        "paired_ordering_accuracy": float(pairs["correct_pair_ordering"].mean()),
        "paired_ordering_count": int(pairs["correct_pair_ordering"].sum()),
        "paired_tie_count": int(pairs["pair_tie"].sum()),
        "mean_probability_delta": float(np.mean(deltas)),
        "median_probability_delta": float(np.median(deltas)),
        "both_summary_classes_correct_proportion": float(
            pairs["both_summary_classes_correct"].mean()
        ),
        "patient_weighted_calibration_ece": _calibration_ece(calibration_sub),
    }


def _bootstrap_indices(
    n_patients: int,
    n_iterations: int,
    random_seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(random_seed)
    return rng.integers(0, n_patients, size=(n_iterations, n_patients))


def _resampled_table(
    grouped: Mapping[str, pd.DataFrame],
    sampled_ids: Sequence[str],
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for instance, patient_id in enumerate(sampled_ids):
        part = grouped[str(patient_id)].copy()
        part[config.PATIENT_ID_COL] = f"bootstrap_{instance:03d}"
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _percentile_interval(values: Iterable[float], confidence_level: float) -> tuple[float, float, int]:
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, 0
    alpha = 1.0 - confidence_level
    return (
        float(np.quantile(x, alpha / 2.0)),
        float(np.quantile(x, 1.0 - alpha / 2.0)),
        int(len(x)),
    )


def bootstrap_metric_intervals(
    segment_predictions: pd.DataFrame,
    patient_condition_predictions: pd.DataFrame,
    patient_specific: pd.DataFrame,
    pair_results: pd.DataFrame,
    n_iterations: int = config.BOOTSTRAP_N_ITERATIONS,
    confidence_level: float = config.BOOTSTRAP_CONFIDENCE_LEVEL,
    random_seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Bootstrap patient-level confidence intervals for all main metrics."""
    seg = _as_clean_ids(segment_predictions)
    pc = _as_clean_ids(patient_condition_predictions)
    patient_ids = sorted(seg[config.PATIENT_ID_COL].unique().tolist())
    indices = _bootstrap_indices(len(patient_ids), n_iterations, random_seed)
    rows: list[dict] = []

    for model in config.MODEL_DISPLAY_ORDER:
        seg_model = seg[seg["candidate_set"] == model].copy()
        pc_model = pc[pc["candidate_set"] == model].copy()
        patient_model = patient_specific[patient_specific["candidate_set"] == model].set_index(
            config.PATIENT_ID_COL
        )
        pair_model = pair_results[pair_results["candidate_set"] == model].set_index(
            config.PATIENT_ID_COL
        )
        patient_to_index = {pid: idx for idx, pid in enumerate(patient_ids)}
        seg_patient_index = seg_model[config.PATIENT_ID_COL].map(patient_to_index).to_numpy(dtype=int)
        pc_patient_index = pc_model[config.PATIENT_ID_COL].map(patient_to_index).to_numpy(dtype=int)
        seg_y = seg_model[config.CLASS_COL].to_numpy(dtype=int)
        seg_p = seg_model["probability_HI"].to_numpy(dtype=float)
        seg_pred = seg_model["predicted_class"].to_numpy(dtype=int)
        seg_base_weights = equal_patient_condition_metric_weights(seg_model)
        pc_y = pc_model[config.CLASS_COL].to_numpy(dtype=int)
        pc_p = pc_model["probability_HI"].to_numpy(dtype=float)
        pc_pred = pc_model["predicted_class"].to_numpy(dtype=int)
        pc_base_weights = equal_patient_condition_metric_weights(pc_model)

        segment_boot: dict[str, list[float]] = {
            "macro_patient_auc_mean": [],
            "macro_patient_auc_median": [],
            "patient_weighted_pooled_auc": [],
            "patient_weighted_balanced_accuracy": [],
            "patient_weighted_sensitivity": [],
            "patient_weighted_specificity": [],
            "patient_weighted_brier_score": [],
            "patient_weighted_log_loss": [],
        }
        pc_boot: dict[str, list[float]] = {
            "patient_weighted_pooled_auc": [],
            "paired_ordering_accuracy": [],
            "mean_probability_delta": [],
            "median_probability_delta": [],
            "patient_weighted_balanced_accuracy": [],
            "patient_weighted_sensitivity": [],
            "patient_weighted_specificity": [],
            "patient_weighted_brier_score": [],
            "patient_weighted_log_loss": [],
        }

        auc_vector = patient_model.loc[patient_ids, "patient_auc"].to_numpy(dtype=float)
        ordering_vector = pair_model.loc[patient_ids, "correct_pair_ordering"].to_numpy(dtype=float)
        delta_vector = pair_model.loc[
            patient_ids, "probability_delta_HI_minus_PreHI"
        ].to_numpy(dtype=float)

        for draw in indices:
            sampled_auc = auc_vector[draw]
            segment_boot["macro_patient_auc_mean"].append(float(np.mean(sampled_auc)))
            segment_boot["macro_patient_auc_median"].append(float(np.median(sampled_auc)))

            multiplicity = np.bincount(draw, minlength=len(patient_ids)).astype(float)
            seg_weights = seg_base_weights * multiplicity[seg_patient_index]
            seg_metrics = _weighted_probability_metrics_arrays(
                seg_y, seg_p, seg_pred, seg_weights
            )
            for metric in segment_boot:
                if metric in seg_metrics:
                    segment_boot[metric].append(float(seg_metrics[metric]))

            sampled_order = ordering_vector[draw]
            sampled_delta = delta_vector[draw]
            pc_boot["paired_ordering_accuracy"].append(float(np.mean(sampled_order)))
            pc_boot["mean_probability_delta"].append(float(np.mean(sampled_delta)))
            pc_boot["median_probability_delta"].append(float(np.median(sampled_delta)))
            pc_weights = pc_base_weights * multiplicity[pc_patient_index]
            pc_metrics = _weighted_probability_metrics_arrays(
                pc_y, pc_p, pc_pred, pc_weights
            )
            for metric in pc_boot:
                if metric in pc_metrics:
                    pc_boot[metric].append(float(pc_metrics[metric]))

        for level, metric_values in (
            ("segment", segment_boot),
            ("patient_condition_median", pc_boot),
        ):
            for metric, values in metric_values.items():
                low, high, n_valid = _percentile_interval(values, confidence_level)
                rows.append(
                    {
                        "candidate_set": model,
                        "analysis_level": level,
                        "metric": metric,
                        "ci_low": low,
                        "ci_high": high,
                        "confidence_level": confidence_level,
                        "n_bootstrap_iterations_requested": n_iterations,
                        "n_bootstrap_iterations_valid": n_valid,
                        "resampling_unit": "patient",
                    }
                )
    return pd.DataFrame(rows)


def coefficient_stability_table(coefficients: pd.DataFrame) -> pd.DataFrame:
    """Summarize standardized coefficient magnitude and sign across outer folds."""
    coef = coefficients[coefficients["feature"] != "__intercept__"].copy()
    rows: list[dict] = []
    for (model, level, feature), sub in coef.groupby(
        ["candidate_set", "analysis_level", "feature"], observed=True
    ):
        values = sub["standardized_coefficient"].to_numpy(dtype=float)
        n_positive = int((values > 0).sum())
        n_negative = int((values < 0).sum())
        n_zero = int((values == 0).sum())
        dominant = "positive" if n_positive >= n_negative else "negative"
        rows.append(
            {
                "candidate_set": model,
                "analysis_level": level,
                "feature": feature,
                "n_outer_folds": int(len(values)),
                "mean_standardized_coefficient": float(np.mean(values)),
                "median_standardized_coefficient": float(np.median(values)),
                "std_standardized_coefficient": float(np.std(values, ddof=1)),
                "coefficient_q025": float(np.quantile(values, 0.025)),
                "coefficient_q25": float(np.quantile(values, 0.25)),
                "coefficient_q75": float(np.quantile(values, 0.75)),
                "coefficient_q975": float(np.quantile(values, 0.975)),
                "minimum_standardized_coefficient": float(np.min(values)),
                "maximum_standardized_coefficient": float(np.max(values)),
                "n_positive": n_positive,
                "n_negative": n_negative,
                "n_zero": n_zero,
                "proportion_positive": n_positive / len(values),
                "sign_consistency": max(n_positive, n_negative, n_zero) / len(values),
                "dominant_coefficient_sign": dominant,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["candidate_set", "analysis_level", "feature"]
    ).reset_index(drop=True)


def hyperparameter_summary_tables(
    selected_hyperparameters: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize regularization and threshold selections across outer folds."""
    hp = selected_hyperparameters.copy()
    c_frequency = (
        hp.groupby(["candidate_set", "analysis_level", "selected_C"], observed=True)
        .size()
        .reset_index(name="n_outer_folds")
    )
    totals = c_frequency.groupby(["candidate_set", "analysis_level"])[
        "n_outer_folds"
    ].transform("sum")
    c_frequency["proportion_outer_folds"] = c_frequency["n_outer_folds"] / totals

    threshold = (
        hp.groupby(["candidate_set", "analysis_level"], observed=True)[
            "selected_threshold"
        ]
        .agg(
            n_outer_folds="count",
            mean_threshold="mean",
            median_threshold="median",
            threshold_q25=lambda x: x.quantile(0.25),
            threshold_q75=lambda x: x.quantile(0.75),
            minimum_threshold="min",
            maximum_threshold="max",
        )
        .reset_index()
    )
    return c_frequency, threshold


def model_comparison_table(
    patient_specific: pd.DataFrame,
    pair_results: pd.DataFrame,
    n_iterations: int = config.BOOTSTRAP_N_ITERATIONS,
    confidence_level: float = config.BOOTSTRAP_CONFIDENCE_LEVEL,
    random_seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Paired patient-bootstrap differences between locked candidate sets."""
    patient_ids = sorted(patient_specific[config.PATIENT_ID_COL].astype(str).unique())
    indices = _bootstrap_indices(len(patient_ids), n_iterations, random_seed + 13)
    rows: list[dict] = []

    segment_pivot = patient_specific.pivot(
        index=config.PATIENT_ID_COL,
        columns="candidate_set",
        values="patient_auc",
    ).loc[patient_ids]
    pair_pivot = pair_results.pivot(
        index=config.PATIENT_ID_COL,
        columns="candidate_set",
        values="correct_pair_ordering",
    ).loc[patient_ids]

    for model_a, model_b in combinations(config.MODEL_DISPLAY_ORDER, 2):
        for level, metric, pivot in (
            ("segment", "macro_patient_auc_mean", segment_pivot),
            (
                "patient_condition_median",
                "paired_ordering_accuracy",
                pair_pivot,
            ),
        ):
            difference_vector = (
                pivot[model_a].to_numpy(dtype=float)
                - pivot[model_b].to_numpy(dtype=float)
            )
            estimate = float(np.mean(difference_vector))
            boot = difference_vector[indices].mean(axis=1)
            low, high, n_valid = _percentile_interval(boot, confidence_level)
            rows.append(
                {
                    "analysis_level": level,
                    "metric": metric,
                    "model_a": model_a,
                    "model_b": model_b,
                    "difference_model_a_minus_model_b": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "confidence_level": confidence_level,
                    "bootstrap_probability_difference_gt_zero": float(
                        np.mean(boot > 0)
                    ),
                    "n_bootstrap_iterations_valid": n_valid,
                    "resampling_unit": "patient",
                    "interpretation": "descriptive_internal_model_comparison",
                }
            )
    return pd.DataFrame(rows)


def evaluate_pass2_predictions(
    segment_predictions: pd.DataFrame,
    patient_condition_predictions: pd.DataFrame,
    coefficients: pd.DataFrame,
    selected_hyperparameters: pd.DataFrame,
    n_bootstrap_iterations: int = config.BOOTSTRAP_N_ITERATIONS,
    confidence_level: float = config.BOOTSTRAP_CONFIDENCE_LEVEL,
    random_seed: int = config.RANDOM_SEED,
) -> EvaluationResults:
    """Run all Pass 3 evaluations from strict outer-fold predictions."""
    seg = _as_clean_ids(segment_predictions)
    pc = _as_clean_ids(patient_condition_predictions)
    audit = validate_prediction_tables(seg, pc)
    patient_specific = patient_specific_segment_metrics(seg)
    pairs = patient_condition_pair_metrics(pc)
    calibration = calibration_table(seg, pc)

    point_rows: list[dict] = []
    for model in config.MODEL_DISPLAY_ORDER:
        seg_sub = seg[seg["candidate_set"] == model]
        patient_sub = patient_specific[patient_specific["candidate_set"] == model]
        seg_cal = calibration[
            (calibration["candidate_set"] == model)
            & (calibration["analysis_level"] == "segment")
        ]
        point_rows.append(
            {
                "candidate_set": model,
                "analysis_level": "segment",
                **_segment_overall_metrics(seg_sub, patient_sub, seg_cal),
            }
        )

        pc_sub = pc[pc["candidate_set"] == model]
        pair_sub = pairs[pairs["candidate_set"] == model]
        pc_cal = calibration[
            (calibration["candidate_set"] == model)
            & (calibration["analysis_level"] == "patient_condition_median")
        ]
        point_rows.append(
            {
                "candidate_set": model,
                "analysis_level": "patient_condition_median",
                **_patient_condition_overall_metrics(pc_sub, pair_sub, pc_cal),
            }
        )
    summary = pd.DataFrame(point_rows)

    intervals = bootstrap_metric_intervals(
        segment_predictions=seg,
        patient_condition_predictions=pc,
        patient_specific=patient_specific,
        pair_results=pairs,
        n_iterations=n_bootstrap_iterations,
        confidence_level=confidence_level,
        random_seed=random_seed,
    )

    # Attach primary-metric confidence limits directly to the compact summary.
    primary_metric = np.where(
        summary["analysis_level"] == "segment",
        config.PASS3_PRIMARY_SEGMENT_METRIC,
        config.PASS3_PRIMARY_PATIENT_CONDITION_METRIC,
    )
    summary["primary_metric"] = primary_metric
    summary["primary_metric_value"] = [
        row[metric] for (_, row), metric in zip(summary.iterrows(), primary_metric)
    ]
    primary_ci = intervals.merge(
        summary[["candidate_set", "analysis_level", "primary_metric"]],
        left_on=["candidate_set", "analysis_level", "metric"],
        right_on=["candidate_set", "analysis_level", "primary_metric"],
        how="inner",
    )[["candidate_set", "analysis_level", "ci_low", "ci_high"]]
    summary = summary.merge(primary_ci, on=["candidate_set", "analysis_level"], how="left")
    summary = summary.rename(
        columns={"ci_low": "primary_metric_ci_low", "ci_high": "primary_metric_ci_high"}
    )

    comparisons = model_comparison_table(
        patient_specific=patient_specific,
        pair_results=pairs,
        n_iterations=n_bootstrap_iterations,
        confidence_level=confidence_level,
        random_seed=random_seed,
    )
    coefficient_stability = coefficient_stability_table(coefficients)
    c_frequency, threshold_summary = hyperparameter_summary_tables(
        selected_hyperparameters
    )

    return EvaluationResults(
        patient_specific_segment_performance=patient_specific,
        patient_condition_pair_results=pairs,
        overall_performance_summary=summary.sort_values(
            ["analysis_level", "candidate_set"]
        ).reset_index(drop=True),
        bootstrap_metric_intervals=intervals.sort_values(
            ["analysis_level", "candidate_set", "metric"]
        ).reset_index(drop=True),
        model_comparison_bootstrap=comparisons,
        calibration_bins=calibration.sort_values(
            ["analysis_level", "candidate_set", "calibration_bin"]
        ).reset_index(drop=True),
        coefficient_stability=coefficient_stability,
        regularization_selection_frequency=c_frequency.sort_values(
            ["analysis_level", "candidate_set", "selected_C"]
        ).reset_index(drop=True),
        threshold_selection_summary=threshold_summary.sort_values(
            ["analysis_level", "candidate_set"]
        ).reset_index(drop=True),
        evaluation_audit=audit,
    )


def load_pass2_tables(pass2_output_dir: Path) -> dict[str, pd.DataFrame]:
    """Load required Pass 2 outputs from disk."""
    base = Path(pass2_output_dir)
    files = {
        "segment_predictions": "outer_fold_predictions_segments.csv",
        "patient_condition_predictions": "outer_fold_predictions_patient_condition.csv",
        "coefficients": "outer_model_coefficients.csv",
        "selected_hyperparameters": "selected_hyperparameters.csv",
    }
    tables: dict[str, pd.DataFrame] = {}
    for key, filename in files.items():
        path = base / filename
        if not path.exists():
            raise FileNotFoundError(f"Required Pass 2 output not found: {path}")
        dtype = (
            {config.PATIENT_ID_COL: str, "held_out_patient_id": str}
            if "predictions" in key
            else None
        )
        tables[key] = pd.read_csv(path, dtype=dtype)
    return tables
