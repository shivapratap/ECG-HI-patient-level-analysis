"""Journal-oriented figures for Pass 3 patient-level evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from . import modeling_config as config
    from .evaluation import EvaluationResults
except ImportError:
    import modeling_config as config
    from evaluation import EvaluationResults


MODEL_COLORS: Mapping[str, str] = {
    "primary_compact_3": "#174A7E",
    "non_hrv_extended_6": "#287D8E",
    "rhythm_inclusive_8": "#4F6D7A",
}
MODEL_MARKERS: Mapping[str, str] = {
    "primary_compact_3": "o",
    "non_hrv_extended_6": "s",
    "rhythm_inclusive_8": "^",
}


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"{stem}.png", output_dir / f"{stem}.pdf"]
    fig.savefig(paths[0], dpi=600, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def plot_patient_specific_auc(results: EvaluationResults, output_dir: Path) -> list[Path]:
    data = results.patient_specific_segment_performance.copy()
    pivot = data.pivot(
        index=config.PATIENT_ID_COL,
        columns="candidate_set",
        values="patient_auc",
    )
    order = pivot["primary_compact_3"].sort_values().index.tolist()
    pivot = pivot.loc[order]

    fig, ax = plt.subplots(figsize=(7.2, 7.8))
    offsets = (-0.22, 0.0, 0.22)
    y = np.arange(len(order))
    for offset, model in zip(offsets, config.MODEL_DISPLAY_ORDER):
        ax.scatter(
            pivot[model],
            y + offset,
            s=28,
            marker=MODEL_MARKERS[model],
            color=MODEL_COLORS[model],
            edgecolor="white",
            linewidth=0.35,
            label=config.MODEL_DISPLAY_LABELS[model],
            zorder=3,
        )
    ax.axvline(0.5, color="0.45", linestyle="--", linewidth=0.9, label="Chance")
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Held-out patient AUROC")
    ax.set_ylabel("Patient ID")
    ax.set_title("Patient-specific segment-level discrimination")
    ax.grid(axis="x", color="0.9", linewidth=0.6)
    ax.legend(loc="lower right", frameon=False)
    return _save(fig, output_dir, "figure_patient_specific_segment_auc")


def plot_patient_condition_probability_delta(
    results: EvaluationResults, output_dir: Path
) -> list[Path]:
    data = results.patient_condition_pair_results.copy()
    pivot = data.pivot(
        index=config.PATIENT_ID_COL,
        columns="candidate_set",
        values="probability_delta_HI_minus_PreHI",
    )
    order = pivot["primary_compact_3"].sort_values().index.tolist()
    pivot = pivot.loc[order]

    fig, ax = plt.subplots(figsize=(7.2, 7.8))
    offsets = (-0.22, 0.0, 0.22)
    y = np.arange(len(order))
    for offset, model in zip(offsets, config.MODEL_DISPLAY_ORDER):
        ax.scatter(
            pivot[model],
            y + offset,
            s=28,
            marker=MODEL_MARKERS[model],
            color=MODEL_COLORS[model],
            edgecolor="white",
            linewidth=0.35,
            label=config.MODEL_DISPLAY_LABELS[model],
            zorder=3,
        )
    ax.axvline(0, color="0.45", linestyle="--", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("Predicted probability difference: HI minus PreHI")
    ax.set_ylabel("Patient ID")
    ax.set_title("Within-patient ordering of held-out condition summaries")
    ax.grid(axis="x", color="0.9", linewidth=0.6)
    ax.legend(loc="lower right", frameon=False)
    return _save(fig, output_dir, "figure_patient_condition_probability_delta")


def _primary_metric_plot(
    results: EvaluationResults,
    output_dir: Path,
    analysis_level: str,
    stem: str,
    title: str,
    ylabel: str,
) -> list[Path]:
    summary = results.overall_performance_summary
    sub = summary[summary["analysis_level"] == analysis_level].copy()
    sub["order"] = sub["candidate_set"].map(
        {name: idx for idx, name in enumerate(config.MODEL_DISPLAY_ORDER)}
    )
    sub = sub.sort_values("order")
    x = np.arange(len(sub))
    value = sub["primary_metric_value"].to_numpy(dtype=float)
    low = sub["primary_metric_ci_low"].to_numpy(dtype=float)
    high = sub["primary_metric_ci_high"].to_numpy(dtype=float)
    yerr = np.vstack([value - low, high - value])

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i, (_, row) in enumerate(sub.iterrows()):
        model = row["candidate_set"]
        ax.errorbar(
            i,
            row["primary_metric_value"],
            yerr=np.array(
                [
                    [row["primary_metric_value"] - row["primary_metric_ci_low"]],
                    [row["primary_metric_ci_high"] - row["primary_metric_value"]],
                ]
            ),
            fmt=MODEL_MARKERS[model],
            markersize=7,
            capsize=4,
            color=MODEL_COLORS[model],
            linewidth=1.2,
        )
    ax.axhline(0.5, color="0.45", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [config.MODEL_DISPLAY_LABELS[m] for m in sub["candidate_set"]], rotation=12
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", color="0.9", linewidth=0.6)
    return _save(fig, output_dir, stem)


def plot_primary_performance_summaries(
    results: EvaluationResults, output_dir: Path
) -> list[Path]:
    paths: list[Path] = []
    paths.extend(
        _primary_metric_plot(
            results,
            output_dir,
            "segment",
            "figure_segment_macro_patient_auc",
            "Segment-level performance across unseen patients",
            "Mean patient-specific AUROC",
        )
    )
    paths.extend(
        _primary_metric_plot(
            results,
            output_dir,
            "patient_condition_median",
            "figure_patient_condition_ordering_accuracy",
            "Patient-condition summary ordering performance",
            "Proportion with P(HI) > P(PreHI)",
        )
    )
    return paths


def plot_primary_coefficient_stability(
    results: EvaluationResults, output_dir: Path
) -> list[Path]:
    data = results.coefficient_stability
    data = data[data["candidate_set"] == "primary_compact_3"].copy()
    feature_order = [
        "kurtosis",
        "QRS_mean",
        "entropyProfiled_maximum_sampleEntropy",
    ]
    labels = {
        "kurtosis": "Kurtosis",
        "QRS_mean": "Mean QRS amplitude",
        "entropyProfiled_maximum_sampleEntropy": "Maximum profiled sample entropy",
    }
    y = np.arange(len(feature_order))
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    level_specs = (
        ("segment", -0.12, "o", "Segment models", "#174A7E"),
        (
            "patient_condition_median",
            0.12,
            "s",
            "Patient-condition median models",
            "#287D8E",
        ),
    )
    for level, offset, marker, label, color in level_specs:
        sub = data[data["analysis_level"] == level].set_index("feature").loc[feature_order]
        med = sub["median_standardized_coefficient"].to_numpy(dtype=float)
        low = sub["coefficient_q025"].to_numpy(dtype=float)
        high = sub["coefficient_q975"].to_numpy(dtype=float)
        ax.errorbar(
            med,
            y + offset,
            xerr=np.vstack([med - low, high - med]),
            fmt=marker,
            markersize=6,
            capsize=3,
            color=color,
            linewidth=1.1,
            label=label,
        )
    ax.axvline(0, color="0.45", linestyle="--", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[f] for f in feature_order])
    ax.set_xlabel("Standardized logistic-regression coefficient")
    ax.set_title("Primary-model coefficient stability across outer folds")
    ax.grid(axis="x", color="0.9", linewidth=0.6)
    ax.legend(frameon=False, loc="best")
    return _save(fig, output_dir, "figure_primary_coefficient_stability")


def plot_segment_calibration(results: EvaluationResults, output_dir: Path) -> list[Path]:
    data = results.calibration_bins
    data = data[
        (data["analysis_level"] == "segment") & (data["weight_sum"] > 0)
    ].copy()
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.plot([0, 1], [0, 1], color="0.45", linestyle="--", linewidth=0.9, label="Ideal")
    for model in config.MODEL_DISPLAY_ORDER:
        sub = data[data["candidate_set"] == model]
        ax.plot(
            sub["mean_probability_HI"],
            sub["observed_HI_rate"],
            marker=MODEL_MARKERS[model],
            markersize=5,
            linewidth=1.1,
            color=MODEL_COLORS[model],
            label=config.MODEL_DISPLAY_LABELS[model],
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability of HI")
    ax.set_ylabel("Patient-weighted observed HI rate")
    ax.set_title("Segment-level calibration of held-out predictions")
    ax.grid(color="0.9", linewidth=0.6)
    ax.legend(frameon=False, loc="best")
    return _save(fig, output_dir, "figure_segment_calibration")


def create_all_plots(results: EvaluationResults, output_dir: Path) -> list[Path]:
    """Create all Pass 3 figures in PNG and vector PDF formats."""
    _set_style()
    paths: list[Path] = []
    paths.extend(plot_patient_specific_auc(results, output_dir))
    paths.extend(plot_patient_condition_probability_delta(results, output_dir))
    paths.extend(plot_primary_performance_summaries(results, output_dir))
    paths.extend(plot_primary_coefficient_stability(results, output_dir))
    paths.extend(plot_segment_calibration(results, output_dir))
    return paths
