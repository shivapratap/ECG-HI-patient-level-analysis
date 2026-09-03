"""Leakage-safe data preparation for patient-independent HI discrimination."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

try:
    from . import modeling_config as config
except ImportError:  # Allows direct script execution from this directory.
    import modeling_config as config


@dataclass(frozen=True)
class DatasetValidationResult:
    """Validated modeling dataset and associated audit tables."""

    data: pd.DataFrame
    summary: pd.DataFrame
    patient_condition_counts: pd.DataFrame
    feature_missingness: pd.DataFrame


def standardize_patient_ids(series: pd.Series) -> pd.Series:
    """Convert numeric or string patient identifiers to stable strings."""

    def _clean(value: object) -> str | None:
        if pd.isna(value):
            return None
        text = str(value).strip()
        if text.endswith(".0"):
            text = text[:-2]
        return text or None

    return series.map(_clean).astype("string")


def standardize_condition(value: object) -> str | None:
    """Map condition variants to exactly ``PreHI`` or ``HI``."""
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    compact = " ".join(text.replace("_", " ").replace("-", " ").split())
    return config.CONDITION_ALIASES.get(text) or config.CONDITION_ALIASES.get(compact)


def load_and_validate_modeling_data(
    data_file: str | Path,
    candidate_features: Sequence[str],
    sheet_name: str = config.DATA_SHEET,
) -> DatasetValidationResult:
    """Load the workbook and fail on structural or label inconsistencies.

    This function does not impute, scale, aggregate, or select features. It only
    standardizes identifiers and labels, coerces the locked features to numeric,
    and emits a reproducible dataset audit.
    """
    data_file = Path(data_file)
    if not data_file.exists():
        raise FileNotFoundError(f"Modeling workbook not found: {data_file}")

    excel = pd.ExcelFile(data_file)
    if sheet_name not in excel.sheet_names:
        raise ValueError(
            f"Expected sheet {sheet_name!r} not found. Available: {excel.sheet_names}"
        )

    df = pd.read_excel(data_file, sheet_name=sheet_name)
    df.columns = [str(col).strip() for col in df.columns]

    required = {
        config.PATIENT_ID_COL,
        config.CLASS_COL,
        config.CONDITION_COL,
        *candidate_features,
    }
    missing_columns = sorted(required.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Required columns missing from workbook: {missing_columns}")

    df = df.copy()
    df[config.ROW_ID_COL] = np.arange(len(df), dtype=int)
    df[config.PATIENT_ID_COL] = standardize_patient_ids(df[config.PATIENT_ID_COL])
    if df[config.PATIENT_ID_COL].isna().any():
        raise ValueError("Missing patient identifiers are not allowed.")

    df[config.CONDITION_STD_COL] = df[config.CONDITION_COL].map(standardize_condition)
    if df[config.CONDITION_STD_COL].isna().any():
        bad = sorted(
            df.loc[df[config.CONDITION_STD_COL].isna(), config.CONDITION_COL]
            .astype(str)
            .unique()
            .tolist()
        )
        raise ValueError(f"Unmapped condition labels: {bad}")

    numeric_class = pd.to_numeric(df[config.CLASS_COL], errors="coerce")
    if numeric_class.isna().any():
        raise ValueError("Class contains missing or non-numeric values.")
    if not set(numeric_class.unique()).issubset({0, 1}):
        raise ValueError(f"Class must be binary 0/1; found {sorted(numeric_class.unique())}")
    df[config.CLASS_COL] = numeric_class.astype(int)

    expected_condition = df[config.CLASS_COL].map(config.CLASS_TO_CONDITION)
    mismatch = expected_condition != df[config.CONDITION_STD_COL]
    if mismatch.any():
        examples = df.loc[
            mismatch,
            [config.PATIENT_ID_COL, config.CLASS_COL, config.CONDITION_COL],
        ].head(10)
        raise ValueError(
            "Class-condition mismatch detected. Examples:\n" + examples.to_string(index=False)
        )

    numeric_failures: dict[str, int] = {}
    for feature in candidate_features:
        original_nonmissing = df[feature].notna()
        numeric = pd.to_numeric(df[feature], errors="coerce")
        failed = int((original_nonmissing & numeric.isna()).sum())
        if failed:
            numeric_failures[feature] = failed
        df[feature] = numeric
    if numeric_failures:
        raise ValueError(f"Non-numeric candidate feature values detected: {numeric_failures}")

    if df[config.ROW_ID_COL].duplicated().any():
        raise AssertionError("Generated row identifiers are unexpectedly duplicated.")

    patient_condition_counts = (
        df.groupby(
            [config.PATIENT_ID_COL, config.CONDITION_STD_COL, config.CLASS_COL],
            observed=True,
        )
        .size()
        .reset_index(name="n_segments")
        .sort_values([config.PATIENT_ID_COL, config.CLASS_COL])
        .reset_index(drop=True)
    )

    presence = patient_condition_counts.pivot_table(
        index=config.PATIENT_ID_COL,
        columns=config.CONDITION_STD_COL,
        values="n_segments",
        aggfunc="sum",
        fill_value=0,
    )
    for condition in ("PreHI", "HI"):
        if condition not in presence.columns:
            presence[condition] = 0
    incomplete = presence[(presence["PreHI"] <= 0) | (presence["HI"] <= 0)]
    if not incomplete.empty:
        raise ValueError(
            "Every patient must contribute both PreHI and HI segments. Incomplete patients: "
            + ", ".join(incomplete.index.astype(str))
        )

    feature_missingness = pd.DataFrame(
        {
            "feature": list(candidate_features),
            "missing_count": [int(df[f].isna().sum()) for f in candidate_features],
            "missing_percent": [100.0 * float(df[f].isna().mean()) for f in candidate_features],
            "non_missing_count": [int(df[f].notna().sum()) for f in candidate_features],
            "n_unique_non_missing": [int(df[f].nunique(dropna=True)) for f in candidate_features],
        }
    )

    n_exact_duplicate_rows = int(
        df.drop(columns=[config.ROW_ID_COL]).duplicated().sum()
    )
    summary = pd.DataFrame(
        [
            {"metric": "data_file", "value": str(data_file)},
            {"metric": "sheet_name", "value": sheet_name},
            {"metric": "n_rows", "value": len(df)},
            {"metric": "n_columns_after_standardization", "value": df.shape[1]},
            {
                "metric": "n_unique_patients",
                "value": df[config.PATIENT_ID_COL].nunique(),
            },
            {"metric": "n_PreHI_segments", "value": int((df[config.CLASS_COL] == 0).sum())},
            {"metric": "n_HI_segments", "value": int((df[config.CLASS_COL] == 1).sum())},
            {
                "metric": "n_patients_with_both_conditions",
                "value": int(len(presence)),
            },
            {"metric": "n_candidate_features", "value": len(candidate_features)},
            {"metric": "n_exact_duplicate_rows", "value": n_exact_duplicate_rows},
            {
                "metric": "class_condition_mismatch_count",
                "value": int(mismatch.sum()),
            },
        ]
    )

    return DatasetValidationResult(
        data=df,
        summary=summary,
        patient_condition_counts=patient_condition_counts,
        feature_missingness=feature_missingness,
    )


def assert_patient_disjoint(
    train_patient_ids: Iterable[object],
    test_patient_ids: Iterable[object],
) -> None:
    """Fail if any patient appears in both model-development and test data."""
    train = {str(x) for x in train_patient_ids}
    test = {str(x) for x in test_patient_ids}
    overlap = sorted(train.intersection(test))
    if overlap:
        raise ValueError(f"Patient leakage detected; overlap: {overlap}")
    if not train:
        raise ValueError("Training patient set is empty.")
    if not test:
        raise ValueError("Test patient set is empty.")


def split_by_held_out_patient(
    df: pd.DataFrame,
    held_out_patient_id: object,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a complete patient-disjoint outer split."""
    held_out = str(held_out_patient_id)
    patient_ids = df[config.PATIENT_ID_COL].astype(str)
    test = df.loc[patient_ids == held_out].copy()
    train = df.loc[patient_ids != held_out].copy()
    if test.empty:
        raise ValueError(f"Held-out patient {held_out!r} not found in dataset.")
    assert_patient_disjoint(
        train[config.PATIENT_ID_COL].unique(),
        test[config.PATIENT_ID_COL].unique(),
    )
    return train, test


def aggregate_patient_condition_medians(
    df: pd.DataFrame,
    features: Sequence[str],
) -> pd.DataFrame:
    """Create one median feature vector per patient and condition."""
    required = {config.PATIENT_ID_COL, config.CLASS_COL, config.CONDITION_STD_COL, *features}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Cannot aggregate; missing columns: {sorted(missing)}")

    grouped = (
        df.groupby(
            [config.PATIENT_ID_COL, config.CONDITION_STD_COL, config.CLASS_COL],
            observed=True,
        )[list(features)]
        .median()
        .reset_index()
    )
    counts = (
        df.groupby(
            [config.PATIENT_ID_COL, config.CONDITION_STD_COL, config.CLASS_COL],
            observed=True,
        )
        .size()
        .reset_index(name="n_segments")
    )
    result = grouped.merge(
        counts,
        on=[config.PATIENT_ID_COL, config.CONDITION_STD_COL, config.CLASS_COL],
        how="left",
        validate="one_to_one",
    )
    return result.sort_values([config.PATIENT_ID_COL, config.CLASS_COL]).reset_index(drop=True)


def calculate_equal_patient_condition_weights(
    df: pd.DataFrame,
    normalize_to_mean_one: bool = config.NORMALIZE_SAMPLE_WEIGHTS_TO_MEAN_ONE,
) -> pd.Series:
    """Assign equal total weight to every patient and condition.

    Before optional normalization, each patient-condition cell sums to 0.5 and
    each patient therefore sums to 1.0, provided both conditions are present.
    """
    required = {config.PATIENT_ID_COL, config.CLASS_COL}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Cannot calculate sample weights; missing: {sorted(missing)}")

    keys = [config.PATIENT_ID_COL, config.CLASS_COL]
    counts = df.groupby(keys, observed=True)[config.CLASS_COL].transform("size")
    if (counts <= 0).any():
        raise AssertionError("Invalid patient-condition segment count.")

    weights = config.CONDITION_TOTAL_RAW_WEIGHT / counts.astype(float)
    weights = pd.Series(weights.to_numpy(), index=df.index, name="sample_weight")

    raw_sums = pd.DataFrame(
        {
            config.PATIENT_ID_COL: df[config.PATIENT_ID_COL].astype(str),
            config.CLASS_COL: df[config.CLASS_COL].astype(int),
            "weight": weights,
        },
        index=df.index,
    ).groupby([config.PATIENT_ID_COL, config.CLASS_COL], observed=True)["weight"].sum()

    if not np.allclose(raw_sums.to_numpy(), config.CONDITION_TOTAL_RAW_WEIGHT):
        raise AssertionError("Raw weights do not balance patient-condition cells.")

    if normalize_to_mean_one:
        mean_weight = float(weights.mean())
        if not np.isfinite(mean_weight) or mean_weight <= 0:
            raise ValueError("Cannot normalize invalid sample weights.")
        weights = weights / mean_weight

    return weights


def sample_weight_balance_table(df: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """Summarize normalized weights by patient and condition for auditing."""
    if not df.index.equals(weights.index):
        raise ValueError("Data and sample-weight indices are not aligned.")
    audit = pd.DataFrame(
        {
            config.PATIENT_ID_COL: df[config.PATIENT_ID_COL].astype(str),
            config.CLASS_COL: df[config.CLASS_COL].astype(int),
            config.CONDITION_STD_COL: df[config.CONDITION_STD_COL].astype(str),
            "sample_weight": weights.astype(float),
        },
        index=df.index,
    )
    return (
        audit.groupby(
            [config.PATIENT_ID_COL, config.CLASS_COL, config.CONDITION_STD_COL],
            observed=True,
        )
        .agg(
            n_segments=("sample_weight", "size"),
            normalized_weight_sum=("sample_weight", "sum"),
            normalized_weight_mean=("sample_weight", "mean"),
        )
        .reset_index()
        .sort_values([config.PATIENT_ID_COL, config.CLASS_COL])
        .reset_index(drop=True)
    )


class PatientConditionRobustPreprocessor(BaseEstimator, TransformerMixin):
    """Training-fold-only imputation and robust population scaling.

    Parameters are estimated from one median per training patient-condition cell,
    not from all segments. This prevents patients with more segments from having
    disproportionate influence on the transformation.

    ``fit`` requires training patient IDs and conditions. ``transform`` never
    recalculates any parameter from the supplied data.
    """

    def __init__(
        self,
        features: Sequence[str],
        scale: bool = True,
        epsilon: float = config.SCALE_EPSILON,
    ) -> None:
        self.features = tuple(features)
        self.scale = bool(scale)
        self.epsilon = float(epsilon)

    @staticmethod
    def _to_frame(X: pd.DataFrame | np.ndarray, features: Sequence[str]) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            missing = set(features).difference(X.columns)
            if missing:
                raise ValueError(f"Preprocessor input missing features: {sorted(missing)}")
            frame = X.loc[:, list(features)].copy()
        else:
            array = np.asarray(X)
            if array.ndim != 2 or array.shape[1] != len(features):
                raise ValueError(
                    f"Expected 2D array with {len(features)} columns; got {array.shape}"
                )
            frame = pd.DataFrame(array, columns=list(features))
        for feature in features:
            frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
        return frame

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: object = None,
        *,
        groups: Sequence[object] | pd.Series | None = None,
        conditions: Sequence[object] | pd.Series | None = None,
    ) -> "PatientConditionRobustPreprocessor":
        del y
        frame = self._to_frame(X, self.features)
        if groups is None or conditions is None:
            raise ValueError(
                "groups and conditions are required so scaling can be estimated "
                "from training patient-condition medians."
            )
        groups_series = pd.Series(groups, index=frame.index, dtype="string")
        conditions_series = pd.Series(conditions, index=frame.index, dtype="string")
        if groups_series.isna().any() or conditions_series.isna().any():
            raise ValueError("Training groups and conditions cannot contain missing values.")
        if not (frame.index.equals(groups_series.index) and frame.index.equals(conditions_series.index)):
            raise ValueError("Preprocessor inputs, groups, and conditions are not index-aligned.")

        working = frame.copy()
        working["__patient_id"] = groups_series.astype(str)
        working["__condition"] = conditions_series.astype(str)

        pc_medians = working.groupby(
            ["__patient_id", "__condition"], observed=True
        )[list(self.features)].median()
        if pc_medians.empty:
            raise ValueError("No training patient-condition summaries available.")

        centers: dict[str, float] = {}
        scales: dict[str, float] = {}
        scale_sources: dict[str, str] = {}
        imputation_values: dict[str, float] = {}
        report_rows: list[dict] = []

        for feature in self.features:
            values = pd.to_numeric(pc_medians[feature], errors="coerce").dropna()
            if values.empty:
                raise ValueError(
                    f"Feature {feature!r} is entirely missing across training "
                    "patient-condition medians."
                )

            center = float(values.median())
            imputation = center
            q25 = float(values.quantile(0.25))
            q75 = float(values.quantile(0.75))
            iqr = q75 - q25
            mad = float((values - center).abs().median())
            robust_mad_scale = config.MAD_NORMALIZATION_CONSTANT * mad
            standard_deviation = float(values.std(ddof=0))

            if not self.scale:
                scale_value = 1.0
                scale_source = "scaling_disabled"
            elif np.isfinite(iqr) and iqr > self.epsilon:
                scale_value = float(iqr)
                scale_source = "IQR"
            elif np.isfinite(robust_mad_scale) and robust_mad_scale > self.epsilon:
                scale_value = float(robust_mad_scale)
                scale_source = "MAD_fallback"
            elif np.isfinite(standard_deviation) and standard_deviation > self.epsilon:
                scale_value = float(standard_deviation)
                scale_source = "standard_deviation_fallback"
            else:
                scale_value = 1.0
                scale_source = "unit_scale_constant_feature_fallback"

            centers[feature] = center
            scales[feature] = scale_value
            scale_sources[feature] = scale_source
            imputation_values[feature] = imputation
            report_rows.append(
                {
                    "feature": feature,
                    "n_training_patient_condition_medians": int(values.size),
                    "n_training_segments": int(frame[feature].notna().sum()),
                    "n_missing_training_segments": int(frame[feature].isna().sum()),
                    "imputation_value": imputation,
                    "center": center,
                    "q25": q25,
                    "q75": q75,
                    "iqr": iqr,
                    "mad_scaled": robust_mad_scale,
                    "standard_deviation": standard_deviation,
                    "scale": scale_value,
                    "scale_source": scale_source,
                }
            )

        self.feature_names_in_ = np.asarray(self.features, dtype=object)
        self.n_features_in_ = len(self.features)
        self.training_patient_ids_ = tuple(sorted(groups_series.astype(str).unique()))
        self.training_conditions_ = tuple(sorted(conditions_series.astype(str).unique()))
        self.n_training_rows_ = int(len(frame))
        self.n_training_patients_ = int(groups_series.nunique())
        self.n_training_patient_condition_cells_ = int(len(pc_medians))
        self.imputation_values_ = pd.Series(imputation_values, dtype=float)
        self.centers_ = pd.Series(centers, dtype=float)
        self.scales_ = pd.Series(scales, dtype=float)
        self.scale_sources_ = pd.Series(scale_sources, dtype="string")
        self.parameter_report_ = pd.DataFrame(report_rows)
        return self

    def _check_is_fitted(self) -> None:
        required = ("imputation_values_", "centers_", "scales_", "parameter_report_")
        if any(not hasattr(self, attr) for attr in required):
            raise RuntimeError("Preprocessor has not been fitted.")

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        self._check_is_fitted()
        frame = self._to_frame(X, self.features)
        transformed = frame.fillna(self.imputation_values_)
        if transformed.isna().any().any():
            unresolved = transformed.columns[transformed.isna().any()].tolist()
            raise ValueError(f"Unresolved missing values after imputation: {unresolved}")
        transformed = (transformed - self.centers_) / self.scales_
        transformed = transformed.astype(float)
        values = transformed.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite values produced by preprocessing.")
        transformed.index = frame.index
        return transformed

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        self._check_is_fitted()
        if input_features is not None and tuple(input_features) != self.features:
            raise ValueError("input_features do not match the fitted feature order.")
        return np.asarray(self.features, dtype=object)

    def get_parameter_report(self) -> pd.DataFrame:
        """Return a defensive copy of fold-specific preprocessing parameters."""
        self._check_is_fitted()
        return self.parameter_report_.copy()
