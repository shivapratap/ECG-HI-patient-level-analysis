"""Locked ECG candidate feature sets for predictive modeling.

The sets are intentionally fixed before model evaluation. The larger sets are
strict supersets of the smaller sets, allowing transparent model comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import pandas as pd


@dataclass(frozen=True)
class CandidateSet:
    """Named, immutable candidate feature set."""

    name: str
    features: tuple[str, ...]
    role: str
    includes_hrv: bool = False


PRIMARY_COMPACT = CandidateSet(
    name="primary_compact_3",
    features=(
        "kurtosis",
        "QRS_mean",
        "entropyProfiled_maximum_sampleEntropy",
    ),
    role="Primary low-complexity model using the three primary exploratory candidates.",
)

NON_HRV_EXTENDED = CandidateSet(
    name="non_hrv_extended_6",
    features=(
        *PRIMARY_COMPACT.features,
        "fuzzyEntropy",
        "fd_median",
        "entropyProfiled_standardDeviation_sampleEntropy",
    ),
    role="Secondary model adding the three non-HRV secondary exploratory candidates.",
)

RHYTHM_INCLUSIVE = CandidateSet(
    name="rhythm_inclusive_8",
    features=(
        *NON_HRV_EXTENDED.features,
        "HRV_pNN50",
        "HRV_MeanNN",
    ),
    role="Exploratory rhythm-inclusive model adding two rhythm-sensitive HRV candidates.",
    includes_hrv=True,
)

CANDIDATE_SETS: Mapping[str, CandidateSet] = {
    item.name: item
    for item in (PRIMARY_COMPACT, NON_HRV_EXTENDED, RHYTHM_INCLUSIVE)
}

EXCLUDED_SCORECARD_FEATURES = {
    "fd_minimum": (
        "Excluded from predictive candidate sets because the final scorecard "
        "classified it as exploratory_or_downgraded with dominant no-change direction."
    )
}


def get_candidate_set(name: str) -> CandidateSet:
    """Return a locked candidate set by name."""
    try:
        return CANDIDATE_SETS[name]
    except KeyError as exc:
        valid = ", ".join(CANDIDATE_SETS)
        raise KeyError(f"Unknown candidate set {name!r}. Valid names: {valid}") from exc


def all_candidate_features() -> tuple[str, ...]:
    """Return the ordered union of all locked candidate features."""
    return RHYTHM_INCLUSIVE.features


def validate_candidate_sets(
    data_columns: Iterable[str],
    scorecard: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Validate feature availability, nesting, uniqueness, and scorecard status.

    Returns one audit row per feature per candidate set. Structural failures raise
    ``ValueError`` so the modeling pipeline cannot silently continue.
    """
    data_columns = set(map(str, data_columns))

    if len(set(PRIMARY_COMPACT.features)) != len(PRIMARY_COMPACT.features):
        raise ValueError("Duplicate feature in primary candidate set.")
    if len(set(NON_HRV_EXTENDED.features)) != len(NON_HRV_EXTENDED.features):
        raise ValueError("Duplicate feature in non-HRV candidate set.")
    if len(set(RHYTHM_INCLUSIVE.features)) != len(RHYTHM_INCLUSIVE.features):
        raise ValueError("Duplicate feature in rhythm-inclusive candidate set.")

    if not set(PRIMARY_COMPACT.features).issubset(NON_HRV_EXTENDED.features):
        raise ValueError("Primary candidate set is not nested in the non-HRV set.")
    if not set(NON_HRV_EXTENDED.features).issubset(RHYTHM_INCLUSIVE.features):
        raise ValueError("Non-HRV candidate set is not nested in the rhythm-inclusive set.")

    scorecard_lookup: dict[str, dict] = {}
    if scorecard is not None:
        required = {"feature", "final_candidate_category"}
        missing = required.difference(scorecard.columns)
        if missing:
            raise ValueError(f"Scorecard missing required columns: {sorted(missing)}")
        if scorecard["feature"].duplicated().any():
            dupes = scorecard.loc[scorecard["feature"].duplicated(), "feature"].tolist()
            raise ValueError(f"Duplicate scorecard feature rows: {dupes}")
        scorecard_lookup = scorecard.set_index("feature").to_dict(orient="index")

    rows: list[dict] = []
    missing_from_data: set[str] = set()
    missing_from_scorecard: set[str] = set()

    for candidate_set in CANDIDATE_SETS.values():
        for order, feature in enumerate(candidate_set.features, start=1):
            in_data = feature in data_columns
            in_scorecard = feature in scorecard_lookup if scorecard is not None else None
            if not in_data:
                missing_from_data.add(feature)
            if scorecard is not None and not in_scorecard:
                missing_from_scorecard.add(feature)

            scorecard_row = scorecard_lookup.get(feature, {})
            rows.append(
                {
                    "candidate_set": candidate_set.name,
                    "feature_order": order,
                    "feature": feature,
                    "role": candidate_set.role,
                    "includes_hrv_model": int(candidate_set.includes_hrv),
                    "present_in_dataset": int(in_data),
                    "present_in_scorecard": (
                        int(bool(in_scorecard)) if scorecard is not None else pd.NA
                    ),
                    "final_candidate_category": scorecard_row.get(
                        "final_candidate_category", ""
                    ),
                    "dominant_direction": scorecard_row.get("dominant_direction", ""),
                    "final_evidence_score": scorecard_row.get(
                        "final_evidence_score", pd.NA
                    ),
                }
            )

    if missing_from_data:
        raise ValueError(
            "Candidate features missing from modeling dataset: "
            + ", ".join(sorted(missing_from_data))
        )
    if missing_from_scorecard:
        raise ValueError(
            "Candidate features missing from final scorecard: "
            + ", ".join(sorted(missing_from_scorecard))
        )

    if scorecard is not None:
        expected_categories = {
            **{f: "primary_exploratory_candidate" for f in PRIMARY_COMPACT.features},
            **{
                f: "secondary_exploratory_candidate"
                for f in set(NON_HRV_EXTENDED.features).difference(PRIMARY_COMPACT.features)
            },
            **{
                f: "secondary_rhythm_sensitive_candidate"
                for f in set(RHYTHM_INCLUSIVE.features).difference(
                    NON_HRV_EXTENDED.features
                )
            },
        }
        category_mismatches = []
        for feature, expected in expected_categories.items():
            observed = scorecard_lookup[feature].get("final_candidate_category")
            if observed != expected:
                category_mismatches.append((feature, expected, observed))
        if category_mismatches:
            raise ValueError(
                "Locked candidate set no longer matches scorecard categories: "
                + repr(category_mismatches)
            )

    return pd.DataFrame(rows)
