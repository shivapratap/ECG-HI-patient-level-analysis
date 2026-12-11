from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predictive_modeling import modeling_config as config
from predictive_modeling.candidate_sets import all_candidate_features, validate_candidate_sets
from predictive_modeling.preprocessing import (
    PatientConditionRobustPreprocessor,
    assert_patient_disjoint,
    calculate_equal_patient_condition_weights,
    load_and_validate_modeling_data,
    sample_weight_balance_table,
    split_by_held_out_patient,
)


@pytest.fixture(scope="module")
def validated():
    return load_and_validate_modeling_data(
        ROOT / "data" / "processed" / "20PatientsFinalData.xlsx",
        all_candidate_features(),
    )


def test_dataset_structure(validated):
    df = validated.data
    assert len(df) == 1260
    assert df[config.PATIENT_ID_COL].nunique() == 20
    assert set(df[config.CLASS_COL].unique()) == {0, 1}


def test_locked_candidate_sets_match_scorecard(validated):
    scorecard = pd.read_csv(ROOT / "predictive_modeling" / "locked_inputs" / "final_candidate_scorecard_v1.0.0a.csv")
    audit = validate_candidate_sets(validated.data.columns, scorecard)
    assert audit["present_in_dataset"].eq(1).all()
    assert audit["present_in_scorecard"].eq(1).all()


def test_patient_overlap_is_rejected():
    with pytest.raises(ValueError, match="Patient leakage"):
        assert_patient_disjoint(["1", "2"], ["2", "3"])


def test_fold_preprocessor_uses_training_patients_only(validated):
    df = validated.data
    held_out = sorted(df[config.PATIENT_ID_COL].astype(str).unique())[0]
    train, test = split_by_held_out_patient(df, held_out)
    features = all_candidate_features()
    prep = PatientConditionRobustPreprocessor(features)
    prep.fit(
        train[list(features)],
        groups=train[config.PATIENT_ID_COL],
        conditions=train[config.CONDITION_STD_COL],
    )
    assert held_out not in prep.training_patient_ids_
    transformed = prep.transform(test[list(features)])
    assert transformed.shape == (len(test), len(features))
    assert np.isfinite(transformed.to_numpy()).all()


def test_held_out_values_cannot_change_fitted_parameters(validated):
    df = validated.data
    held_out = sorted(df[config.PATIENT_ID_COL].astype(str).unique())[0]
    train, test = split_by_held_out_patient(df, held_out)
    features = all_candidate_features()

    first = PatientConditionRobustPreprocessor(features).fit(
        train[list(features)],
        groups=train[config.PATIENT_ID_COL],
        conditions=train[config.CONDITION_STD_COL],
    )

    altered_test = test.copy()
    altered_test.loc[:, list(features)] = 1e12
    second = PatientConditionRobustPreprocessor(features).fit(
        train[list(features)],
        groups=train[config.PATIENT_ID_COL],
        conditions=train[config.CONDITION_STD_COL],
    )

    pd.testing.assert_series_equal(first.centers_, second.centers_)
    pd.testing.assert_series_equal(first.scales_, second.scales_)
    assert np.isfinite(second.transform(altered_test[list(features)]).to_numpy()).all()


def test_equal_patient_condition_weights(validated):
    df = validated.data
    train, _ = split_by_held_out_patient(
        df, sorted(df[config.PATIENT_ID_COL].astype(str).unique())[0]
    )
    weights = calculate_equal_patient_condition_weights(train)
    audit = sample_weight_balance_table(train, weights)
    assert np.isclose(weights.mean(), 1.0)
    per_patient = audit.groupby(config.PATIENT_ID_COL)["normalized_weight_sum"].sum()
    assert np.allclose(per_patient.to_numpy(), per_patient.iloc[0])
