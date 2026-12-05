
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "machine_failure_feature_engineered.csv"
)


# --------------------------------------------------
# EXPECTED FEATURES
# --------------------------------------------------

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature Difference [K]",
    "Mechanical Power [W]",
]


# --------------------------------------------------
# FIXTURES
# --------------------------------------------------

@pytest.fixture(scope="module")
def model():

    assert MODEL_PATH.exists(), "Model file not found"

    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def sample_data():

    assert DATA_PATH.exists(), "Feature dataset not found"

    df = pd.read_csv(DATA_PATH)

    return df[FEATURE_COLUMNS].head(10)


# --------------------------------------------------
# MODEL TESTS
# --------------------------------------------------

def test_model_file_exists():

    assert MODEL_PATH.exists()


def test_model_loads_successfully(model):

    assert model is not None


def test_dataset_has_required_features(sample_data):

    for column in FEATURE_COLUMNS:
        assert column in sample_data.columns


def test_model_has_eight_features(model):

    assert model.n_features_in_ == len(FEATURE_COLUMNS)


def test_prediction_output_shape(model, sample_data):

    predictions = model.predict(sample_data)

    assert len(predictions) == len(sample_data)


def test_prediction_values_are_binary(model, sample_data):

    predictions = model.predict(sample_data)

    assert set(np.unique(predictions)).issubset({0, 1})


def test_probability_output_shape(model, sample_data):

    probabilities = model.predict_proba(sample_data)

    assert probabilities.shape == (len(sample_data), 2)


def test_probability_values_are_valid(model, sample_data):

    probabilities = model.predict_proba(sample_data)

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_probabilities_sum_to_one(model, sample_data):

    probabilities = model.predict_proba(sample_data)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )


def test_no_nan_predictions(model, sample_data):

    probabilities = model.predict_proba(sample_data)

    assert not np.isnan(probabilities).any()
