
from pathlib import Path

import pandas as pd
import pytest


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "machine_failure_model_data.csv"
)

FEATURE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "machine_failure_feature_engineered.csv"
)


# --------------------------------------------------
# REQUIRED COLUMNS
# --------------------------------------------------

BASE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
]

FEATURE_COLUMNS = [
    "Temperature Difference [K]",
    "Mechanical Power [W]",
]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@pytest.fixture
def processed_data():

    assert DATA_FILE.exists(), (
        f"Dataset not found: {DATA_FILE}"
    )

    return pd.read_csv(DATA_FILE)


@pytest.fixture
def engineered_data():

    assert FEATURE_FILE.exists(), (
        f"Feature dataset not found: {FEATURE_FILE}"
    )

    return pd.read_csv(FEATURE_FILE)


# --------------------------------------------------
# PREPROCESSING TESTS
# --------------------------------------------------

def test_dataset_exists():

    assert DATA_FILE.exists()


def test_dataset_not_empty(processed_data):

    assert len(processed_data) > 0


def test_required_columns_exist(processed_data):

    for column in BASE_COLUMNS:
        assert column in processed_data.columns


def test_no_missing_values(processed_data):

    assert processed_data.isnull().sum().sum() == 0


def test_no_duplicate_records(processed_data):

    assert not processed_data.duplicated().any()


def test_target_values_are_valid(processed_data):

    assert set(
        processed_data["Machine failure"].unique()
    ).issubset({0, 1})


def test_target_contains_both_classes(processed_data):

    assert processed_data["Machine failure"].nunique() == 2


def test_sensor_values_are_numeric(processed_data):

    numeric_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]

    for column in numeric_columns:
        assert pd.api.types.is_numeric_dtype(
            processed_data[column]
        )


# --------------------------------------------------
# FEATURE ENGINEERING TESTS
# --------------------------------------------------

def test_engineered_columns_exist(engineered_data):

    for column in BASE_COLUMNS + FEATURE_COLUMNS:
        assert column in engineered_data.columns


def test_engineered_dataset_not_empty(engineered_data):

    assert len(engineered_data) > 0


def test_no_missing_engineered_values(engineered_data):

    assert engineered_data.isnull().sum().sum() == 0


def test_temperature_difference_calculation(engineered_data):

    expected = (
        engineered_data["Process temperature [K]"]
        - engineered_data["Air temperature [K]"]
    )

    actual = engineered_data["Temperature Difference [K]"]

    assert (expected - actual).abs().max() < 1e-6


def test_mechanical_power_calculation(engineered_data):

    import numpy as np

    expected = (
        engineered_data["Torque [Nm]"]
        * engineered_data["Rotational speed [rpm]"]
        * (2 * np.pi / 60)
    )

    actual = engineered_data["Mechanical Power [W]"]

    assert (expected - actual).abs().max() < 1e-6
