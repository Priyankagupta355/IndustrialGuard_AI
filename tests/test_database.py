
from pathlib import Path
import sqlite3

import pandas as pd
import pytest


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DB_PATH = PROJECT_ROOT / "database" / "machine_monitoring.db"

TABLE_NAME = "machine_sensor_data"


# --------------------------------------------------
# DATABASE FIXTURE
# --------------------------------------------------

@pytest.fixture
def connection():

    assert DB_PATH.exists(), "Database file not found"

    conn = sqlite3.connect(DB_PATH)

    yield conn

    conn.close()


# --------------------------------------------------
# DATABASE TESTS
# --------------------------------------------------

def test_database_file_exists():

    assert DB_PATH.exists()


def test_database_connection(connection):

    result = connection.execute(
        "SELECT 1"
    ).fetchone()

    assert result[0] == 1


def test_sensor_table_exists(connection):

    result = connection.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type='table'
        AND name=?
        """,
        (TABLE_NAME,)
    ).fetchone()

    assert result is not None


def test_sensor_table_has_records(connection):

    result = connection.execute(
        f"SELECT COUNT(*) FROM {TABLE_NAME}"
    ).fetchone()

    assert result[0] > 0


def test_sensor_table_has_required_columns(connection):

    result = connection.execute(
        f"PRAGMA table_info({TABLE_NAME})"
    ).fetchall()

    columns = [row[1] for row in result]

    expected_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
        "Temperature Difference [K]",
        "Mechanical Power [W]",
    ]

    for column in expected_columns:
        assert column in columns


def test_database_has_valid_target_values(connection):

    result = connection.execute(
        f"""
        SELECT DISTINCT "Machine failure"
        FROM {TABLE_NAME}
        """
    ).fetchall()

    values = {row[0] for row in result}

    assert values.issubset({0, 1})


def test_database_has_no_null_values(connection):

    df = pd.read_sql_query(
        f"SELECT * FROM {TABLE_NAME}",
        connection
    )

    assert df.isnull().sum().sum() == 0


def test_database_numeric_values_are_valid(connection):

    result = connection.execute(
        f"""
        SELECT COUNT(*)
        FROM {TABLE_NAME}
        WHERE
            "Torque [Nm]" <= 0
            OR "Rotational speed [rpm]" <= 0
        """
    ).fetchone()

    assert result[0] == 0


def test_database_record_count(connection):

    result = connection.execute(
        f"SELECT COUNT(*) FROM {TABLE_NAME}"
    ).fetchone()

    assert result[0] == 10000
