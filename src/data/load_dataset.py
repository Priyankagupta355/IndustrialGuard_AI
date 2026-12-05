
"""
IndustrialGuard AI
File: src/data/load_dataset.py

Purpose:
1. Download AI4I 2020 dataset from UCI.
2. Combine features and target columns.
3. Validate dataset structure and quality.
4. Save original dataset in data/raw/.
"""

from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


# -----------------------------------------
# 1. PROJECT PATH CONFIGURATION
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_PATH = RAW_DATA_DIR / "ai4i2020.csv"


# -----------------------------------------
# 2. EXPECTED DATASET COLUMNS
# -----------------------------------------

EXPECTED_COLUMNS = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]


# -----------------------------------------
# 3. DOWNLOAD DATASET
# -----------------------------------------

def download_dataset():

    print("\nDownloading AI4I 2020 dataset...")

    RAW_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = fetch_ucirepo(id=601)

    # Get input features
    features = dataset.data.features.copy()

    # Get target columns
    targets = dataset.data.targets.copy()

    # Combine features and targets
    df = pd.concat(
        [
            features.reset_index(drop=True),
            targets.reset_index(drop=True)
        ],
        axis=1
    )

    # Save original downloaded data
    df.to_csv(
        DATASET_PATH,
        index=False
    )

    print("\nDataset downloaded successfully!")
    print(f"Saved location: {DATASET_PATH}")

    return df


# -----------------------------------------
# 4. VALIDATE DATASET STRUCTURE
# -----------------------------------------

def validate_structure(df):

    print("\nChecking dataset structure...")

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if len(df) != 10000:

        raise ValueError(
            f"Expected 10000 records, got {len(df)}"
        )

    print("PASS: All expected columns exist.")
    print("PASS: Dataset contains 10000 records.")


# -----------------------------------------
# 5. VALIDATE DATA QUALITY
# -----------------------------------------

def validate_data_quality(df):

    print("\nChecking data quality...")

    missing_values = df.isnull().sum().sum()

    duplicate_rows = df.duplicated().sum()

    print(f"Missing values: {missing_values}")
    print(f"Duplicate rows: {duplicate_rows}")

    if missing_values > 0:
        print("WARNING: Missing values detected.")

    else:
        print("PASS: No missing values.")

    if duplicate_rows > 0:
        print("WARNING: Duplicate rows detected.")

    else:
        print("PASS: No duplicate rows.")


# -----------------------------------------
# 6. VALIDATE TARGET VARIABLE
# -----------------------------------------

def validate_target(df):

    print("\nChecking target variable...")

    target_values = set(
        df["Machine failure"].dropna().unique()
    )

    if not target_values.issubset({0, 1}):

        raise ValueError(
            f"Unexpected target values: {target_values}"
        )

    print("PASS: Target contains only 0 and 1.")

    print("\nMachine Failure Distribution:")

    print(
        df["Machine failure"].value_counts()
    )

    print("\nFailure Percentage:")

    print(
        df["Machine failure"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )


# -----------------------------------------
# 7. DATASET SUMMARY
# -----------------------------------------

def display_summary(df):

    print("\n" + "=" * 50)

    print("INDUSTRIALGUARD AI - DATASET SUMMARY")

    print("=" * 50)

    print(f"Total Records: {df.shape[0]}")

    print(f"Total Columns: {df.shape[1]}")

    print("\nColumn Names:")

    print(df.columns.tolist())

    print("\nData Types:")

    print(df.dtypes)

    print("\nStatistical Summary:")

    print(df.describe(include="all").T)

    print("\nFirst 5 Records:")

    print(df.head())


# -----------------------------------------
# 8. MAIN EXECUTION
# -----------------------------------------

def main():

    try:

        df = download_dataset()

        validate_structure(df)

        validate_data_quality(df)

        validate_target(df)

        display_summary(df)

        print("\n" + "=" * 50)

        print("DATASET DOWNLOAD AND VALIDATION COMPLETED!")

        print("=" * 50)

    except Exception as error:

        print("\nERROR OCCURRED:")

        print(error)

        raise


if __name__ == "__main__":

    main()
