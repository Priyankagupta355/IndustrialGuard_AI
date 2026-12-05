
"""
IndustrialGuard AI
File: src/data/inspect_source_dataset.py

Purpose:
1. Download original UCI CSV archive.
2. Read original dataset.
3. Validate all 14 columns.
4. Compare original and previously downloaded dataset.
5. Save original data separately.
"""

from pathlib import Path
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd


# 1. Project paths

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"

SOURCE_FILE = RAW_DIR / "ai4i2020_official.csv"

EXISTING_FILE = RAW_DIR / "ai4i2020.csv"

URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)


# 2. Expected original columns

EXPECTED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]


# 3. Download original dataset

def download_original_dataset():

    print("\nDownloading original UCI dataset...")

    with urlopen(URL, timeout=60) as response:
        archive_data = response.read()

    with ZipFile(BytesIO(archive_data)) as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise ValueError("CSV file not found in ZIP archive.")

        with archive.open(csv_files[0]) as file:
            df = pd.read_csv(file, encoding="utf-8-sig")

    print("Original dataset downloaded.")

    return df


# 4. Validate original dataset

def validate_original_dataset(df):

    print("\nValidating original dataset...")

    print("Shape:", df.shape)

    missing_columns = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    if df.shape[0] != 10000:
        raise ValueError("Unexpected number of records.")

    if df.shape[1] != 14:
        raise ValueError("Expected exactly 14 columns.")

    if df.isnull().sum().sum() != 0:
        raise ValueError("Missing values detected.")

    if df["UDI"].duplicated().any():
        raise ValueError("Duplicate UDI detected.")

    print("PASS: All 14 columns verified.")
    print("PASS: 10000 records verified.")
    print("PASS: No missing values.")
    print("PASS: UDI is unique.")


# 5. Compare with previous downloaded file

def compare_datasets(original_df):

    print("\nComparing existing dataset...")

    if not EXISTING_FILE.exists():

        print("Existing dataset not found.")
        return

    existing_df = pd.read_csv(EXISTING_FILE)

    print("Original dataset shape:", original_df.shape)

    print("Existing dataset shape:", existing_df.shape)

    print("\nOriginal columns:")
    print(original_df.columns.tolist())

    print("\nExisting columns:")
    print(existing_df.columns.tolist())

    original_only = set(original_df.columns) - set(existing_df.columns)

    existing_only = set(existing_df.columns) - set(original_df.columns)

    print("\nColumns missing from existing dataset:")
    print(sorted(original_only))

    print("\nColumns only in existing dataset:")
    print(sorted(existing_only))


# 6. Save original source dataset

def save_original_dataset(df):

    df.to_csv(
        SOURCE_FILE,
        index=False
    )

    print("\nOriginal dataset saved at:")
    print(SOURCE_FILE)


# 7. Main function

def main():

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = download_original_dataset()

    validate_original_dataset(df)

    compare_datasets(df)

    save_original_dataset(df)

    print("\n" + "=" * 50)
    print("SOURCE DATA INSPECTION COMPLETED!")
    print("=" * 50)


if __name__ == "__main__":

    main()
