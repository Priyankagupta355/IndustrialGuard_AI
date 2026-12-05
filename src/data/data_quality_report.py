
"""
IndustrialGuard AI
File: src/data/data_quality_report.py

Purpose:
Generate a detailed data quality report
for the official AI4I 2020 dataset.
"""

from pathlib import Path

import pandas as pd


# 1. Project paths

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "raw" / "ai4i2020_official.csv"

REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_FILE = REPORT_DIR / "data_quality_report.txt"


# 2. Load dataset

def load_data():

    print("\nLoading official dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    print("Dataset loaded successfully!")

    return df


# 3. Basic information

def basic_information(df):

    print("\n" + "=" * 60)
    print("1. BASIC DATASET INFORMATION")
    print("=" * 60)

    print("Total Records:", df.shape[0])
    print("Total Columns:", df.shape[1])

    print("\nColumn Names:")

    for column in df.columns:
        print("-", column)


# 4. Data types

def data_type_analysis(df):

    print("\n" + "=" * 60)
    print("2. DATA TYPES")
    print("=" * 60)

    print(df.dtypes)


# 5. Missing values

def missing_value_analysis(df):

    print("\n" + "=" * 60)
    print("3. MISSING VALUE ANALYSIS")
    print("=" * 60)

    missing = df.isnull().sum()

    print(missing)

    total_missing = missing.sum()

    print("\nTotal Missing Values:", total_missing)


# 6. Duplicate analysis

def duplicate_analysis(df):

    print("\n" + "=" * 60)
    print("4. DUPLICATE ANALYSIS")
    print("=" * 60)

    duplicate_rows = df.duplicated().sum()

    duplicate_udi = df["UDI"].duplicated().sum()

    print("Duplicate Rows:", duplicate_rows)
    print("Duplicate UDI:", duplicate_udi)


# 7. Statistical summary

def statistical_analysis(df):

    print("\n" + "=" * 60)
    print("5. STATISTICAL SUMMARY")
    print("=" * 60)

    numeric_df = df.select_dtypes(include="number")

    print(numeric_df.describe().round(2))


# 8. Target distribution

def target_analysis(df):

    print("\n" + "=" * 60)
    print("6. MACHINE FAILURE DISTRIBUTION")
    print("=" * 60)

    counts = df["Machine failure"].value_counts().sort_index()

    percentages = (
        df["Machine failure"]
        .value_counts(normalize=True)
        .sort_index() * 100
    )

    print("\nFailure Counts:")

    print(counts)

    print("\nFailure Percentages:")

    print(percentages.round(2))

    print("\nInterpretation:")

    print(
        "Normal machines:",
        counts.get(0, 0)
    )

    print(
        "Failed machines:",
        counts.get(1, 0)
    )


# 9. Unique values

def unique_value_analysis(df):

    print("\n" + "=" * 60)
    print("7. UNIQUE VALUE ANALYSIS")
    print("=" * 60)

    for column in df.columns:

        print(
            f"{column}: {df[column].nunique()} unique values"
        )


# 10. Generate report file

def save_report(df):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("INDUSTRIALGUARD AI - DATA QUALITY REPORT\n")

        file.write("=" * 60 + "\n\n")

        file.write(f"Total Records: {df.shape[0]}\n")
        file.write(f"Total Columns: {df.shape[1]}\n\n")

        file.write("DATA TYPES\n")
        file.write(str(df.dtypes) + "\n\n")

        file.write("MISSING VALUES\n")
        file.write(str(df.isnull().sum()) + "\n\n")

        file.write("DUPLICATE ROWS\n")
        file.write(str(df.duplicated().sum()) + "\n\n")

        file.write("STATISTICAL SUMMARY\n")
        file.write(
            str(
                df.select_dtypes(include="number")
                .describe()
                .round(2)
            )
        )

        file.write("\n\nMACHINE FAILURE DISTRIBUTION\n")

        file.write(
            str(df["Machine failure"].value_counts())
        )

        file.write("\n\nUNIQUE VALUES\n")

        for column in df.columns:

            file.write(
                f"{column}: {df[column].nunique()}\n"
            )

    print("\nReport saved successfully!")
    print("Location:", REPORT_FILE)


# 11. Main function

def main():

    df = load_data()

    basic_information(df)

    data_type_analysis(df)

    missing_value_analysis(df)

    duplicate_analysis(df)

    statistical_analysis(df)

    target_analysis(df)

    unique_value_analysis(df)

    save_report(df)

    print("\n" + "=" * 60)
    print("DATA QUALITY ANALYSIS COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":

    main()
