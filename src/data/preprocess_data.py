from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "ai4i2020_official.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = PROCESSED_DIR / "machine_failure_model_data.csv"

print("\nLoading original dataset...")

df = pd.read_csv(RAW_FILE)

print("Original Shape:", df.shape)

print("\nChecking data quality...")

print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())

if df.isnull().sum().sum() > 0:
    raise ValueError("Dataset contains missing values.")
if df.duplicated().sum() > 0:
    raise ValueError("Dataset contains duplicate rows.")
if not df["Machine failure"].isin([0, 1]).all():
    raise ValueError("Target column contains invalid values.")

selected_columns = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]

df_processed = df[selected_columns].copy()


print("\nValidating selected features...")

if df_processed.isnull().sum().sum() > 0:
    raise ValueError("selected features contain missing values.")

if not df_processed["Type"].isin(["L", "M", "H"]).all():
    raise ValueError("Unexpected machine type found.")

numeric_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

if not df_processed[numeric_columns].apply(
    lambda col: pd.api.types.is_numeric_dtype(col)
).all():
    raise ValueError("A numeric feature has an invalid data type.")

df_processed.to_csv(OUTPUT_FILE, index=False)

# ---FINAL REPORT----

print("\n====== PREPROCESSING REPORT ======")

print("Original Dataset Shape:", df.shape)
print("Processed Dataset Shape:", df_processed.shape)

print("\nSelected Columns:")
print(df_processed.columns.tolist())

print("\nTarget Distribution (%):")
print(df_processed["Machine failure"].value_counts())

print("\nTarget Distribution (%):")
print(
    df_processed["Machine failure"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nProcessed Dataset Preview:")
print(df_processed.head())

print("\nSaved Successfully:")
print(OUTPUT_FILE)

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")