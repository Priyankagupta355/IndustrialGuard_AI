
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "machine_failure_model_data.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "machine_failure_feature_engineered.csv"


# --------------------------------------------------
# 2. LOAD PROCESSED DATA
# --------------------------------------------------

print("\nLoading preprocessed dataset...")

df = pd.read_csv(INPUT_FILE)

print("Original Shape:", df.shape)


# --------------------------------------------------
# 3. CREATE TEMPERATURE DIFFERENCE
# --------------------------------------------------

print("\nCreating new features...")

df["Temperature Difference [K]"] = (
    df["Process temperature [K]"]
    - df["Air temperature [K]"]
)


# --------------------------------------------------
# 4. CREATE MECHANICAL POWER
# --------------------------------------------------

df["Mechanical Power [W]"] = (
    df["Torque [Nm]"]
    * df["Rotational speed [rpm]"]
    * (2 * np.pi / 60)
)


# --------------------------------------------------
# 5. VALIDATE NEW FEATURES
# --------------------------------------------------

print("\nValidating engineered features...")

new_features = [
    "Temperature Difference [K]",
    "Mechanical Power [W]"
]

if df[new_features].isnull().sum().sum() > 0:
    raise ValueError("Missing values found in new features.")

if not np.isfinite(df[new_features].to_numpy()).all():
    raise ValueError("Infinite or invalid values found.")

if (df["Mechanical Power [W]"] < 0).any():
    raise ValueError("Negative mechanical power detected.")


# --------------------------------------------------
# 6. SAVE FEATURE-ENGINEERED DATA
# --------------------------------------------------

df.to_csv(OUTPUT_FILE, index=False)


# --------------------------------------------------
# 7. FEATURE ENGINEERING REPORT
# --------------------------------------------------

print("\n========== FEATURE ENGINEERING REPORT ==========")

print("Original Dataset Shape:", (len(df), 7))
print("New Dataset Shape:", df.shape)

print("\nNew Features Created:")
for feature in new_features:
    print("-", feature)

print("\nNew Feature Statistics:")
print(df[new_features].describe().round(2))

print("\nDataset Preview:")
print(df.head())

print("\nTarget Distribution:")
print(df["Machine failure"].value_counts())

print("\nSaved Successfully:")
print(OUTPUT_FILE)

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
