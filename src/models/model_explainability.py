
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "machine_failure_feature_engineered.csv"
)

MODEL_FILE = PROJECT_ROOT / "models" / "best_model.pkl"

THRESHOLD_FILE = (
    PROJECT_ROOT / "models" / "decision_threshold.txt"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "model_explainability"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD DATA AND MODEL
# ==================================================

print("\nLoading dataset and final model...")

df = pd.read_csv(DATA_FILE)

final_model = joblib.load(MODEL_FILE)

print("Dataset Shape:", df.shape)
print("Final Model Loaded Successfully!")


# ==================================================
# 3. PREPARE FEATURES
# ==================================================

TARGET = "Machine failure"

categorical_features = ["Type"]

numeric_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature Difference [K]",
    "Mechanical Power [W]"
]

feature_columns = categorical_features + numeric_features

X = df[feature_columns]
y = df[TARGET].astype(int)


# ==================================================
# 4. RECREATE SAME TEST DATASET
# ==================================================

print("\nRecreating test dataset...")

X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    stratify=y_temp,
    random_state=42
)

print("Test Records:", len(X_test))
print("Test Failure Records:", int(y_test.sum()))


# ==================================================
# 5. TRANSFORM TEST DATA
# ==================================================

print("\nTransforming test features...")

preprocessor = final_model.named_steps["preprocessor"]

xgb_model = final_model.named_steps["model"]

X_transformed = preprocessor.transform(X_test)

# IMPORTANT:
# Convert transformed data to NumPy array.
# This avoids invalid XGBoost feature names containing
# square brackets or angle brackets.

X_transformed = np.asarray(
    X_transformed,
    dtype=np.float32
)

print("Transformed Shape:", X_transformed.shape)


# ==================================================
# 6. GENERATE SAFE FEATURE NAMES
# ==================================================

raw_feature_names = preprocessor.get_feature_names_out()

feature_names = [
    re.sub(r"[\[\]<>]", "_", str(name))
    for name in raw_feature_names
]

# Remove pipeline prefixes for cleaner chart labels
feature_names = [
    name.replace("numeric__", "")
        .replace("categorical__", "")
    for name in feature_names
]

print("\nFeature Names:")
for name in feature_names:
    print("-", name)


# ==================================================
# 7. CALCULATE SHAP VALUES
# ==================================================

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(xgb_model)

raw_shap_values = explainer.shap_values(
    X_transformed,
    check_additivity=False
)

# Handle different SHAP output formats
if isinstance(raw_shap_values, list):

    # Binary classification: positive class
    shap_values = raw_shap_values[-1]

else:

    shap_values = np.asarray(raw_shap_values)

    # Some SHAP versions return:
    # (samples, features, classes)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

print("SHAP Values Shape:", shap_values.shape)

if shap_values.shape != X_transformed.shape:
    raise ValueError(
        "SHAP values and transformed features have "
        "different shapes. Check SHAP/XGBoost compatibility."
    )

print("SHAP calculation completed!")


# ==================================================
# 8. FEATURE IMPORTANCE REPORT
# ==================================================

print("\nCalculating global feature importance...")

mean_abs_shap = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean Absolute SHAP": mean_abs_shap
})

importance_df = importance_df.sort_values(
    by="Mean Absolute SHAP",
    ascending=False
).reset_index(drop=True)

importance_df.to_csv(
    OUTPUT_DIR / "shap_feature_importance.csv",
    index=False
)

print("\nTop 10 Important Features:")
print(importance_df.head(10).to_string(index=False))


# ==================================================
# 9. FEATURE IMPORTANCE BAR CHART
# ==================================================

print("\nGenerating feature importance chart...")

top_features = importance_df.head(10).sort_values(
    by="Mean Absolute SHAP",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Mean Absolute SHAP"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Features")
plt.title("IndustrialGuard AI - SHAP Feature Importance")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Feature importance chart saved!")


# ==================================================
# 10. SHAP SUMMARY / BEESWARM PLOT
# ==================================================

print("\nGenerating SHAP summary plot...")

plt.figure(figsize=(11, 7))

shap.summary_plot(
    shap_values,
    X_transformed,
    feature_names=feature_names,
    max_display=10,
    show=False
)

plt.title("SHAP Summary Plot - Machine Failure Prediction")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_summary_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP summary plot saved!")


# ==================================================
# 11. INDIVIDUAL MACHINE EXPLANATION
# ==================================================

print("\nGenerating individual machine explanation...")

# Prefer an actual failed machine from test data
failed_positions = np.where(y_test.to_numpy() == 1)[0]

if len(failed_positions) > 0:
    sample_index = int(failed_positions[0])
else:
    sample_index = 0

sample_features = X_transformed[sample_index]

sample_shap_values = shap_values[sample_index]

# Get base value for positive class
base_value = explainer.expected_value

if isinstance(base_value, (list, np.ndarray)):
    base_value = np.asarray(base_value).flatten()[-1]

base_value = float(base_value)

# Create SHAP Explanation object
individual_explanation = shap.Explanation(
    values=sample_shap_values,
    base_values=base_value,
    data=sample_features,
    feature_names=feature_names
)

plt.figure(figsize=(11, 7))

shap.plots.waterfall(
    individual_explanation,
    max_display=10,
    show=False
)

plt.title("Individual Machine Failure Explanation")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "individual_machine_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Individual explanation saved!")


# ==================================================
# 12. PREDICTION AND THRESHOLD INFORMATION
# ==================================================

print("\nGenerating prediction summary...")

if THRESHOLD_FILE.exists():

    with open(THRESHOLD_FILE, "r", encoding="utf-8") as file:
        decision_threshold = float(file.read().strip())

else:

    decision_threshold = 0.50

sample_original = X_test.iloc[sample_index]

sample_actual = int(y_test.iloc[sample_index])

sample_probability = float(
    final_model.predict_proba(
        X_test.iloc[[sample_index]]
    )[0, 1]
)

sample_prediction = int(
    sample_probability >= decision_threshold
)

prediction_label = (
    "FAILURE RISK"
    if sample_prediction == 1
    else "NORMAL"
)

actual_label = (
    "FAILURE"
    if sample_actual == 1
    else "NORMAL"
)

print("\nIndividual Machine Details:")
print("----------------------------------------")
print("Actual Status:", actual_label)
print("Predicted Status:", prediction_label)
print(f"Failure Probability: {sample_probability:.4f}")
print(f"Decision Threshold: {decision_threshold:.2f}")

# Save individual prediction details
sample_report = f"""
INDUSTRIALGUARD AI
INDIVIDUAL MACHINE EXPLANATION
========================================

Test Sample Index: {sample_index}

ACTUAL STATUS
----------------------------------------
{actual_label}

PREDICTED STATUS
----------------------------------------
{prediction_label}

FAILURE PROBABILITY
----------------------------------------
{sample_probability:.4f}

DECISION THRESHOLD
----------------------------------------
{decision_threshold:.2f}

INPUT SENSOR VALUES
----------------------------------------
{sample_original.to_string()}

SHAP FEATURE CONTRIBUTIONS
----------------------------------------
"""

contribution_df = pd.DataFrame({
    "Feature": feature_names,
    "SHAP Value": sample_shap_values
})

contribution_df["Absolute SHAP"] = (
    contribution_df["SHAP Value"].abs()
)

contribution_df = contribution_df.sort_values(
    by="Absolute SHAP",
    ascending=False
)

sample_report += contribution_df[
    ["Feature", "SHAP Value"]
].to_string(index=False)

with open(
    OUTPUT_DIR / "individual_machine_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(sample_report)


# ==================================================
# 13. TEST PERFORMANCE AT SELECTED THRESHOLD
# ==================================================

print("\nCalculating final test performance...")

test_probabilities = final_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= decision_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

performance_report = f"""
INDUSTRIALGUARD AI
MODEL PERFORMANCE SUMMARY
========================================

Decision Threshold: {decision_threshold:.2f}

Precision: {precision:.4f}
Recall: {recall:.4f}
F1 Score: {f1:.4f}

CONFUSION MATRIX
----------------------------------------
True Negatives: {tn}
False Positives: {fp}
False Negatives: {fn}
True Positives: {tp}

NOTE:
SHAP values explain model output contributions.
They do not establish causation.
The AI4I dataset is synthetic and external
validation is required before industrial deployment.
"""

with open(
    OUTPUT_DIR / "model_performance_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(performance_report)


# ==================================================
# 14. FINAL OUTPUT
# ==================================================

print("\n========================================")
print("MODEL EXPLAINABILITY COMPLETED")
print("========================================")

print("\nGenerated Files:")

for output_file in sorted(OUTPUT_DIR.iterdir()):
    if output_file.is_file():
        print(output_file.name)

print("\nAll explainability reports saved successfully!")
