
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "machine_failure_feature_engineered.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading feature-engineered dataset...")

df = pd.read_csv(DATA_FILE)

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

print("Dataset Shape:", df.shape)
print("Total Records:", len(df))


# --------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

print("\nCreating 60-20-20 data split...")

# First: 80% temporary data, 20% final test data
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second: 60% training, 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    stratify=y_temp,
    random_state=42
)

print("\nData Split Summary:")
print("Training Records:", len(X_train))
print("Validation Records:", len(X_val))
print("Testing Records:", len(X_test))

print("\nFailure Records:")
print("Training:", int(y_train.sum()))
print("Validation:", int(y_val.sum()))
print("Testing:", int(y_test.sum()))


# --------------------------------------------------
# 4. CREATE MODEL PIPELINE
# --------------------------------------------------

def create_model_pipeline(training_labels):

    numeric_transformer = StandardScaler()

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        drop="first"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features)
        ]
    )

    negative_count = int((training_labels == 0).sum())
    positive_count = int((training_labels == 1).sum())

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negative_count / positive_count,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    return pipeline


# --------------------------------------------------
# 5. TRAIN ON TRAINING DATA ONLY
# --------------------------------------------------

print("\nTraining XGBoost model...")

model = create_model_pipeline(y_train)

model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 6. THRESHOLD OPTIMIZATION ON VALIDATION DATA
# --------------------------------------------------

print("\nOptimizing decision threshold...")

validation_probabilities = model.predict_proba(X_val)[:, 1]

threshold_results = []

threshold_values = np.arange(0.05, 0.951, 0.01)

for threshold in threshold_values:

    predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Specificity": specificity,
        "False Positives": int(fp),
        "False Negatives": int(fn)
    })


threshold_df = pd.DataFrame(threshold_results)

# Business-oriented selection:
# First prefer thresholds with at least 90% recall.
eligible_thresholds = threshold_df[
    threshold_df["Recall"] >= 0.90
]

if not eligible_thresholds.empty:

    best_row = eligible_thresholds.sort_values(
        by=["Precision", "F1 Score", "Threshold"],
        ascending=[False, False, False]
    ).iloc[0]

    selection_rule = (
        "Highest precision among thresholds with validation recall >= 0.90"
    )

else:

    best_row = threshold_df.sort_values(
        by=["Recall", "Precision", "Threshold"],
        ascending=[False, False, False]
    ).iloc[0]

    selection_rule = (
        "90% validation recall was not reached; "
        "selected highest recall, then precision"
    )


best_threshold = float(best_row["Threshold"])

print("\nThreshold Optimization Results:")
print(threshold_df[
    threshold_df["Threshold"].round(2).isin([0.20, 0.30, 0.40, 0.50, 0.60, 0.70])
].round(4).to_string(index=False))

print("\nSelected Threshold:", best_threshold)
print("Selection Rule:", selection_rule)


# Save all threshold results
threshold_df.to_csv(
    REPORT_DIR / "threshold_comparison.csv",
    index=False
)


# --------------------------------------------------
# 7. RETRAIN FINAL MODEL ON TRAIN + VALIDATION
# --------------------------------------------------

print("\nRetraining final model on 80% data...")

X_train_validation = pd.concat(
    [X_train, X_val],
    axis=0
)

y_train_validation = pd.concat(
    [y_train, y_val],
    axis=0
)

final_model = create_model_pipeline(y_train_validation)

final_model.fit(
    X_train_validation,
    y_train_validation
)

print("Final model training completed!")


# --------------------------------------------------
# 8. FINAL EVALUATION ON UNTOUCHED TEST DATA
# --------------------------------------------------

print("\nEvaluating on untouched test data...")

test_probabilities = final_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

accuracy = accuracy_score(y_test, test_predictions)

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

roc_auc = roc_auc_score(
    y_test,
    test_probabilities
)

pr_auc = average_precision_score(
    y_test,
    test_probabilities
)

specificity = tn / (tn + fp) if (tn + fp) > 0 else 0


# --------------------------------------------------
# 9. SAVE FINAL MODEL AND THRESHOLD
# --------------------------------------------------

joblib.dump(
    final_model,
    MODEL_DIR / "best_model.pkl"
)

with open(
    MODEL_DIR / "decision_threshold.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(str(best_threshold))


# --------------------------------------------------
# 10. GENERATE FINAL REPORT
# --------------------------------------------------

report = f"""
INDUSTRIALGUARD AI
THRESHOLD OPTIMIZATION REPORT
========================================

DATA SPLIT
----------------------------------------
Training Records: {len(X_train)}
Validation Records: {len(X_val)}
Testing Records: {len(X_test)}

Training + Validation Records: {len(X_train_validation)}

THRESHOLD SELECTION
----------------------------------------
Selected Threshold: {best_threshold:.2f}
Selection Rule: {selection_rule}

Validation Precision: {best_row['Precision']:.4f}
Validation Recall: {best_row['Recall']:.4f}
Validation F1 Score: {best_row['F1 Score']:.4f}

FINAL TEST PERFORMANCE
----------------------------------------
Accuracy: {accuracy:.4f}
Precision: {precision:.4f}
Recall: {recall:.4f}
F1 Score: {f1:.4f}
ROC-AUC: {roc_auc:.4f}
PR-AUC: {pr_auc:.4f}
Specificity: {specificity:.4f}

CONFUSION MATRIX
----------------------------------------
True Negatives: {tn}
False Positives: {fp}
False Negatives: {fn}
True Positives: {tp}

BUSINESS INTERPRETATION
----------------------------------------
Machines correctly identified as normal: {tn}
Machines incorrectly flagged for maintenance: {fp}
Failed machines missed by the model: {fn}
Failed machines correctly detected: {tp}

NOTE:
The selected threshold was chosen using validation data.
The final test set was not used for threshold selection.

The AI4I 2020 dataset is synthetic.
These results do not guarantee real-world industrial performance.
External validation is required before deployment.
"""

report_path = REPORT_DIR / "threshold_optimization_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report)


# --------------------------------------------------
# 11. FINAL OUTPUT
# --------------------------------------------------

print("\n========================================")
print("FINAL TEST PERFORMANCE")
print("========================================")

print(f"Selected Threshold: {best_threshold:.2f}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")
print(f"Specificity: {specificity:.4f}")

print("\nConfusion Matrix:")
print(f"True Negatives: {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives: {tp}")

print("\nSaved Files:")
print("Final Model:", MODEL_DIR / "best_model.pkl")
print("Threshold:", MODEL_DIR / "decision_threshold.txt")
print("Threshold Comparison:", REPORT_DIR / "threshold_comparison.csv")
print("Final Report:", report_path)

print("\nTHRESHOLD OPTIMIZATION COMPLETED SUCCESSFULLY!")
