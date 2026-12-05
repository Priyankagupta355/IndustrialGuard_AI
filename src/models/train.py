
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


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
# 2. LOAD DATASET
# --------------------------------------------------

print("\nLoading feature-engineered dataset...")

df = pd.read_csv(DATA_FILE)

print("Dataset Shape:", df.shape)


# --------------------------------------------------
# 3. DEFINE FEATURES AND TARGET
# --------------------------------------------------

target = "Machine failure"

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

X = df[feature_columns].copy()
y = df[target].copy()

print("\nTotal Features:", len(feature_columns))
print("Target Distribution:")
print(y.value_counts())


# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())


# --------------------------------------------------
# 5. PREPROCESSING PIPELINE
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            categorical_features
        )
    ]
)


# --------------------------------------------------
# 6. DEFINE ML MODELS
# --------------------------------------------------

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = negative_count / positive_count

models = {

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# --------------------------------------------------
# 7. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

results = []
trained_models = {}

print("\n========== MODEL TRAINING STARTED ==========")

for model_name, model in models.items():

    print(f"\nTraining: {model_name}")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)

    # Failure probability
    y_probability = pipeline.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, y_probability
    )

    pr_auc = average_precision_score(
        y_test, y_probability
    )

    cm = confusion_matrix(y_test, y_pred)

    # Store results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc,
        "PR AUC": pr_auc
    })

    trained_models[model_name] = pipeline

    # Save individual model
    model_filename = (
        model_name.lower().replace(" ", "_")
        + ".pkl"
    )

    joblib.dump(
        pipeline,
        MODEL_DIR / model_filename
    )

    print("\nEvaluation Results:")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(roc_auc, 4))
    print("PR AUC   :", round(pr_auc, 4))

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )


# --------------------------------------------------
# 8. COMPARE MODELS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="PR AUC",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(results_df.round(4).to_string(index=False))

results_file = REPORT_DIR / "model_comparison.csv"

results_df.to_csv(
    results_file,
    index=False
)


# --------------------------------------------------
# 9. SELECT BEST MODEL
# --------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

best_model_path = MODEL_DIR / "best_model.pkl"

joblib.dump(best_model, best_model_path)

print("\n========== BEST MODEL ==========")

print("Selected Model:", best_model_name)
print(
    "Best PR AUC:",
    round(results_df.iloc[0]["PR AUC"], 4)
)

print("\nBest Model Saved At:")
print(best_model_path)


# --------------------------------------------------
# 10. SAVE TRAINING SUMMARY
# --------------------------------------------------

summary_file = REPORT_DIR / "training_summary.txt"

with open(summary_file, "w", encoding="utf-8") as file:

    file.write("INDUSTRIALGUARD AI - MODEL TRAINING REPORT\n")

    file.write("\nTraining Records: ")
    file.write(str(len(X_train)))

    file.write("\nTesting Records: ")
    file.write(str(len(X_test)))

    file.write("\nFeatures Used: ")
    file.write(str(feature_columns))

    file.write("\n\nMODEL COMPARISON\n")
    file.write(results_df.round(4).to_string(index=False))

    file.write("\n\nBest Model: ")
    file.write(best_model_name)


print("\nTraining Report Saved:")
print(summary_file)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")
