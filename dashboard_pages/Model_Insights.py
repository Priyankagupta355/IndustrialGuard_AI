
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"

EXPLAINABILITY_DIR = (
    PROJECT_ROOT / "reports" / "model_explainability"
)

SHAP_CSV = (
    EXPLAINABILITY_DIR / "shap_feature_importance.csv"
)

SHAP_PLOT = (
    EXPLAINABILITY_DIR / "shap_feature_importance.png"
)

SHAP_SUMMARY = (
    EXPLAINABILITY_DIR / "shap_summary_plot.png"
)

INDIVIDUAL_PLOT = (
    EXPLAINABILITY_DIR / "individual_machine_explanation.png"
)

PERFORMANCE_REPORT = (
    EXPLAINABILITY_DIR / "model_performance_summary.txt"
)

INDIVIDUAL_REPORT = (
    EXPLAINABILITY_DIR / "individual_machine_report.txt"
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    try:
        return joblib.load(MODEL_PATH)

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


# --------------------------------------------------
# FILE HELPERS
# --------------------------------------------------

def read_text_file(file_path):

    if file_path.exists():

        try:
            return file_path.read_text(
                encoding="utf-8",
                errors="replace"
            )

        except Exception as e:
            st.error(f"Error reading {file_path.name}: {e}")

    return None


def display_image(file_path, caption):

    if file_path.exists():

        try:
            st.image(
                str(file_path),
                caption=caption,
                use_container_width=True
            )

        except Exception as e:
            st.warning(
                f"Unable to display {file_path.name}: {e}"
            )

    else:

        st.warning(
            f"Image not found: {file_path.name}"
        )


def load_shap_importance():

    if not SHAP_CSV.exists():
        return None

    try:

        importance_df = pd.read_csv(SHAP_CSV)

        if importance_df.empty:
            return None

        if len(importance_df.columns) < 2:
            st.warning(
                "SHAP CSV must contain at least two columns."
            )
            return None

        return importance_df

    except Exception as e:

        st.error(
            f"Error loading SHAP feature importance: {e}"
        )

        return None


# --------------------------------------------------
# MAIN PAGE
# --------------------------------------------------

def render_model_insights(df):

    st.title("🧠 Model Insights")

    st.caption(
        "Machine failure prediction model performance "
        "and explainability"
    )

    # --------------------------------------------------
    # MODEL OVERVIEW
    # --------------------------------------------------

    model = load_model()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training Dataset",
        f"{len(df):,}"
    )

    col2.metric(
        "Model",
        "XGBoost"
    )

    col3.metric(
        "Target",
        "Machine Failure"
    )

    st.info(
        "The model was trained on the AI4I 2020 synthetic "
        "predictive maintenance dataset. Results should not "
        "be interpreted as guaranteed real-world performance."
    )

    if model is None:

        st.warning(
            "Model file not found or could not be loaded. "
            "Please check models/best_model.pkl."
        )

    # --------------------------------------------------
    # PERFORMANCE REPORT
    # --------------------------------------------------

    st.divider()

    st.subheader("Model Performance Report")

    performance_text = read_text_file(
        PERFORMANCE_REPORT
    )

    if performance_text:

        st.code(
            performance_text,
            language="text"
        )

    else:

        st.warning(
            "Performance report not found in "
            "reports/model_explainability/"
        )

    # --------------------------------------------------
    # LOAD SHAP DATA
    # --------------------------------------------------

    importance_df = load_shap_importance()

    # --------------------------------------------------
    # SHAP FEATURE IMPORTANCE
    # --------------------------------------------------

    st.divider()

    st.subheader("SHAP Feature Importance")

    if importance_df is not None:

        st.write(
            "Top features influencing model predictions."
        )

        st.dataframe(
            importance_df,
            use_container_width=True,
            hide_index=True
        )

        display_image(
            SHAP_PLOT,
            "SHAP Global Feature Importance"
        )

    else:

        st.warning(
            "SHAP feature importance data is unavailable. "
            "Run src/models/model_explainability.py first."
        )

    # --------------------------------------------------
    # SHAP SUMMARY PLOT
    # --------------------------------------------------

    st.divider()

    st.subheader("SHAP Summary Plot")

    display_image(
        SHAP_SUMMARY,
        "SHAP Summary Plot"
    )

    st.caption(
        "SHAP values explain how model features contribute "
        "to individual predictions. They indicate model "
        "attributions, not causal relationships."
    )

    # --------------------------------------------------
    # INDIVIDUAL MACHINE EXPLANATION
    # --------------------------------------------------

    st.divider()

    st.subheader("Individual Machine Explanation")

    display_image(
        INDIVIDUAL_PLOT,
        "Individual Machine SHAP Explanation"
    )

    individual_text = read_text_file(
        INDIVIDUAL_REPORT
    )

    if individual_text:

        with st.expander(
            "View Individual Machine Report"
        ):

            st.code(
                individual_text,
                language="text"
            )

    else:

        st.warning(
            "Individual machine report not found."
        )

    # --------------------------------------------------
    # FEATURE IMPORTANCE INSIGHT
    # --------------------------------------------------

    st.divider()

    st.subheader("Key Model Findings")

    if importance_df is not None:

        # Identify feature and importance columns
        feature_col = importance_df.columns[0]

        importance_col = importance_df.columns[1]

        # Convert importance values to numeric
        importance_df[importance_col] = pd.to_numeric(
            importance_df[importance_col],
            errors="coerce"
        )

        # Remove invalid values
        ranked = importance_df.dropna(
            subset=[importance_col]
        ).copy()

        if not ranked.empty:

            # Sort by descending importance
            ranked = ranked.sort_values(
                by=importance_col,
                ascending=False
            )

            # Select top 5 features
            top_features = ranked.head(5)

            st.write(
                "Top 5 important features:"
            )

            # IMPORTANT:
            # Use iterrows() instead of itertuples()
            # because column names may contain spaces.

            for index, (_, row) in enumerate(
                top_features.iterrows(),
                start=1
            ):

                feature_name = row[feature_col]

                feature_value = row[importance_col]

                st.write(
                    f"{index}. **{feature_name}** — "
                    f"{float(feature_value):.4f}"
                )

        else:

            st.warning(
                "No valid numerical SHAP importance values found."
            )

    else:

        st.warning(
            "Cannot display key findings because "
            "SHAP feature importance data is unavailable."
        )

    # --------------------------------------------------
    # OPTIONAL FEATURE IMPORTANCE CHART
    # --------------------------------------------------

    if importance_df is not None:

        if not ranked.empty:

            st.divider()

            st.subheader(
                "Top 5 Feature Importance Visualization"
            )

            chart_df = ranked.head(5).copy()

            chart_df = chart_df.sort_values(
                by=importance_col,
                ascending=True
            )

            fig, ax = plt.subplots(
                figsize=(10, 5)
            )

            ax.barh(
                chart_df[feature_col].astype(str),
                chart_df[importance_col],
                color="#269B83"
            )

            ax.set_xlabel(
                "Mean Absolute SHAP Value"
            )

            ax.set_ylabel(
                "Features"
            )

            ax.set_title(
                "Top 5 Features Influencing Machine Failure Predictions"
            )

            ax.grid(
                axis="x",
                linestyle="--",
                alpha=0.3
            )

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

    # --------------------------------------------------
    # FINAL STATUS
    # --------------------------------------------------

    st.divider()

    st.success(
        "Model Insights page loaded successfully. "
        "Review the performance and explainability reports "
        "before interpreting predictions."
    )
