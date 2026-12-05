
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import joblib


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "decision_threshold.txt"


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def load_threshold():
    if not THRESHOLD_PATH.exists():
        return 0.08

    try:
        return float(THRESHOLD_PATH.read_text().strip())
    except (ValueError, OSError):
        return 0.08


# --------------------------------------------------
# FEATURE PREPARATION
# --------------------------------------------------

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature Difference [K]",
    "Mechanical Power [W]",
]


def prepare_features(df):
    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    features = df[FEATURE_COLUMNS].copy()

    features["Temperature Difference [K]"] = (
        features["Process temperature [K]"]
        - features["Air temperature [K]"]
    )

    features["Mechanical Power [W]"] = (
        features["Torque [Nm]"]
        * features["Rotational speed [rpm]"]
        * (2 * np.pi / 60)
    )

    return features


# --------------------------------------------------
# RISK CLASSIFICATION
# --------------------------------------------------

def classify_risk(probability, threshold):
    if probability >= threshold:
        return "High Risk"

    elif probability >= threshold / 2:
        return "Watch"

    return "Low Risk"


# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------

def render_maintenance_alerts(df):

    st.title("🚨 Maintenance Alerts")
    st.caption(
        "Model-based machine failure risk screening"
    )

    st.info(
        "These are model-estimated risk scores from historical "
        "sensor records. They are not confirmed future failures "
        "or validated maintenance instructions."
    )

    try:
        model = load_model()
        threshold = load_threshold()

        features = prepare_features(df)

        # Predict failure probability
        probabilities = model.predict_proba(features)[:, 1]

        alerts = pd.DataFrame({
            "Record ID": range(1, len(df) + 1),
            "Machine Type": features["Type"].values,
            "Failure Risk (%)": probabilities * 100,
            "Torque [Nm]": features["Torque [Nm]"].values,
            "Tool Wear [min]": features["Tool wear [min]"].values,
            "Rotational Speed [rpm]": (
                features["Rotational speed [rpm]"].values
            ),
        })

        alerts["Risk Status"] = [
            classify_risk(probability, threshold)
            for probability in probabilities
        ]

        alerts = alerts.sort_values(
            by="Failure Risk (%)",
            ascending=False
        ).reset_index(drop=True)

        # --------------------------------------------------
        # FILTERS
        # --------------------------------------------------

        st.subheader("Alert Filters")

        col1, col2 = st.columns(2)

        with col1:
            selected_risk = st.selectbox(
                "Risk Category",
                ["All", "High Risk", "Watch", "Low Risk"]
            )

        with col2:
            selected_type = st.selectbox(
                "Machine Type",
                ["All"] + sorted(
                    alerts["Machine Type"].dropna().unique().tolist()
                )
            )

        filtered = alerts.copy()

        if selected_risk != "All":
            filtered = filtered[
                filtered["Risk Status"] == selected_risk
            ]

        if selected_type != "All":
            filtered = filtered[
                filtered["Machine Type"] == selected_type
            ]

        # --------------------------------------------------
        # KPI METRICS
        # --------------------------------------------------

        high_risk_count = int(
            (alerts["Risk Status"] == "High Risk").sum()
        )

        watch_count = int(
            (alerts["Risk Status"] == "Watch").sum()
        )

        low_risk_count = int(
            (alerts["Risk Status"] == "Low Risk").sum()
        )

        avg_risk = alerts["Failure Risk (%)"].mean()

        st.divider()
        st.subheader("Alert Summary")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("High Risk Records", high_risk_count)
        c2.metric("Watch Records", watch_count)
        c3.metric("Low Risk Records", low_risk_count)
        c4.metric("Average Risk", f"{avg_risk:.2f}%")

        st.caption(
            f"High Risk threshold: {threshold:.2f} "
            f"({threshold * 100:.0f}%)"
        )

        # --------------------------------------------------
        # RISK DISTRIBUTION
        # --------------------------------------------------

        st.divider()
        st.subheader("Risk Distribution")

        risk_counts = (
            alerts["Risk Status"]
            .value_counts()
            .reindex(
                ["High Risk", "Watch", "Low Risk"],
                fill_value=0
            )
        )

        chart_data = risk_counts.reset_index()
        chart_data.columns = ["Risk Category", "Records"]

        st.bar_chart(
            chart_data,
            x="Risk Category",
            y="Records"
        )

        # --------------------------------------------------
        # ALERT TABLE
        # --------------------------------------------------

        st.divider()
        st.subheader("Machine Risk Queue")

        st.write(
            f"Showing {len(filtered):,} records "
            f"out of {len(alerts):,}."
        )

        display_data = filtered.copy()
        display_data["Failure Risk (%)"] = (
            display_data["Failure Risk (%)"].round(2)
        )

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # TOP HIGH RISK RECORDS
        # --------------------------------------------------

        st.divider()
        st.subheader("Top 10 Highest-Risk Records")

        top_records = alerts.head(10).copy()
        top_records["Failure Risk (%)"] = (
            top_records["Failure Risk (%)"].round(2)
        )

        st.dataframe(
            top_records,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # DOWNLOAD REPORT
        # --------------------------------------------------

        csv_data = filtered.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Filtered Alerts CSV",
            data=csv_data,
            file_name="industrialguard_maintenance_alerts.csv",
            mime="text/csv"
        )

    except Exception as error:
        st.error(f"Unable to generate maintenance alerts: {error}")


