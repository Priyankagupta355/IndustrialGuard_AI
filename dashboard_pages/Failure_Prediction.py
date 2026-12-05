
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = PROJECT_ROOT / "models" / "best_model.pkl"

THRESHOLD_FILE = (
    PROJECT_ROOT / "models" / "decision_threshold.txt"
)


# ==========================================================
# 2. LOAD MODEL
# ==========================================================

@st.cache_resource
def load_prediction_model():

    if not MODEL_FILE.exists():
        return None

    return joblib.load(MODEL_FILE)


def load_decision_threshold():

    if THRESHOLD_FILE.exists():

        try:
            return float(
                THRESHOLD_FILE.read_text(encoding="utf-8").strip()
            )
        except ValueError:
            return 0.50

    return 0.50


model = load_prediction_model()

decision_threshold = load_decision_threshold()


# ==========================================================
# 3. PAGE DESIGN
# ==========================================================

def render_failure_prediction():

    st.title("AI Machine Failure Prediction")

    st.caption(
        "Predict machine failure risk using sensor readings "
        "and trained XGBoost machine learning model."
    )

    st.divider()

    if model is None:

        st.error(
            "Trained model not found. "
            "Please check models/best_model.pkl"
        )

        return

    st.success("XGBoost Model Loaded Successfully")

    st.info(
        f"Current optimized decision threshold: "
        f"{decision_threshold:.2f}"
    )

    # ------------------------------------------------------
    # 4. SENSOR INPUT FORM
    # ------------------------------------------------------

    st.subheader("Enter Machine Sensor Readings")

    st.write(
        "Enter the sensor measurements to analyze "
        "the machine's failure risk."
    )

    with st.form("machine_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            machine_type = st.selectbox(
                "Machine Type",
                options=["L", "M", "H"],
                help="L = Low, M = Medium, H = High"
            )

            air_temperature = st.number_input(
                "Air Temperature (K)",
                min_value=295.0,
                max_value=305.0,
                value=300.0,
                step=0.1
            )

            process_temperature = st.number_input(
                "Process Temperature (K)",
                min_value=305.0,
                max_value=315.0,
                value=310.0,
                step=0.1
            )

            rotational_speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=1000,
                max_value=3000,
                value=1500,
                step=10
            )

        with col2:

            torque = st.number_input(
                "Torque (Nm)",
                min_value=3.0,
                max_value=80.0,
                value=40.0,
                step=0.5
            )

            tool_wear = st.number_input(
                "Tool Wear (min)",
                min_value=0,
                max_value=300,
                value=100,
                step=1
            )

        submitted = st.form_submit_button(
            "Predict Machine Failure",
            use_container_width=True
        )

    # ------------------------------------------------------
    # 5. PREDICTION
    # ------------------------------------------------------

    if submitted:

        # Feature engineering must match training pipeline

        temperature_difference = (
            process_temperature - air_temperature
        )

        mechanical_power = (
            torque
            * rotational_speed
            * (2 * np.pi / 60)
        )

        # Create input DataFrame with exact training columns

        input_data = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature [K]": air_temperature,
            "Process temperature [K]": process_temperature,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
            "Temperature Difference [K]": temperature_difference,
            "Mechanical Power [W]": mechanical_power
        }])

        # --------------------------------------------------
        # 6. MODEL PREDICTION
        # --------------------------------------------------

        try:

            failure_probability = float(
                model.predict_proba(input_data)[0, 1]
            )

            prediction = int(
                failure_probability >= decision_threshold
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            return

        st.divider()

        st.subheader("Prediction Results")

        # --------------------------------------------------
        # 7. RESULT STATUS
        # --------------------------------------------------

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Failure Probability",
                f"{failure_probability * 100:.2f}%"
            )

        with result_col2:

            st.metric(
                "Decision Threshold",
                f"{decision_threshold * 100:.2f}%"
            )

        if prediction == 1:

            st.error(
                "HIGH FAILURE RISK DETECTED"
            )

            st.warning(
                "The model classifies this machine as "
                "a potential failure case. Consider inspection."
            )

        else:

            st.success(
                "MACHINE CLASSIFIED AS NORMAL"
            )

            st.info(
                "The predicted failure probability is below "
                "the configured decision threshold."
            )

        # --------------------------------------------------
        # 8. PROBABILITY GAUGE
        # --------------------------------------------------

        st.subheader("Failure Probability Gauge")

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=failure_probability * 100,
                number={"suffix": "%"},
                title={
                    "text": "Predicted Failure Probability"
                },
                gauge={
                    "axis": {
                        "range": [0, 100]
                    },
                    "bar": {
                        "color": "#F59E0B"
                    },
                    "steps": [
                        {
                            "range": [
                                0,
                                decision_threshold * 100
                            ],
                            "color": "#166534"
                        },
                        {
                            "range": [
                                decision_threshold * 100,
                                100
                            ],
                            "color": "#7F1D1D"
                        }
                    ],
                    "threshold": {
                        "line": {
                            "color": "white",
                            "width": 4
                        },
                        "thickness": 0.8,
                        "value": decision_threshold * 100
                    }
                }
            )
        )

        gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111827",
            font={"color": "#FFFFFF"},
            height=350
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

        # --------------------------------------------------
        # 9. SENSOR INPUT SUMMARY
        # --------------------------------------------------

        st.subheader("Machine Sensor Summary")

        summary = input_data.T.reset_index()

        summary.columns = [
            "Sensor",
            "Input Value"
        ]

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # 10. DOWNLOAD PREDICTION REPORT
        # --------------------------------------------------

        report = f"""
INDUSTRIALGUARD AI
MACHINE FAILURE PREDICTION REPORT
========================================

MACHINE INPUTS
----------------------------------------
Machine Type: {machine_type}
Air Temperature: {air_temperature} K
Process Temperature: {process_temperature} K
Rotational Speed: {rotational_speed} rpm
Torque: {torque} Nm
Tool Wear: {tool_wear} min

DERIVED FEATURES
----------------------------------------
Temperature Difference: {temperature_difference:.2f} K
Mechanical Power: {mechanical_power:.2f} W

PREDICTION RESULTS
----------------------------------------
Failure Probability: {failure_probability:.4f}
Decision Threshold: {decision_threshold:.2f}
Prediction: {"FAILURE RISK" if prediction == 1 else "NORMAL"}

MODEL
----------------------------------------
XGBoost Pipeline

NOTE:
This is a model-based risk estimate, not a confirmed
machine diagnosis. AI4I 2020 is a synthetic dataset.
Real industrial deployment requires external validation.
"""

        st.download_button(
            label="Download Prediction Report",
            data=report,
            file_name="machine_failure_prediction.txt",
            mime="text/plain",
            use_container_width=True
        )

        st.caption(
            "Prediction is based on the trained model and "
            "its configured decision threshold."
        )


# ==========================================================
# 11. PAGE ENTRY POINT
# ==========================================================

render_failure_prediction()
