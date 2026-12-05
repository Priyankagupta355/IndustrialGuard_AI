
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st
import plotly.express as px
import joblib

from dashboard_pages.Machine_Health import render_machine_health
from dashboard_pages.Failure_Prediction import render_failure_prediction
from dashboard_pages.Maintenance_Alerts import render_maintenance_alerts
from dashboard_pages.Model_Insights import render_model_insights

# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATABASE_FILE = PROJECT_ROOT / "database" / "machine_monitoring.db"

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "machine_failure_feature_engineered.csv"
)

MODEL_FILE = PROJECT_ROOT / "models" / "best_model.pkl"

THRESHOLD_FILE = PROJECT_ROOT / "models" / "decision_threshold.txt"


# ==========================================================
# 2. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="IndustrialGuard AI",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 3. CUSTOM CSS
# ==========================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0B1120;
        color: #E5E7EB;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263247;
    }

    [data-testid="stMetric"] {
        background-color: #172235;
        border: 1px solid #263247;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #9CA3AF;
    }

    [data-testid="stMetricValue"] {
        color: #F9FAFB;
    }

    h1, h2, h3 {
        color: #F9FAFB;
    }

    .subtitle {
        color: #9CA3AF;
        font-size: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# 4. LOAD DATA
# ==========================================================

@st.cache_data
def load_data():

    if DATABASE_FILE.exists():

        connection = sqlite3.connect(DATABASE_FILE)

        try:
            data = pd.read_sql_query(
                "SELECT * FROM machine_sensor_data",
                connection
            )
        finally:
            connection.close()

        return data

    elif DATA_FILE.exists():

        return pd.read_csv(DATA_FILE)

    return pd.DataFrame()


df = load_data()


# ==========================================================
# 5. LOAD ML MODEL
# ==========================================================

@st.cache_resource
def load_model():

    if MODEL_FILE.exists():
        return joblib.load(MODEL_FILE)

    return None


model = load_model()


# ==========================================================
# 6. LOAD DECISION THRESHOLD
# ==========================================================

def get_threshold():

    if THRESHOLD_FILE.exists():

        try:
            return float(
                THRESHOLD_FILE.read_text(encoding="utf-8").strip()
            )
        except ValueError:
            return 0.50

    return 0.50


decision_threshold = get_threshold()


# ==========================================================
# 7. VALIDATE DATA
# ==========================================================

if df.empty:

    st.error(
        "Dataset not found. Please check your database or processed CSV."
    )

    st.stop()


required_columns = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "Temperature Difference [K]",
    "Mechanical Power [W]"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(f"Missing columns: {missing_columns}")

    st.stop()


df["Machine failure"] = df["Machine failure"].astype(int)


# ==========================================================
# 8. SIDEBAR NAVIGATION
# ==========================================================

with st.sidebar:

    st.markdown("# 🏭 IndustrialGuard AI")

    st.caption("Predictive Maintenance System")

    st.divider()

    st.markdown("### Navigation")

    selected_page = st.radio(
        "Select Dashboard",
        [
            "Overview",
            "Machine Health",
            "Failure Prediction",
            "Maintenance Alerts",
            "Model Insights"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### System Information")

    st.write("**Dataset:** AI4I 2020")

    st.write(f"**Total Records:** {len(df):,}")

    st.write(
        f"**Decision Threshold:** {decision_threshold:.2f}"
    )

    if model is not None:
        st.success("ML Model Loaded")
    else:
        st.warning("ML Model Not Found")

    st.divider()

    st.caption("IndustrialGuard AI | 2026")


# ==========================================================
# 9. COMMON CHART DESIGN
# ==========================================================

def style_chart(fig, height=350):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(color="#E5E7EB"),
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        )
    )

    return fig


# ==========================================================
# 10. OVERVIEW PAGE
# ==========================================================

if selected_page == "Overview":

    st.title("Industrial Monitoring Overview")

    st.markdown(
        '<p class="subtitle">'
        'Machine monitoring and predictive maintenance analytics'
        '</p>',
        unsafe_allow_html=True
    )

    st.divider()

    # KPI calculations

    total_machines = len(df)

    failed_machines = int(
        df["Machine failure"].sum()
    )

    normal_machines = total_machines - failed_machines

    failure_rate = (
        failed_machines / total_machines * 100
    )

    avg_tool_wear = df["Tool wear [min]"].mean()

    avg_temperature = df["Air temperature [K]"].mean()

    avg_torque = df["Torque [Nm]"].mean()

    # KPI cards

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Machine Records",
        f"{total_machines:,}"
    )

    col2.metric(
        "Normal Records",
        f"{normal_machines:,}"
    )

    col3.metric(
        "Failure Records",
        f"{failed_machines:,}"
    )

    col4.metric(
        "Failure Rate",
        f"{failure_rate:.2f}%"
    )

    st.divider()

    # Machine status distribution

    left_col, right_col = st.columns(2)

    with left_col:

        st.subheader("Machine Status Distribution")

        status_df = pd.DataFrame({
            "Status": ["Normal", "Failed"],
            "Count": [
                normal_machines,
                failed_machines
            ]
        })

        fig_status = px.pie(
            status_df,
            names="Status",
            values="Count",
            hole=0.65,
            title="Normal vs Failed Machines"
        )

        fig_status.update_traces(
            textinfo="label+percent"
        )

        st.plotly_chart(
            style_chart(fig_status),
            use_container_width=True
        )

    # Machine type distribution

    with right_col:

        st.subheader("Machine Type Distribution")

        type_df = (
            df["Type"]
            .value_counts()
            .reset_index()
        )

        type_df.columns = ["Machine Type", "Count"]

        fig_type = px.bar(
            type_df,
            x="Machine Type",
            y="Count",
            text="Count",
            title="Records by Machine Type"
        )

        fig_type.update_traces(
            textposition="outside"
        )

        st.plotly_chart(
            style_chart(fig_type),
            use_container_width=True
        )

    st.divider()

    # Failure rate by type

    st.subheader("Failure Rate by Machine Type")

    failure_by_type = (
        df.groupby("Type")["Machine failure"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    failure_by_type.columns = [
        "Machine Type",
        "Total Records",
        "Failed Records",
        "Failure Rate"
    ]

    failure_by_type["Failure Rate"] *= 100

    fig_failure = px.bar(
        failure_by_type,
        x="Machine Type",
        y="Failure Rate",
        color="Machine Type",
        text_auto=".2f",
        title="Failure Rate (%)"
    )

    st.plotly_chart(
        style_chart(fig_failure),
        use_container_width=True
    )

    st.dataframe(
        failure_by_type.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Sensor KPIs

    st.subheader("Sensor Performance")

    sensor1, sensor2, sensor3 = st.columns(3)

    sensor1.metric(
        "Average Tool Wear",
        f"{avg_tool_wear:.2f} min"
    )

    sensor2.metric(
        "Average Air Temperature",
        f"{avg_temperature:.2f} K"
    )

    sensor3.metric(
        "Average Torque",
        f"{avg_torque:.2f} Nm"
    )

    # Sensor comparison

    comparison = (
        df.groupby("Machine failure")[
            [
                "Torque [Nm]",
                "Tool wear [min]",
                "Rotational speed [rpm]"
            ]
        ]
        .mean()
        .reset_index()
    )

    comparison["Machine Status"] = (
        comparison["Machine failure"]
        .map({0: "Normal", 1: "Failed"})
    )

    melted = comparison.melt(
        id_vars="Machine Status",
        var_name="Sensor",
        value_name="Average Reading"
    )

    fig_sensor = px.bar(
        melted,
        x="Sensor",
        y="Average Reading",
        color="Machine Status",
        barmode="group",
        title="Normal vs Failed Sensor Readings"
    )

    st.plotly_chart(
        style_chart(fig_sensor, 400),
        use_container_width=True
    )

    st.divider()

    # Dataset preview

    st.subheader("Machine Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Dataset CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="industrialguard_machine_data.csv",
        mime="text/csv"
    )


# ==========================================================
# 11. MACHINE HEALTH PAGE
# ==========================================================

elif selected_page == "Machine Health":

    render_machine_health(df)


# ==========================================================
# 12. FAILURE PREDICTION PAGE
# ==========================================================

elif selected_page == "Failure Prediction":

    render_failure_prediction()

# ==========================================================
# 13. MAINTENANCE ALERTS PAGE
# ==========================================================

elif selected_page == "Maintenance Alerts":

    render_maintenance_alerts(df)

# ==========================================================
# 14. MODEL INSIGHTS PAGE
# ==========================================================

elif selected_page == "Model Insights":

    render_model_insights(df)


# ==========================================================
# 15. FOOTER
# ==========================================================

st.divider()

st.caption(
    "IndustrialGuard AI | Predictive Maintenance & Machine Failure Monitoring"
)
