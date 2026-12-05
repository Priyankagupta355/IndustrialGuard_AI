
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ==========================================================
# 1. MACHINE HEALTH PAGE
# ==========================================================

def render_machine_health(df):

    st.title("Machine Health Monitoring")

    st.caption(
        "Monitor sensor readings, machine conditions "
        "and failure patterns."
    )

    st.divider()

    # ------------------------------------------------------
    # 2. DATA VALIDATION
    # ------------------------------------------------------

    required_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing columns: {missing_columns}")
        return

    data = df.copy()

    data["Machine failure"] = (
        data["Machine failure"].astype(int)
    )

    # Create readable status
    data["Machine Status"] = (
        data["Machine failure"]
        .map({0: "Normal", 1: "Failed"})
    )

    # Sample IDs because the processed dataset
    # does not contain original UDI identifiers.
    data["Machine Record ID"] = [
        f"M-{i:05d}" for i in range(1, len(data) + 1)
    ]

    # ------------------------------------------------------
    # 3. FILTERS
    # ------------------------------------------------------

    st.subheader("Machine Filters")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        selected_types = st.multiselect(
            "Select Machine Type",
            options=sorted(data["Type"].unique()),
            default=sorted(data["Type"].unique())
        )

    with filter_col2:

        selected_status = st.multiselect(
            "Select Machine Status",
            options=["Normal", "Failed"],
            default=["Normal", "Failed"]
        )

    filtered_data = data[
        data["Type"].isin(selected_types)
        & data["Machine Status"].isin(selected_status)
    ].copy()

    if filtered_data.empty:
        st.warning("No machine records match the selected filters.")
        return

    st.caption(
        f"Showing {len(filtered_data):,} machine records"
    )

    st.divider()

    # ------------------------------------------------------
    # 4. MACHINE HEALTH KPIs
    # ------------------------------------------------------

    total_records = len(filtered_data)

    failed_records = int(
        filtered_data["Machine failure"].sum()
    )

    normal_records = total_records - failed_records

    failure_rate = (
        failed_records / total_records * 100
    )

    avg_tool_wear = filtered_data[
        "Tool wear [min]"
    ].mean()

    avg_torque = filtered_data[
        "Torque [Nm]"
    ].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Normal Records",
        f"{normal_records:,}"
    )

    col3.metric(
        "Failed Records",
        f"{failed_records:,}"
    )

    col4.metric(
        "Failure Rate",
        f"{failure_rate:.2f}%"
    )

    st.divider()

    # ------------------------------------------------------
    # 5. SENSOR DISTRIBUTION
    # ------------------------------------------------------

    st.subheader("Sensor Reading Distribution")

    sensor_options = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    selected_sensor = st.selectbox(
        "Choose Sensor",
        sensor_options
    )

    fig_distribution = px.histogram(
        filtered_data,
        x=selected_sensor,
        color="Machine Status",
        nbins=35,
        marginal="box",
        barmode="overlay",
        opacity=0.75,
        title=f"{selected_sensor} Distribution"
    )

    fig_distribution.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        height=420
    )

    st.plotly_chart(
        fig_distribution,
        use_container_width=True
    )

    st.divider()

    # ------------------------------------------------------
    # 6. SENSOR COMPARISON
    # ------------------------------------------------------

    st.subheader("Normal vs Failed Machine Sensors")

    sensor_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    comparison = (
        filtered_data.groupby("Machine Status")[
            sensor_columns
        ]
        .mean()
        .reset_index()
    )

    melted_data = comparison.melt(
        id_vars="Machine Status",
        var_name="Sensor",
        value_name="Average Reading"
    )

    fig_comparison = px.bar(
        melted_data,
        x="Sensor",
        y="Average Reading",
        color="Machine Status",
        barmode="group",
        title="Average Sensor Values by Machine Status"
    )

    fig_comparison.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        height=420,
        xaxis_tickangle=-20
    )

    st.plotly_chart(
        fig_comparison,
        use_container_width=True
    )

    st.divider()

    # ------------------------------------------------------
    # 7. TORQUE VS TOOL WEAR
    # ------------------------------------------------------

    st.subheader("Mechanical Condition Analysis")

    fig_scatter = px.scatter(
        filtered_data,
        x="Tool wear [min]",
        y="Torque [Nm]",
        color="Machine Status",
        symbol="Type",
        hover_data=[
            "Machine Record ID",
            "Rotational speed [rpm]"
        ],
        title="Torque vs Tool Wear"
    )

    fig_scatter.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        height=450
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )

    st.divider()

    # ------------------------------------------------------
    # 8. MACHINE RECORD TABLE
    # ------------------------------------------------------

    st.subheader("Machine Records")

    display_columns = [
        "Machine Record ID",
        "Type",
        "Machine Status",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    st.dataframe(
        filtered_data[display_columns],
        use_container_width=True,
        hide_index=True
    )

    # ------------------------------------------------------
    # 9. DOWNLOAD FILTERED DATA
    # ------------------------------------------------------

    csv_data = filtered_data[
        display_columns
    ].to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Machine Health Report",
        data=csv_data,
        file_name="machine_health_report.csv",
        mime="text/csv"
    )

    st.success(
        "Machine Health Analysis Loaded Successfully!"
    )
