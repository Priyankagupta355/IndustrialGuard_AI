
from pathlib import Path
import sqlite3
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_FILE = PROJECT_ROOT / "database" / "machine_monitoring.db"

REPORT_DIR = PROJECT_ROOT / "reports" / "sql"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = REPORT_DIR / "sql_analysis_report.txt"


# --------------------------------------------------
# 2. SQL QUERIES
# --------------------------------------------------

QUERIES = {
    "Overall Machine Failure Summary": """
        SELECT
            COUNT(*) AS total_machines,
            SUM("Machine failure") AS failed_machines,
            COUNT(*) - SUM("Machine failure") AS normal_machines,
            ROUND(
                100.0 * SUM("Machine failure") / COUNT(*), 2
            ) AS failure_rate_percentage
        FROM machine_sensor_data
    """,

    "Failure Rate By Machine Type": """
        SELECT
            Type,
            COUNT(*) AS total_machines,
            SUM("Machine failure") AS failed_machines,
            ROUND(
                100.0 * SUM("Machine failure") / COUNT(*), 2
            ) AS failure_rate_percentage
        FROM machine_sensor_data
        GROUP BY Type
        ORDER BY failure_rate_percentage DESC
    """,

    "Normal Vs Failed Sensor Comparison": """
        SELECT
            "Machine failure" AS machine_status,
            COUNT(*) AS total_machines,
            ROUND(AVG("Torque [Nm]"), 2) AS avg_torque,
            ROUND(AVG("Tool wear [min]"), 2) AS avg_tool_wear,
            ROUND(AVG("Rotational speed [rpm]"), 2)
                AS avg_rotation_speed,
            ROUND(AVG("Mechanical Power [W]"), 2)
                AS avg_mechanical_power
        FROM machine_sensor_data
        GROUP BY "Machine failure"
    """,

    "High Tool Wear Analysis": """
        SELECT
            COUNT(*) AS high_tool_wear_machines,
            SUM("Machine failure") AS failed_machines
        FROM machine_sensor_data
        WHERE "Tool wear [min]" >= 200
    """,

    "High Torque Analysis": """
        SELECT
            COUNT(*) AS high_torque_machines,
            SUM("Machine failure") AS failed_machines,
            ROUND(AVG("Torque [Nm]"), 2) AS average_torque
        FROM machine_sensor_data
        WHERE "Torque [Nm]" >= 60
    """,

    "Maintenance Priority Candidates": """
        SELECT
            Type,
            "Air temperature [K]",
            "Process temperature [K]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Machine failure"
        FROM machine_sensor_data
        WHERE "Tool wear [min]" >= 200
           OR "Torque [Nm]" >= 60
        ORDER BY
            "Tool wear [min]" DESC,
            "Torque [Nm]" DESC
        LIMIT 20
    """
}


# --------------------------------------------------
# 3. EXECUTE QUERIES
# --------------------------------------------------

print("\nConnecting to SQLite database...")

if not DB_FILE.exists():
    raise FileNotFoundError(f"Database not found: {DB_FILE}")

report_sections = []

with sqlite3.connect(DB_FILE) as connection:

    for title, query in QUERIES.items():

        print(f"\n{'=' * 55}")
        print(title)
        print("=" * 55)

        result = pd.read_sql_query(query, connection)

        print(result.to_string(index=False))

        report_sections.append(
            f"\n{'=' * 55}\n"
            f"{title}\n"
            f"{'=' * 55}\n"
            f"{result.to_string(index=False)}\n"
        )


# --------------------------------------------------
# 4. SAVE SQL ANALYSIS REPORT
# --------------------------------------------------

with open(REPORT_FILE, "w", encoding="utf-8") as file:

    file.write("INDUSTRIALGUARD AI - SQL ANALYSIS REPORT\n")

    for section in report_sections:
        file.write(section)


# --------------------------------------------------
# 5. FINAL STATUS
# --------------------------------------------------

print("\n" + "=" * 55)
print("SQL ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("\nReport saved at:")
print(REPORT_FILE)
