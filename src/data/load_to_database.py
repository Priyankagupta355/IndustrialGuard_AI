
from pathlib import Path
import sqlite3
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "machine_failure_feature_engineered.csv"
)

DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DB_FILE = DATABASE_DIR / "machine_monitoring.db"


# --------------------------------------------------
# 2. LOAD FEATURE-ENGINEERED DATA
# --------------------------------------------------

print("\nLoading feature-engineered dataset...")

df = pd.read_csv(CSV_FILE)

print("Dataset Shape:", df.shape)


# --------------------------------------------------
# 3. CREATE DATABASE CONNECTION
# --------------------------------------------------

print("\nConnecting to SQLite database...")

connection = sqlite3.connect(DB_FILE)

try:

    # --------------------------------------------------
    # 4. INSERT DATA INTO DATABASE
    # --------------------------------------------------

    df.to_sql(
        name="machine_sensor_data",
        con=connection,
        if_exists="replace",
        index=False
    )

    print("Data inserted successfully.")

    # --------------------------------------------------
    # 5. VERIFY DATABASE RECORDS
    # --------------------------------------------------

    cursor = connection.cursor()

    cursor.execute(
        "SELECT COUNT(*) FROM machine_sensor_data"
    )

    total_records = cursor.fetchone()[0]

    cursor.execute(
        "PRAGMA table_info(machine_sensor_data)"
    )

    columns = cursor.fetchall()

    print("\n========== DATABASE REPORT ==========")

    print("Database Path:", DB_FILE)
    print("Table Name: machine_sensor_data")
    print("Total Records:", total_records)
    print("Total Columns:", len(columns))

    print("\nTable Columns:")

    for column in columns:
        print("-", column[1])

    # --------------------------------------------------
    # 6. SAMPLE SQL QUERY
    # --------------------------------------------------

    print("\nSample SQL Query: Failure Distribution")

    query = """
        SELECT
            "Machine failure",
            COUNT(*) AS total_machines
        FROM machine_sensor_data
        GROUP BY "Machine failure"
    """

    result = pd.read_sql_query(query, connection)

    print(result)

    # --------------------------------------------------
    # 7. FINAL VALIDATION
    # --------------------------------------------------

    if total_records != len(df):
        raise ValueError("Database record count mismatch.")

    print("\nDATABASE INTEGRATION COMPLETED SUCCESSFULLY!")

finally:
    connection.close()
