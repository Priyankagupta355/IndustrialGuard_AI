
-- ==========================================
-- INDUSTRIALGUARD AI
-- BUSINESS ANALYSIS QUERIES
-- ==========================================


-- 1. OVERALL MACHINE FAILURE SUMMARY

SELECT
    COUNT(*) AS total_machines,
    SUM("Machine failure") AS failed_machines,
    COUNT(*) - SUM("Machine failure") AS normal_machines,
    ROUND(
        100.0 * SUM("Machine failure") / COUNT(*), 2
    ) AS failure_rate_percentage
FROM machine_sensor_data;


-- 2. FAILURE RATE BY MACHINE TYPE

SELECT
    Type,
    COUNT(*) AS total_machines,
    SUM("Machine failure") AS failed_machines,
    ROUND(
        100.0 * SUM("Machine failure") / COUNT(*), 2
    ) AS failure_rate_percentage
FROM machine_sensor_data
GROUP BY Type
ORDER BY failure_rate_percentage DESC;


-- 3. SENSOR COMPARISON: NORMAL VS FAILED

SELECT
    "Machine failure" AS machine_status,
    COUNT(*) AS total_machines,
    ROUND(AVG("Torque [Nm]"), 2) AS avg_torque,
    ROUND(AVG("Tool wear [min]"), 2) AS avg_tool_wear,
    ROUND(AVG("Rotational speed [rpm]"), 2) AS avg_rotation_speed,
    ROUND(AVG("Mechanical Power [W]"), 2) AS avg_mechanical_power
FROM machine_sensor_data
GROUP BY "Machine failure";


-- 4. HIGH TOOL WEAR ANALYSIS

SELECT
    COUNT(*) AS high_tool_wear_machines,
    SUM("Machine failure") AS failed_machines
FROM machine_sensor_data
WHERE "Tool wear [min]" >= 200;


-- 5. HIGH TORQUE MACHINES

SELECT
    COUNT(*) AS high_torque_machines,
    SUM("Machine failure") AS failed_machines,
    ROUND(AVG("Torque [Nm]"), 2) AS average_torque
FROM machine_sensor_data
WHERE "Torque [Nm]" >= 60;


-- 6. MAINTENANCE PRIORITY CANDIDATES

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
LIMIT 20;
