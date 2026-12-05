# 🏭 IndustrialGuard AI
### Predictive Maintenance & Machine Failure Monitoring System

IndustrialGuard AI is an end-to-end Machine Learning project designed to predict potential machine failures using industrial sensor data. It helps monitor machine health, identify high-risk conditions, analyze operational patterns, and support predictive maintenance decisions.

The project combines **Machine Learning, Data Analysis, SQL, Explainable AI, and Streamlit** into an interactive monitoring dashboard.

---

## 🚀 Project Overview

Unexpected machine failures can lead to production downtime, maintenance expenses, and operational disruptions.

IndustrialGuard AI addresses this challenge by analyzing machine operating conditions and estimating the probability of machine failure using historical sensor data.

The system provides:
- Machine health monitoring
- Machine failure risk prediction
- Maintenance risk alerts
- Exploratory data analysis
- Model performance comparison
- SHAP-based model explainability
- Interactive Streamlit dashboard
- SQL-based business analysis

## 🎯 Key Features

### 1. Machine Health Monitoring
- Analyze industrial machine sensor readings.
- Monitor temperature, torque, rotational speed, and tool wear.
- Explore machine operating conditions through interactive visualizations.

### 2. Failure Prediction
- Predict potential machine failures using trained ML models.
- Generate failure probability scores.
- Classify machine records based on a configurable decision threshold.

### 3. Maintenance Alerts
- Identify machine records with elevated predicted failure risk.
- Prioritize records for further inspection.
- Support data-driven maintenance screening.

### 4. Model Insights & Explainable AI
- Compare multiple machine learning models.
- Analyze feature importance using SHAP.
- Understand which sensor features influence model predictions.

### 5. Interactive Dashboard
- Streamlit-based dashboard.
- Multiple navigation pages.
- Interactive Plotly visualizations.
- Model insights and monitoring reports.

## 📊 Dataset Information

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Source:** UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

| Attribute | Details |
|---|---|
| Total Records | 10,000 |
| Original Features | 14 |
| Machine Types | L, M, H |
| Target Variable | Machine Failure |
| Normal Records | 9,661 |
| Failure Records | 339 |
| Failure Rate | 3.39% |

The dataset contains synthetic industrial sensor data designed to simulate predictive maintenance scenarios.

### Important Features
- Type
- Air Temperature [K]
- Process Temperature [K]
- Rotational Speed [rpm]
- Torque [Nm]
- Tool Wear [min]

### Engineered Features
- Temperature Difference [K]
- Mechanical Power [W] (estimated proxy)

Identifiers and failure-mode labels are excluded from model predictors to reduce data leakage.

## 🤖 Machine Learning Models

The following models were trained and evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

The classification threshold was optimized using validation data to achieve at least 90% recall.

### Final Model Evaluation

**Test Set Performance at Threshold 0.08**

| Metric | Score |
|---|---:|
| Accuracy | 92.45% |
| Precision | 30.14% |
| Recall | 92.65% |
| F1-Score | 45.49% |
| ROC-AUC | 97.47% |
| PR-AUC | 88.71% |
| Specificity | 92.44% |

**Confusion Matrix**

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1,786 | 146 |
| Actual Failure | 5 | 63 |

The selected threshold prioritizes detecting potential failures. This increases recall but also produces false-positive alerts.

## 🔍 SHAP Explainability

SHAP was used to understand the contribution of different features to model predictions.

### Important Features

| Feature | SHAP Importance |
|---|---:|
| Tool Wear | 2.083679 |
| Rotational Speed | 1.367543 |
| Mechanical Power | 1.198383 |
| Torque | 0.994335 |
| Temperature Difference | 0.645425 |

These results help explain which sensor measurements have a stronger influence on model predictions.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Database | SQLite, SQL |
| Dashboard | Streamlit |
| Testing | Pytest |
| Development | Jupyter Notebook, VS Code, Git, GitHub |

## 📁 Project Structure

```text
IndustrialGuard_AI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── config/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── database/
│   ├── schema.sql
│   ├── business_queries.sql
│   └── data_analysis.sql
│
├── notebooks/
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── monitoring/
│
├── models/
│
├── dashboard_pages/
│   ├── Machine_Health.py
│   ├── Failure_Prediction.py
│   ├── Maintenance_Alerts.py
│   └── Model_Insights.py
│
├── reports/
│   ├── eda/
│   ├── models/
│   ├── model_explainability/
│   └── sql/
│
└── tests/
    ├── test_preprocessing.py
    ├── test_model.py
    └── test_database.py
```

## ⚙️ Installation & Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/Priyankagupta355/IndustrialGuard_AI.git
```

### Step 2: Navigate to Project

```bash
cd IndustrialGuard_AI
```

### Step 3: Create Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Dataset and Model Files

Download the AI4I 2020 dataset from the UCI Machine Learning Repository.

Place the dataset and required trained model artifacts in their expected project directories. Large local data and model files may not be included in the GitHub repository.

### Step 7: Run Application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## 🧪 Run Automated Tests

Run the preprocessing tests:

```bash
pytest tests/test_preprocessing.py -v
```

Run the model tests:

```bash
pytest tests/test_model.py -v
```

Run the database tests:

```bash
pytest tests/test_database.py -v
```

## 📈 Project Outcomes

- Developed an end-to-end predictive maintenance workflow.
- Performed data cleaning and exploratory data analysis.
- Engineered additional machine operating features.
- Trained and evaluated multiple classification models.
- Optimized the classification threshold for high failure recall.
- Integrated SQL-based analysis.
- Applied SHAP for model interpretability.
- Built an interactive multi-page Streamlit dashboard.
- Added automated tests for important project components.

## ⚠️ Limitations

- The project uses a synthetic dataset and has not been validated on live industrial machinery.
- Predicted probabilities and risk categories are model estimates, not confirmed machine failures.
- Maintenance alerts are intended for screening and should not replace professional inspection.
- The selected threshold prioritizes recall and can generate false positives.
- The estimated mechanical power feature is a derived proxy, not a directly measured sensor value.

## 🔮 Future Improvements

- Real-time industrial sensor integration.
- IoT-based machine monitoring.
- Live alert notifications.
- Model retraining with real industrial datasets.
- Cloud deployment and monitoring.
- Integration with industrial maintenance management systems.

## 👩‍💻 Author

**Priyanka Gupta**

B.Tech – Artificial Intelligence & Data Science

GitHub: https://github.com/Priyankagupta355

---

⭐ If you find this project useful, consider giving the repository a star.

**IndustrialGuard AI – Turning Industrial Sensor Data into Predictive Maintenance Insights.**
