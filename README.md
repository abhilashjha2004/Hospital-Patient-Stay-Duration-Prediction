# Patient Stay Duration Prediction and Machine Learning Model Comparison using Apache Spark

**Course:** INT315 Cluster Computing  
**Technology:** Apache Spark MLlib & PySpark  
**Interface:** Streamlit Interactive Web Application  

---

## 1. Project Overview & Problem Statement

Predicting the duration of hospital stay (**Length of Stay — LOS**) is a fundamental clinical resource management challenge in healthcare operations. Accurate estimations assist hospital administration in bed allocation, staffing planning, and financial resource optimization.

In this project, we process a clinical dataset of **100,000 patient admission records** using **Apache Spark MLlib**. We clean the dataset, eliminate target leakage, construct a scalable feature engineering pipeline, train four regression models, compare their performance on unseen test data, and deploy an interactive **Streamlit dashboard** for sample inference.

> **Academic Notice:** This software is an academic demonstration developed for INT315 Cluster Computing. The predictions represent statistical approximations from historical data and must not be used for clinical triage, medical diagnosis, or hospital discharge decisions.

---

## 2. Technologies Used

- **Apache Spark (PySpark 4.3.0 & Spark MLlib):** Distributed in-memory data processing, feature engineering, and model training.
- **Spark ML Pipelines:** Standardized, leakage-free transformers (`Imputer`, `StringIndexer`, `OneHotEncoder`, `VectorAssembler`).
- **Python (3.14):** Core programming language.
- **Streamlit:** Interactive web interface for model comparison and patient stay prediction.
- **Plotly & Seaborn / Matplotlib:** Diagnostic and evaluation visualizations.
- **Pandas:** Used strictly for small tabular summaries and sample predictions.

---

## 3. Dataset Description

The dataset (`LengthOfStay.csv`) contains **100,000 patient records** with **28 columns**:

- **Target Variable:** `lengthofstay` (Integer days: range 1 to 17 days, mean ~4.0 days).
- **Patient Identifiers & Leakage Removed:**
  - `eid`: Encounter ID (arbitrary identifier).
  - `vdate`: Visit date.
  - `discharged`: Discharge date (**Critical target leakage**: known only after the patient is discharged!).
- **Demographics & Facility:** `gender` (F/M), `facid` (Facility A–E), `rcount` (Prior readmissions: 0–5+).
- **Clinical Vitals & Labs:** `hematocrit`, `neutrophils`, `sodium`, `glucose`, `bloodureanitro`, `creatinine`, `bmi`, `pulse`, `respiration`, `secondarydiagnosisnonicd9`.
- **Chronic Conditions / Co-morbidities:** `dialysisrenalendstage`, `asthma`, `irondef`, `pneum`, `substancedependence`, `psychologicaldisordermajor`, `depress`, `psychother`, `fibrosisandother`, `malnutrition`, `hemo`.

---

## 4. Spark ML Preprocessing Pipeline

To ensure **zero data leakage**, all preprocessing transformers are fitted **strictly on the 80% training split**:

1. **`Imputer`**: Computes median values for numerical attributes to handle potential missing values.
2. **`StringIndexer`**: Encodes categorical variables (`gender`, `facid`) into numerical indices (`handleInvalid="keep"`).
3. **`OneHotEncoder`**: Converts indexed categorical columns into one-hot binary vectors.
4. **`VectorAssembler`**: Combines 22 numerical features and encoded categorical vectors into a single feature vector named `features`.

---

## 5. Machine Learning Models Evaluated

All four models are trained using **PySpark MLlib** on the identical training set (80,175 rows) and evaluated on the identical test set (19,825 rows):

1. **Linear Regression (Baseline):** Models linear relationships between clinical features and length of stay.
2. **Decision Tree Regressor:** Non-linear decision rules splitting feature spaces hierarchically (`maxDepth=7`).
3. **Random Forest Regressor:** Ensemble of 30 trees trained on bootstrap samples with random feature subsets (`maxDepth=8`).
4. **Gradient Boosted Trees (GBT):** Sequentially trains shallow trees where each consecutive tree corrects the residuals of previous trees (`maxDepth=5`, `maxIter=25`).

---

## 6. Real Model Performance Results

The following are the actual results generated from training on the 100,000 record dataset:

| Model | RMSE (Days) | MAE (Days) | R² Score | Training Time |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | 1.1563 | 0.8763 | 0.7599 | ~4.1s |
| **Decision Tree** | 1.0901 | 0.8428 | 0.7866 | ~2.7s |
| **Random Forest** | 0.9875 | 0.7558 | 0.8249 | ~9.4s |
| **Gradient Boosted Trees** | **0.6573** | **0.4696** | **0.9224** | ~20.3s |

### Key Observations:
- **Best Model:** **Gradient Boosted Trees (GBT)** achieved the lowest error (**RMSE = 0.6573 days**, **MAE = 0.4696 days**) and highest variance explained (**R² = 0.9224**).
- **Ensemble Gain:** GBT improved the R² score from 0.7599 (Linear Regression baseline) to 0.9224.
- **Residual Distribution:** GBT residuals show a sharp, symmetric Gaussian distribution centered at zero.

---

## 7. Project Directory Structure

```
spark ml project/
│
├── dataset/
│   └── LengthOfStay.csv             # Full 100,000 record patient dataset
│
├── notebooks/
│   └── 01_Data_Exploration.ipynb    # PySpark EDA & schema analysis
│
├── src/
│   ├── data_processing.py           # Spark session, data loading, cleaning & leakage prevention
│   ├── preprocessing.py             # Spark ML Pipeline (Imputer, Indexer, OHE, Assembler)
│   ├── train_models.py              # MLlib training (Linear Reg, Decision Tree, Random Forest, GBT)
│   ├── evaluate_models.py           # Evaluation (RMSE, MAE, R2) & prediction consolidation
│   └── visualization.py             # Matplotlib/Seaborn diagnostic plot generation
│
├── models/
│   ├── pipeline_model/              # Saved fitted Spark ML Preprocessing Pipeline
│   ├── linear_regression/           # Saved Linear Regression model
│   ├── decision_tree/               # Saved Decision Tree model
│   ├── random_forest/               # Saved Random Forest model
│   └── gbt/                         # Saved Gradient Boosted Trees model
│
├── outputs/
│   ├── model_metrics.csv            # Evaluation metrics table
│   ├── predictions.csv              # Sample test predictions for all 4 models
│   ├── summary.json                 # Training summary metadata
│   └── plots/                       # 7 generated evaluation plots (PNG)
│       ├── 01_stay_distribution.png
│       ├── 02_model_rmse_comparison.png
│       ├── 03_model_mae_comparison.png
│       ├── 04_model_r2_comparison.png
│       ├── 05_actual_vs_predicted.png
│       ├── 06_prediction_residuals.png
│       └── 07_feature_importance.png
│
├── app.py                           # 4-page interactive Streamlit dashboard
├── main.py                          # Full orchestration training script
├── requirements.txt                 # Dependencies
└── README.md                        # Project documentation
```

---

## 8. Installation & Setup Instructions

### Prerequisites
- **Python:** 3.10 to 3.14
- **Java:** OpenJDK 17 or 21 (with `JAVA_HOME` configured)
- **Hadoop winutils (Windows only):** Automatically handled or placed in `%USERPROFILE%\hadoop\bin`.

### Step 1: Install Dependencies
Open Windows PowerShell inside the project directory:
```powershell
pip install -r requirements.txt
```

### Step 2: Run End-to-End Model Training Pipeline
To run data cleaning, pipeline fitting, model training, evaluation, and plot generation:
```powershell
python main.py
```
*Expected duration: ~45–60 seconds on a standard 4-core CPU.*

### Step 3: Launch the Interactive Streamlit Dashboard
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 9. Dashboard Features

The dashboard includes 4 distinct pages in the sidebar navigation:

1. **Overview:** Project objectives, record count (80,175 train / 19,825 test), best model KPI cards, and interactive distribution histogram.
2. **Model Comparison:** Formatted metrics table highlighting the best performing models, alongside interactive Plotly comparison charts for RMSE, MAE, and R².
3. **Model Analysis:** Model selector dropdown, actual vs. predicted scatter plots with ideal reference lines, residual histograms, and feature importance bar charts.
4. **Patient Prediction:** Comprehensive clinical input form (Demographics, Lab Measurements, Chronic Conditions) applying the saved Spark ML pipeline and returning real-time stay duration predictions across all four models.

---

## 10. Viva & Academic Presentation Q&A Guide

### Q1: Why use Apache Spark instead of standard Scikit-Learn for this project?
**Answer:** In clinical and hospital network databases, millions of patient encounters and continuous telemetry data are generated. Scikit-learn runs in a single process and is constrained by local RAM. Apache Spark distributes DataFrames and ML computations across executor nodes in a cluster, enabling horizontal scalability to gigabyte- and terabyte-scale datasets without running out of memory.

### Q2: What is target leakage and how did we prevent it?
**Answer:** Target leakage happens when information that is only available *after* the event has occurred is used as a feature during model training. In our dataset, `discharged` (discharge date) is only known *after* the patient is discharged. Using it would falsely inflate accuracy. We removed `eid`, `vdate`, and `discharged` before training. Furthermore, we fit our preprocessing transformers strictly on the training partition.

### Q3: Why does Gradient Boosted Trees outperform Decision Tree and Linear Regression?
**Answer:** Linear Regression assumes linear additive effects, which fails to capture non-linear clinical interactions (e.g., elevated BUN combined with high creatinine indicating acute kidney failure). Single Decision Trees capture non-linear patterns but suffer from high variance. Gradient Boosted Trees sequentially build shallow trees where each subsequent tree minimizes the pseudo-residuals of earlier trees, resulting in low bias and low variance.

### Q4: What do RMSE, MAE, and R² represent?
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors more heavily due to squaring. In days of stay, lower is better.
- **MAE (Mean Absolute Error):** Average magnitude of absolute error in days. Highly intuitive for clinical staff.
- **R² (Coefficient of Determination):** Proportion of variance in patient stay duration explained by the independent features (0.9224 = 92.2% explained).

---

## 11. Project Limitations & Future Scope

- **Static Snapshot:** Data is processed as tabular records; time-series vital telemetry (continuous ICU heart rate / blood pressure) could be modeled using Spark Structured Streaming.
- **Hyperparameter Tuning:** CrossValidator with ParamGridBuilder can be integrated to tune tree depths and learning rates.
- **Clinical Integration:** Integration with HL7/FHIR hospital data exchange protocols for real-time electronic health record (EHR) ingestion.
