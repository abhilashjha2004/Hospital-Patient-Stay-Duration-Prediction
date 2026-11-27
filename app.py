"""
Interactive Streamlit Dashboard for Patient Stay Duration Prediction.
Allows users to explore dataset statistics, compare trained Spark ML models,
analyze prediction diagnostics, and predict hospital stay duration interactively.
"""

import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.ml.regression import (
    LinearRegressionModel,
    DecisionTreeRegressionModel,
    RandomForestRegressionModel,
    GBTRegressionModel
)

# Page configuration
st.set_page_config(
    page_title="Patient Stay Duration Prediction | Spark ML",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean custom CSS styling for light theme and academic look
st.markdown("""
<style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .main-title {
        color: #1e3a8a;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .sub-title {
        color: #475569;
        font-size: 1.05rem;
        margin-bottom: 24px;
    }
    .disclaimer {
        padding: 12px 16px;
        background-color: #fef3c7;
        border-left: 4px solid #f59e0b;
        color: #92400e;
        border-radius: 4px;
        margin-top: 16px;
        margin-bottom: 16px;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_spark():
    """Initializes a lightweight local Spark session for the web app."""
    user_hadoop = os.path.expanduser("~/hadoop")
    if os.path.exists(os.path.join(user_hadoop, "bin", "winutils.exe")):
        os.environ["HADOOP_HOME"] = user_hadoop
        bin_dir = os.path.join(user_hadoop, "bin")
        if bin_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

    spark = (
        SparkSession.builder
        .appName("PatientStayDashboard")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


@st.cache_resource
def load_all_artifacts():
    """Loads saved models, pipeline, and evaluation artifacts."""
    # Ensure active Spark session exists before calling PipelineModel.load
    get_spark()

    pipeline_path = "models/pipeline_model"
    if not os.path.exists(pipeline_path):
        return None

    pipeline_model = PipelineModel.load(pipeline_path)

    models = {
        "Linear Regression": LinearRegressionModel.load("models/linear_regression"),
        "Decision Tree": DecisionTreeRegressionModel.load("models/decision_tree"),
        "Random Forest": RandomForestRegressionModel.load("models/random_forest"),
        "Gradient Boosted Trees": GBTRegressionModel.load("models/gbt")
    }

    metrics_df = pd.read_csv("outputs/model_metrics.csv")
    predictions_df = pd.read_csv("outputs/predictions.csv")

    with open("outputs/summary.json", "r") as f:
        summary = json.load(f)

    return {
        "pipeline_model": pipeline_model,
        "models": models,
        "metrics_df": metrics_df,
        "predictions_df": predictions_df,
        "summary": summary
    }


def main():
    st.sidebar.title("🏥 Patient Stay ML")
    st.sidebar.markdown("**Cluster Computing (INT315)**")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation Menu",
        ["1. Overview", "2. Model Comparison", "3. Model Analysis", "4. Patient Prediction"]
    )

    artifacts = load_all_artifacts()

    if artifacts is None:
        st.error("⚠️ Trained models and artifacts not found!")
        st.info("Please train the models first by executing: `python main.py` in your terminal.")
        return

    metrics_df = artifacts["metrics_df"]
    predictions_df = artifacts["predictions_df"]
    summary = artifacts["summary"]

    # =========================================================================
    # PAGE 1: OVERVIEW
    # =========================================================================
    if page == "1. Overview":
        st.markdown("<h1 class='main-title'>Hospital Patient Stay Duration Prediction</h1>", unsafe_allow_html=True)
        st.markdown("<p class='sub-title'>Predicting length of stay (days) and evaluating ML algorithms using <b>Apache Spark MLlib</b></p>", unsafe_allow_html=True)

        st.markdown("""
        <div class='disclaimer'>
            <b>Academic Notice:</b> This system is designed as an academic demonstration for INT315 Cluster Computing.
            Predictions represent statistical estimations based on historical patient records and are not clinical diagnosis or discharge recommendations.
        </div>
        """, unsafe_allow_html=True)

        # High-level Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records Processed", f"{summary['dataset_total']:,}")
        col2.metric("Training Split (80%)", f"{summary['train_count']:,}")
        col3.metric("Testing Split (20%)", f"{summary['test_count']:,}")
        col4.metric("Models Trained", "4 Models")

        st.markdown("---")
        st.subheader("🏆 Best Performing Model Summary")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Top Model", summary["best_rmse_model"])
        b2.metric("Lowest RMSE (Days)", f"{summary['best_rmse']:.4f}")
        b3.metric("Lowest MAE (Days)", f"{summary['best_mae']:.4f}")
        b4.metric("Highest R² Score", f"{summary['best_r2']:.4f}")

        st.markdown("---")
        st.subheader("📊 Patient Stay Duration Distribution (Target Variable)")
        
        # Interactive Distribution Plot
        fig_dist = px.histogram(
            predictions_df,
            x="Actual_LengthOfStay",
            nbins=17,
            title="Distribution of Hospital Stay (Days) in Historical Dataset",
            labels={"Actual_LengthOfStay": "Length of Stay (Days)"},
            color_discrete_sequence=["#2563eb"],
            opacity=0.8
        )
        fig_dist.update_layout(bargap=0.1, yaxis_title="Number of Patient Visits", template="plotly_white")
        st.plotly_chart(fig_dist, use_container_width=True)

    # =========================================================================
    # PAGE 2: MODEL COMPARISON
    # =========================================================================
    elif page == "2. Model Comparison":
        st.markdown("<h1 class='main-title'>Machine Learning Model Comparison</h1>", unsafe_allow_html=True)
        st.markdown("<p class='sub-title'>Side-by-side performance evaluation on the unseen test dataset (19,825 records)</p>", unsafe_allow_html=True)

        # Model comparison table
        st.subheader("📋 Evaluation Metrics Table")
        
        # Format table with highlighting
        styled_df = metrics_df.copy()
        st.dataframe(styled_df.style.highlight_min(subset=["RMSE", "MAE"], color="#dcfce7")
                                   .highlight_max(subset=["R2"], color="#dcfce7"),
                     use_container_width=True)

        st.markdown("---")
        st.subheader("📈 Performance Visualizations")

        c1, c2, c3 = st.columns(3)

        with c1:
            fig_rmse = px.bar(
                metrics_df, x="Model", y="RMSE",
                title="RMSE (Days) — Lower is Better",
                color="Model",
                text="RMSE",
                color_discrete_sequence=px.colors.sequential.Blues_r
            )
            fig_rmse.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig_rmse.update_layout(showlegend=False, template="plotly_white", yaxis_range=[0, metrics_df["RMSE"].max() * 1.2])
            st.plotly_chart(fig_rmse, use_container_width=True)

        with c2:
            fig_mae = px.bar(
                metrics_df, x="Model", y="MAE",
                title="MAE (Days) — Lower is Better",
                color="Model",
                text="MAE",
                color_discrete_sequence=px.colors.sequential.Teal_r
            )
            fig_mae.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig_mae.update_layout(showlegend=False, template="plotly_white", yaxis_range=[0, metrics_df["MAE"].max() * 1.2])
            st.plotly_chart(fig_mae, use_container_width=True)

        with c3:
            fig_r2 = px.bar(
                metrics_df, x="Model", y="R2",
                title="R² Score — Higher is Better",
                color="Model",
                text="R2",
                color_discrete_sequence=px.colors.sequential.Purples_r
            )
            fig_r2.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig_r2.update_layout(showlegend=False, template="plotly_white", yaxis_range=[0, 1.1])
            st.plotly_chart(fig_r2, use_container_width=True)

        st.info("💡 **Academic Insight:** Gradient Boosted Trees achieved the highest performance (R² = 0.9224, RMSE = 0.6573 days) by iteratively correcting the residual errors of preceding trees.")

    # =========================================================================
    # PAGE 3: MODEL ANALYSIS
    # =========================================================================
    elif page == "3. Model Analysis":
        st.markdown("<h1 class='main-title'>Model Diagnostic & Diagnostic Analysis</h1>", unsafe_allow_html=True)
        st.markdown("<p class='sub-title'>Detailed error diagnostics and feature importance exploration</p>", unsafe_allow_html=True)

        selected_model = st.selectbox(
            "Select Model to Inspect:",
            ["Gradient Boosted Trees", "Random Forest", "Decision Tree", "Linear Regression"]
        )

        pred_col = f"Pred_{selected_model.replace(' ', '_')}"
        sub_sample = predictions_df.sample(min(1500, len(predictions_df)), random_state=42)

        c1, c2 = st.columns(2)

        with c1:
            fig_scatter = px.scatter(
                sub_sample,
                x="Actual_LengthOfStay",
                y=pred_col,
                title=f"Actual vs Predicted Stay — {selected_model}",
                labels={"Actual_LengthOfStay": "Actual Stay (Days)", pred_col: "Predicted Stay (Days)"},
                opacity=0.4,
                color_discrete_sequence=["#1d4ed8"]
            )
            # Add ideal line
            max_val = max(sub_sample["Actual_LengthOfStay"].max(), sub_sample[pred_col].max())
            fig_scatter.add_shape(
                type="line", line=dict(dash="dash", color="#ef4444", width=2),
                x0=0, y0=0, x1=max_val, y1=max_val
            )
            fig_scatter.update_layout(template="plotly_white")
            st.plotly_chart(fig_scatter, use_container_width=True)

        with c2:
            sub_sample["Residual"] = sub_sample["Actual_LengthOfStay"] - sub_sample[pred_col]
            fig_res = px.histogram(
                sub_sample,
                x="Residual",
                nbins=35,
                title=f"Prediction Residuals Distribution — {selected_model}",
                labels={"Residual": "Residual Error (Actual - Predicted Days)"},
                color_discrete_sequence=["#f97316"],
                opacity=0.75
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color="black")
            fig_res.update_layout(template="plotly_white")
            st.plotly_chart(fig_res, use_container_width=True)

        st.markdown("---")
        st.subheader("🌲 Feature Importance Analysis")
        if os.path.exists("outputs/plots/07_feature_importance.png"):
            st.image("outputs/plots/07_feature_importance.png", caption="Relative Feature Importance determined by Tree Models")
        else:
            st.info("Feature importance plot will appear after running main.py.")

    # =========================================================================
    # PAGE 4: PATIENT PREDICTION
    # =========================================================================
    elif page == "4. Patient Prediction":
        st.markdown("<h1 class='main-title'>Interactive Patient Stay Predictor</h1>", unsafe_allow_html=True)
        st.markdown("<p class='sub-title'>Input clinical parameters and obtain predicted stay duration using the trained Spark ML models</p>", unsafe_allow_html=True)

        st.markdown("""
        <div class='disclaimer'>
            <b>Academic Notice:</b> This interactive form is purely for academic demonstration and software validation.
            It must not be utilized for clinical triage or medical decision-making.
        </div>
        """, unsafe_allow_html=True)

        with st.form("prediction_form"):
            st.markdown("### 1. Patient Demographics & Facility")
            p_col1, p_col2, p_col3 = st.columns(3)
            with p_col1:
                gender = st.selectbox("Gender", ["F", "M"])
            with p_col2:
                facid = st.selectbox("Facility ID (Hospital Unit)", ["A", "B", "C", "D", "E"])
            with p_col3:
                rcount = st.selectbox("Prior Readmissions Count (rcount)", [0, 1, 2, 3, 4, 5])

            st.markdown("### 2. Clinical Vitals & Lab Measurements")
            v_col1, v_col2, v_col3, v_col4 = st.columns(4)
            with v_col1:
                bmi = st.number_input("BMI (Body Mass Index)", min_value=12.0, max_value=60.0, value=28.5, step=0.1)
                pulse = st.number_input("Pulse Rate (bpm)", min_value=40, max_value=180, value=75, step=1)
                respiration = st.number_input("Respiration Rate (breaths/min)", min_value=5.0, max_value=40.0, value=12.0, step=0.5)
            with v_col2:
                hematocrit = st.number_input("Hematocrit (vol %)", min_value=10.0, max_value=60.0, value=11.5, step=0.1)
                neutrophils = st.number_input("Neutrophils (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5)
                sodium = st.number_input("Sodium (mEq/L)", min_value=100.0, max_value=180.0, value=138.0, step=0.5)
            with v_col3:
                glucose = st.number_input("Glucose (mg/dL)", min_value=40.0, max_value=500.0, value=140.0, step=1.0)
                bloodureanitro = st.number_input("Blood Urea Nitrogen (BUN)", min_value=2.0, max_value=100.0, value=15.0, step=0.5)
                creatinine = st.number_input("Creatinine (mg/dL)", min_value=0.2, max_value=15.0, value=1.1, step=0.1)
            with v_col4:
                hemo = st.selectbox("Hemodialysis/Hemo Indicator", [0, 1])
                secondary_diag = st.selectbox("Secondary Non-ICD9 Diagnosis", [0, 1, 2, 3, 4, 5])

            st.markdown("### 3. Chronic & Co-morbid Conditions")
            c_col1, c_col2, c_col3, c_col4 = st.columns(4)
            with c_col1:
                dialysis = st.checkbox("End-Stage Renal Dialysis", value=False)
                asthma = st.checkbox("Asthma", value=False)
                irondef = st.checkbox("Iron Deficiency", value=False)
            with c_col2:
                pneum = st.checkbox("Pneumonia", value=False)
                substance = st.checkbox("Substance Dependence", value=False)
                psych_major = st.checkbox("Major Psychological Disorder", value=False)
            with c_col3:
                depress = st.checkbox("Depression", value=False)
                psychother = st.checkbox("Other Psychological Condition", value=False)
            with c_col4:
                fibrosis = st.checkbox("Fibrosis / Other Chronic", value=False)
                malnutrition = st.checkbox("Malnutrition", value=False)

            submitted = st.form_submit_button("⚡ Predict Hospital Stay Duration", use_container_width=True)

        if submitted:
            # Build single-record input dictionary
            input_dict = {
                "gender": [gender],
                "facid": [facid],
                "rcount": [int(rcount)],
                "dialysisrenalendstage": [1 if dialysis else 0],
                "asthma": [1 if asthma else 0],
                "irondef": [1 if irondef else 0],
                "pneum": [1 if pneum else 0],
                "substancedependence": [1 if substance else 0],
                "psychologicaldisordermajor": [1 if psych_major else 0],
                "depress": [1 if depress else 0],
                "psychother": [1 if psychother else 0],
                "fibrosisandother": [1 if fibrosis else 0],
                "malnutrition": [1 if malnutrition else 0],
                "hemo": [int(hemo)],
                "hematocrit": [float(hematocrit)],
                "neutrophils": [float(neutrophils)],
                "sodium": [float(sodium)],
                "glucose": [float(glucose)],
                "bloodureanitro": [float(bloodureanitro)],
                "creatinine": [float(creatinine)],
                "bmi": [float(bmi)],
                "pulse": [int(pulse)],
                "respiration": [float(respiration)],
                "secondarydiagnosisnonicd9": [int(secondary_diag)],
                "lengthofstay": [0.0]  # Placeholder for pipeline
            }

            input_pdf = pd.DataFrame(input_dict)
            spark = get_spark()
            spark_df = spark.createDataFrame(input_pdf)

            # Apply fitted preprocessing pipeline
            transformed_df = artifacts["pipeline_model"].transform(spark_df)

            # Generate predictions across all 4 models
            predictions = {}
            for name, model in artifacts["models"].items():
                pred = model.transform(transformed_df).select("prediction").collect()[0]["prediction"]
                predictions[name] = max(1.0, round(float(pred), 2))

            st.markdown("---")
            st.subheader("🎯 Model Prediction Results")

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Linear Regression", f"{predictions['Linear Regression']} Days")
            p2.metric("Decision Tree", f"{predictions['Decision Tree']} Days")
            p3.metric("Random Forest", f"{predictions['Random Forest']} Days")
            p4.metric("Gradient Boosted Trees (Best)", f"{predictions['Gradient Boosted Trees']} Days")

            # Comparative bar chart
            pred_chart_df = pd.DataFrame({
                "Model": list(predictions.keys()),
                "Predicted Stay (Days)": list(predictions.values())
            })
            fig_pred = px.bar(
                pred_chart_df,
                x="Model",
                y="Predicted Stay (Days)",
                color="Model",
                text="Predicted Stay (Days)",
                title="Predicted Hospital Stay Duration Comparison Across Models",
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig_pred.update_traces(texttemplate='%{text:.2f} Days', textposition='outside')
            fig_pred.update_layout(template="plotly_white", showlegend=False, yaxis_range=[0, max(predictions.values()) + 3])
            st.plotly_chart(fig_pred, use_container_width=True)


if __name__ == "__main__":
    main()
