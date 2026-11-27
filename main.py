"""
Main Orchestration Script for Patient Stay Duration Prediction using Apache Spark ML.
Executes the full pipeline:
1. Initialize Spark Session
2. Load and inspect dataset
3. Data cleaning and target leakage prevention
4. Train/Test split (80/20)
5. Build and fit Spark ML Preprocessing Pipeline
6. Train 4 regression models (Linear Regression, Decision Tree, Random Forest, GBT)
7. Evaluate all models (RMSE, MAE, R2)
8. Identify best model
9. Generate & save comparison charts
10. Persist models, pipeline, metrics, and sample predictions
11. Clean shutdown of Spark session
"""

import os
import sys
import json
import pandas as pd

from src.data_processing import create_spark_session, load_and_inspect_data, clean_patient_data
from src.preprocessing import build_preprocessing_pipeline, TARGET_COL
from src.train_models import train_all_models
from src.evaluate_models import evaluate_and_compare_models, build_consolidated_predictions
from src.visualization import generate_all_plots


def main():
    print("=" * 80)
    print("   PATIENT STAY DURATION PREDICTION & ML COMPARISON (APACHE SPARK ML)")
    print("   Academic Project for INT315 Cluster Computing")
    print("=" * 80)

    # 1. Initialize Spark Session
    print("\n[STEP 1/11] Initializing Apache Spark local cluster session...")
    spark = create_spark_session("PatientStayDurationCluster")
    print(f"[INFO] Spark Version: {spark.version}")

    # 2. Load Dataset
    data_path = os.path.join("dataset", "LengthOfStay.csv")
    if not os.path.exists(data_path):
        print(f"[ERROR] Dataset file not found at {data_path}!")
        spark.stop()
        sys.exit(1)

    print("\n[STEP 2/11] Loading dataset...")
    raw_df = load_and_inspect_data(spark, data_path)

    # 3. Clean Data & Prevent Target Leakage
    print("\n[STEP 3/11] Cleaning data & removing identifier/leakage columns...")
    cleaned_df = clean_patient_data(raw_df)

    # 4. Train / Test Split
    print("\n[STEP 4/11] Splitting dataset into 80% Training and 20% Testing sets (Seed=42)...")
    train_raw, test_raw = cleaned_df.randomSplit([0.8, 0.2], seed=42)
    train_count = train_raw.count()
    test_count = test_raw.count()
    print(f"[INFO] Training set size: {train_count} records")
    print(f"[INFO] Testing set size:  {test_count} records")

    # 5. Build & Fit Preprocessing Pipeline
    print("\n[STEP 5/11] Fitting Spark ML Preprocessing Pipeline on training data...")
    pipeline, assembled_features = build_preprocessing_pipeline()
    pipeline_model = pipeline.fit(train_raw)

    train_transformed = pipeline_model.transform(train_raw).cache()
    test_transformed = pipeline_model.transform(test_raw).cache()

    # 6. Train 4 Regression Models
    print("\n[STEP 6/11] Training 4 PySpark MLlib Regression Models...")
    models = train_all_models(train_transformed, features_col="features", label_col=TARGET_COL)

    # 7. Evaluate and Compare Models
    print("\n[STEP 7/11] Evaluating models on test dataset (RMSE, MAE, R2)...")
    eval_results = evaluate_and_compare_models(models, test_transformed, label_col=TARGET_COL)
    metrics_table = eval_results["metrics_table"]

    print("\n" + "=" * 55)
    print("            MODEL PERFORMANCE COMPARISON")
    print("=" * 55)
    print(metrics_table.to_string(index=False))
    print("=" * 55)

    best_rmse = eval_results["best_rmse_model"]
    best_mae = eval_results["best_mae_model"]
    best_r2 = eval_results["best_r2_model"]
    print(f"\n[BEST] Lowest RMSE : {best_rmse} ({metrics_table.loc[metrics_table['Model']==best_rmse, 'RMSE'].values[0]})")
    print(f"[BEST] Lowest MAE  : {best_mae} ({metrics_table.loc[metrics_table['Model']==best_mae, 'MAE'].values[0]})")
    print(f"[BEST] Highest R²  : {best_r2} ({metrics_table.loc[metrics_table['Model']==best_r2, 'R2'].values[0]})")

    # 8. Build Consolidated Predictions
    print("\n[STEP 8/11] Consolidating predictions and exporting sample...")
    predictions_df = build_consolidated_predictions(
        eval_results["predictions_map"],
        test_transformed,
        label_col=TARGET_COL,
        sample_size=5000
    )

    # 9. Generate Visualizations
    print("\n[STEP 9/11] Generating performance & diagnostic visualizations...")
    generate_all_plots(
        metrics_table,
        predictions_df,
        rf_model=models.get("Random Forest"),
        feature_names=assembled_features
    )

    # 10. Persist Outputs, Models, and Metadata
    print("\n[STEP 10/11] Saving models, preprocessing pipeline, and outputs...")
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Save metrics table CSV
    metrics_table.to_csv("outputs/model_metrics.csv", index=False)
    print("[SAVE] Model metrics saved to outputs/model_metrics.csv")

    # Save sample predictions CSV
    predictions_df.to_csv("outputs/predictions.csv", index=False)
    print("[SAVE] Predictions sample saved to outputs/predictions.csv")

    # Save metadata JSON for the dashboard
    training_summary = {
        "dataset_total": train_count + test_count,
        "train_count": train_count,
        "test_count": test_count,
        "best_rmse_model": best_rmse,
        "best_mae_model": best_mae,
        "best_r2_model": best_r2,
        "best_rmse": float(metrics_table.loc[metrics_table['Model']==best_rmse, 'RMSE'].values[0]),
        "best_mae": float(metrics_table.loc[metrics_table['Model']==best_mae, 'MAE'].values[0]),
        "best_r2": float(metrics_table.loc[metrics_table['Model']==best_r2, 'R2'].values[0]),
    }
    with open("outputs/summary.json", "w") as f:
        json.dump(training_summary, f, indent=4)
    print("[SAVE] Training summary metadata saved to outputs/summary.json")

    # Save Preprocessing Pipeline Model
    pipeline_path = "models/pipeline_model"
    pipeline_model.write().overwrite().save(pipeline_path)
    print(f"[SAVE] Preprocessing pipeline saved to {pipeline_path}")

    # Save all 4 ML models
    model_dir_names = {
        "Linear Regression": "linear_regression",
        "Decision Tree": "decision_tree",
        "Random Forest": "random_forest",
        "Gradient Boosted Trees": "gbt"
    }
    for model_name, model_obj in models.items():
        dir_name = model_dir_names[model_name]
        save_path = os.path.join("models", dir_name)
        model_obj.write().overwrite().save(save_path)
        print(f"[SAVE] {model_name} model saved to {save_path}")

    # 11. Stop Spark Session
    print("\n[STEP 11/11] Stopping Spark session properly...")
    spark.stop()
    print("\n[SUCCESS] Pipeline execution finished successfully!")
    print("You can now run 'streamlit run app.py' to launch the interactive dashboard.")


if __name__ == "__main__":
    main()
