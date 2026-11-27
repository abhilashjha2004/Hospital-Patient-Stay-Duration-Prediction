"""
Model Evaluation and Comparison Module.
Evaluates regression models on test data calculating RMSE, MAE, and R2 using RegressionEvaluator.
Consolidates predictions and selects the best model.
"""

import pandas as pd
from pyspark.ml.evaluation import RegressionEvaluator


def evaluate_regression_model(predictions_df, label_col="lengthofstay", prediction_col="prediction"):
    """
    Computes RMSE, MAE, and R2 for a single model's predictions using Spark's RegressionEvaluator.
    """
    evaluator_rmse = RegressionEvaluator(labelCol=label_col, predictionCol=prediction_col, metricName="rmse")
    evaluator_mae = RegressionEvaluator(labelCol=label_col, predictionCol=prediction_col, metricName="mae")
    evaluator_r2 = RegressionEvaluator(labelCol=label_col, predictionCol=prediction_col, metricName="r2")

    rmse = evaluator_rmse.evaluate(predictions_df)
    mae = evaluator_mae.evaluate(predictions_df)
    r2 = evaluator_r2.evaluate(predictions_df)

    return {"RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2, 4)}


def evaluate_and_compare_models(models_dict, test_df, label_col="lengthofstay"):
    """
    Evaluates all trained models on the test set.
    Builds a comparison metrics table and collects individual predictions.
    """
    metrics_list = []
    predictions_map = {}

    for name, model in models_dict.items():
        print(f"[EVAL] Evaluating {name}...")
        pred_df = model.transform(test_df)
        predictions_map[name] = pred_df
        
        metrics = evaluate_regression_model(pred_df, label_col=label_col)
        metrics["Model"] = name
        metrics_list.append(metrics)

    metrics_df = pd.DataFrame(metrics_list)[["Model", "RMSE", "MAE", "R2"]]
    
    # Identify best models per metric
    best_rmse_model = metrics_df.loc[metrics_df["RMSE"].idxmin(), "Model"]
    best_mae_model = metrics_df.loc[metrics_df["MAE"].idxmin(), "Model"]
    best_r2_model = metrics_df.loc[metrics_df["R2"].idxmax(), "Model"]

    summary = {
        "metrics_table": metrics_df,
        "best_rmse_model": best_rmse_model,
        "best_mae_model": best_mae_model,
        "best_r2_model": best_r2_model,
        "predictions_map": predictions_map
    }

    return summary


def build_consolidated_predictions(predictions_map, test_df, label_col="lengthofstay", sample_size=5000):
    """
    Extracts actual target and predicted values for all models into a single Pandas DataFrame.
    Samples records for lightweight reporting, plotting, and Streamlit exploration.
    """
    # Sample test dataset to avoid driver memory saturation when exporting to Pandas
    sample_df = test_df.limit(sample_size)
    
    # Base dataframe with actual length of stay
    actual_pd = sample_df.select(label_col).toPandas()
    result_df = pd.DataFrame({"Actual_LengthOfStay": actual_pd[label_col]})

    # Add each model's predictions
    for name, pred_df in predictions_map.items():
        # Match by joining or selecting the same sample
        preds = pred_df.limit(sample_size).select("prediction").toPandas()
        col_name = f"Pred_{name.replace(' ', '_')}"
        result_df[col_name] = preds["prediction"].round(2)

    return result_df
