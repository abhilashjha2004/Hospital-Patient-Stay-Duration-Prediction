"""
Visualization Module for Model Evaluation & Analysis.
Generates publication-ready, clean charts using Matplotlib and Seaborn:
1. Patient Stay Distribution (Target histogram/KDE)
2. Model RMSE Comparison Bar Chart
3. Model MAE Comparison Bar Chart
4. Model R2 Comparison Bar Chart
5. Actual vs Predicted Scatter Plot with Reference Line
6. Prediction Error (Residuals) Distribution
7. Feature Importance Chart (Random Forest)
"""

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


# Set clean, academic aesthetic styling
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 15
})


def plot_target_distribution(data_series, output_path="outputs/plots/01_stay_distribution.png"):
    """
    Plots the frequency distribution of the target variable (Length of Stay in Days).
    """
    plt.figure(figsize=(8, 5))
    sns.histplot(data_series, bins=17, kde=True, color="#2b5c8f", edgecolor="black", alpha=0.7)
    plt.title("Distribution of Patient Hospital Stay Duration", weight="bold")
    plt.xlabel("Length of Stay (Days)")
    plt.ylabel("Number of Patients")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[PLOT] Saved target distribution plot to {output_path}")


def plot_metric_comparison(metrics_df, metric_col, output_path, title, ylabel, palette="Blues_r"):
    """
    Generic bar chart function to compare performance metrics across models.
    """
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(data=metrics_df, x="Model", y=metric_col, hue="Model", palette=palette, legend=False)
    plt.title(title, weight="bold")
    plt.xlabel("Machine Learning Model")
    plt.ylabel(ylabel)
    plt.xticks(rotation=15)
    
    # Annotate bar values
    for p in ax.patches:
        val = p.get_height()
        if not np.isnan(val):
            ax.annotate(f"{val:.3f}",
                        (p.get_x() + p.get_width() / 2., val),
                        ha='center', va='bottom',
                        fontsize=10, weight="bold",
                        xytext=(0, 4), textcoords='offset points')
            
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[PLOT] Saved {metric_col} comparison plot to {output_path}")


def plot_actual_vs_predicted(actual, predicted, model_name, output_path="outputs/plots/05_actual_vs_predicted.png"):
    """
    Scatter plot of actual stay days vs predicted stay days with a 45-degree ideal fit line.
    """
    plt.figure(figsize=(7, 6))
    plt.scatter(actual, predicted, alpha=0.3, color="#1f77b4", edgecolors="none", s=25)
    
    # Ideal line
    min_val = min(min(actual), min(predicted))
    max_val = max(max(actual), max(predicted))
    plt.plot([min_val, max_val], [min_val, max_val], color="#d62728", linestyle="--", linewidth=2, label="Ideal Fit (y = x)")
    
    plt.title(f"Actual vs. Predicted Stay Duration — {model_name}", weight="bold")
    plt.xlabel("Actual Stay Duration (Days)")
    plt.ylabel("Predicted Stay Duration (Days)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[PLOT] Saved actual vs predicted plot to {output_path}")


def plot_prediction_residuals(actual, predicted, model_name, output_path="outputs/plots/06_prediction_residuals.png"):
    """
    Plots the distribution of prediction residuals (Errors: Actual - Predicted).
    A normal distribution centered around zero indicates an unbiased estimator.
    """
    residuals = np.array(actual) - np.array(predicted)
    plt.figure(figsize=(8, 5))
    sns.histplot(residuals, bins=30, kde=True, color="#e67e22", edgecolor="black", alpha=0.7)
    plt.axvline(0, color="black", linestyle="--", linewidth=1.5, label="Zero Error")
    plt.title(f"Prediction Error (Residuals) Distribution — {model_name}", weight="bold")
    plt.xlabel("Residual Error (Actual - Predicted Days)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[PLOT] Saved residual distribution plot to {output_path}")


def plot_feature_importance(importances, feature_names, top_n=15, output_path="outputs/plots/07_feature_importance.png"):
    """
    Plots horizontal bar chart of the top N most important features from Tree-based models.
    """
    num_features = min(len(importances), len(feature_names))
    importances = importances[:num_features]
    feature_names = feature_names[:num_features]

    # Sort feature importances
    indices = np.argsort(importances)[::-1][:min(top_n, num_features)]
    top_features = [feature_names[i] for i in indices]
    top_values = [importances[i] for i in indices]

    plt.figure(figsize=(9, 6))
    y_pos = np.arange(len(top_features))
    plt.barh(y_pos, top_values[::-1], color="#27ae60", edgecolor="black", alpha=0.8)
    plt.yticks(y_pos, top_features[::-1])
    plt.title("Top Feature Importances (Random Forest)", weight="bold")
    plt.xlabel("Relative Importance Score")
    plt.ylabel("Clinical & Patient Features")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[PLOT] Saved feature importance plot to {output_path}")


def generate_all_plots(metrics_df, predictions_df, rf_model=None, feature_names=None):
    """
    Orchestrates the generation and export of all required academic charts.
    """
    os.makedirs("outputs/plots", exist_ok=True)

    # 1. Stay Distribution
    plot_target_distribution(predictions_df["Actual_LengthOfStay"])

    # 2. RMSE Comparison
    plot_metric_comparison(metrics_df, "RMSE", "outputs/plots/02_model_rmse_comparison.png",
                           "Model Comparison: Root Mean Squared Error (RMSE)", "RMSE (Days - Lower is Better)")

    # 3. MAE Comparison
    plot_metric_comparison(metrics_df, "MAE", "outputs/plots/03_model_mae_comparison.png",
                           "Model Comparison: Mean Absolute Error (MAE)", "MAE (Days - Lower is Better)", palette="crest_r")

    # 4. R2 Comparison
    plot_metric_comparison(metrics_df, "R2", "outputs/plots/04_model_r2_comparison.png",
                           "Model Comparison: Coefficient of Determination ($R^2$)", "$R^2$ Score (Higher is Better)", palette="Purples_r")

    # Best model selection for residual & scatter plots (default to Random Forest or GBT)
    best_model_name = metrics_df.loc[metrics_df["RMSE"].idxmin(), "Model"]
    pred_col = f"Pred_{best_model_name.replace(' ', '_')}"
    if pred_col in predictions_df.columns:
        actual = predictions_df["Actual_LengthOfStay"]
        pred = predictions_df[pred_col]
        # 5. Actual vs Predicted
        plot_actual_vs_predicted(actual, pred, best_model_name)
        # 6. Residuals
        plot_prediction_residuals(actual, pred, best_model_name)

    # 7. Feature Importance if Random Forest model is supplied
    if rf_model is not None and hasattr(rf_model, "featureImportances"):
        importances = rf_model.featureImportances.toArray()
        num_imp = len(importances)
        
        # Build expanded names matching one-hot vector dimensions
        # 22 numerical features + 2 for gender (M/F) + 5 for facid (A,B,C,D,E) = 29
        expanded_names = [f.replace("_imputed", "") for f in feature_names if not f.endswith("_vec")]
        cat_expanded = ["gender_F", "gender_M", "facid_A", "facid_B", "facid_E", "facid_C", "facid_D"]
        full_names = expanded_names + cat_expanded
        
        # If lengths don't match, fallback to generic or truncated
        if len(full_names) != num_imp:
            full_names = [f"Feature_{i+1}" for i in range(num_imp)]
            
        plot_feature_importance(importances, full_names)
