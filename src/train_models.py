"""
Spark MLlib Model Training Module.
Trains four regression models using PySpark MLlib:
1. Linear Regression (Baseline)
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient-Boosted Trees (GBT) Regressor
"""

import time
from pyspark.ml.regression import (
    LinearRegression,
    DecisionTreeRegressor,
    RandomForestRegressor,
    GBTRegressor
)


def train_linear_regression(train_df, features_col="features", label_col="lengthofstay"):
    """
    Trains a Linear Regression model.
    Models linear relationships between patient features and hospital stay days.
    """
    print("[TRAIN] Fitting Model 1: Linear Regression...")
    start_time = time.time()
    lr = LinearRegression(
        featuresCol=features_col,
        labelCol=label_col,
        maxIter=50,
        regParam=0.01,
        elasticNetParam=0.0
    )
    model = lr.fit(train_df)
    elapsed = time.time() - start_time
    print(f"[TRAIN] Linear Regression trained in {elapsed:.2f}s")
    return model


def train_decision_tree(train_df, features_col="features", label_col="lengthofstay"):
    """
    Trains a Decision Tree Regressor.
    Nonlinear model splitting data hierarchically by feature decision rules.
    """
    print("[TRAIN] Fitting Model 2: Decision Tree Regressor...")
    start_time = time.time()
    dt = DecisionTreeRegressor(
        featuresCol=features_col,
        labelCol=label_col,
        maxDepth=7,
        seed=42
    )
    model = dt.fit(train_df)
    elapsed = time.time() - start_time
    print(f"[TRAIN] Decision Tree trained in {elapsed:.2f}s")
    return model


def train_random_forest(train_df, features_col="features", label_col="lengthofstay"):
    """
    Trains a Random Forest Regressor.
    Ensemble of decision trees trained on bootstrap samples with random feature subsets.
    """
    print("[TRAIN] Fitting Model 3: Random Forest Regressor...")
    start_time = time.time()
    rf = RandomForestRegressor(
        featuresCol=features_col,
        labelCol=label_col,
        numTrees=30,
        maxDepth=8,
        seed=42
    )
    model = rf.fit(train_df)
    elapsed = time.time() - start_time
    print(f"[TRAIN] Random Forest trained in {elapsed:.2f}s")
    return model


def train_gradient_boosted_trees(train_df, features_col="features", label_col="lengthofstay"):
    """
    Trains a Gradient-Boosted Trees Regressor (GBT).
    Sequentially builds shallow trees where each tree corrects the residual errors of the previous ones.
    """
    print("[TRAIN] Fitting Model 4: Gradient-Boosted Trees Regressor...")
    start_time = time.time()
    gbt = GBTRegressor(
        featuresCol=features_col,
        labelCol=label_col,
        maxIter=25,
        maxDepth=5,
        seed=42
    )
    model = gbt.fit(train_df)
    elapsed = time.time() - start_time
    print(f"[TRAIN] Gradient-Boosted Trees trained in {elapsed:.2f}s")
    return model


def train_all_models(train_df, features_col="features", label_col="lengthofstay"):
    """
    Convenience function to train all 4 Spark ML models sequentially on the same train set.
    """
    models = {
        "Linear Regression": train_linear_regression(train_df, features_col, label_col),
        "Decision Tree": train_decision_tree(train_df, features_col, label_col),
        "Random Forest": train_random_forest(train_df, features_col, label_col),
        "Gradient Boosted Trees": train_gradient_boosted_trees(train_df, features_col, label_col)
    }
    return models
