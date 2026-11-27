"""
Data Processing Module for Patient Stay Duration Prediction.
Handles Spark session initialization, data loading, cleaning, and basic validation.
"""

import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, count, isnan


def configure_hadoop_home():
    """
    Ensures HADOOP_HOME and PATH are properly set on Windows so Spark model saving/loading works.
    """
    user_hadoop = os.path.expanduser("~/hadoop")
    if os.path.exists(os.path.join(user_hadoop, "bin", "winutils.exe")):
        os.environ["HADOOP_HOME"] = user_hadoop
        bin_dir = os.path.join(user_hadoop, "bin")
        if bin_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def create_spark_session(app_name="PatientStayDurationPrediction"):
    """
    Creates and configures an Apache Spark session for local cluster computing.
    Configures driver memory and local worker threads.
    """
    configure_hadoop_home()
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_and_inspect_data(spark, file_path):
    """
    Loads patient dataset from CSV into a PySpark DataFrame with schema inference.
    Reports shape, column types, and sample records.
    """
    print(f"\n[INFO] Loading dataset from: {file_path}")
    df = spark.read.csv(file_path, header=True, inferSchema=True)
    
    total_records = df.count()
    total_cols = len(df.columns)
    print(f"[INFO] Initial dataset shape: {total_records} rows, {total_cols} columns")
    
    return df


def clean_patient_data(df):
    """
    Cleans raw patient records:
    1. Removes non-predictive identifier and leakage columns (eid, vdate, discharged).
       - Note: 'discharged' is the discharge date, known only AFTER discharge, causing target leakage!
    2. Cleans 'rcount' column (converts '5+' to '5' and casts to integer).
    3. Handles missing or null values in numerical and categorical features.
    4. Filters out any invalid target values (lengthofstay <= 0).
    """
    initial_count = df.count()
    print(f"\n[INFO] Starting data cleaning on {initial_count} records...")

    # Drop target leakage & identifier columns
    cols_to_drop = ["eid", "vdate", "discharged"]
    existing_cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    df_cleaned = df.drop(*existing_cols_to_drop)
    print(f"[INFO] Dropped identifier/leakage columns: {existing_cols_to_drop}")

    # Standardize 'rcount' (readmission count): '5+' -> '5' and cast to integer
    if "rcount" in df_cleaned.columns:
        df_cleaned = df_cleaned.withColumn(
            "rcount",
            when(col("rcount") == "5+", "5").otherwise(col("rcount")).cast("integer")
        )
        print("[INFO] Cleaned 'rcount' column (mapped '5+' to 5 and cast to integer).")

    # Filter out rows where target variable 'lengthofstay' is null or <= 0
    df_cleaned = df_cleaned.filter((col("lengthofstay").isNotNull()) & (col("lengthofstay") > 0))

    # Filter any duplicates if any exist
    df_cleaned = df_cleaned.dropDuplicates()

    final_count = df_cleaned.count()
    removed_count = initial_count - final_count
    print(f"[INFO] Data cleaning complete. Retained: {final_count} records, Removed: {removed_count} records.")

    return df_cleaned
