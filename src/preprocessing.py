"""
Spark ML Preprocessing Pipeline Module.
Builds feature transformers: StringIndexer, OneHotEncoder, Imputer, and VectorAssembler.
Ensures zero data leakage by fitting transformers strictly on training data.
"""

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, Imputer


# Categorical and numerical feature definitions based on LengthOfStay dataset
CATEGORICAL_COLS = ["gender", "facid"]

NUMERICAL_COLS = [
    "rcount",
    "dialysisrenalendstage",
    "asthma",
    "irondef",
    "pneum",
    "substancedependence",
    "psychologicaldisordermajor",
    "depress",
    "psychother",
    "fibrosisandother",
    "malnutrition",
    "hemo",
    "hematocrit",
    "neutrophils",
    "sodium",
    "glucose",
    "bloodureanitro",
    "creatinine",
    "bmi",
    "pulse",
    "respiration",
    "secondarydiagnosisnonicd9"
]

TARGET_COL = "lengthofstay"


def build_preprocessing_pipeline():
    """
    Creates an unfitted Spark ML Pipeline with stages:
    1. Imputer: Imputes any potential missing values in numerical columns with median.
    2. StringIndexer: Converts categorical string labels into numerical category indices.
    3. OneHotEncoder: Encodes categorical indices into binary vectors.
    4. VectorAssembler: Combines all processed numerical and encoded features into a single 'features' vector.
    """
    stages = []

    # 1. Imputer for numerical columns
    imputed_numerical_cols = [f"{col_name}_imputed" for col_name in NUMERICAL_COLS]
    imputer = Imputer(
        inputCols=NUMERICAL_COLS,
        outputCols=imputed_numerical_cols,
        strategy="median"
    )
    stages.append(imputer)

    # 2. StringIndexer for categorical features
    indexed_cat_cols = [f"{col_name}_idx" for col_name in CATEGORICAL_COLS]
    string_indexer = StringIndexer(
        inputCols=CATEGORICAL_COLS,
        outputCols=indexed_cat_cols,
        handleInvalid="keep"
    )
    stages.append(string_indexer)

    # 3. OneHotEncoder for indexed categorical features
    encoded_cat_cols = [f"{col_name}_vec" for col_name in CATEGORICAL_COLS]
    encoder = OneHotEncoder(
        inputCols=indexed_cat_cols,
        outputCols=encoded_cat_cols,
        dropLast=False
    )
    stages.append(encoder)

    # 4. VectorAssembler: combine all numerical and categorical vectors
    assembled_feature_inputs = imputed_numerical_cols + encoded_cat_cols
    assembler = VectorAssembler(
        inputCols=assembled_feature_inputs,
        outputCol="features",
        handleInvalid="skip"
    )
    stages.append(assembler)

    pipeline = Pipeline(stages=stages)
    return pipeline, assembled_feature_inputs
