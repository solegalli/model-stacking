# Load the data of the Kaggle competition "Predicting Credit Card Fraud" (Playground Series S6E11),
# and define 6 feature engineering pipelines to train the models.
#
# Download the data from https://www.kaggle.com/competitions/playground-series-s6e11/data
# and leave train.csv and test.csv in the root folder of the repository.
#
# Citation: Predicting Credit Card Fraud, Playground Series - Season 6 Episode 11.
# https://www.kaggle.com/competitions/playground-series-s6e11, 2026. Kaggle. License: CC BY 4.0.
#
# Unlike fraud_data.py, load_fraud_extreme() returns the categorical variables as text. The feature
# engineering happens in the pipelines. load_fraud_transformed() returns the data transformed by one of the
# pipelines, so that the models don't repeat the feature engineering in every fold of every search.

import re
from pathlib import Path

import joblib
import pandas as pd
from feature_engine.creation import DecisionTreeFeatures
from feature_engine.discretisation import DecisionTreeDiscretiser, EqualFrequencyDiscretiser
from feature_engine.encoding import DecisionTreeEncoder, MeanEncoder, OneHotEncoder, OrdinalEncoder
from feature_engine.selection import DropConstantFeatures, DropDuplicateFeatures
from feature_engine.text import TextFeatures
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# the root folder of the repository
DATA_FOLDER = Path(__file__).resolve().parents[2]

# the transformed data is saved next to this script
TRANSFORMED_FOLDER = Path(__file__).resolve().parent / "data-extreme"

TARGET = "is_fraud"

# ==== The variables ====

CATEGORICAL = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]

INTEGER = [
    "txn_count_last_24h", "card_age_months", "customer_age", "cvv_retry_count",
    "time_of_day_hour", "day_of_week", "prior_disputes",
]

FLOAT = [
    "amount_usd", "hours_since_last_txn", "distance_from_home_km",
    "account_balance_usd", "velocity_score", "merchant_risk_score",
]

BOOLEAN = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]

# The variables with more than 2 distinct values: all except the booleans. We combine them in pairs and in
# groups of 3 with decision trees: 153 pairs plus 816 groups of 3, that is 969 trees.
NON_BINARY = FLOAT + INTEGER + CATEGORICAL

# Fraction of fraud in the competition's train set. The decision tree encoder gives it to the values
# not seen in fit, which happens with rare values like some card ages.
FRAUD_RATE = 0.0167


def load_fraud_extreme(folder=DATA_FOLDER):
    """
    Return the train set, a test set taken from the competition's train set, and the competition's test set.

    We keep 10% of the competition's train set as a test set, to evaluate the models on data with labels.

    The categorical variables stay as text, and the boolean ones are turned into 0 and 1.

    Returns X_train, X_test, y_train, y_test, X_kaggle. X_kaggle is the test set of the competition,
    without labels, indexed by id, which is the format of the submission.
    """
    train = pd.read_csv(folder / "train.csv", index_col="id")
    kaggle = pd.read_csv(folder / "test.csv", index_col="id")

    y = train.pop(TARGET).astype(int)

    X = train.astype({column: int for column in BOOLEAN})
    X_kaggle = kaggle.astype({column: int for column in BOOLEAN})

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y, random_state=0)

    return X_train, X_test, y_train, y_test, X_kaggle


# ==== The feature engineering pipelines ====

def ordinal_encoder():
    """Replace each category by its rank in the fraction of fraud. Categories not seen in fit become -1."""
    return OrdinalEncoder(variables=CATEGORICAL, encoding_method="ordered", unseen="encode")


def tree_features(variables, features_to_combine, drop_original=False):
    """Probability of fraud predicted by decision trees trained on each combination of variables."""
    return DecisionTreeFeatures(
        variables=variables,
        features_to_combine=features_to_combine,
        regression=False,
        scoring="roc_auc",
        random_state=0,
        drop_original=drop_original,
    )


def clean_names(X):
    """XGBoost and LightGBM don't accept brackets or quotes in the names of the variables."""
    return X.rename(columns=lambda name: re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_"))


pipelines = {
    # 1. numerical variables as they are, categorical variables ordinal encoded
    "ordinal": Pipeline([
        ("ordinal", ordinal_encoder()),
    ]),

    # 2. numerical variables as they are, categorical variables one hot encoded
    "one_hot": Pipeline([
        ("one_hot", OneHotEncoder(variables=CATEGORICAL)),
    ]),

    # 3. continuous variables sorted into 10 bins with the same number of rows, then all variables except
    # the booleans replaced by the fraction of fraud in their bin, value or category
    "target_mean": Pipeline([
        ("bins", EqualFrequencyDiscretiser(variables=FLOAT, q=10, return_object=True)),
        ("mean", MeanEncoder(variables=FLOAT + INTEGER + CATEGORICAL, ignore_format=True, unseen="encode")),
    ]),

    # 4. text features of the categorical variables, like the number of characters, words or uppercase
    # letters, then the categorical variables ordinal encoded. Many text features are constant or
    # duplicated, so we drop them
    "text": Pipeline([
        ("text", TextFeatures(variables=CATEGORICAL, drop_original=False)),
        ("ordinal", ordinal_encoder()),
        ("constant", DropConstantFeatures()),
        ("duplicates", DropDuplicateFeatures()),
    ]),

    # 5. categorical and integer variables replaced by the probability of fraud predicted by a decision tree
    # trained on each, and the float variables sorted into the bins of a decision tree, replaced by its prediction.
    # The trees are tuned to maximize the ROC-AUC
    "tree_simple": Pipeline([
        ("encoder", DecisionTreeEncoder(
            variables=CATEGORICAL + INTEGER,
            encoding_method="ordered",
            regression=False,
            scoring="roc_auc",
            random_state=0,
            ignore_format=True,
            unseen="encode",
            fill_value=FRAUD_RATE,
        )),
        ("discretiser", DecisionTreeDiscretiser(
            variables=FLOAT,
            regression=False,
            scoring="roc_auc",
            random_state=0,
        )),
    ]),

    # 6. categorical variables ordinal encoded. Then, new features from trees trained on all combinations of 2
    # and 3 of the non-binary variables, which are added to the original variables
    "tree_interaction": Pipeline([
        ("ordinal", ordinal_encoder()),
        ("combinations", tree_features(NON_BINARY, features_to_combine=[2, 3])),
        # tree(['merchant_risk_score', 'velocity_score']) becomes tree_merchant_risk_score_velocity_score
        ("names", FunctionTransformer(clean_names)),
    ]),
}


# ==== The transformed data ====

def transform_out_of_fold(pipeline, cv, X_train, y_train):
    """For each fold of cv, fit the pipeline on the other folds, and transform this fold."""
    X_train_oof = None

    for other_rows, fold_rows in cv.split(X_train, y_train):
        fitted = clone(pipeline).fit(X_train.iloc[other_rows], y_train.iloc[other_rows])
        fold = fitted.transform(X_train.iloc[fold_rows])

        # with tree_interaction, the transformed train set takes 5 GB, so we fill a single dataframe, fold
        # by fold, instead of joining copies of the folds
        if X_train_oof is None:
            X_train_oof = pd.DataFrame(0.0, index=X_train.index, columns=fold.columns)

        # the pipelines that drop variables (text) could keep different ones in each fold
        if set(fold.columns) != set(X_train_oof.columns):
            raise ValueError("The pipeline keeps different variables in each fold.")

        # the one hot encoder orders the categories as it finds them, which changes with the fold
        X_train_oof.iloc[fold_rows] = fold[X_train_oof.columns].to_numpy(dtype="float64")

    return X_train_oof


def load_fraud_transformed(pipeline_name, cv, folder=TRANSFORMED_FOLDER):
    """
    Return X_train, X_test, y_train, y_test, X_kaggle, with the variables transformed by one of the pipelines.

    The train set is transformed out of fold: for each fold of cv, the pipeline is fitted on the other folds,
    and transforms this fold. Pass the cv of the models, so that each fold that evaluates a model is
    transformed by a pipeline fitted on the rows that train it.

    Then, the pipeline is fitted on the entire train set, and transforms the test set and the competition's
    test set.

    The first call saves the transformed sets in folder/<pipeline_name>.joblib, and the pipeline fitted on the
    entire train set in folder/<pipeline_name>_pipeline.joblib. Later calls with the same cv read the
    transformed sets. If you change a pipeline, delete its files.
    """
    X_train, X_test, y_train, y_test, X_kaggle = load_fraud_extreme()

    file = folder / f"{pipeline_name}.joblib"
    saved = joblib.load(file) if file.exists() else None

    if saved is not None and saved["cv"] == repr(cv):
        X_train, X_test, X_kaggle = saved["data"]
    else:
        pipeline = pipelines[pipeline_name]
        X_train_oof = transform_out_of_fold(pipeline, cv, X_train, y_train)

        fitted = clone(pipeline).fit(X_train, y_train)
        X_test = fitted.transform(X_test)
        X_kaggle = fitted.transform(X_kaggle)

        if set(X_test.columns) != set(X_train_oof.columns):
            raise ValueError("The pipeline keeps different variables in the folds and in the entire train set.")

        # the variables in the same order in the 3 sets
        X_train = X_train_oof
        X_test = X_test[X_train.columns].astype("float64")
        X_kaggle = X_kaggle[X_train.columns].astype("float64")

        folder.mkdir(exist_ok=True)
        joblib.dump({"cv": repr(cv), "data": (X_train, X_test, X_kaggle)}, file)
        joblib.dump(fitted, folder / f"{pipeline_name}_pipeline.joblib")

    return X_train, X_test, y_train, y_test, X_kaggle
