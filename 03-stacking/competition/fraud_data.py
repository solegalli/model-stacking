# Load the data of the Kaggle competition "Predicting Credit Card Fraud" (Playground Series S6E11).
#
# Download the data from https://www.kaggle.com/competitions/playground-series-s6e11/data
# and leave train.csv and test.csv in the root folder of the repository.
#
# Citation: Predicting Credit Card Fraud, Playground Series - Season 6 Episode 11.
# https://www.kaggle.com/competitions/playground-series-s6e11, 2026. Kaggle. License: CC BY 4.0.

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# the root folder of the repository
DATA_FOLDER = Path(__file__).resolve().parents[2]

TARGET = "is_fraud"


def prepare(data, categories):
    """
    Ordinal encode the categorical variables, which are text, and turn the boolean ones into 0 and 1.
    The numerical variables, integers and floats, stay as they are.

    categories has the categories of each variable, in alphabetical order. Each category is replaced by
    its position: 0, 1, 2... A category that is not in the list becomes -1.
    """
    booleans = data.select_dtypes(include="bool").columns
    data = data.astype({column: int for column in booleans})

    for column, values in categories.items():
        data[column] = pd.Categorical(data[column], categories=values).codes.astype(int)

    return data


def load_fraud(folder=DATA_FOLDER):
    """
    Return the train set, a test set taken from the competition's train set, and the competition's test set.

    If the competition's train set has more than 300,000 rows, we keep 10% of them as a test set, to
    evaluate the models on data with labels. Otherwise, X_test and y_test are None.

    Returns X_train, X_test, y_train, y_test, X_kaggle. X_kaggle is the test set of the competition,
    without labels, indexed by id, which is the format of the submission.
    """
    train = pd.read_csv(folder / "train.csv", index_col="id")
    kaggle = pd.read_csv(folder / "test.csv", index_col="id")

    y = train.pop(TARGET).astype(int)

    # the categories of each categorical variable, from the competition's train set
    text_columns = train.select_dtypes(include="str").columns
    categories = {column: sorted(train[column].unique()) for column in text_columns}

    X = prepare(train, categories)
    X_kaggle = prepare(kaggle, categories)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y, random_state=0)

    return X_train, X_test, y_train, y_test, X_kaggle
