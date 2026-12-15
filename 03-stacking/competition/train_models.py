# Tune several models to predict credit card fraud, and save the best ones.
#
# Data: Kaggle competition "Predicting Credit Card Fraud" (Playground Series S6E11). See fraud_data.py.
#
# How to run it, from any folder:
#
#   python 03-stacking/competition/train_models.py                       trains all the models
#   python 03-stacking/competition/train_models.py logistic xgboost      trains only these models
#
# The script creates the folder "models", next to this script, with:
#
#   <name>.joblib    the model with the best hyperparameters
#   results.json     cv mean and std of the ROC-AUC, best hyperparameters and minutes of every model
#
# The train set has more than 600,000 rows, so we search the hyperparameters on a random sample of
# SAMPLE_SIZE rows. The saved models are trained on that sample. In the notebook, we only take their
# hyperparameters, and train them again on the entire train set.
#
# We use the models of train_classifiers.py, except the SVMs and naive Bayes, which don't scale to this
# number of rows.

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from fraud_data import load_fraud

# The neural network warns when it stops at max_iter, which is what we want here
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Number of rows used to search the hyperparameters, and combinations tried per model.
# train_models_extreme.py uses them too
SAMPLE_SIZE = 300_000
N_ITER = 30

# The same 5 folds for all the models, here and in train_models_extreme.py
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def scaled(model):
    """Scale the variables before training the model."""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def grid_search(model, params):
    """Try all the combinations of hyperparameters."""
    return GridSearchCV(model, params, scoring="roc_auc", cv=cv, n_jobs=-1)


def random_search(model, params, n_iter=N_ITER):
    """Try n_iter combinations, sampled at random from the distributions."""
    return RandomizedSearchCV(model, params, n_iter=n_iter, scoring="roc_auc", cv=cv, n_jobs=-1, random_state=0)


# ==== The models and their hyperparameters ====

# loguniform(a, b): between a and b, in logarithmic scale
# uniform(a, b): between a and a + b
# randint(a, b): integers from a to b - 1

searches = {
    # ---- Simple models: grid search ----
    "logistic": grid_search(
        scaled(LogisticRegression(solver="saga", max_iter=1000, random_state=0)),
        {"model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 1], "model__l1_ratio": [0, 0.5, 1]},
    ),
    "lda": grid_search(
        scaled(LinearDiscriminantAnalysis(solver="lsqr")),
        {"model__shrinkage": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]},
    ),
    # ---- Neural network ----
    # training for too long causes overfitting, so we tune the number of epochs, max_iter
    "mlp": random_search(
        scaled(MLPClassifier(random_state=0)),
        {
            "model__hidden_layer_sizes": [(10,), (50,), (100,), (50, 25), (100, 50)],
            "model__alpha": loguniform(0.001, 100),
            "model__learning_rate_init": loguniform(0.0001, 0.01),
            "model__max_iter": randint(5, 50),
        },
    ),
    # ---- More trees don't hurt: we use 200 here, and choose the number of trees afterwards ----
    # with this many rows, very small leaves make huge trees, so the leaves have at least 10 rows
    "random_forest": random_search(
        RandomForestClassifier(n_estimators=200, random_state=0),
        {
            "max_depth": randint(3, 21),
            "min_samples_leaf": randint(10, 201),
            "max_features": uniform(0.05, 0.55),
        },
    ),
    "extra_trees": random_search(
        ExtraTreesClassifier(n_estimators=200, random_state=0),
        {
            "max_depth": randint(3, 61),
            "min_samples_leaf": randint(10, 201),
            "max_features": uniform(0.05, 0.95),
        },
    ),
    "adaboost": random_search(
        AdaBoostClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=0),
        {"estimator__max_depth": randint(1, 4), "learning_rate": loguniform(0.05, 2)},
    ),
    # ---- Too many trees cause overfitting: we tune the number of trees as well ----
    # the signal in this dataset is mostly additive: we allow very small trees, down to stumps,
    # and more of them
    "hist_gradient_boosting": random_search(
        HistGradientBoostingClassifier(early_stopping=False, random_state=0),
        {
            "max_iter": randint(50, 2000),
            "learning_rate": loguniform(0.01, 0.3),
            "max_leaf_nodes": randint(2, 64),
            "min_samples_leaf": randint(5, 200),
            "l2_regularization": loguniform(0.001, 100),
            "max_features": uniform(0.2, 0.8),
        },
    ),
    "xgboost": random_search(
        XGBClassifier(n_jobs=1, random_state=0),
        {
            "n_estimators": randint(50, 2000),
            "learning_rate": loguniform(0.01, 0.3),
            "max_depth": randint(1, 9),
            "min_child_weight": loguniform(1, 100),
            "subsample": uniform(0.5, 0.5),
            "colsample_bytree": uniform(0.2, 0.8),
            "reg_lambda": loguniform(0.001, 100),
        },
    ),
    "lightgbm": random_search(
        LGBMClassifier(subsample_freq=1, n_jobs=1, random_state=0, verbose=-1),
        {
            "n_estimators": randint(50, 2000),
            "learning_rate": loguniform(0.01, 0.3),
            "num_leaves": randint(2, 64),
            "min_child_samples": randint(5, 200),
            "subsample": uniform(0.5, 0.5),
            "colsample_bytree": uniform(0.2, 0.8),
            "reg_lambda": loguniform(0.001, 100),
        },
    ),
    "catboost": random_search(
        CatBoostClassifier(thread_count=1, random_state=0, verbose=0, allow_writing_files=False),
        {
            "n_estimators": randint(50, 2000),
            "learning_rate": loguniform(0.01, 0.3),
            "max_depth": randint(1, 9),
            "subsample": uniform(0.5, 0.5),
            "reg_lambda": loguniform(0.1, 100),
        },
    ),
}


# ==== The number of trees of the random forest, extra trees and AdaBoost ====

def fewest_trees(cv_results):
    """Position of the smallest number of trees that (almost) reaches the maximum ROC-AUC."""
    scores = pd.Series(cv_results["mean_test_score"])
    return scores[scores >= scores.max() - 0.0005].index[0]


def choose_n_trees(model, n_trees):
    """Try an increasing number of trees, and keep the smallest one that performs well."""
    return GridSearchCV(model, {"n_estimators": n_trees}, scoring="roc_auc", cv=cv, n_jobs=-1, refit=fewest_trees)


# at most 1000 trees in the forests, to keep their size manageable on the entire train set.
# AdaBoost uses very small trees, so it can have more
n_trees = {
    "random_forest": [200, 300, 500, 1000],
    "extra_trees": [200, 300, 500, 1000],
    "adaboost": [200, 300, 500, 750, 1000, 1500, 2000],
}


# ==== Train and save the models ====

if __name__ == "__main__":

    # the test sets are not used here
    X_train, _, y_train, _, _ = load_fraud()

    # a random sample of the train set, with the same fraction of fraud
    X_sample, _, y_sample, _ = train_test_split(
        X_train, y_train, train_size=SAMPLE_SIZE, stratify=y_train, random_state=0
    )

    folder = Path(__file__).resolve().parent / "models"
    folder.mkdir(exist_ok=True)

    # keep the results of the models trained before
    results_file = folder / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}

    # the models named in the command line, or all of them
    for name in sys.argv[1:] or searches:
        start = time.time()

        search = searches[name].fit(X_sample, y_sample)
        best_params = search.best_params_

        if name in n_trees:
            search = choose_n_trees(search.best_estimator_, n_trees[name]).fit(X_sample, y_sample)
            best_params = best_params | search.best_params_

        minutes = (time.time() - start) / 60

        results[name] = {
            "cv_mean": search.cv_results_["mean_test_score"][search.best_index_],
            "cv_std": search.cv_results_["std_test_score"][search.best_index_],
            "best_params": best_params,
            "minutes": round(minutes, 1),
        }

        # save after each model
        joblib.dump(search.best_estimator_, folder / f"{name}.joblib", compress=3)
        results_file.write_text(json.dumps(results, indent=4))

        print(f"{name}: {results[name]['cv_mean']:.4f} ± {results[name]['cv_std']:.4f} ({minutes:.1f} min)", flush=True)
