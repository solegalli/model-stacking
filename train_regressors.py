# Tune several models to predict apartment rent, and save the best ones.
#
# How to run it, from the root folder of the repository:
#
#   python train_regressors.py                   trains all the models
#   python train_regressors.py ridge xgboost     trains only these models
#
# The script creates the folder "models-regression", with:
#
#   <name>.joblib    the model with the best hyperparameters, trained on the train set
#   results.json     cv mean and std of the rmse, and best hyperparameters, of every model
#
# How to load them, for example in a notebook:
#
#   model = joblib.load("models-regression/xgboost.joblib")
#   print(model)                                 the model with its hyperparameters, ready to copy
#   results = json.load(open("models-regression/results.json"))
#   results["xgboost"]["cv_mean"]
#   XGBRegressor(**results["xgboost"]["best_params"])
#   pd.DataFrame(results).T                      table with all the models
#
# best_params only has the hyperparameters that we tuned. print(model) also shows those that we
# fixed in this script, like early_stopping=False in HistGradientBoostingRegressor.

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from load_data import load_apartment_rent

# The neural network warns when it stops at max_iter, which is what we want here
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# The same 5 folds for all the models
cv = KFold(n_splits=5, shuffle=True, random_state=0)

# scikit-learn uses the negative rmse, so that higher is better
scoring = "neg_root_mean_squared_error"


def scaled(model):
    """Scale the variables before training the model."""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def scaled_target(model):
    """Scale the variables and the rent. The predictions are returned in dollars."""
    return TransformedTargetRegressor(scaled(model), transformer=StandardScaler())


def grid_search(model, params):
    """Try all the combinations of hyperparameters."""
    return GridSearchCV(model, params, scoring=scoring, cv=cv, n_jobs=-1)


def random_search(model, params, n_iter=50):
    """Try n_iter combinations, sampled at random from the distributions."""
    return RandomizedSearchCV(model, params, n_iter=n_iter, scoring=scoring, cv=cv, n_jobs=-1, random_state=0)


# ==== The models and their hyperparameters ====

# loguniform(a, b): between a and b, in logarithmic scale
# uniform(a, b): between a and a + b
# randint(a, b): integers from a to b - 1

searches = {
    # ---- Simple models: grid search ----
    "ridge": grid_search(
        scaled(Ridge()),
        {"model__alpha": [0.1, 1, 10, 100, 1000, 10000]},
    ),
    "lasso": grid_search(
        scaled(Lasso()),
        {"model__alpha": [0.01, 0.1, 0.3, 1, 3, 10, 100]},
    ),
    # ---- SVM and neural network: they work better if we also scale the rent ----
    "svm_linear": grid_search(
        scaled_target(LinearSVR(random_state=0)),
        {"regressor__model__C": [0.0001, 0.001, 0.01, 0.1, 1], "regressor__model__epsilon": [0, 0.1, 0.5]},
    ),
    # training for too long causes overfitting, so we tune the number of epochs, max_iter
    "mlp": random_search(
        scaled_target(MLPRegressor(random_state=0)),
        {
            "regressor__model__hidden_layer_sizes": [(100,), (200,), (100, 50), (200, 100)],
            "regressor__model__alpha": loguniform(0.0001, 10),
            "regressor__model__learning_rate_init": loguniform(0.0001, 0.01),
            "regressor__model__max_iter": randint(20, 100),
        },
    ),
    # ---- More trees don't hurt: we use 100 or 50 here, and choose the number of trees afterwards ----
    "random_forest": random_search(
        RandomForestRegressor(n_estimators=100, random_state=0),
        {
            "max_depth": randint(10, 41),
            "min_samples_leaf": randint(1, 11),
            "max_features": uniform(0.2, 0.8),
        },
    ),
    "extra_trees": random_search(
        ExtraTreesRegressor(n_estimators=100, random_state=0),
        {
            "max_depth": randint(10, 41),
            "min_samples_leaf": randint(1, 11),
            "max_features": uniform(0.2, 0.8),
        },
    ),
    "adaboost": random_search(
        AdaBoostRegressor(DecisionTreeRegressor(), n_estimators=50, random_state=0),
        {"estimator__max_depth": randint(10, 41), "learning_rate": loguniform(0.05, 2)},
    ),
    # ---- Too many trees cause overfitting: we tune the number of trees as well ----
    "hist_gradient_boosting": random_search(
        HistGradientBoostingRegressor(early_stopping=False, random_state=0),
        {
            "max_iter": randint(200, 1500),
            "learning_rate": loguniform(0.02, 0.3),
            "max_leaf_nodes": randint(31, 256),
            "min_samples_leaf": randint(5, 100),
            "l2_regularization": loguniform(0.001, 100),
            "max_features": uniform(0.2, 0.8),
        },
    ),
    "xgboost": random_search(
        XGBRegressor(n_jobs=1, random_state=0),
        {
            "n_estimators": randint(200, 1500),
            "learning_rate": loguniform(0.02, 0.3),
            "max_depth": randint(4, 13),
            "min_child_weight": loguniform(1, 100),
            "subsample": uniform(0.5, 0.5),
            "colsample_bytree": uniform(0.2, 0.8),
            "reg_lambda": loguniform(0.001, 100),
        },
    ),
    "lightgbm": random_search(
        LGBMRegressor(subsample_freq=1, n_jobs=1, random_state=0, verbose=-1),
        {
            "n_estimators": randint(200, 1500),
            "learning_rate": loguniform(0.02, 0.3),
            "num_leaves": randint(31, 256),
            "min_child_samples": randint(5, 100),
            "subsample": uniform(0.5, 0.5),
            "colsample_bytree": uniform(0.2, 0.8),
            "reg_lambda": loguniform(0.001, 100),
        },
    ),
    "catboost": random_search(
        CatBoostRegressor(thread_count=1, random_state=0, verbose=0, allow_writing_files=False),
        {
            "n_estimators": randint(200, 1500),
            "learning_rate": loguniform(0.02, 0.3),
            "max_depth": randint(4, 11),
            "subsample": uniform(0.5, 0.5),
            "reg_lambda": loguniform(0.1, 100),
        },
    ),
}


# ==== The number of trees of the random forest, extra trees and AdaBoost ====

def fewest_trees(cv_results):
    """Position of the smallest number of trees with an rmse within 1 dollar of the best one."""
    scores = pd.Series(cv_results["mean_test_score"])
    return scores[scores >= scores.max() - 1].index[0]


def choose_n_trees(model):
    """Try an increasing number of trees, and keep the smallest one that performs well."""
    n_trees = {"n_estimators": [50, 100, 200, 300]}
    # these models are large: we train only 4 at a time, so that they fit in memory
    return GridSearchCV(model, n_trees, scoring=scoring, cv=cv, n_jobs=4, refit=fewest_trees)


# ==== Train and save the models ====

if __name__ == "__main__":

    X, y = load_apartment_rent()

    # the same split as in the notebooks. The test set is not used here
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

    folder = Path("models-regression")
    folder.mkdir(exist_ok=True)

    # keep the results of the models trained before
    results_file = folder / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}

    # the models named in the command line, or all of them
    for name in sys.argv[1:] or searches:
        start = time.time()

        search = searches[name].fit(X_train, y_train)
        best_params = search.best_params_

        if name in ["random_forest", "extra_trees", "adaboost"]:
            search = choose_n_trees(search.best_estimator_).fit(X_train, y_train)
            best_params = best_params | search.best_params_

        results[name] = {
            # we change the sign to obtain a positive rmse
            "cv_mean": -search.cv_results_["mean_test_score"][search.best_index_],
            "cv_std": search.cv_results_["std_test_score"][search.best_index_],
            "best_params": best_params,
        }

        # save after each model
        joblib.dump(search.best_estimator_, folder / f"{name}.joblib", compress=3)
        results_file.write_text(json.dumps(results, indent=4))

        minutes = (time.time() - start) / 60
        print(f"{name}: {results[name]['cv_mean']:.2f} ± {results[name]['cv_std']:.2f} ({minutes:.1f} min)", flush=True)
