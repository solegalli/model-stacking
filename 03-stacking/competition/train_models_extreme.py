# Tune the models of train_models.py on each of the 6 feature engineering pipelines of
# fraud_data_extreme.py, and save the best ones.
#
# How to run it, from any folder:
#
#   python 03-stacking/competition/train_models_extreme.py                      all pipelines and models
#   python 03-stacking/competition/train_models_extreme.py one_hot text         only these pipelines
#   python 03-stacking/competition/train_models_extreme.py text xgboost         only xgboost, on the text pipeline
#
# The script creates the folder "models-extreme", next to this script, with:
#
#   <pipeline>/<model>.joblib   the model with the best hyperparameters, trained on the data transformed by
#                               the pipeline
#   results.json                cv mean and std of the ROC-AUC, best hyperparameters and minutes,
#                               for every pipeline and model
#
# The first time, it also creates the folder "data-extreme", with the data transformed by each pipeline,
# and the pipeline fitted on the entire train set (see load_fraud_transformed() in fraud_data_extreme.py).
# The train set is transformed out of fold, with the folds of cv.
#
# We use the searches of train_models.py as they are: the same models, hyperparameter ranges, folds (cv),
# and number of combinations (N_ITER). Like there, we search the hyperparameters on a random sample of
# SAMPLE_SIZE rows of the train set. The rows of the sample are the same for all the pipelines.
#
# tree_interaction has 993 variables. With 10 searches in parallel, it doesn't fit in 16 GB of memory, so
# for this pipeline we use float32, which halves the size of the data, and fewer workers (MEMORY_LIMITED).

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split

from fraud_data_extreme import load_fraud_transformed, pipelines
from train_models import SAMPLE_SIZE, choose_n_trees, cv, n_trees, searches

# The neural network warns when it stops at max_iter, which is what we want here.
# TextFeatures adds many columns one by one, and pandas warns that the dataframe is fragmented.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# Pipelines too large for memory, and the number of models or folds that we train in parallel for them.
# The other pipelines use all the cores
MEMORY_LIMITED = {"tree_interaction": 3}


if __name__ == "__main__":

    # the pipelines and models named in the command line, or all of them
    chosen_pipelines = [name for name in sys.argv[1:] if name in pipelines] or list(pipelines)
    chosen_models = [name for name in sys.argv[1:] if name in searches] or list(searches)

    folder = Path(__file__).resolve().parent / "models-extreme"

    # keep the results of the models trained before
    results_file = folder / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}

    for pipeline_name in chosen_pipelines:
        (folder / pipeline_name).mkdir(parents=True, exist_ok=True)
        results.setdefault(pipeline_name, {})

        # the train set transformed by the pipeline, out of fold. The test sets are not used here.
        # With tree_interaction, the train set takes 5 GB, and the test sets 3 GB
        X_train, X_test, y_train, _, X_kaggle = load_fraud_transformed(pipeline_name, cv)
        del X_test, X_kaggle

        # a random sample of the train set, with the same fraction of fraud. The rows are the same for all
        # the pipelines. We split the index only, so that the rows left out are not copied
        rows, _ = train_test_split(X_train.index, train_size=SAMPLE_SIZE, stratify=y_train, random_state=0)
        X_sample, y_sample = X_train.loc[rows], y_train.loc[rows]
        del X_train

        n_jobs = MEMORY_LIMITED.get(pipeline_name, -1)
        if pipeline_name in MEMORY_LIMITED:
            X_sample = X_sample.astype("float32")

        for name in chosen_models:
            start = time.time()

            search = clone(searches[name]).set_params(n_jobs=n_jobs).fit(X_sample, y_sample)
            best_params = search.best_params_

            if name in n_trees:
                search = choose_n_trees(search.best_estimator_, n_trees[name]).set_params(n_jobs=n_jobs)
                search = search.fit(X_sample, y_sample)
                best_params = best_params | search.best_params_

            minutes = (time.time() - start) / 60

            results[pipeline_name][name] = {
                "cv_mean": search.cv_results_["mean_test_score"][search.best_index_],
                "cv_std": search.cv_results_["std_test_score"][search.best_index_],
                "best_params": best_params,
                "minutes": round(minutes, 1),
            }

            # save after each model
            joblib.dump(search.best_estimator_, folder / pipeline_name / f"{name}.joblib", compress=3)
            results_file.write_text(json.dumps(results, indent=4))

            score = results[pipeline_name][name]
            print(f"{pipeline_name} / {name}: {score['cv_mean']:.4f} ± {score['cv_std']:.4f} ({minutes:.1f} min)", flush=True)
