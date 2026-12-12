![Python](https://img.shields.io/badge/python-3.11%2B-success)
[![Powered by Train in Data](https://img.shields.io/badge/Powered%20By-TrainInData-orange.svg)](https://www.trainindata.com/)

# Model Stacking

Learn how to combine machine learning models to obtain better predictions than any single model. From simple voting and averaging, to weighting the models, stacking several layers of models, and AutoML with AutoGluon.

This repository contains the practical notebooks for the **[Model Stacking](https://www.trainindata.com/p/stacking-machine-learning-models)** course. The examples cover binary classification and regression, using scikit-learn, XGBoost, LightGBM, CatBoost and AutoGluon.

**Course launch:** December 2026

**Status:** Actively maintained

[<img src="./logo.png" width="248" alt="Train in Data">](https://www.trainindata.com/p/stacking-machine-learning-models)

## What you will learn

- Combine models by voting and averaging their predictions, for classification and regression.
- Obtain out-of-fold predictions, and use the same cross-validation to train and evaluate every model of the ensemble.
- Find out whether an ensemble is really better than its best model, with paired comparisons across folds and by bootstrapping the test set.
- Find the weight of each model with a linear model and with ensemble selection.
- Build stacks with 2 layers of models, and decide whether the extra layer is worth it.
- Train and stack many models automatically with AutoGluon, and weigh accuracy against complexity.
- Apply stacking in a Kaggle competition.

## Course contents

1. **Voting and Averaging** — [notebooks](01-voting-and-averaging)
   - Averaging with `VotingClassifier` and `VotingRegressor`, for binary classification and regression
   - Out-of-fold predictions with `cross_val_predict`
   - Averaging the models trained in each fold of the cross-validation, instead of re-training them
   - Evaluating ensembles: mean and std across folds, paired comparisons, and bootstrapping the test set
   - Averaging tuned models
   - Averaging only the best models
   - Averaging ranks instead of probabilities
   - Assignment: predicting apartment rent

2. **Weighting the Models** — [notebooks](02-weighting)
   - Weighting the models with a linear model: `StackingClassifier`, and manually with the out-of-fold predictions
   - Correlation between the predictions of the models
   - Ensemble selection (Caruana et al., 2004)
   - Evaluating ensemble selection on data that was not used to select the models
   - Assignment: predicting apartment rent with ensemble selection, a linear regression and `StackingRegressor`

3. **Stacking** — [notebooks](03-stacking)
   - Stacks with 2 layers of models
   - Training layer 2 on the out-of-fold predictions, or on the train set plus the out-of-fold predictions
   - Using the same folds in the entire stack
   - Combining the models of layer 2 with ensemble selection
   - Comparing the layers fold by fold: is the extra layer worth it?
   - Predicting the test set with the stack
   - Kaggle competition: stacking to predict credit card fraud — [notebooks](03-stacking/competition)

4. **AutoGluon** — [notebooks](04-autogluon)
   - Training and stacking many models automatically, with the `high` preset and 5 folds
   - The leaderboard and the weights of the final ensemble
   - Why AutoGluon's out-of-fold ROC-AUC is optimistic
   - Comparing AutoGluon with our ensembles: accuracy and complexity
   - Predicting house rent with AutoGluon
   - Kaggle competition: AutoGluon to predict credit card fraud — [notebooks](04-autogluon/competition)


## Getting started

Clone the repository (Python 3.11+ required), then set up a dedicated environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

## Course

For lectures, explanations, and the complete learning path, visit the [online course](https://www.trainindata.com/p/stacking-machine-learning-models).
