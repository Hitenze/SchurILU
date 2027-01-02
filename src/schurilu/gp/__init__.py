"""Matrix-free Gaussian processes for local and row-distributed observations."""

from ._training import GPObjective, GPTraining
from ._classification import (
    ClassPrediction,
    GPClassifier,
    classification_loss,
    fit_classifier,
)
from ._regression import (
    GPRegressor,
    RegressionPrediction,
    fit_regressor,
    regression_loss,
)

__all__ = [
    "GPObjective",
    "GPTraining",
    "GPRegressor",
    "GPClassifier",
    "RegressionPrediction",
    "ClassPrediction",
    "regression_loss",
    "classification_loss",
    "fit_regressor",
    "fit_classifier",
]
