"""Optional single-process adapters. Import the external PTSS only at setup."""

from . import magi
from ._direct import DirectOperator, direct
from ._hierarchy import H2Operator, HSSOperator, h2, hss, schur_hss
from ._preconditioner import Preconditioner, preconditioner
from ._gp import (
    ClassificationPrediction, GPProblem, RegressionPrediction, Sampling,
    TorchHistory, gpc, gpr,
)

__all__ = ["DirectOperator", "direct", "H2Operator", "HSSOperator", "h2", "hss", "schur_hss",
           "Preconditioner", "preconditioner", "GPProblem", "Sampling", "gpr", "gpc",
           "ClassificationPrediction", "RegressionPrediction", "TorchHistory", "magi"]
