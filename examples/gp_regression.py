"""Fit a small GP with an auditable basis sum. Add --mpi to use local rows."""

import argparse

import numpy as np

from schurilu import distributed, kernels
from schurilu.gp.regression import fit_regressor


def points(n, mpi):
    rows = distributed.RowLayout.from_global_size(n) if mpi else None
    local = np.arange(rows.start, rows.stop) if rows is not None else np.arange(n)
    return (local/(n-1))[:, None], rows


def main(mpi):
    X, rows = points(10, mpi)
    Z, _ = points(7, mpi)
    y = np.sin(7.*X[:, 0])
    K = kernels.matrix(X, layout=rows, length_scale=.55, noise=.2)
    training = dict(parameters="length_scale", probes="basis", m=10,
                    max_steps=10, bounds={"length_scale": (.1, 1.)})
    model = fit_regressor(K, y, rank=4, tol=1.e-10, optimize=training)
    prediction = model.predict(Z, batch_size=3)
    error = np.sum((prediction.mean-np.sin(7.*Z[:, 0]))**2)
    if mpi:
        error = rows.sum(error)
    if rows is None or rows.rank == 0:
        history = model.training
        assert history is not None
        print("Initial and final loss", history.initial.loss, history.final.loss)
        print("Optimizer stop", history.message)
        print("Fitted length scale", model.kernel.length_scale)
        print("Root mean square error", np.sqrt(error/7))
        print("Prediction variance error bound", prediction.info["variance_error_bound"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpi", action="store_true")
    main(parser.parse_args().mpi)
