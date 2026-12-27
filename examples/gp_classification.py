"""Three-class GP classification. Add --mpi when launching with mpiexec."""

import argparse

import numpy as np

from schurilu import distributed, kernels
from schurilu.gp.classification import fit_classifier


def clusters(n, seed, mpi):
    centers = np.array([[-1., 0.], [.25, 1.], [1., -.75]])
    if mpi:
        rows = distributed.RowLayout.from_global_size(n)
        u = rows.random(seed, 2)
        labels = np.arange(rows.start, rows.stop) % len(centers)
    else:
        rows = None
        u = np.random.default_rng(seed).random((n, 2))
        labels = np.arange(n) % len(centers)
    return centers[labels] + .8*(u-.5), labels, rows


def main(mpi=False):
    X, y, rows = clusters(60, 7, mpi)
    Z, labels, _ = clusters(17, 23, mpi)
    K = kernels.matrix(X, layout=rows, length_scale=.5, noise=.05, block_size=32)
    model = fit_classifier(K, y, rank=12, tol=1.e-8, seed=40)
    result = model.predict(Z, batch_size=6, samples=256)
    correct = np.count_nonzero(labels == result.labels)
    if rows is not None:
        correct = rows.sum(correct)
    if rows is None or not rows.rank:
        print(f"Accuracy {correct}/17")
        print("Training relative residuals", model.info["relative_residuals"])
        print("Largest prediction relative residual", result.info["max_relative_residual"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpi", action="store_true")
    main(parser.parse_args().mpi)
