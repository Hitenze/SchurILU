"""Cross-check small Gaussian processes against an installed PTSS extension.

PTSS is used only on rank zero, after the distributed calculations finish.
Reports go to stderr or --output since the extension logs to stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, roots_hermitenorm, softmax

from schurilu import backend, gp, kernels
from schurilu.distributed import RowLayout
from schurilu.kernels import ptss


RAW = np.array([-.43, .72, -.93])
NAMES = ("length_scale", "amplitude", "noise")
PARAMS = dict(zip(NAMES, np.logaddexp(0., RAW)))
DRAWS = 32768


def difference(a, b, limit=2.e-9):
    np.testing.assert_allclose(a, b, rtol=0., atol=limit)
    return float(np.max(np.abs(np.asarray(a) - b)))


def integrate(mean, variance):
    """Tensor-product normal quadrature, feasible for two or three classes."""
    nodes, weights = roots_hermitenorm(36)
    grid = np.indices((len(nodes),) * mean.shape[1]).reshape(mean.shape[1], -1).T
    z = nodes[grid]
    w = weights[grid].prod(axis=1)
    w /= w.sum()
    expected, sd = np.empty_like(mean), np.empty_like(mean)
    for i, (mu, var) in enumerate(zip(mean, variance)):
        p = softmax(mu + z * np.sqrt(var), axis=1)
        expected[i] = w @ p
        sd[i] = np.sqrt(w @ np.square(p - expected[i]))
    return expected, sd


def probability_error(actual, expected, stderr):
    difference(actual.sum(axis=1), np.ones(len(actual)))
    error = np.abs(actual - expected)
    # Include a small quadrature allowance in addition to sampling error.
    if np.any(error > 6. * stderr + 2.e-8):
        raise AssertionError((actual, expected, stderr))
    return float(error.max())


def compare(n_classes, x, y, z, options, score, mean, variance,
            probs=None, uncertainty=None, labels=None):
    classify = n_classes > 1
    ref = (ptss.gpc if classify else ptss.gpr)(x, y, exact=True, nthreads=1, **options)
    raw = np.tile(RAW, n_classes)
    if tuple(score.parameters) != NAMES:
        raise AssertionError(score.parameters)
    difference(score.values, list(PARAMS.values()))
    difference(ref.physical_params(raw), np.tile(score.values, n_classes))
    objective, grad = ref.loss_grad(raw)
    # Tied class parameters give a sum of raw gradients. PTSS normalizes
    # the classification loss by n, and differentiates before softplus.
    scale = len(x) if classify else 1
    tied = grad.reshape(n_classes, 3).sum(axis=0)
    physical = scale * tied / expit(RAW)
    finite = []
    for step in 1.e-5 * np.eye(3):
        h = np.tile(step, n_classes)
        finite.append((ref.loss_grad(raw + h)[0] - ref.loss_grad(raw - h)[0]) / 2.e-5)
    pred = ref.predict(z, raw, seed=579, nsample=DRAWS if classify else None)
    report = dict(schurilu_loss=score.loss, ptss_loss=objective,
                  loss_error=difference(score.loss, scale * objective),
                  physical_gradient=score.gradient.tolist(),
                  gradient_error=difference(score.gradient, physical),
                  raw_gradient_fd_error=difference(tied, finite, 2.e-7),
                  mean_error=difference(mean, pred.mean))
    if not classify:
        report.update(observation_variance_error=difference(variance, pred.variance))
        return report

    # PTSS exposes no GPC variance. Check the latent diagonal independently
    # with dense solves before integrating both probability conventions.
    np.testing.assert_array_equal(ref.classes, np.unique(y))
    np.testing.assert_array_equal(pred.labels, ref.classes[pred.mean.argmax(axis=1)])
    np.testing.assert_array_equal(labels, ref.classes[probs.argmax(axis=1)])
    k = kernels.matrix(x, **options, **PARAMS) @ np.eye(len(x))
    cross = kernels.matrix(x, z, **options, **dict(PARAMS, noise=0.)) @ np.eye(len(z))
    dense_var = np.empty_like(variance)
    for j, label in enumerate(ref.classes):
        d = np.log1p(1. / (.01 + (y == label)))
        sol = np.linalg.solve(k + np.diag(d), cross)
        dense_var[:, j] = PARAMS["amplitude"] ** 2 - (cross * sol).sum(axis=0)
    latent, _ = integrate(mean, dense_var)
    noisy, stddev = integrate(mean, dense_var + PARAMS["noise"])
    report.update(latent_variance_error=difference(variance, dense_var),
                  schurilu_probability_error=probability_error(probs, latent, uncertainty),
                  ptss_probability_error=probability_error(
                      pred.probabilities, noisy, stddev / np.sqrt(DRAWS)),
                  probability_gap=float(np.max(np.abs(probs - pred.probabilities))),
                  noise_effect=float(np.max(np.abs(latent - noisy))))
    return report


def benchmark(args):
    rng = np.random.default_rng(607)
    x = rng.normal(size=(16, 2))
    z = .66 * rng.normal(size=(5, 2))
    z[1] = x[3]  # Duplicate coordinates still represent a new observation.
    rows = RowLayout.from_global_size(len(x)) if args.mpi else None
    test = RowLayout.from_global_size(len(z)) if args.mpi else None
    train_rows = slice(None) if rows is None else rows.rows
    test_rows = slice(None) if test is None else test.rows
    options = dict(kind=args.kind, nu=1.8 if args.kind == "matern" else None)
    k = kernels.matrix(x[train_rows], layout=rows, engine=args.engine, **options, **PARAMS)
    tasks = {}
    for c in (1, 2, 3):
        if c == 1:
            y: np.ndarray = np.cos(3. * x[:, 0]) + .3 * x[:, 1]
            score = gp.regression_loss(k, y[train_rows], probes="basis", m=len(x), tol=1.e-11)
            regression = gp.fit_regressor(k, y[train_rows], tol=1.e-11)
            reg = regression.predict(z[test_rows], batch_size=3, include_noise=True)
            arrays = [reg.mean, reg.variance]
        else:
            ids = np.argsort(np.argsort(x[:, 0])) * c // len(x)
            y = np.array([19, -7, 2])[ids]
            score = gp.classification_loss(k, y[train_rows], probes="basis", m=len(x), tol=1.e-11)
            classifier = gp.fit_classifier(k, y[train_rows], tol=1.e-11)
            pred = classifier.predict(z[test_rows], batch_size=3, quadrature=64, samples=8192, seed=31)
            arrays = [pred.mean, pred.variance, pred.probabilities, pred.probability_error, pred.labels]
        if test is not None:
            arrays = [test.gather(a) for a in arrays]
        tasks[c] = (x, y, z, options, score, *arrays)

    if rows is not None and rows.rank != 0:
        return None
    return dict(backend=backend.get_backend(), engine=args.engine, kernel=args.kind,
                ranks=1 if rows is None else rows.size, n=len(x), raw=RAW.tolist(),
                physical=PARAMS, ptss_draws=DRAWS,
                regression=compare(1, *tasks[1]), binary=compare(2, *tasks[2]),
                multiclass=compare(3, *tasks[3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("scipy", "torch"), default="scipy")
    parser.add_argument("--kind", choices=("gaussian", "matern32", "matern52", "matern"),
                        default="gaussian")
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.engine == "torch" and args.kind == "matern":
        parser.error("general Matérn requires --engine scipy")
    results = benchmark(args)
    if results is not None:
        report = json.dumps(results, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(report, encoding="utf-8")
        else:
            sys.stderr.write(report)
