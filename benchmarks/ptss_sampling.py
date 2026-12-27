"""Sampling error, empirical bias and cost of a finite-depth GP objective."""
from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np

from schurilu import estimators as est, kernels


def run(args):
    n = args.points
    if min(n, args.seeds) < 2 or not 0 <= args.base < args.depth <= n:
        raise ValueError("require n, seeds >= 2 and 0 <= base < depth <= n")
    rng = np.random.default_rng(34)
    X = rng.random((n, 2))
    y = np.sin(4.*X[:, 0]) + .3*rng.normal(size=n)
    K = kernels.matrix(X, noise=.25, length_scale=.3, amplitude=1.2)
    keys = ["length_scale", "amplitude", "noise"]
    t0 = perf_counter()
    P = kernels.nystrom(K, rank=min(n, args.rank), seed=5)
    setup = perf_counter() - t0
    H = K @ np.eye(n)
    x = np.linalg.solve(H, y)
    target = [.5*(n*np.log(2.*np.pi) + y @ x + np.linalg.slogdet(H)[1])]
    for key in keys:
        D = K.derivative(key) @ np.eye(n)
        target.append(.5*(np.trace(np.linalg.solve(H, D)) - x @ D @ x))
    summary = dict(options=vars(args), columns=["loss", *keys], exact=target, setup_seconds=setup)
    p = est.truncation_probabilities(args.base, args.depth, decay=args.decay)
    for mode in ("ordinary", "control"):
        draws = []
        steps = []
        t0 = perf_counter()
        for seed in range(args.seeds):
            result = est.ptss_loss(K, y, base=args.base, maxiter=args.depth, P=P, seed=seed,
                                   probes=args.probes, probabilities=p, nsamples=args.samples,
                                   control_variate=(mode == "control"))
            draws.append(np.r_[result.loss, result.gradient])
            steps.append(result.plan.limit)
        elapsed = perf_counter() - t0
        values = np.array(draws)
        std = values.std(axis=0, ddof=1)
        summary[mode] = dict(mean=values.mean(axis=0).tolist(),
                             empirical_bias=(values.mean(axis=0)-target).tolist(),
                             variance=(std**2).tolist(),
                             stderr=(std/np.sqrt(len(draws))).tolist(),
                             seconds=elapsed, mean_max_depth=float(np.mean(steps)))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option, default in (("seeds", 32), ("points", 64), ("base", 5), ("depth", 19),
                            ("probes", 6), ("rank", 16), ("samples", 2)):
        parser.add_argument("--" + option, type=int, default=default)
    parser.add_argument("--decay", type=float, default=.25)
    print(json.dumps(run(parser.parse_args()), indent=2, allow_nan=False))
