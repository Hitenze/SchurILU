from __future__ import annotations

import argparse
import csv
import sys
import time
from statistics import median
from typing import Any, Callable

import numpy as np
import torch

import schurilu as si
from schurilu import parallel
from schurilu.utils import fd3d

CASES: dict[str, tuple[Callable[..., parallel.Prepared], dict[str, Any]]] = {
    "ilu0": (parallel.ilu0, {}),
    "multicolor": (parallel.ilu0, {"ordering": "multicolor"}),
    "iluk": (parallel.iluk, {"ordering": "nd", "lfil": 1}),
    "ilut": (parallel.ilut, {"ordering": "nd", "droptol": .01, "lfil": 8}),
    "fsai0": (parallel.fsai0, {}),
    "arms": (parallel.arms, {"nlev": 3, "lfil": 10}),
    "armsc": (parallel.arms, {"nlev": 3, "variant": "armsc", "tol_ind": .85, "last": "ilut"}),
    "gemslr": (parallel.GeMSLR, {"nlev": 3, "rank_k": 4, "lfil": 10}),
}


def milliseconds(fn, repeats, *args, **kwargs):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn(*args, **kwargs)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return round(median(samples), 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--rhs", type=int, default=8)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--methods", choices=CASES, nargs="+", default=list(CASES))
    args = parser.parse_args()
    if min(args.size, args.rhs, args.repeats, *args.threads) < 1:
        parser.error("sizes, repeats and thread counts must be positive")

    A = fd3d(args.size, args.size, args.size)
    B = np.asfortranarray(np.random.default_rng(42).standard_normal((A.shape[0], args.rhs)))
    b = B[:, 0]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["method", "n", "threads", "rhs", "setup_ms", "vector_ms", "batch_ms",
                  "fgmres_ms", "iterations", "relative_residual"])
    for name in args.methods:
        method, options = CASES[name]
        reference = None
        for threads in args.threads:
            torch.set_num_threads(threads)
            M = method(A, **options)
            X = M(B)
            if reference is None:
                reference = X
            np.testing.assert_array_equal(X, reference)
            np.testing.assert_array_equal(M(b), X[:, 0])
            setup = milliseconds(method, args.repeats, A, **options)
            vector = milliseconds(M, 3 * args.repeats, b)
            batch = milliseconds(M, args.repeats, B)
            history: list[float] = []
            params: dict[str, Any] = {"M": M, "restart": 30, "maxiter": 300, "tol": 1e-8}
            x, info = si.fgmres(A, b, callback=history.append, **params)
            residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
            if info or not residual <= 1e-8:
                raise RuntimeError(f"{name} failed with info={info}, residual={residual}")
            elapsed = milliseconds(si.fgmres, args.repeats, A, b, **params)
            out.writerow([name, A.shape[0], threads, args.rhs, setup, vector, batch,
                          elapsed, len(history), residual])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
