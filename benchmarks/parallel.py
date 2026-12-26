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
import schurilu.parallel as sip
from schurilu.utils import fd3d

CASES: dict[str, tuple[Callable[..., sip.Prepared], dict[str, Any]]] = {
    "ilu0": (sip.ilu0, {"check_stability": False}),
    "multicolor": (sip.ilu0, {"ordering": "multicolor", "check_stability": False}),
    "iluk": (sip.iluk, {"ordering": "nd", "lfil": 1, "check_stability": False}),
    "ilut": (sip.ilut, {"ordering": "nd", "droptol": .01, "lfil": 8,
                       "check_stability": False}),
    "fsai0": (sip.fsai0, {}),
    "arms": (sip.arms, {"nlev": 3, "lfil": 10}),
    "armsc": (sip.arms, {"nlev": 3, "variant": "armsc", "tol_ind": .85, "last": "ilut",
                        "check_stability": False}),
    "gemslr": (sip.GeMSLR, {"nlev": 3, "rank_k": 4, "lfil": 10, "check_stability": False}),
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
    # armsc ends in a long dependency chain, so its setup is slow even serially; run it on request.
    parser.add_argument("--methods", choices=[*CASES, "plain"], nargs="+",
                        default=[name for name in CASES if name != "armsc"])
    args = parser.parse_args()
    if min(args.size, args.rhs, args.repeats, *args.threads) < 1:
        parser.error("sizes, repeats and thread counts must be positive")

    A = fd3d(args.size, args.size, args.size)
    B = np.asfortranarray(np.random.default_rng(42).standard_normal((A.shape[0], args.rhs)))
    b = B[:, 0]
    product = sip.SpMV(A)
    expected = np.zeros_like(b)
    np.add.at(expected, np.repeat(np.arange(len(b)), np.diff(A.indptr)), A.data * b[A.indices])
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["method", "n", "threads", "rhs", "setup_ms", "vector_ms", "batch_ms",
                  "fgmres_ms", "iterations", "relative_residual", "spmv_ms", "workers"])
    for name in args.methods:
        reference = None
        first_solve = None
        for threads in args.threads:
            torch.set_num_threads(threads)
            workers = sip._runtime.team_size()
            np.testing.assert_array_equal(product(b), expected)
            spmv = milliseconds(product, 3 * args.repeats, b)
            M = None
            setup = vector = batch = None
            if name != "plain":
                method, options = CASES[name]
                M = method(A, **options)
                X = M(B)
                if reference is None:
                    reference = X
                np.testing.assert_array_equal(X, reference)
                np.testing.assert_array_equal(M(b), X[:, 0])
                setup = milliseconds(method, args.repeats, A, **options)
                vector = milliseconds(M, 3 * args.repeats, b)
                batch = milliseconds(M, args.repeats, B)
            system = product if M is None else A
            history: list[float] = []
            params: dict[str, Any] = {
                "M": M, "restart": 30, "maxiter": 1000 if M is None else 300, "tol": 1e-8,
            }
            x, info = si.fgmres(system, b, callback=history.append, **params)
            residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
            if info or not residual <= 1e-8:
                raise RuntimeError(f"{name} failed with info={info}, residual={residual}")
            if first_solve is None:
                first_solve = x, history
            else:
                np.testing.assert_array_equal(x, first_solve[0])
                np.testing.assert_array_equal(history, first_solve[1])
            elapsed = milliseconds(si.fgmres, args.repeats, system, b, **params)
            out.writerow([name, A.shape[0], threads, args.rhs, setup, vector, batch,
                          elapsed, len(history), residual, spmv, workers])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
