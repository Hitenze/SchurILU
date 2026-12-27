"""One Gaussian kernel for extreme eigenpairs and preconditioned systems.

python examples/05_kernel_solvers.py --verify
python examples/05_kernel_solvers.py --engine torch --threads 4
mpiexec -n 2 python examples/05_kernel_solvers.py --mpi --verify
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any, Callable

import numpy as np
import scipy.linalg as la
from scipy.spatial.distance import cdist
import schurilu as si
from schurilu import eigen, kernels


def points(seed, start, count, width):
    random = np.random.Generator(np.random.PCG64(seed).advance(start * width))
    return random.random((count, width))


def run(args):
    if args.engine == "torch":
        import torch
        torch.set_num_threads(args.threads)
    rows = None
    start, count = 0, args.n
    extreme: Callable[..., Any] = eigen.extreme
    pcg: Callable[..., Any] = si.pcg
    if args.mpi:
        from schurilu import distributed
        rows = distributed.RowLayout.from_global_size(args.n)
        start, count = rows.start, rows.nloc
        extreme, pcg = eigen.mpi.extreme, distributed.pcg

    X = points(17, start, count, 2)
    B = points(18, start, count, 3) - .5
    if rows is not None:
        rows.comm.Barrier()
    t0 = time.perf_counter()
    K = kernels.matrix(X, layout=rows, length_scale=.23, noise=.2, engine=args.engine,
                       block_size=256, compile=args.compile)
    P = kernels.nystrom(K, rank=24, seed=31)
    t1 = time.perf_counter()
    eig = extreme(K, 3, which="LA", v0=B[:, 0], m=24, tol=1e-9)
    t2 = time.perf_counter()
    history: list[Any] = []
    U, info = pcg(K, B, M=P, method="pseudo", tol=1e-9, maxiter=250,
                  callback=history.append)
    t3 = time.perf_counter()
    if np.any(info) or not eig.converged:
        raise RuntimeError(f"linear status {info}, eigenpairs converged {eig.converged}")
    w, V = eig
    def norms(value):
        return rows.column_norms(value) if rows is not None else la.norm(value, axis=0)
    linear = float(max(norms(K @ U - B) / norms(B)))
    residual = float(max(norms(K @ V - V*w)))
    if not (linear <= 1.01e-9 and residual <= 1.01e-9):
        raise ArithmeticError((linear, residual))
    elapsed = np.array([t1-t0, t2-t1, t3-t2])
    if rows is not None:
        elapsed = rows.max(elapsed)
    report = dict(n=args.n, ranks=1 if rows is None else rows.size, engine=args.engine,
                  threads=args.threads, compile=args.compile, cache_bytes=K.cache_bytes,
                  top3=w.tolist(), eigen_max_abs=residual, pcg_max_rel=linear,
                  iterations=len(history), setup_seconds=float(elapsed[0]),
                  eigen_seconds=float(elapsed[1]), pcg_seconds=float(elapsed[2]))
    # Verification only. The normal solve path never gathers the points or vectors.
    if args.verify:
        if rows is not None:
            gathered = [rows.gather(value) for value in (X, B, U, V)]
            if rows.rank == 0:
                X, B, U, V = (np.asarray(value) for value in gathered)
        if rows is None or rows.rank == 0:
            ref = np.exp(-.5 * cdist(X, X, "sqeuclidean")/.23**2) + .2*np.eye(args.n)
            expected = la.eigvalsh(ref, subset_by_index=(args.n-3, args.n-1))[::-1]
            np.testing.assert_allclose(w, expected, rtol=0., atol=1e-9)
            np.testing.assert_allclose(V.T @ V, np.eye(3), atol=1e-10)
            err = float(max(la.norm(ref @ V - V*w, axis=0)))
            rel = float(max(la.norm(ref @ U - B, axis=0)/la.norm(B, axis=0)))
            if not (err <= 1.01e-9 and rel <= 1.01e-9):
                raise ArithmeticError((err, rel))
            report.update(dense_eigen_max_abs=err, dense_pcg_max_rel=rel)
    if rows is None or rows.rank == 0:
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1025)
    parser.add_argument("--engine", choices=("scipy", "torch"), default="scipy")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.n < 25 or args.threads < 1:
        parser.error("choose n >= 25 and at least one thread")
    if args.engine != "torch" and (args.threads != 1 or args.compile):
        parser.error("--threads and --compile apply to the torch engine")
    run(args)
