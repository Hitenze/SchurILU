"""Compare a compressed covariance with blocked products on the original rows."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import schurilu as si
from schurilu import distributed, kernels


def _high_water():
    try:
        import resource
    except ImportError:
        return 0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss*1024)


def benchmark(args: Any):
    rows = distributed.RowLayout.from_global_size(args.n) if args.mpi else None
    start, count = (0, args.n) if rows is None else (rows.start, rows.nloc)
    if args.engine == "torch":
        import torch
        torch.set_num_threads(args.threads)
    if args.engine == "ptss" and rows is not None:
        raise ValueError("the PTSS baseline runs in one process")

    def sample(d, seed):
        stream = np.random.PCG64(seed).advance(start*d)
        return np.random.Generator(stream).random((count, d))

    def timed(fn):
        if rows is not None:
            rows.comm.Barrier()
        t0 = perf_counter()
        result = fn()
        seconds = perf_counter()-t0
        return result, seconds if rows is None else float(rows.max(seconds))

    def median(fn):
        result = [timed(fn)[1] for _ in range(args.repeat)]
        return float(np.median(result))

    def relative(X, Y):
        norm: Any = np.linalg.norm if rows is None else rows.norm
        return float(norm(X-Y)/max(norm(Y), 1.e-300))

    def peak():
        return _high_water() if rows is None else int(rows.max(_high_water()))

    X, B = sample(args.dim, args.seed), sample(args.rhs, args.seed+1)-.5
    if args.design == "grid":
        X = ((np.arange(start, start+count)+.5)/args.n)[:, None]
    options = dict(kind=args.kind, noise=args.noise, length_scale=args.scale)
    oracle = kernels.matrix(X, layout=rows, **options)
    kwargs: dict[str, Any] = dict(options, layout=rows, storage=args.storage,
                                  compression_tol=args.tol, leaf_size=args.leaf,
                                  engine=args.engine)
    if args.engine == "ptss":
        kwargs["nthreads"] = args.threads
    else:
        kwargs.update(max_rank=args.max_rank, sample_size=args.samples, max_bytes=args.max_bytes)
        if args.storage == "h2":
            kwargs["eta"] = args.eta
    stats: dict[str, Any] = dict(options=vars(args), processes=1 if rows is None else rows.size,
                                 peak_before_bytes=peak())
    H, stats["setup_seconds"] = timed(lambda: kernels.matrix(X, **kwargs))
    stats["peak_after_setup_bytes"] = peak()
    product, stats["first_seconds"] = timed(lambda: H @ B)
    stats["product_seconds"] = median(lambda: H @ B)
    data = H.storage_stats()
    stats["local_storage"] = [data] if rows is None else rows.comm.allgather(data)
    exact, _ = timed(lambda: oracle @ B)
    stats["reference_seconds"] = median(lambda: oracle @ B)
    stats["product_relative_error"] = relative(product, exact)
    if args.storage == "hss" and args.solve:
        if args.engine == "ptss":
            P = H
            if args.noise:
                raise ValueError("optional PTSS HSS solve requires --noise 0")
        else:
            P, stats["factor_seconds"] = timed(lambda: H.factorize(max_front_bytes=args.front_bytes))
            stats["logdet"] = P.logdet()
        U, stats["first_solve_seconds"] = timed(lambda: P.solve(B))
        stats["peak_after_solve_bytes"] = peak()
        stats["solve_seconds"] = median(lambda: P.solve(B))
        stats["represented_residual"] = relative(H @ U, B)
        stats["original_residual"] = relative(oracle @ U, B)
        f = P.storage_stats()
        stats["local_factors"] = [f] if rows is None else rows.comm.allgather(f)
        if args.engine != "ptss":
            history: list[Any] = []
            solve = si.pcg if rows is None else distributed.pcg
            (V, info), stats["refine_seconds"] = timed(
                lambda: solve(oracle, B, M=P, x0=U, tol=1.e-9, method="pseudo",
                              maxiter=100, callback=history.append))
            stats["corrected_residual"] = relative(oracle @ V, B)
            stats["pcg_iterations"] = len(history)
            stats["pcg_status"] = np.atleast_1d(info).tolist()
    if args.dense_check:
        # Compute diagnostics last. They must not affect the reported peak
        # RSS, compression/solve times or memory of the benchmarked path.
        A = oracle.block(slice(None), slice(None))
        spectrum = np.linalg.eigvalsh(A)
        lo, hi = float(spectrum[0]), float(spectrum[-1])
        stats["dense_min_eigenvalue"], stats["dense_max_eigenvalue"] = lo, hi
        stats["dense_condition"] = hi/lo if lo > 0. and np.isfinite(hi/lo) else None
        stats["dense_spd_resolved"] = bool(lo > np.finfo(A.dtype).eps*hi*len(A))
        if args.solve and stats["dense_spd_resolved"]:
            ref = np.linalg.solve(A, B)
            stats["dense_logdet"] = float(np.log(spectrum).sum())
            stats["dense_solve_residual"] = relative(A @ ref, B)
            stats["solution_relative_error"] = relative(U, ref)
            if args.engine != "ptss":
                stats["corrected_solution_relative_error"] = relative(V, ref)
    return stats, (rows is None or rows.rank == 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mpi", action="store_true")
    p.add_argument("--solve", action="store_true")
    p.add_argument("--design", choices=["random", "grid"], default="random")
    p.add_argument("--dense-check", action="store_true",
                   help="build a dense reference at the end of a local run")
    p.add_argument("--engine", choices=["scipy", "torch", "ptss"], default="scipy")
    p.add_argument("--storage", choices=["h2", "hss"], default="h2")
    p.add_argument("--kind", choices=["gaussian", "matern32", "matern52"], default="gaussian")
    p.add_argument("--output")
    for key, default in (("n", 1536), ("dim", 2), ("rhs", 3), ("seed", 10), ("leaf", 48),
                         ("samples", 96), ("threads", 1), ("repeat", 5)):
        p.add_argument("--"+key, type=int, default=default)
    for key in ("max-rank", "max-bytes", "front-bytes"):
        p.add_argument("--"+key, type=int)
    for name, value in (("tol", 1.e-5), ("eta", .5), ("scale", .19), ("noise", .1)):
        p.add_argument("--"+name, type=float, default=value)
    args = p.parse_args()
    if min(args.n, args.rhs, args.dim, args.repeat, args.threads) < 1:
        p.error("counts must be positive")
    if args.solve and args.storage != "hss":
        p.error("use --storage hss to solve")
    if args.design == "grid" and args.dim != 1:
        p.error("use --dim 1 for equally spaced points")
    if args.dense_check and args.mpi:
        p.error("run --dense-check on the same points in local mode")
    stats, root = benchmark(args)
    if root:
        data = json.dumps(stats, indent=2, allow_nan=False)
        if args.output:
            Path(args.output).write_text(data+"\n", encoding="utf-8")
        else:
            print(data)


if __name__ == "__main__":
    main()
