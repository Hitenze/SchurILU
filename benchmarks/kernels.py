"""Compare CPU product, neighborhood and solve costs at a fixed accuracy.

Use one process per thread count. Set OPENBLAS_NUM_THREADS and MKL_NUM_THREADS
before starting Python. Compilation timings include any pre-existing disk cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import scipy

import schurilu as si
from schurilu import kernels


def timed(fn):
    start = perf_counter()
    result = fn()
    return result, 1e3 * (perf_counter() - start)


def samples(fn, n):
    return median(timed(fn)[1] for _ in range(n))


def benchmark(args):
    if args.engine != "scipy":
        import torch
        torch.set_num_threads(args.threads)
    rng = np.random.default_rng(23)
    dtype = np.dtype(args.dtype)
    X = rng.uniform(size=(args.n, args.dim)).astype(dtype)
    B = rng.normal(size=(args.n, args.rhs)).astype(dtype)
    C = rng.integers(0, args.n, size=(args.batch_size, min(args.n, args.width)))
    length = np.sqrt(args.dim) / 4
    if args.ard:
        length = length * np.linspace(.8, 1.4, args.dim)
    options = dict(kind=args.kind, length_scale=length,
                   noise=.2, block_size=args.block_size)
    reference = kernels.matrix(X, **options)
    P, prec_ms = (None, 0.) if args.rank is None else timed(
        lambda: kernels.nystrom(reference, rank=args.rank, seed=31))
    expected = reference @ B
    local = reference.local_blocks(C)
    if args.fsai:
        pattern = kernels.neighbor_pattern(reference, neighbors=C.shape[1] - 1)
        inverse = kernels.fsai(reference, pattern=pattern, batch_size=args.batch_size).solve(B)
    tol = 2.e-5 if dtype == np.float32 else 1.e-10
    modes = [(engine, False) for engine in ("scipy", "torch")
             if args.engine in ("both", engine)]
    if args.compile and args.engine != "scipy":
        modes.append(("torch", True))
    if args.ptss:
        # The native extension can change the calling thread's OpenMP
        # settings. Keep it last and measure a direct product, without H².
        modes.append(("ptss", False))
    for engine, compiled in modes:
        direct = engine == "ptss"
        extra = dict(nthreads=args.threads) if direct else dict(compile=compiled)
        op, setup = timed(lambda: kernels.matrix(X, engine=engine, **extra, **options))
        output, first = timed(lambda: op @ B)
        error = float(np.linalg.norm(output - expected) / np.linalg.norm(expected))
        if not error <= tol:
            raise AssertionError(error)
        name = engine + ("_compiled" if compiled else "")
        row = dict(engine=name, setup_ms=setup, first_ms=first, product_rel=error,
                   product_ms=samples(lambda: op @ B, args.repeats))
        if not direct:
            blocks, local_first = timed(lambda: op.local_blocks(C))
            np.testing.assert_allclose(blocks, local, rtol=tol, atol=tol)
            row.update(local_first_ms=local_first,
                       local_ms=samples(lambda: op.local_blocks(C), args.repeats))
        if args.cross:
            count = (args.n + 1) // 2
            cross = kernels.matrix(X[:count], X, engine=engine, **extra,
                                   **dict(options, noise=0.))
            target = expected[:count] - options["noise"] * B[:count]
            np.testing.assert_allclose(cross @ B, target, rtol=tol, atol=tol)
            row.update(cross_ms=samples(lambda: cross @ B, args.repeats))
        if args.fsai and not direct:
            def factor():
                return kernels.fsai(op, pattern=pattern, batch_size=args.batch_size)

            np.testing.assert_allclose(factor().solve(B), inverse, atol=tol, rtol=tol)
            row.update(fsai_setup_ms=samples(factor, args.repeats))
        if args.solve:
            row.update(solve(op, B, reference, tol, args.solve_repeats or args.repeats, P))
            row["preconditioner_ms"] = prec_ms
        yield row
        if args.cache_bytes and not direct:
            cache, build = timed(lambda: op.cached(max_bytes=args.cache_bytes))
            np.testing.assert_allclose(cache @ B, expected, atol=tol, rtol=tol)
            cached = dict(engine=name + "_cached", build_ms=build, cache_bytes=cache.cache_bytes,
                          product_ms=samples(lambda: cache @ B, args.repeats))
            if args.solve:
                cached.update(solve(cache, B, reference, tol, args.solve_repeats or args.repeats, P))
                cached["preconditioner_ms"] = prec_ms
            yield cached


def solve(op, rhs, reference, tol, repeats, preconditioner):
    steps = 0

    def count(_):
        nonlocal steps
        steps += 1

    def run():
        nonlocal steps
        steps = 0
        x, status = si.pcg(op, rhs, method="pseudo", M=preconditioner,
                           tol=tol, maxiter=500, callback=count)
        if np.any(np.asarray(status) != 0):
            raise ArithmeticError(f"PCG failed after {steps} steps, status {status}")
        return x

    sol, first = timed(run)
    first_steps = steps
    measured = np.linalg.norm(reference @ sol.reshape(rhs.shape) - rhs, axis=0)
    measured /= np.linalg.norm(rhs, axis=0)
    if not max(measured) <= 1.1 * tol:
        raise AssertionError(measured)
    return dict(solve_first_ms=first, solve_ms=samples(run, repeats),
                solve_rel=float(max(measured)), iterations=first_steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--rhs", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--engine", choices=("scipy", "torch", "both"), default="both")
    parser.add_argument("--ptss", action="store_true",
                        help="append direct, uncached products using a separate PTSS installation")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=64,
                        help="Neighborhood size including the central point")
    parser.add_argument("--ard", action="store_true")
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--fsai", action="store_true")
    parser.add_argument("--kind", choices=["gaussian", "matern32", "matern52"], default="gaussian")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--solve", action="store_true")
    parser.add_argument("--rank", type=int,
                        help="use the same SciPy Nyström factor for all solves")
    parser.add_argument("--solve-repeats", type=int, help="override --repeats for PCG")
    parser.add_argument("--cache-bytes", type=int, default=0)
    parser.add_argument("--output", help="write the JSON report to a file")
    args = parser.parse_args()
    if min(args.n, args.dim, args.rhs, args.block_size, args.threads, args.repeats,
           args.width, args.batch_size) < 1:
        parser.error("sizes, threads and repetitions must be positive")
    if args.rank is not None and (not args.solve or not 1 <= args.rank <= args.n):
        parser.error("use --rank in [1, n] together with --solve")
    if args.solve_repeats is not None and (not args.solve or args.solve_repeats < 1):
        parser.error("use a positive --solve-repeats with --solve")
    if args.ptss and args.ard:
        parser.error("--ptss requires a scalar length scale, omit --ard")
    threads = {name: os.environ.get(name) for name in
               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    report = dict(options=vars(args), schurilu=si.__version__, numpy=np.__version__,
                  scipy=scipy.__version__, thread_environment=threads,
                  backend=si.get_backend(), results=list(benchmark(args)),
                  torch=getattr(sys.modules.get("torch"), "__version__", None))
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        Path(args.output).write_text(data+"\n", encoding="utf-8")
    else:
        print(data)
