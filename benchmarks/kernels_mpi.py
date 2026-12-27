"""Time exact distributed kernel products and neighborhood batches.

Launch via mpiexec. As a correctness check on small inputs, each rank also
evaluates the serial SciPy operator outside the timed region.
"""

from __future__ import annotations

import argparse
import json
from statistics import median

import numpy as np
from mpi4py import MPI

from schurilu import kernels
from schurilu.distributed import RowLayout


def benchmark(args):
    rows = RowLayout.from_global_size(args.n)
    x = rows.random(seed=23, columns=args.dim)
    b = rows.random(seed=47, columns=args.rhs) - .5
    scale = np.sqrt(args.dim) / 4.
    if args.ard:
        scale = scale * np.linspace(.8, 1.4, args.dim)
    rng = np.random.default_rng(97 + rows.rank)
    batch = args.batch_size if rows.nloc else 0
    local = rows.start + rng.integers(max(rows.nloc, 1), size=(batch, args.width))
    mixed = rng.integers(rows.n, size=(args.batch_size, args.width))

    options = dict(kind=args.kind, length_scale=scale, noise=.2, block_size=args.block_size)
    k = kernels.matrix(x, layout=rows, engine=args.engine, exchange=args.exchange, **options)
    noise = k.derivative("noise")
    reference = kernels.matrix(rows.allgather(x), **options)
    full = rows.allgather(b)

    def sample(operation, expected):
        actual = operation()
        rows.checked("check reference", np.testing.assert_allclose, actual, expected,
                     atol=1.e-10, rtol=1.e-10)
        times = []
        for _ in range(args.repeats):
            rows.comm.Barrier()
            start = MPI.Wtime()
            operation()
            elapsed = (MPI.Wtime() - start) * 1000.
            times.append(rows.comm.allreduce(elapsed, op=MPI.MAX))
        return median(times)

    return dict(processes=rows.size, options=vars(args),
                product_ms=sample(lambda: k @ b, (reference @ full)[rows.rows]),
                noise_ms=sample(lambda: noise @ b, b),
                local_ms=sample(lambda: k.local_blocks(local), reference.local_blocks(local)),
                mixed_ms=sample(lambda: k.local_blocks(mixed), reference.local_blocks(mixed)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1025)
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--rhs", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--kind", choices=["gaussian", "matern32", "matern52"], default="gaussian")
    parser.add_argument("--engine", choices=["scipy", "torch"], default="scipy")
    parser.add_argument("--exchange", choices=["ring", "allgather"], default="ring")
    parser.add_argument("--ard", action="store_true")
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if min(args.n, args.dim, args.rhs, args.block_size, args.batch_size,
           args.width, args.repeats) < 1:
        parser.error("sizes and repetitions must be positive")
    result = benchmark(args)
    if MPI.COMM_WORLD.rank == 0:
        print(json.dumps(result, indent=2, allow_nan=False))
