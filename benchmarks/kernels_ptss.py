"""Run each PTSS compression / construction comparison in a fresh process."""

import argparse
import json
import resource
import sys
from time import perf_counter

import numpy as np

from schurilu.kernels import matrix, ptss


def peak_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def relative(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def run(args):
    __import__("ptss")  # exclude imports from native setup timing
    rng = np.random.default_rng(35)
    x = (.47 * np.arange(args.n) + rng.uniform(-.04, .04, args.n))[:, None]
    z = rng.normal(size=(len(x), 4))
    options = dict(kind="matern52", length_scale=.65, amplitude=1.23)
    build = dict(**options, compression_tol=args.tol, leaf_size=args.leaf_size,
                 impl=args.impl, nthreads=args.threads)
    baseline = peak_bytes()
    factory = {"hss": ptss.hss, "h2": ptss.h2, "schur": ptss.schur_hss}[args.storage]
    start = perf_counter()
    result = factory(x, **build)
    setup = perf_counter() - start
    peak = peak_bytes()
    kernel = result[0] if args.storage == "schur" else result
    ref = matrix(x, **options)
    report = dict(**vars(args), setup_seconds=setup, baseline_peak_bytes=baseline,
                  through_setup_peak_bytes=peak,
                  representation_bytes=kernel.storage_stats()["total_representation_bytes"],
                  product_error=relative(kernel @ z, ref @ z))
    if args.storage != "h2":
        answer = kernel.solve(z)
        report.update(compressed_residual=relative(kernel @ answer, z),
                      original_residual=relative(ref @ answer, z))
    if args.storage == "schur":
        s = result[1]
        report.update(s_bytes=s.storage_stats()["total_representation_bytes"],
                      s_compressed_residual=relative(s @ s.solve(z), z))
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--storage", choices=("h2", "hss", "schur"), default="hss")
    parser.add_argument("--impl", choices=("serial", "omp_v1"), default="serial")
    parser.add_argument("--leaf-size", type=int, default=32)
    parser.add_argument("--tol", type=float, default=1.e-6)
    parser.add_argument("--threads", type=int, default=1)
    run(parser.parse_args())
