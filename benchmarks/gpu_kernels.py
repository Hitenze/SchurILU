"""Check and time products, fsai0, ILU(0), ILUT and triangular solves on an NVIDIA GPU against the CPU.

python benchmarks/gpu_kernels.py --size 100

Every line has the relative difference between the results on the GPU and on the CPU. Use
--device cpu to run the same kernels on CPU tensors.
"""
from __future__ import annotations

import argparse
import statistics
import time
import warnings
from typing import Any

import numpy as np
import torch
from scipy import sparse

import schurilu as si
import schurilu.parallel as sip
from schurilu.gpu import GpuMatrix
from schurilu.gpu._prepare import prepare
from schurilu.utils import fd3d

warnings.simplefilter("ignore", UserWarning)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--size", type=int, default=100, help="points per side of the 3D grid")
parser.add_argument("--rhs", type=int, default=8, help="right-hand sides in a block")
parser.add_argument("--repeats", type=int, default=10)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
device = torch.device(args.device)
gpu = device.type != "cpu"


def seconds(func, repeats=1):
    """The median time of func and its last result, with all work on the GPU finished."""
    times = []
    result: Any = None
    for _ in range(repeats + 1):    # the first call warms up
        if gpu:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        result = func()
        if gpu:
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:]), result


def difference(x, y):
    return float(np.abs(x.cpu().numpy() - y).max() / np.abs(y).max())


def pcg(apply, solve, b, tol=1e-8, limit=2000):
    """Conjugate gradients on tensors. Return the number of steps."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = z = solve(r)
    rho = torch.dot(r, z)
    goal = tol * float(torch.linalg.norm(b))
    for step in range(1, limit + 1):
        q = apply(p)
        alpha = rho / torch.dot(p, q)
        x += alpha * p
        r -= alpha * q
        if float(torch.linalg.norm(r)) <= goal:
            return step
        z = solve(r)
        rho, previous = torch.dot(r, z), rho
        p = z + rho / previous * p
    return limit


if gpu:
    print(f"{torch.cuda.get_device_name(device)}, CUDA {torch.version.cuda}")
print(f"torch {torch.__version__}, {torch.get_num_threads()} CPU threads, schurilu {si.__version__}")
A = fd3d(args.size, args.size, args.size)
n = A.shape[0]
rng = np.random.default_rng(0)
b, B = rng.standard_normal(n), rng.standard_normal((n, args.rhs))
upload, G = seconds(lambda: GpuMatrix(A, device=device))
x, X = torch.from_numpy(b).to(G.device), torch.from_numpy(B).to(G.device)
print(f"7-point Laplacian, n={n}, nnz={A.nnz}, copy to the device {1e3 * upload:.1f} ms\n")
print(f"{'':24s}{'setup ms':>10s}{'CPU':>10s}{'1 rhs ms':>10s}{'CPU':>10s}"
      f"{f'{args.rhs} rhs ms':>10s}{'CPU':>10s}{'difference':>12s}{'steps':>7s}")


def compare(name, build, build_cpu, krylov=True):
    setup, M = seconds(build)
    setup_cpu, H = seconds(build_cpu)
    one, y = seconds(lambda: M(x), args.repeats)
    one_cpu, z = seconds(lambda: H(b), args.repeats)
    many, Y = seconds(lambda: M(X), args.repeats)
    many_cpu, Z = seconds(lambda: H(B), args.repeats)
    steps = str(pcg(G, M, x)) if krylov else ""
    print(f"{name:24s}" + "".join(f"{1e3 * v:10.2f}" for v in (setup, setup_cpu, one, one_cpu, many, many_cpu))
          + f"{max(difference(y, z), difference(Y, Z)):12.1e}{steps:>7s}", flush=True)
    return M


compare("product", lambda: G, lambda: sip.SpMV(A), krylov=False)
compare("fsai0", lambda: si.fsai0(G), lambda: sip.fsai0(A))
for ordering in ("multicolor", "nd", "wavefront"):
    M = compare(f"ilu0 {ordering}", lambda: sip.ilu0(G, ordering=ordering),
                lambda: sip.ilu0(A, ordering=ordering))
    print(f"{'':4s}steps in the solves with L and U: {M.levels}")
options: Any = dict(droptol=1e-2, lfil=10, ordering="nd")
M = compare("ilut nd, setup on CPU", lambda: sip.ilut(G, **options), lambda: sip.ilut(A, **options),
            krylov=False)    # not symmetric
print(f"{'':4s}steps in the solves with L and U: {M.levels}")

# cuSPARSE through PyTorch, which analyses the factor in every call.
F = sip.ilut(A, **options).factor
L = sparse.csr_matrix(F.L + sparse.eye(n))
L.sort_indices()
ptr, col, val = (torch.from_numpy(v).to(G.device) for v in (L.indptr, L.indices, L.data))
T = torch.sparse_csr_tensor(ptr, col, val, size=L.shape, check_invariants=False)
only = prepare(si.ILUResult(F.L, np.ones(n), sparse.csr_matrix((n, n))), device)
one, y = seconds(lambda: torch.triangular_solve(x[:, None], T, upper=False)[0], 3)
own, z = seconds(lambda: only.solve(x), 3)
print(f"{'':4s}solve with L alone: {1e3 * own:.2f} ms, torch.triangular_solve {1e3 * one:.2f} ms, "
      f"difference {difference(z, y[:, 0].cpu().numpy()):.1e}")
if gpu:
    print(f"\npeak memory {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB")
