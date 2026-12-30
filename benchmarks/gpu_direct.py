"""Time cuDSS, dense LU and GeMSLR on an NVIDIA GPU against SuperLU and GeMSLR on the CPU.

python benchmarks/gpu_direct.py --size 48
"""
import argparse
import functools
import time

import numpy as np
import torch

import schurilu as si
from schurilu.gpu import cudss, dense_lu
from schurilu.utils import fd3d

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--size", type=int, default=48, help="points per side of the 3D grid")
parser.add_argument("--k", type=int, default=8, help="domains per level")
parser.add_argument("--rank", type=int, default=20)
parser.add_argument("--repeats", type=int, default=5)
args = parser.parse_args()

A = fd3d(args.size, args.size, args.size)
n = A.shape[0]
b = np.random.default_rng(0).standard_normal(n)
b_gpu = torch.from_numpy(b).cuda()
print(f"{torch.cuda.get_device_name()}, torch {torch.__version__}, CUDA {torch.version.cuda}")
print(f"7-point Laplacian, n={n}, nnz={A.nnz}")


def measure(name, setup, rhs, solves=True):
    torch.cuda.synchronize()
    start = time.perf_counter()
    M = setup()
    torch.cuda.synchronize()
    built = time.perf_counter() - start
    times = []
    for _ in range(args.repeats + 1):  # the first solve warms up
        start = time.perf_counter()
        x = M.solve(rhs)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    line = f"{name:34s} setup {built:8.3f} s  solve {1e3 * np.median(times[1:]):9.2f} ms"
    line += f"  factor entries {si.factor_nnz(M) / 1e6:8.1f} M"
    if solves:
        x = x.cpu().numpy() if isinstance(x, torch.Tensor) else x
        line += f"  residual {np.linalg.norm(A @ x - b) / np.linalg.norm(b):.1e}"
    print(line, flush=True)
    return M


exact = functools.partial(si.superlu, droptol=0)
options = dict(nlev=2, k=args.k, rank_k=args.rank)
measure("SuperLU, CPU", lambda: exact(A), b)
measure("cuDSS", lambda: cudss(A), b_gpu)
measure("cuDSS, no trial solve", lambda: cudss(A, check_stability=False), b_gpu)
M = measure("GeMSLR, ILUT, CPU", lambda: si.GeMSLR(A, **options), b, False)
p, lev_ptr = M.p, M.lev_ptr
options = dict(p=p, lev_ptr=lev_ptr, rank_k=args.rank)
measure("GeMSLR, SuperLU blocks, CPU",
        lambda: si.GeMSLR(A, block_method=exact, last_method=exact, **options), b, False)
last = n - int(lev_ptr[-2])
print(f"GeMSLR on the GPU, last level of order {last}")
measure("GeMSLR, cuDSS last level", lambda: si.GeMSLR(A, device="cuda", last_method=cudss, **options),
        b_gpu, False)
if last <= 20000:
    measure("GeMSLR, dense last level",
            lambda: si.GeMSLR(A, device="cuda", last_method=dense_lu, **options), b_gpu, False)
nB = int(lev_ptr[1])
P = A[p][:, p].tocsr()
start = time.perf_counter()
M = cudss(P, nB=nB)
torch.cuda.synchronize()
print(f"Schur complement of order {n - nB}: {time.perf_counter() - start:.3f} s, "
      f"{M.S.values().numel() / 1e6:.1f} M entries")
