---
name: preconditioned-krylov-solver
description: Recommended settings for running a preconditioned Krylov solver (SchurILU) as the baseline in an experiment. Use when you compare a new solver, preconditioner or learned method with ILU-preconditioned CG or GMRES, or choose and tune one.
license: MIT
---

# Preconditioned Krylov solver as a baseline

## Solver settings

| Matrix | Solver | Preconditioner, first try |
| --- | --- | --- |
| Symmetric positive definite | `pcg` | `ilu0(A)`, `iluk(A, lfil=1)` |
| General real | `fgmres`, `restart=30` | `ilut(A, droptol=1e-2, lfil=10)`, `ilu0(A)` |
| Complex | `fgmrez`, `restart=30` | same as general real |
| Any with zero or tiny diagonal entries | `fgmres`, `restart=30` | `ilutp(A, droptol=1e-2, lfil=10)` |

Tune for each matrix, or once for the whole set if your method is tuned that way. Pick the
smallest setup + solve time:

- with `pcg`: `ilu0`, and `iluk` with `lfil` = 1, 2, 3. Not `ilut`: it isn't symmetric
- with `fgmres`: also `ilut` or `ilutp` with `(droptol, lfil)` = `(1e-1, 5)`, `(1e-2, 10)`, `(1e-3, 20)`, `(1e-4, 40)`
- each of them in the original order and after `reorder(A, "rcm")`
- `restart` = 30, 100 for `fgmres`

If it stalls or breaks down (`info` isn't 0), look at the warnings, then try `ilutp`,
`arms` or `GeMSLR` with `fgmres` before you report a failure.

```python
import numpy as np
import schurilu as si

assert si.get_backend() == "cpp"  # the Python kernels are much slower
rng = np.random.default_rng(0)
b = rng.standard_normal(A.shape[0])

p = si.reorder(A, "rcm")  # part of the setup time
PA = si.permute(A, p)
M = si.ilut(PA, droptol=1e-2, lfil=10)
history = []  # leave the callback out when you time it
y, info = si.fgmres(PA, b[p], M=M, tol=1e-8, restart=30, maxiter=10000,
                    callback=history.append)
assert info == 0
iterations = len(history)
x = np.empty_like(y)
x[p] = y
residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
```

For several threads, use the factorizations in `schurilu.parallel`, for example `sip.ilut`
after `import schurilu.parallel as sip`, with the same solvers. For several right-hand
sides, pass `b` as one `(n, k)` array.

## Experiment settings

1. Make the right-hand side or the starting guess random, or both. Never use all ones with
   a zero start. Give every method the same `b` and `x0`.
2. Stop every method at the same true residual `||b - A x|| / ||b||`, recomputed after the
   solve. Don't use the preconditioned residual or the solver's own estimate.
3. If your method only reaches 1e-4, run the baseline to 1e-4 too.
4. Give every method the same matrix, dtype, thread count and tuning effort.
5. Time one experiment at a time, with no other program running.
6. Don't use more threads than physical cores. The BLAS, OpenMP and PyTorch pools add up.
   For `n` threads in `schurilu.parallel`, start Python with `OPENBLAS_NUM_THREADS=1
   OMP_NUM_THREADS=n` and call `torch.set_num_threads(n)`.
7. Warm up, repeat the same solve at least 5 times, drop the fastest and the slowest run,
   and average the rest.
8. Report setup, solve and total time. Setup includes reordering and factorization. List
   the training time of a learned method separately.
9. On a GPU, synchronize before you read the clock, for example with
   `torch.cuda.synchronize()` or `torch.mps.synchronize()`. SchurILU runs on the CPU unless
   the matrix was put on a GPU with `sip.SpMV(A, device="cuda")` or `device="mps"`.
10. Use several kinds of matrices, not only model problems, and report failures.
11. Report the parameters, iterations, seeds, hardware and versions.
