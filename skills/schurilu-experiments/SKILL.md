---
name: schurilu-experiments
description: Run fair, reproducible experiments with SchurILU and other sparse linear solvers. Use when benchmarking or timing SchurILU, comparing it with SciPy, PyAMG, PETSc, hypre or a GPU library, choosing a preconditioner or Krylov solver, tuning droptol, lfil, restart or threads, or writing up such results.
license: MIT
---

# Experiments with SchurILU

Copy [scripts/bench.py](scripts/bench.py), put your methods in `cases()`, and run it in
this order:

```bash
python bench.py --matrix m.mtx --seed 100 --out tune.json            # 1. tune, other right-hand side
python bench.py --matrix m.mtx --only "name" "name" --out final.json # 2. time the winners
python bench.py --matrix m.mtx --only "name" "name" --out again.json # 3. repeat later
```

The script applies rules 2, 5, 6 and 12 to 15. The choice of matrices, the baseline and
an idle machine are up to you. If you need your own code, for a GPU library for example,
keep the same rules.

## Set up a fair comparison

**Problem**

1. Use a random right-hand side, or the real one from the application. Never `b = ones`:
   it is smooth and symmetric, and `A @ ones` is almost zero for many PDE matrices, so
   iteration counts come out unusual.
2. Use a random starting guess, scaled so that `||A x0|| = ||b||`. Without the scaling a
   badly scaled matrix starts with a huge residual. Give every method the same `A`, `b`,
   `x0` and dtype, and record the seeds.
3. If no method reaches the target because `A` is very ill-conditioned, use `b = A @ x`
   with a random `x` (`--rhs-from solution`) for all methods and say so.
4. Test matrices of several kinds and sizes, including ones where you expect to lose.
   `fd3d` and `rlap2d` are model problems, so add real ones, for example from
   [SuiteSparse](https://sparse.tamu.edu). Choose them before you see results.

**Stopping**

5. Compare at the same **true** relative residual `||b - A x|| / ||b||`, recomputed by
   your own code after every run. Solvers stop on different quantities: a left
   preconditioned residual, a recursively updated one, or the true one.
6. If a solver stops too early, tighten its own tolerance until the true residual meets
   the target, then time that. A run that misses the target is a failure. Report it as
   one, with no time. Give every method the same time limit, not a small iteration limit:
   cheap iterations need more of them.

**Baseline**

7. Compare with the best the other library offers for this matrix: CG for SPD matrices,
   both BiCGSTAB and GMRES for the rest, each with no preconditioner, Jacobi and an ILU,
   and a sparse direct solver. The winner changes from matrix to matrix.
8. Tune every library with the same number of variants, or none. Tune on one right-hand
   side and time on another. List what you tried for each.
9. To compare preconditioners, use the same solver. To compare solvers, use the same
   preconditioner. To compare libraries, take the best of each and name both parts.
10. Give every method the same thread budget. For a parallel speedup, divide by the best
    serial time, not by the parallel code on one thread, and take both from one run of
    the script.

**Timing**

11. Run one experiment at a time on an idle machine: no second benchmark, no parallel
    test jobs, no other agent. They share memory bandwidth even with cores to spare.
12. Warm up first. Then repeat at least 5 times, drop the fastest and the slowest run,
    and average the rest. Report the median too and keep every raw time. A single run
    proves nothing.
13. Go through the methods in a new random order each round, so that slow drift hits all.
14. Time setup and solve separately and report their sum. Hand each library `A` in the
    format it wants, but count orderings as setup. If the factorization is reused, say for
    how many solves.
15. On a GPU, synchronize before every clock reading (`torch.cuda.synchronize()`, or
    `block_until_ready()` in JAX). Calls return before the work is done. State whether
    copies between CPU and GPU are included.
16. If the kept runs differ by more than 20%, look at the raw times in round order. If all
    methods slow down together, the machine was busy: run it again. If one method varies
    alone, report its range.
17. Repeat the final run at another time. A shared or virtual machine can change speed by
    a third between two runs that both look steady. If the winner changes, there is no winner.

## Choose a solver

Check `schurilu.get_backend()` first. If it says `python`, you would time the reference
implementation, not the C++ kernels.

| Matrix | Start with |
| --- | --- |
| Symmetric positive definite | `pcg` with `ilu0`, `iluk` or `fsai0` |
| General real | `fgmres(restart=30)` with `ilut(droptol=1e-2, lfil=10)`, `ilu0` or `iluk` |
| Complex, or a real matrix with a complex preconditioner | `fgmrez` with the same factorizations |
| Zero or tiny diagonal, or `M.n_pivot_replaced > 0` | `ilutp` |
| ILUT needs too much fill | `arms` or `GeMSLR` |
| 2D or moderate size, or many solves | `superlu(droptol=0)`, a complete LU by SciPy's SuperLU |

- Use ILUT, ILUTP, ARMS and GeMSLR with `fgmres`, not `pcg`: they aren't symmetric in general.
- `fsai0` raises an error if it can't verify that the matrix is positive definite, which
  can happen for a hard SPD matrix. Use `ilu0` or `iluk` then.
- Pass `A` and `M` to the solver directly. A Python function or a SciPy `LinearOperator`
  adds a Python call per iteration.
- Pass all right-hand sides as one `(n, k)` array. `method="auto"` is block Krylov. Also
  time `method="pseudo"`, which can win on easy problems.
- Several threads: `import schurilu.parallel as sip`, `torch.set_num_threads(physical cores)`,
  then `sip.ilu0`, `sip.ilut` and so on with the same solvers. With such an `M`, the
  solvers also run the products with `A` on the threads.

[Choosing a preconditioner](https://github.com/Hitenze/SchurILU/blob/main/web/src/guide/choosing-a-preconditioner/index.md)
has the full table and worked examples.

## Tune

Minimize setup + solve at the target residual, not the iteration count. Widen a grid
whose best value is at its edge, for every library alike.

| Method | Grid |
| --- | --- |
| `si.iluk` | `lfil` = 1, 2, 3 |
| `si.ilut` | `(droptol, lfil)` = `(1e-1, 5)`, `(1e-2, 10)`, `(1e-3, 20)`, `(1e-4, 40)`. The default `lfil=100` allows a lot of fill |
| SciPy `spilu` | `(drop_tol, fill_factor)` = `(1e-1, 3)`, `(1e-2, 5)`, `(1e-3, 10)`, `(1e-4, 20)`, in symmetric mode, see below |
| SciPy `splu` | default options and symmetric mode |
| GMRES of any library | `restart` = 30, 100 |

1. Run each factorization in the natural order and after `si.reorder(A, "rcm")`.
   `reordered()` in the script does this and counts the ordering as setup.
2. For `ilu0` and `iluk` with `pcg`, also try `modified=True`. It can save many iterations
   on diffusion problems, and it can break down.
3. Several threads: compare `ordering="wavefront"`, `"nd"` and `"multicolor"`. They change
   the iteration count as well as the speed. Also time no preconditioner at all, with
   `sip.SpMV(A)` as the matrix: products gain more from threads than triangular solves.
4. Record `si.factor_nnz(M) / A.nnz` and `M.n_pivot_replaced`. If nothing converges, look
   for replaced pivots and warnings first, then try `ilutp`, `arms` or `GeMSLR`. More fill
   does not fix an unstable factorization.

## Traps with SciPy

- `gmres` iterates on the left preconditioned residual and reports that one to the
  callback. Its `maxiter` counts restart cycles, while SchurILU counts iterations. Pass
  `callback_type="pr_norm"` to count iterations.
- `cg` stops on a residual it updates and never recomputes.
- One BiCGSTAB iteration applies `A` and `M` twice. Compare time or products, not iterations.
  It is often much faster than GMRES, so a baseline of GMRES alone is too weak.
- `spilu` is not symmetric. For SPD matrices use it with `bicgstab`, not `cg`.
- `splu` and `spilu` want CSC. Convert once, outside the timer. For a nearly symmetric
  pattern use symmetric mode, `permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.1,
  options=dict(SymmetricMode=True)`, which can be several times faster than the defaults.
- OpenBLAS threads often slow SciPy's Krylov solvers down, and they disturb PyTorch's
  threads. The script uses one. With several threads, also run `--blas-threads N` and keep
  the faster result of each method.

## Report

Give enough to repeat the experiment:

- CPU or GPU model, cores, thread settings, operating system, package versions, backend
- each matrix: name, source, `n`, `nnz`; how `b` and `x0` were made, and the seeds
- the target residual and how it was checked
- for every method: solver, preconditioner, all parameters, and what was tuned
- setup, solve and total time, number of runs, how many were dropped, the median
- iterations, the true residual reached, fill, and every failure
- the script and its JSON files, which hold every single run

Give times, not only ratios. Claim only what you measured: "on these 6 matrices, on this
machine". Say where the method lost.

[references/sources.md](references/sources.md) lists where the rules come from.
