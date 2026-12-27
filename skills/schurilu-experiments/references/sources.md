# Where the rules come from

| Rule | Source |
| --- | --- |
| Best serial time as the base, absolute times, all settings (10, Report) | T. Hoefler and R. Belli, [Scientific benchmarking of parallel computing systems](https://doi.org/10.1145/2807591.2807644), SC 2015, rules 1, 4 and 9 |
| More than 5 runs, warm-up excluded, dropped runs reported (12) | the same paper. It prefers the median to dropping runs, so report both |
| Tune all methods or none, the same start, count failures, many problems (2, 4, 6, 8) | V. Beiranvand, W. Hare and Y. Lucet, [Best practices for comparing optimization algorithms](https://doi.org/10.1007/s11081-017-9366-1), 2017. It asks for at least 20 problems and calls fewer a case study |
| Real matrices, not only generated ones (4) | [About the SuiteSparse Matrix Collection](https://sparse.tamu.edu/about) |
| Left preconditioning can stop too early or too late (5) | N. Spillane, P. Matalon and D. B. Szyld, [Do you precondition on the left or on the right?](https://arxiv.org/abs/2512.05160), 2025 |
| An updated residual can drift from the true one (5) | A. Greenbaum, [Estimating the attainable accuracy of recursively computed residual methods](https://doi.org/10.1137/S0895479895284944), 1997 |
| Report all varying factors and the spread (16, 17) | Hoefler and Belli, rules 5 and 9. The one third comes from our own runs of one LU factorization on a cloud machine |
| Synchronize the GPU before reading the clock (15) | [PyTorch, CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html); [CuPy, performance best practices](https://docs.cupy.dev/en/latest/user_guide/performance.html) |
| Stopping rules of SciPy | source of `cg` and `gmres` in SciPy 1.18.1. Check yours if the version differs |
