# Changelog

## Unreleased

- Add `schurilu.parallel` (import it as `sip`), which runs the C++ kernels on
  PyTorch's CPU threads. Install PyTorch first, then `schurilu[parallel]`.
- `schurilu.parallel` reads factor arrays in place by default (`readonly=True`)
  and marks them read-only, including the arrays of a factorization passed to
  `sip.prepare(f)`. Pass `readonly=False` to work on a writable copy instead.
- Factorizations take `check_finite=True` and raise
  `ValueError("array must not contain infs or NaNs")` for NaN or Inf input, as
  `scipy.linalg` does. The message replaces the earlier "Matrix A contains NaN
  or Inf entries" and "A contains non-finite values". `check_finite=False`
  skips the check.
- Under `schurilu.parallel`, for systems with 65,536 unknowns or more, the
  C++ `fgmres`, `fgmrez` and `pcg` add inner products in fixed blocks of 8,192
  entries, so their results do not depend on the thread count. They can differ
  from the serial solvers in the last bits. The serial solvers are unchanged.
- `schurilu.parallel` with `ordering="nd"` now computes the nested dissection,
  the symmetric permutation, the separator rows of ILU(k)/ILUT/ARMS and the
  triangular solves on several threads. Results do not depend on the thread
  count; the ordering equals `nested_dissection(..., backend="cpp")`.
- Solves with right-hand sides of shape (n, k) use the threads of a parallel
  preconditioner or `sip.SpMV`. Block PCG and the pseudo solves give the same
  result at any thread count; below 65,536 unknowns it is the serial C++
  result. With more than one thread, block FGMRES does its dense algebra in
  PyTorch's BLAS on the same threads, and its results agree with the serial
  solver to rounding.
- Under `schurilu.parallel` with 65,536 unknowns or more, each column of
  `method="pseudo"` uses the 8,192-entry blocks of the single-vector solvers,
  so it still equals a separate parallel solve.
- Fill factorizations whose elimination tree has many thin levels run serially
  instead of slowing down with more threads, and independent diagonal blocks
  are factored in parallel (this made `sip.GeMSLR` setup faster at 4 threads).
