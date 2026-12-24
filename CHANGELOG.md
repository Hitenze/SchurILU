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
- For systems with 65,536 unknowns or more, the C++ `fgmres`, `fgmrez` and
  `pcg` add inner products in fixed blocks of 8,192 entries. Their results can
  differ from v0.2.0 in the last bits. The Python `fgmres` and `fgmrez` use the
  same blocks, so both backends still agree bit for bit.
- `schurilu.parallel` with `ordering="nd"` now computes the nested dissection,
  the symmetric permutation, the separator rows of ILU(k)/ILUT/ARMS and the
  triangular solves on several threads. Results do not depend on the thread
  count; the ordering equals `nested_dissection(..., backend="cpp")`.
- Solves with right-hand sides of shape (n, k) use the threads of a parallel
  preconditioner or `sip.SpMV`. Block PCG and the pseudo solves give the
  serial C++ result at any thread count. With more than one thread, block
  FGMRES does its dense algebra in PyTorch's BLAS on the same threads, and its
  results agree with the serial solver to rounding.
- With 65,536 unknowns or more, each column of `method="pseudo"` uses the
  8,192-entry blocks of the single-vector solvers, so it still equals a
  separate solve and can differ from main in the last bits.
- Fill factorizations whose elimination tree has many thin levels run serially
  instead of slowing down with more threads, and independent diagonal blocks
  are factored in parallel (this made `sip.GeMSLR` setup faster at 4 threads).
