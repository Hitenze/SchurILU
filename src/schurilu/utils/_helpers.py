from __future__ import annotations

from fractions import Fraction
from operator import index
from typing import Optional, Union

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csr_matrix, diags, eye, kron, spmatrix


_NONFINITE = "array must not contain infs or NaNs"


def _check_finite(data, converted_to=None) -> None:
    """Raise SciPy's ``check_finite`` error when ``data`` holds NaN or Inf."""
    if data.dtype.kind in "fc" and not np.isfinite(data).all():
        if converted_to is None:
            raise ValueError(_NONFINITE)
        raise ValueError(f"{_NONFINITE} after conversion to {np.dtype(converted_to)}")


def ensure_csr(A: Union[spmatrix, npt.ArrayLike], finite: bool = False) -> csr_matrix:
    """Return canonical CSR storage without modifying the input."""
    matrix = _canonical_csr(A)
    if finite:
        _check_finite(matrix.data)
    return matrix


def _canonical_csr(A, dtype=None, check_finite=False) -> csr_matrix:
    """Canonical CSR storage; with check_finite, raise on NaN or Inf in A or after narrowing."""
    if not sparse.issparse(A):
        if hasattr(A, "_local_rows"):
            raise TypeError("A is distributed over MPI ranks. Precondition it with "
                            "schurilu.distributed.ras(A, method), for example method=schurilu.ilut")
        if getattr(A, "tensors", False) is True:
            raise TypeError(f"expected a matrix on the CPU, got one on {A.device}. Factor the CPU "
                            "matrix and move the solve with schurilu.parallel.prepare(M, device=...)")
        matrix = csr_matrix(A)
        if check_finite:
            _check_finite(matrix.data)
        return matrix
    matrix = A
    if A.format in ("csr", "csc") and A.ndim == 2:
        # Some SciPy versions leave the cached ordering flags stale after setdiag.
        matrix = type(A)((A.data, A.indices, A.indptr), shape=A.shape, copy=False)
        if matrix.has_canonical_format:
            if len(A.data) > len(matrix.data):  # without the unused storage of A
                A = matrix
            if check_finite:
                _check_finite(A.data)
            return A.tocsr()
    if not getattr(matrix, "has_canonical_format", False):
        target = get_dtype(matrix, dtype)
        if matrix.dtype.kind == "c" and target.kind != "c":
            raise ValueError(f"A is complex but dtype {target} is real")
        work = np.result_type(matrix.dtype, target, np.float64)
        entries = matrix.tocoo(copy=True)
        if check_finite:
            _check_finite(entries.data)
        entries.data = entries.data.astype(work, copy=False)
        matrix = entries.tocsr()
        matrix.sum_duplicates()
        if work == target:
            if check_finite:
                _check_finite(matrix.data)  # sums of duplicates can overflow
            return matrix
        with np.errstate(over="ignore"):
            matrix = matrix.astype(target, copy=False)
        if check_finite:
            _check_finite(matrix.data, target)
        return matrix
    matrix = matrix.tocsr()
    if check_finite:
        _check_finite(matrix.data)
    return matrix


def get_dtype(
    A: Union[spmatrix, npt.ArrayLike], dtype: Optional[npt.DTypeLike] = None
) -> np.dtype:
    if dtype is None:
        dtype = A.dtype if hasattr(A, "dtype") else np.asarray(A).dtype
    dtype = np.dtype(dtype)
    return np.dtype(np.float64) if dtype.kind in "biu" else dtype


def is_complex_dtype(dtype: npt.DTypeLike) -> bool:
    return np.issubdtype(dtype, np.complexfloating)


def fd3d(
    nx: int,
    ny: int = 1,
    nz: int = 1,
    shift: Union[float, complex, np.number] = 0.0,
    dtype: npt.DTypeLike = np.float64,
) -> csr_matrix:
    """Construct a Dirichlet finite difference Laplacian minus shift times the identity."""
    dtype = get_dtype(None, dtype)
    if np.iscomplexobj(shift):
        dtype = np.result_type(dtype, np.complex64)

    def tridiag_1d(n: int) -> csr_matrix:
        return diags(
            [-np.ones(n - 1, dtype=dtype),
             2 * np.ones(n, dtype=dtype),
             -np.ones(n - 1, dtype=dtype)],
            [-1, 0, 1],
            format="csr",
        )

    tx = tridiag_1d(nx)
    Ix = eye(nx, format="csr", dtype=dtype)

    if ny == 1 and nz == 1:
        A = tx
    elif nz == 1:
        ty = tridiag_1d(ny)
        Iy = eye(ny, format="csr", dtype=dtype)
        A = kron(Iy, tx) + kron(ty, Ix)
    else:
        if ny == 1:
            raise ValueError("ny must be > 1 for 3D problems (nz > 1).")
        ty = tridiag_1d(ny)
        tz = tridiag_1d(nz)
        Iy = eye(ny, format="csr", dtype=dtype)
        Iz = eye(nz, format="csr", dtype=dtype)
        Ixy = eye(nx * ny, format="csr", dtype=dtype)
        A = kron(Iz, kron(Iy, tx)) + kron(Iz, kron(ty, Ix)) + kron(tz, Ixy)

    if shift != 0.0:
        n = nx * ny * nz
        A = A - dtype.type(shift) * eye(n, format="csr", dtype=dtype)

    A = A.tocsr()
    A.eliminate_zeros()
    return A


def _shifted_diagonal(scale, epsilon, shift, real_dtype):
    try:
        d = Fraction(*scale.as_integer_ratio())
        e = Fraction(*epsilon.as_integer_ratio())
        value = 2 * d * (1 + e) - Fraction(*shift.as_integer_ratio())
    except (ValueError, OverflowError):
        return 2 * (scale + scale * epsilon) - shift
    if not value:
        return real_dtype.type(0)
    limits = np.finfo(real_dtype)
    exponent = abs(value.numerator).bit_length() - value.denominator.bit_length()
    unit_exponent = int(max(exponent, limits.minexp) - limits.nmant)
    significand = round(value / (Fraction(2) ** unit_exponent))
    return np.ldexp(real_dtype.type(significand), unit_exponent)


def rlap2d(
    nx: int,
    ny: int,
    epsilon: Union[float, np.floating, np.integer],
    theta: Union[float, np.floating, np.integer],
    shift: Union[float, complex, np.number] = 0.0,
    dtype: npt.DTypeLike = np.float64,
    D: Union[float, complex, np.number] = 1.0,
) -> csr_matrix:
    """Construct the rotated anisotropic 2D Dirichlet stencil with diffusion scale D."""
    nx, ny = index(nx), index(ny)
    if nx < 0 or ny < 0:
        raise ValueError("grid dimensions must be nonnegative")
    dtype = get_dtype(None, dtype)
    if np.iscomplexobj(D) or np.iscomplexobj(epsilon):
        dtype = np.result_type(dtype, np.complex64)
    real_dtype = np.empty((), dtype=dtype).real.dtype
    epsilon = np.asarray(epsilon).item()
    dx = np.asarray(D).item()
    if np.isrealobj(epsilon) and not epsilon > 0:
        raise ValueError(f"epsilon must be a positive anisotropy ratio, got {epsilon!r}")

    if epsilon == 1:
        c_n = c_w = -dx
        c_ne = 0.0
    else:
        inputs = (np.asarray(theta), np.asarray(epsilon), np.asarray(dx).real)
        work_dtype = np.result_type(np.float64, real_dtype,
                                    *(a.dtype for a in inputs if a.dtype.kind in "fc"))
        angle = work_dtype.type(theta)
        ratio = work_dtype.type(epsilon)
        cosine, sine = np.cos(angle), np.sin(angle)

        limits = np.finfo(work_dtype)
        power = min(limits.maxexp // 2, limits.maxexp - max(1, np.frexp(abs(ratio))[1]))
        unit = np.ldexp(limits.dtype.type(1), power)
        dy = unit * ratio
        stencil = np.array([
            -((dy * cosine) * cosine + (unit * sine) * sine),
            -((unit * cosine) * cosine + (dy * sine) * sine),
            (((unit * (ratio - 1)) * cosine) * sine) * 0.5,
        ])

        def rotate(scale):
            mantissa, exponent = np.frexp(limits.dtype.type(scale))
            result = mantissa * stencil
            if np.iscomplexobj(result):
                return (np.ldexp(result.real, exponent - power)
                        + 1j * np.ldexp(result.imag, exponent - power))
            return np.ldexp(result, exponent - power)

        coefficients = rotate(dx.real)
        if np.iscomplexobj(dx):
            coefficients = coefficients + 1j * rotate(dx.imag)
        c_n, c_w, c_ne = coefficients

    if np.isrealobj(epsilon):
        if dtype.kind == "f" and np.iscomplexobj(shift) and shift != 0:
            c_n, c_w, c_ne = dtype.type(c_n), dtype.type(c_w), dtype.type(c_ne)
            dtype = np.result_type(dtype, shift)
            real_dtype = np.empty((), dtype=dtype).real.dtype
        shift = np.asarray(shift).item()
        c_c = _shifted_diagonal(dx.real, epsilon, shift.real, real_dtype)
        if dtype.kind == "c" and (np.iscomplexobj(dx) or np.iscomplexobj(shift)):
            center = np.empty((), dtype=dtype)
            center.real = c_c
            center.imag = _shifted_diagonal(dx.imag, epsilon, shift.imag, real_dtype)
            c_c = center[()]
        shift = 0
    else:
        c_c = 2 * (dx + dx * epsilon)
    c_s, c_e, c_sw = c_n, c_w, c_ne
    c_nw = c_se = -c_ne

    n = nx * ny
    rows: list[int] = []
    cols: list[int] = []
    data: list[Union[float, complex]] = []

    for j in range(ny):
        base = j * nx
        for i in range(nx):
            r = base + i
            rows.append(r)
            cols.append(r)
            data.append(c_c)

            if i > 0:
                rows.append(r)
                cols.append(r - 1)
                data.append(c_w)
            if i + 1 < nx:
                rows.append(r)
                cols.append(r + 1)
                data.append(c_e)
            if j > 0:
                rows.append(r)
                cols.append(r - nx)
                data.append(c_n)
            if j + 1 < ny:
                rows.append(r)
                cols.append(r + nx)
                data.append(c_s)

            if i + 1 < nx and j > 0:
                rows.append(r)
                cols.append(r - nx + 1)
                data.append(c_ne)
            if i > 0 and j > 0:
                rows.append(r)
                cols.append(r - nx - 1)
                data.append(c_nw)
            if i > 0 and j + 1 < ny:
                rows.append(r)
                cols.append(r + nx - 1)
                data.append(c_sw)
            if i + 1 < nx and j + 1 < ny:
                rows.append(r)
                cols.append(r + nx + 1)
                data.append(c_se)

    A = sparse.csr_matrix((np.asarray(data, dtype=dtype), (np.asarray(rows), np.asarray(cols))), shape=(n, n))

    if shift != 0.0:
        A = A - dtype.type(shift) * eye(n, format="csr", dtype=dtype)

    A.eliminate_zeros()
    return A
