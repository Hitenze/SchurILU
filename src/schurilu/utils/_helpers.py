"""
Utility functions for schurilu.
"""

from __future__ import annotations

from fractions import Fraction
from operator import index
from typing import Optional, Union

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csr_matrix, diags, eye, kron, spmatrix


def ensure_csr(A: Union[spmatrix, npt.ArrayLike], finite: bool = False) -> csr_matrix:
    """
    Ensure the input matrix is in CSR format.

    Parameters
    ----------
    A : sparse matrix or array-like
        Input matrix.
    finite : bool, optional
        Raise ValueError if A has NaN or Inf entries.

    Returns
    -------
    A_csr : scipy.sparse.csr_matrix
        Matrix in CSR format.
    """
    A = A.tocsr() if sparse.issparse(A) else csr_matrix(A)
    if not A.has_canonical_format:
        A = A.copy()
        A.sum_duplicates()
    if finite and A.dtype.kind in "fc" and not np.isfinite(A.data).all():
        raise ValueError("Matrix A contains NaN or Inf entries")
    return A


def get_dtype(
    A: Union[spmatrix, npt.ArrayLike], dtype: Optional[npt.DTypeLike] = None
) -> np.dtype:
    """
    Determine the dtype to use for computation.

    Parameters
    ----------
    A : sparse matrix or array
        Input matrix.
    dtype : dtype, optional
        Explicit dtype. If None, uses A's dtype. Integer and boolean
        types use float64.

    Returns
    -------
    dtype : numpy dtype
        The dtype to use (always floating point).
    """
    dtype = np.dtype(getattr(A, "dtype", np.float64) if dtype is None else dtype)
    return np.dtype(np.float64) if dtype.kind in "biu" else dtype


def is_complex_dtype(dtype: npt.DTypeLike) -> bool:
    """
    Check if a dtype is complex.

    Parameters
    ----------
    dtype : numpy dtype
        The dtype to check.

    Returns
    -------
    is_complex : bool
        True if dtype is complex.
    """
    return np.issubdtype(dtype, np.complexfloating)


def get_real_dtype(dtype: npt.DTypeLike) -> np.dtype:
    """
    Get the corresponding real dtype for a possibly complex dtype.

    Parameters
    ----------
    dtype : numpy dtype
        Input dtype (real or complex).

    Returns
    -------
    real_dtype : numpy dtype
        The corresponding real dtype.
    """
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        if dtype == np.complex64:
            return np.dtype(np.float32)
        else:
            return np.dtype(np.float64)
    return dtype


def get_complex_dtype(dtype: npt.DTypeLike) -> np.dtype:
    """
    Get the corresponding complex dtype for a real dtype.

    Parameters
    ----------
    dtype : numpy dtype
        Input dtype (real or complex).

    Returns
    -------
    complex_dtype : numpy dtype
        The corresponding complex dtype.
    """
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        return dtype
    if dtype == np.float32:
        return np.dtype(np.complex64)
    else:
        return np.dtype(np.complex128)


def fd3d(
    nx: int,
    ny: int = 1,
    nz: int = 1,
    shift: float = 0.0,
    dtype: npt.DTypeLike = np.float64,
) -> csr_matrix:
    """
    Construct a 3D finite difference Laplacian matrix.

    Creates the standard 7-point stencil discretization of the Laplacian
    operator on a regular nx x ny x nz grid with Dirichlet boundary conditions.

    Parameters
    ----------
    nx : int
        Number of grid points in x direction.
    ny : int, optional
        Number of grid points in y direction. Default is 1 (1D problem).
    nz : int, optional
        Number of grid points in z direction. Default is 1 (2D problem if ny > 1).
    shift : float, optional
        Diagonal shift. Subtracts shift * I from the matrix.
        Use to create indefinite problems (shift > 0 reduces diagonal dominance).
    dtype : numpy dtype, optional
        Data type of the matrix. Default is float64.

    Returns
    -------
    A : scipy.sparse.csr_matrix
        Sparse matrix of size (nx*ny*nz) x (nx*ny*nz).

    Examples
    --------
    >>> from schurilu.utils import fd3d
    >>> A = fd3d(10, 10, 10)  # 1000x1000 3D Laplacian
    >>> A = fd3d(10, 10, 10, shift=0.1)  # shifted (less diagonally dominant)
    >>> A = fd3d(10, 10, 1)  # 100x100 2D Laplacian
    """
    dtype = np.dtype(dtype)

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
        A = A - shift * eye(n, format="csr", dtype=dtype)

    A = A.tocsr()
    A.eliminate_zeros()
    return A


def _shifted_diagonal(scale, epsilon, shift, real_dtype):
    """Evaluate 2 * scale * (1 + epsilon) - shift for one real component."""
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
    epsilon: float,
    theta: float,
    shift: float = 0.0,
    dtype: npt.DTypeLike = np.float64,
    D: float = 1.0,
) -> csr_matrix:
    """
    2D rotated anisotropic Laplacian (9-point) with Dirichlet BC.

    Parameters
    ----------
    nx, ny : int
        Number of grid points in x and y directions.
    epsilon : float
        Anisotropy ratio (>0) along the y axis before rotation. A ratio of 1
        gives the five-point Laplacian at every angle.
    theta : float
        Rotation angle in radians.
    shift : float, optional
        Diagonal shift. Subtracts shift * I from the matrix.
    dtype : numpy dtype, optional
        Data type of the matrix. Default is float64.
    D : float, optional
        Diffusion scaling. Default is 1.0.

    Returns
    -------
    A : scipy.sparse.csr_matrix
        (nx*ny) x (nx*ny) sparse matrix in unit scaling, with a positive
        diagonal. With grid index j taken as the +y direction, the cross
        term matches the textbook tensor R(-theta) diag(1, epsilon)
        R(-theta)^T; keep this convention when comparing with other codes.

    Raises
    ------
    ValueError
        If nx or ny is negative, or a real epsilon is not positive.
    """
    nx, ny = index(nx), index(ny)
    if nx < 0 or ny < 0:
        raise ValueError("grid dimensions must be nonnegative")
    dtype = np.dtype(dtype)
    real_dtype = np.empty((), dtype=dtype).real.dtype
    epsilon = np.asarray(epsilon).item()
    dx = np.asarray(D).item()
    if np.isrealobj(epsilon) and not epsilon > 0:
        # A ratio <= 0 (or nan) flips or removes the y coupling and the
        # stencil is no longer an anisotropic Laplacian.
        raise ValueError(f"epsilon must be a positive anisotropy ratio, got {epsilon!r}")

    if epsilon == 1:
        c_n = c_w = -dx
        c_ne = 0.0
    else:
        work_dtype = np.result_type(np.float64, real_dtype, np.asarray(theta).dtype,
                                    np.asarray(epsilon).dtype, np.asarray(dx).real.dtype)
        angle = work_dtype.type(theta)
        ratio = work_dtype.type(epsilon)
        dy = dx * ratio
        cosine, sine = np.cos(angle), np.sin(angle)
        c_n = -((dy * cosine) * cosine + (dx * sine) * sine)
        c_w = -((dx * cosine) * cosine + (dy * sine) * sine)
        c_ne = (((dx * (ratio - 1)) * cosine) * sine) * 0.5

    if dtype.kind in "fc" and np.isrealobj(epsilon):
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
    data: list[float] = []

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
        A = A - shift * eye(n, format="csr", dtype=dtype)

    A.eliminate_zeros()
    return A
