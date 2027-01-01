"""Scalar and vector kernels that reproduce the compiled backend's floating-point order.

The pure-Python backend uses these where its results must match the compiled backend
bit for bit: sums of four interleaved running totals, complex products without fused
multiply-add, and complex division by Smith's method.
"""
from __future__ import annotations

import numpy as np


def _complex(re, im):
    dtype = np.result_type(np.asarray(re).dtype, np.complex64)
    if np.ndim(re) == 0:
        return dtype.type(complex(re, im))
    out = np.empty(np.shape(re), dtype=dtype)
    out.real = re
    out.imag = im
    return out


def _mul(a, b):
    """Product without fused multiply-add, as the compiled kernels compute it.

    NumPy's complex array loops may fuse; the compiled backend uses the plain formula.
    """
    if not (np.iscomplexobj(a) or np.iscomplexobj(b)):
        return a * b
    ar, ai, br, bi = np.real(a), np.imag(a), np.real(b), np.imag(b)
    return _complex(ar * br - ai * bi, ar * bi + ai * br)


def _scale(z, r):
    """Multiply by a real scalar componentwise."""
    if not np.iscomplexobj(z):
        return z * r
    return _complex(np.real(z) * r, np.imag(z) * r)


def _div_real(z, r):
    """Divide by a real scalar componentwise, as std::complex does (NumPy would use Smith)."""
    if not np.iscomplexobj(z):
        return z / r
    return _complex(np.real(z) / r, np.imag(z) / r)


def _div(a, b):
    """Complex division by Smith's method, as the compiled backend computes it."""
    if not (np.iscomplexobj(a) or np.iscomplexobj(b)):
        return a / b
    ar, ai, br, bi = a.real, a.imag, b.real, b.imag
    if abs(br) >= abs(bi):
        if br == 0 and bi == 0:
            return _complex(ar / abs(br), ai / abs(br))
        rat = bi / br
        scl = 1 / (br + bi * rat)
        return _complex((ar + ai * rat) * scl, (ai - ar * rat) * scl)
    rat = br / bi
    scl = 1 / (bi + br * rat)
    return _complex((ar * rat + ai) * scl, (ai * rat - ar) * scl)


def _sum_terms(terms):
    """Sum as the compiled kernels do: four interleaved running sums, then the tail."""
    n = len(terms)
    m = n - n % 4
    if m:
        sums = np.cumsum(terms[:m].reshape(-1, 4), axis=0)[-1]
        total = (sums[0] + sums[2]) + (sums[1] + sums[3])
    else:
        total = terms.dtype.type(0)
    for value in terms[m:]:
        total += value
    return total


def _dot(x, y):
    return _sum_terms(_mul(x.conj(), y))


def _length(x):
    # Match krylov::squares by widening *before* multiplication. Outside
    # the double square range the scaled path handles finite input.
    with np.errstate(over="ignore", under="ignore"):
        terms = np.square(x.real, dtype=np.float64)
        if np.iscomplexobj(x):
            terms += np.square(x.imag, dtype=np.float64)
        total = float(_sum_terms(terms))
        if np.isnan(total):
            return total
        if total >= np.finfo(np.float64).tiny and np.isfinite(total):
            return float(np.sqrt(total))
        return _row_norm2(x)


def _row_norm2(x):
    """Scaled two-norm, accumulated in the same order as the compiled backend."""
    if np.iscomplexobj(x):
        parts = np.column_stack([x.real, x.imag]).ravel()
    else:
        parts = np.asarray(x).ravel()
    real = parts.dtype.type
    scale, ssq = real(0), real(1)
    for value in parts[np.flatnonzero(parts)]:
        magnitude = abs(value)
        if scale < magnitude:
            ratio = scale / magnitude
            ssq = real(1) + ssq * ratio * ratio
            scale = magnitude
        else:
            ratio = magnitude / scale
            ssq += ratio * ratio
    root = np.sqrt(ssq)
    with np.errstate(over="ignore"):
        length = scale * root
    return float(length)


def _axpy(y, a, x):
    """y += a * x in place."""
    y += _mul(a, x)
