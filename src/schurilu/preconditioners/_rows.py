from contextlib import nullcontext
from itertools import chain

import numpy as np

from schurilu._operators import scale_power2

from ._base import _inverse_pivot, _result_from_arrays, _typical_size


def _arrays(rows, dtype, offset=0):
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum([len(row) for row in rows], out=ptr[1:])
    cols = np.fromiter(chain.from_iterable(rows), np.int64, count=ptr[-1])
    cols -= offset
    values = chain.from_iterable(row.values() for row in rows)
    return ptr, cols, np.fromiter(values, dtype=dtype, count=ptr[-1])


class RowFactors:

    def __init__(self, A, nB):
        self.nB = nB
        self.typical = _typical_size(A.data)
        self.L = []
        self.U = []
        self.S = []
        self.D = np.zeros(A.shape[0], dtype=A.dtype)
        self.replaced = 0
        self.first = -1
        self.row_sum = {}

    def append(self, i, row, lower, upper, original, tol=0.0, floor_only=False):
        self.L.append({j: row[j] for j in lower})
        if i < self.nB:
            self.U.append({j: row[j] for j in upper})
            total = self.D.dtype.type(0)
            with np.errstate(over="ignore", invalid="ignore"):
                for j in upper:
                    total += row[j]
            self.row_sum[i] = total
            self.D[i], replaced = _inverse_pivot(row[i], original, self.typical, tol,
                                                 floor_only)
            if replaced:
                if not self.replaced:
                    self.first = i
                self.replaced += 1
        else:
            self.U.append({})
            self.S.append({j: row[j] for j in sorted([i, *upper])})

    def result(self):
        dtype = self.D.dtype
        arrays = (*_arrays(self.L, dtype), *_arrays(self.U, dtype),
                  *_arrays(self.S, dtype, self.nB), self.D, self.replaced, self.first)
        return _result_from_arrays(arrays, len(self.D), self.nB, dtype, backend="python")


def _scaled_diagonal(i, row, lower, factors):
    """Retry an overflowing MILU sum with room for every dropped product."""
    # There are at most n * len(lower) products, each with up to two real
    # terms per component. Scale the multipliers separately if they are large.
    bits = (len(factors.D) * len(lower)).bit_length() + 1
    largest = max(max(abs(row[j].real), abs(row[j].imag)) for j in lower)
    exponent = max(0, int(np.frexp(largest)[1]))
    real = np.finfo(factors.D.dtype).dtype.type
    a, b = np.ldexp(real(1), -bits), np.ldexp(real(1), -exponent)
    dropped = factors.D.dtype.type(0)
    for j in lower:
        multiplier = row[j] * b
        for col, u in factors.U[j].items():
            if col not in row:
                dropped -= (u * a) * multiplier
    # The dropped sum alone may exceed the range of the dtype.
    return scale_power2(row[i] * a * b + dropped, bits + exponent)


def fixed_pattern(A, nB, modified, symbolic=None):
    factors = RowFactors(A, nB)
    zero = A.dtype.type(0)
    for i in range(A.shape[0]):
        start, end = A.indptr[i:i + 2]
        values = A.data[start:end]
        row = dict(zip(A.indices[start:end].tolist(), values))
        row.setdefault(i, zero)
        if symbolic is not None:
            symbolic(i, row)

        split = min(i, nB)
        lower = sorted(j for j in row if j < split)
        upper_cols = [j for j in row if j >= split and j != i] if modified else ()
        dropped = zero
        # An overflowing dropped sum is retried below, once per affected row.
        with np.errstate(over="ignore", invalid="ignore") if modified else nullcontext():
            for position, j in enumerate(lower):
                multiplier = row[j] * factors.D[j]
                row[j] = multiplier
                pivot_row = factors.U[j]
                if modified and len(pivot_row) > 8 * (len(lower) - position + len(upper_cols)):
                    # Long pivot row: the dropped sum is the row sum minus the kept entries,
                    # added in ascending column order (the compiled backend does the same).
                    kept = []
                    for col in sorted(chain(lower[position + 1:], (i,), upper_cols)):
                        u = pivot_row.get(col)
                        if u is not None:
                            row[col] += -u * multiplier
                            kept.append(u)
                    gone = zero
                    for u in kept:
                        gone += u
                    gone = factors.row_sum[j] - gone
                    dropped -= gone * multiplier
                    continue
                for col, u in pivot_row.items():
                    if col in row:
                        row[col] += -u * multiplier
                    elif modified:
                        dropped -= u * multiplier
        if modified:
            if np.isfinite(dropped):
                row[i] += dropped
            else:
                row[i] = _scaled_diagonal(i, row, lower, factors)

        upper = [j for j in row if j >= split and j != i]
        if i < nB:
            upper.sort()
        factors.append(i, row, lower, upper, values, floor_only=modified and symbolic is None)
    return factors.result()
