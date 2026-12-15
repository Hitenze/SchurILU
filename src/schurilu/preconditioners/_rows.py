"""Row storage and fixed-pattern elimination for the Python ILU routines."""

from itertools import chain

import numpy as np

from ._base import _inverse_pivot, _result_from_arrays


def _arrays(rows, dtype, offset=0):
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum([len(row) for row in rows], out=ptr[1:])
    cols = np.fromiter(chain.from_iterable(rows), np.int64, count=ptr[-1])
    cols -= offset
    values = chain.from_iterable(row.values() for row in rows)
    return ptr, cols, np.fromiter(values, dtype=dtype, count=ptr[-1])


class RowFactors:
    """Store the last rows of L and last columns of U as transformed couplings."""

    def __init__(self, A, nB):
        self.nB = nB
        self.L = []
        self.U = []
        self.S = []
        self.D = np.zeros(A.shape[0], dtype=A.dtype)
        self.replaced = 0
        self.first = -1

    def append(self, i, row, lower, upper, original, tol=0.0, floor_only=False):
        self.L.append({j: row[j] for j in lower})
        if i < self.nB:
            self.U.append({j: row[j] for j in upper})
            self.D[i], replaced = _inverse_pivot(row[i], original, tol, floor_only)
            if replaced:
                if not self.replaced:
                    self.first = i
                self.replaced += 1
        else:
            self.U.append({})
            self.S.append({j: row[j] for j in [i, *upper]})

    def result(self):
        dtype = self.D.dtype
        arrays = (*_arrays(self.L, dtype), *_arrays(self.U, dtype),
                  *_arrays(self.S, dtype, self.nB), self.D, self.replaced, self.first)
        return _result_from_arrays(arrays, len(self.D), self.nB, dtype, backend="python")


def fixed_pattern(A, nB, modified, symbolic=None):
    """Use the input pattern for ILU(0) or complete a symbolic row for ILU(k)."""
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
        dropped = zero
        for j in lower:
            multiplier = row[j] * factors.D[j]
            row[j] = multiplier
            for col, u in factors.U[j].items():
                if col in row:
                    row[col] += -u * multiplier
                elif modified:
                    dropped -= u * multiplier
        if modified:
            row[i] += dropped

        upper = [j for j in row if j >= split and j != i]
        if i < nB:
            upper.sort()
        factors.append(i, row, lower, upper, values, floor_only=modified and symbolic is None)
    return factors.result()
