# SPDX-License-Identifier: LGPL-2.1-only
"""Symbolic structure of a SchurCheb pencil, shared across shifts."""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp


class ShiftPattern:
    """Align coefficients on the sorted union, including numerical cancellations.

    The index arrays are independent of sigma. Values have separate storage
    for each shift, so two active systems can never overwrite one another.
    """

    def __init__(self, A, M, fmt="csr"):
        self.matrix_type = sp.csc_matrix if fmt == "csc" else sp.csr_matrix
        self.shape = A.shape
        a = self.matrix_type(A, dtype=np.float64, copy=True)
        m = self.matrix_type(M, dtype=np.float64, copy=True)
        a.sum_duplicates()
        m.sum_duplicates()
        if np.array_equal(a.indptr, m.indptr) and np.array_equal(a.indices, m.indices):
            self.a, self.mass = a.data, m.data
            self.indptr, self.indices = a.indptr, a.indices
        elif not m.nnz:
            self.a, self.mass = a.data, None
            self.indptr, self.indices = a.indptr, a.indices
        else:
            # An entry in just A, just M or both gets tag 1, 2 or 3.
            adata, mdata = a.data, m.data
            a.data = np.ones(a.nnz, dtype=np.int8)
            m.data = np.full(m.nnz, 2, dtype=np.int8)
            tags = a + m
            tags.sort_indices()
            self.indptr, self.indices = tags.indptr, tags.indices
            self.a = np.zeros(tags.nnz)
            self.mass = np.zeros(tags.nnz)
            self.a[tags.data != 2] = adata
            self.mass[tags.data != 1] = mdata

    def matrix(self, data):
        return self.matrix_type((data, self.indices, self.indptr), shape=self.shape, copy=False)

    def at(self, sigma):
        values = self.a.copy() if self.mass is None else self.a - sigma * self.mass
        return self.matrix(values)

    def permuted(self, order):
        A = self.matrix(self.a)[order][:, order]
        M = (self.matrix(self.mass)[order][:, order] if self.mass is not None
             else self.matrix_type(self.shape))
        return ShiftPattern(A, M, "csc")


class ShiftStructure:
    """Union sparsity and fill-reducing ordering for one partition.

    Reuse the first successful SuperLU column ordering by symmetrically
    permuting subsequent systems. Numerical pivoting and factorization still
    run at every shift. ILUTP sees the original interior order.
    """

    def __init__(self, split):
        self.F = ShiftPattern(split.F, split.MF)
        self.Ft = ShiftPattern(split.F.T, split.MF.T)
        self.C = ShiftPattern(split.C, split.MC)
        self.exact: Optional[ShiftPattern] = None
        self.inexact: Optional[ShiftPattern] = None
        self.order: Optional[np.ndarray] = None
        self.factorizations = 0
        self.orderings = 0

    def factor(self, split, sigma, splu):
        if self.exact is None:
            self.exact = ShiftPattern(split.B, split.MB, "csc")
        order = self.order
        lu = splu(self.exact.at(sigma), permc_spec="MMD_AT_PLUS_A" if order is None else "NATURAL")
        if order is None:
            # perm_c maps an original column number to its ordered position.
            perm = np.argsort(lu.perm_c)
            self.exact = self.exact.permuted(perm)
            self.order = perm
            self.orderings += 1
        self.factorizations += 1
        return lu, order

    def interior(self, split, sigma):
        if self.inexact is None:
            self.inexact = ShiftPattern(split.B, split.MB)
        return self.inexact.at(sigma)

    def report(self):
        active = self.exact if self.exact is not None else self.inexact
        return {"orderings": self.orderings, "factorizations": self.factorizations,
                "interior_nnz": 0 if active is None else len(active.indices),
                "coupling_nnz": len(self.F.indices), "interface_nnz": len(self.C.indices)}
