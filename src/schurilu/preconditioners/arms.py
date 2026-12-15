"""
ARMS: Algebraic Recursive Multilevel Solver with diagonal-dominance (ddPQ)
ordering.

The default variant ("itsol") implements the ARMS preconditioner of Saad and
Suchomel, in the nonsymmetric-permutation variant ("ARMS with ddPQ") described
in

    Y. Saad and B. Suchomel, "ARMS: an algebraic recursive multilevel solver
    for general sparse linear systems", Numer. Linear Algebra Appl. 9 (2002).
    Y. Saad, "Multilevel ILU with reorderings for diagonal dominance",
    SIAM J. Sci. Comput. 27 (2005).

The implementation was written from the algorithm descriptions and checked
against two reference implementations from Saad's software page: the MATLAB
teaching suite (``armsC.m``, ``PQ.m``, ``presel.m``, ``descend.m``,
``ascend.m``) and the C library ITSOL 2 (``arms2``, ``PQperm``, ``pilu``,
``ilutD``, ``ilutpC``, ``armsol2``).  The algorithm structure follows the
MATLAB code; the dropping rules follow ITSOL 2, because the MATLAB code
delegates them to MATLAB's built-in ``luinc``.  The verification branch
documents differences from the reference implementations.

The optional "armsc" variant uses SchurILU's partial ILUT and a separate
last-level solver. Its implementation is in ``_armsc.py``.

At each level the current matrix ``S`` (``S = A`` at level 0) is

1. optionally scaled, ``S <- D1 S D2`` (row then column 1-norm scaling);
2. reordered by the ddPQ ordering, ``P S Q = [[B, F], [E, C]]`` where ``B``
   collects rows/columns chosen to be diagonally dominant and sparse;
3. factored by a partial ILUT: ``B ~ L U``, and the next Schur complement
   ``S <- C - (E U^{-1}) (L^{-1} F)`` is formed with dropping.

After the last level the remaining Schur complement is optionally scaled and
reordered (ddPQ with tolerance 0), and factored by ILUT or by ILUTP (column
pivoting).
"""

from __future__ import annotations

import heapq
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csr_matrix, spmatrix
from scipy.sparse.linalg import LinearOperator, spsolve_triangular

from schurilu.preconditioners._params import check_int, check_real
from schurilu.reordering.ddpq import ddpq
from schurilu.utils._helpers import ensure_csr, get_dtype

__all__ = ["ARMSLastLevel", "ARMSLevel", "ARMSResult", "arms", "ddpq_ordering"]

#: Default dropping coefficients of the ITSOL 2 driver (``set_arms_pars``):
#: ``droptol[k] = tol0 * coef[k]`` with ``tol0 = 1e-3``.
_ITSOL_DROPCOEF = (1.6, 1.6, 1.6, 1.6, 0.004, 0.004, 0.004)
_DROPTOL_NAMES = ("L", "U", "L^{-1}F", "EU^{-1}", "Schur", "last L", "last U")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _magnitude(values):
    """Use hypot for complex arrays as in the compiled kernels."""
    if np.iscomplexobj(values):
        return np.hypot(values.real, values.imag)
    return np.abs(values)


def _keep_largest(cols, vals, limit):
    """Keep at most ``limit`` entries of largest modulus, sorted by column.

    Ties in modulus are broken in favour of the smaller column index, so the
    result does not depend on the order in which entries were generated.
    """
    m = cols.size
    if m > limit:
        order = np.lexsort((cols, -_magnitude(vals)))[:limit]
        cols = cols[order]
        vals = vals[order]
    if cols.size > 1:
        order = np.argsort(cols, kind="stable")
        cols = cols[order]
        vals = vals[order]
    return cols, vals


def _rows_of(M):
    """Return per-row (cols, vals) views of a canonical CSR matrix."""
    ip, ix, dv = M.indptr, M.indices, M.data
    return [(ix[ip[i] : ip[i + 1]], dv[ip[i] : ip[i + 1]]) for i in range(M.shape[0])]


def _pack_rows(rows_c, rows_v, nrows, ncols, dtype):
    """Pack lists of per-row arrays into a CSR matrix (rows already sorted)."""
    counts = np.fromiter((c.size for c in rows_c), dtype=np.int64, count=nrows)
    indptr = np.zeros(nrows + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    if indptr[-1]:
        indices = np.concatenate(rows_c).astype(np.int64, copy=False)
        data = np.concatenate(rows_v).astype(dtype, copy=False)
    else:
        indices = np.zeros(0, dtype=np.int64)
        data = np.zeros(0, dtype=dtype)
    M = csr_matrix((data, indices, indptr), shape=(nrows, ncols))
    M.has_sorted_indices = True
    return M


def _rowsum_sequential(indptr, vals):
    """Row sums accumulated left to right within each row (the order a
    plain C loop uses), vectorized across rows.  ``np.add.reduceat`` may
    associate differently, which changes ties in the ddPQ ordering."""
    n = indptr.size - 1
    lens = np.diff(indptr)
    out = np.zeros(n, dtype=vals.dtype)
    if n == 0 or vals.size == 0:
        return out
    order = np.argsort(-lens, kind="stable")
    slens = lens[order]
    starts = indptr[:-1][order]
    neg = -slens
    for k in range(int(slens[0])):
        m = int(np.searchsorted(neg, -k, side="left"))  # rows with len > k
        idx = order[:m]
        out[idx] += vals[starts[:m] + k]
    return out


def _permute(S, p, q):
    """Return the matrix with entry (i, j) of ``S`` moved to (p[i], q[j])."""
    C = S.tocoo()
    out = csr_matrix((C.data, (p[C.row], q[C.col])), shape=S.shape)
    out.sum_duplicates()
    return out


def _row_scale(S):
    """1-norm row scaling: returns (d, d S); zero rows get d = 1."""
    nrm = np.zeros(S.shape[0])
    np.add.at(nrm, np.repeat(np.arange(S.shape[0]), np.diff(S.indptr)), _magnitude(S.data))
    d = np.ones_like(nrm)
    nz = nrm != 0
    d[nz] = 1.0 / nrm[nz]
    out = S.copy()
    out.data = out.data * np.repeat(d, np.diff(S.indptr))
    return d, out


def _col_scale(S):
    """1-norm column scaling: returns (d, S d); zero columns get d = 1."""
    nrm = np.zeros(S.shape[1])
    np.add.at(nrm, S.indices, _magnitude(S.data))
    d = np.ones_like(nrm)
    nz = nrm != 0
    d[nz] = 1.0 / nrm[nz]
    out = S.copy()
    out.data = out.data * d[S.indices]
    return d, out


# ---------------------------------------------------------------------------
# ddPQ ordering
# ---------------------------------------------------------------------------


def ddpq_ordering(S: spmatrix, tol: float, scan: str = "c") -> Tuple[np.ndarray, np.ndarray, int]:
    """Return the ITSOL old-to-new form of :func:`schurilu.ddpq`.

    ITSOL requires a nonzero in every row. Its ``p[i]`` and ``q[j]`` give
    the new positions of input row ``i`` and column ``j``. The public ddPQ
    ordering and the armsC variant use the inverse convention.
    """
    S = ensure_csr(S, finite=True)
    if S.shape[0] != S.shape[1]:
        raise ValueError("ddpq_ordering: matrix must be square")
    if S.shape[0]:
        if np.any(np.diff(S.indptr) == 0):
            raise ValueError("ddpq_ordering: matrix has an empty row")
        if not np.logical_or.reduceat(S.data != 0, S.indptr[:-1]).all():
            raise ValueError("ddpq_ordering: matrix has a zero row")
    p, q, nB = ddpq(S, tol=tol, scan=scan)
    return np.argsort(p), np.argsort(q), nB


# ---------------------------------------------------------------------------
# factorization kernels
# ---------------------------------------------------------------------------


def _pilu(B, F, E, C, droptol, lfil, dtype):
    """Partial ILUT of one level (``pilu`` in ITSOL 2).

    Returns L (strict lower, unit diagonal implied), pivots, U (strict
    upper) of ``B`` and the next Schur complement.
    """
    nB = B.shape[0]
    nC = C.shape[0]
    drop0, drop1, drop2, drop3, drop4 = droptol[:5]
    fil0, fil1, fil2, fil3, fil4 = lfil[:5]

    w = np.zeros(nB, dtype=dtype)
    mark = np.zeros(nB, dtype=bool)
    w2 = np.zeros(nC, dtype=dtype)
    mark2 = np.zeros(nC, dtype=bool)

    L_c: List[np.ndarray] = []
    L_v: List[np.ndarray] = []
    U_c: List[np.ndarray] = []
    U_v: List[np.ndarray] = []
    W_c: List[np.ndarray] = []
    W_v: List[np.ndarray] = []
    piv = np.zeros(nB, dtype=dtype)
    dinv = np.zeros(nB, dtype=dtype)
    Brows = _rows_of(B)
    Frows = _rows_of(F)

    for i in range(nB):
        bc, bv = Brows[i]
        if not np.any(bv != 0):
            raise ValueError(f"arms: zero row {i} in a B block")
        mark[bc] = True
        w[bc] = bv
        if not mark[i]:
            mark[i] = True
            w[i] = 0
        heap = bc[bc < i].tolist()
        heapq.heapify(heap)
        upper = bc[bc > i].tolist()
        fc, fv = Frows[i]
        mark2[fc] = True
        w2[fc] = fv
        touched2 = fc.tolist()
        lc: List[int] = []
        lv: List[Any] = []
        while heap:
            j = heapq.heappop(heap)
            fact = w[j] * dinv[j]
            mark[j] = False
            w[j] = 0
            if abs(fact) > drop0:
                uc, uv = U_c[j], U_v[j]
                if uc.size:
                    new = uc[~mark[uc]]
                    if new.size:
                        mark[new] = True
                        w[new] = 0
                        for c in new.tolist():
                            if c < i:
                                heapq.heappush(heap, c)
                            else:
                                upper.append(c)
                    w[uc] -= fact * uv
                gc, gv = W_c[j], W_v[j]
                if gc.size:
                    new = gc[~mark2[gc]]
                    if new.size:
                        mark2[new] = True
                        w2[new] = 0
                        touched2.extend(new.tolist())
                    w2[gc] -= fact * gv
                lc.append(j)
                lv.append(fact)
        # L row
        lcols = np.asarray(lc, dtype=np.int64)
        lvals = np.asarray(lv, dtype=dtype)
        lcols, lvals = _keep_largest(lcols, lvals, fil0)
        L_c.append(lcols)
        L_v.append(lvals)
        # U row
        t = w[i]
        tnorm = abs(t)
        ucols = np.asarray(upper, dtype=np.int64)
        uvals = w[ucols]
        keep = _magnitude(uvals) > drop1 * tnorm
        ucols, uvals = _keep_largest(ucols[keep], uvals[keep], fil1 - 1)
        U_c.append(ucols)
        U_v.append(uvals.copy())
        if t == 0:
            t = dtype.type(0.0001 + drop1)
        piv[i] = t
        dinv[i] = 1.0 / t
        # row of L^{-1} F
        wcols = np.asarray(touched2, dtype=np.int64)
        wvals = w2[wcols]
        keep = _magnitude(wvals) > drop2 * tnorm
        wcols, wvals = _keep_largest(wcols[keep], wvals[keep], fil2)
        W_c.append(wcols)
        W_v.append(wvals.copy())
        # reset work arrays
        mark[i] = False
        w[i] = 0
        if upper:
            ua = np.asarray(upper, dtype=np.int64)
            mark[ua] = False
            w[ua] = 0
        if touched2:
            ta = np.asarray(touched2, dtype=np.int64)
            mark2[ta] = False
            w2[ta] = 0

    # ---- Schur complement rows ----
    S_c: List[np.ndarray] = []
    S_v: List[np.ndarray] = []
    Erows = _rows_of(E)
    Crows = _rows_of(C)
    for i in range(nC):
        ec, ev = Erows[i]
        mark[ec] = True
        w[ec] = ev
        heap = ec.tolist()
        heapq.heapify(heap)
        gc: List[int] = []
        gv: List[Any] = []
        while heap:
            j = heapq.heappop(heap)
            fact = w[j] * dinv[j]
            mark[j] = False
            w[j] = 0
            if abs(fact) > drop3:
                uc, uv = U_c[j], U_v[j]
                if uc.size:
                    new = uc[~mark[uc]]
                    if new.size:
                        mark[new] = True
                        w[new] = 0
                        for c in new.tolist():
                            heapq.heappush(heap, c)
                    w[uc] -= fact * uv
                gc.append(j)
                gv.append(fact)
        gcols = np.asarray(gc, dtype=np.int64)
        gvals = np.asarray(gv, dtype=dtype)
        if gcols.size > fil3:
            gcols, gvals = _keep_largest(gcols, gvals, fil3)
        cc, cv = Crows[i]
        mark2[cc] = True
        w2[cc] = cv
        touched2 = cc.tolist()
        for j, fact in zip(gcols.tolist(), gvals.tolist()):
            wc, wv = W_c[j], W_v[j]
            if wc.size:
                new = wc[~mark2[wc]]
                if new.size:
                    mark2[new] = True
                    w2[new] = 0
                    touched2.extend(new.tolist())
                w2[wc] -= fact * wv
        scols = np.sort(np.asarray(touched2, dtype=np.int64))
        svals = w2[scols].copy()
        if touched2:
            mark2[scols] = False
            w2[scols] = 0
        a = _magnitude(svals)
        # sequential sum in column order (deterministic; see PORT.md)
        tnorm = float(np.cumsum(a)[-1]) if a.size else 0.0
        if tnorm == 0.0:
            scols = np.array([i], dtype=np.int64)
            svals = np.ones(1, dtype=dtype)
        else:
            tmax = float(a.max())
            tabs = drop4 * tmax * tmax / (tnorm * a.size)
            keep = a > tabs
            scols, svals = scols[keep], svals[keep]
        scols, svals = _keep_largest(scols, svals, fil4)
        S_c.append(scols)
        S_v.append(svals)

    L = _pack_rows(L_c, L_v, nB, nB, dtype)
    U = _pack_rows(U_c, U_v, nB, nB, dtype)
    S = _pack_rows(S_c, S_v, nC, nC, dtype)
    return L, piv, dinv, U, S


def _ilut_last(S, drop5, drop6, fil5, fil6, pivot, permtol, dtype):
    """ILUT (``pivot=False``, as ITSOL ``ilutD``) or ILUTP with column
    pivoting (``pivot=True``, as ITSOL ``ilutpC``) of the last Schur
    complement.

    Returns L (strict lower), pivots, U (strict upper, columns in pivoted
    order), colperm (position -> column of ``S``, or None) and the number of
    column interchanges.
    """
    n = S.shape[0]
    rows = _rows_of(S)
    w = np.zeros(n, dtype=dtype)
    mark = np.zeros(n, dtype=bool)
    iperm = np.arange(n, dtype=np.int64)  # position -> original column
    iprev = np.arange(n, dtype=np.int64)  # original column -> position
    L_c: List[np.ndarray] = []
    L_v: List[np.ndarray] = []
    U_c: List[np.ndarray] = []  # original column ids (mapped at the end)
    U_v: List[np.ndarray] = []
    piv = np.zeros(n, dtype=dtype)
    dinv = np.zeros(n, dtype=dtype)
    npiv = 0
    rowsums = _rowsum_sequential(S.indptr, _magnitude(S.data))
    for i in range(n):
        rc, rv = rows[i]
        rowsum = float(rowsums[i])
        if rowsum == 0.0:
            raise ValueError(f"arms: zero row {i} in the last Schur complement")
        avg = rowsum / rv.size
        pc = iprev[rc] if pivot else rc
        mark[pc] = True
        w[pc] = rv
        if not mark[i]:
            mark[i] = True
            w[i] = 0
        heap = pc[pc < i].tolist()
        heapq.heapify(heap)
        upper = pc[pc > i].tolist()
        lc: List[int] = []
        lv: List[Any] = []
        while heap:
            j = heapq.heappop(heap)
            fact = w[j] * dinv[j]
            mark[j] = False
            w[j] = 0
            if abs(fact) > drop5:
                uc = U_c[j]
                if uc.size:
                    uc = iprev[uc] if pivot else uc
                    new = uc[~mark[uc]]
                    if new.size:
                        mark[new] = True
                        w[new] = 0
                        for c in new.tolist():
                            if c < i:
                                heapq.heappush(heap, c)
                            else:
                                upper.append(c)
                    w[uc] -= fact * U_v[j]
                lc.append(j)
                lv.append(fact)
        lcols, lvals = _keep_largest(np.asarray(lc, dtype=np.int64), np.asarray(lv, dtype=dtype), fil5)
        L_c.append(lcols)
        L_v.append(lvals)
        t = w[i]
        ucols = np.asarray(upper, dtype=np.int64)
        uvals = w[ucols].copy()
        thr = drop6 * (avg if pivot else abs(t))
        keep = _magnitude(uvals) > thr
        ucols, uvals = _keep_largest(ucols[keep], uvals[keep], fil6 - 1)
        # reset work arrays
        mark[i] = False
        w[i] = 0
        if upper:
            ua = np.asarray(upper, dtype=np.int64)
            mark[ua] = False
            w[ua] = 0
        if pivot and ucols.size:
            au = _magnitude(uvals)
            k = int(np.argmax(au))  # first maximum = smallest position
            if au[k] * permtol > abs(t):
                j = int(ucols[k])
                uvals[k], t = t, uvals[k]
                a, b = iperm[i], iperm[j]
                iperm[i], iperm[j] = b, a
                iprev[iperm[i]] = i
                iprev[iperm[j]] = j
                npiv += 1
        if t == 0:
            t = dtype.type((0.0001 + drop6) * avg)
        piv[i] = t
        dinv[i] = 1.0 / t
        if pivot:
            ucols = iperm[ucols]
        U_c.append(ucols)
        U_v.append(uvals)
    if pivot:
        U_c = [iprev[c] for c in U_c]
        U_c, U_v = zip(*[(c[np.argsort(c)], v[np.argsort(c)]) for c, v in zip(U_c, U_v)]) if n else ([], [])
        U_c, U_v = list(U_c), list(U_v)
    L = _pack_rows(L_c, L_v, n, n, dtype)
    U = _pack_rows(U_c, U_v, n, n, dtype)
    colperm = iperm if pivot else None
    return L, piv, dinv, U, colperm, npiv


# ---------------------------------------------------------------------------
# result containers
# ---------------------------------------------------------------------------


class _TriFactors:
    """L (strict lower, unit diag), U (strict upper) and pivots of a block."""

    def __init__(self, L, piv, dinv, U):
        self.L = L
        self.piv = piv
        self.dinv = dinv
        self.U = U
        n = L.shape[0]
        self.n = n
        if n:
            eye = sparse.identity(n, dtype=L.dtype, format="csr")
            self._Lfull = (L + eye).tocsr()
            self._Lfull.sort_indices()
            self._Ufull = (U + sparse.diags(piv, format="csr")).tocsr()
            self._Ufull.sort_indices()

    def lsolve(self, b):
        if self.n == 0:
            return b.copy()
        return spsolve_triangular(self._Lfull, b, lower=True, unit_diagonal=True)

    def usolve(self, b):
        if self.n == 0:
            return b.copy()
        return spsolve_triangular(self._Ufull, b, lower=False)

    # reference solves, operation for operation as ITSOL Lsol / Usol
    def lsolve_ref(self, b):
        x = np.array(b, copy=True)
        ip, ix, dv = self.L.indptr, self.L.indices, self.L.data
        for i in range(self.n):
            for k in range(ip[i], ip[i + 1]):
                x[i] = x[i] - dv[k] * x[ix[k]]
        return x

    def usolve_ref(self, b):
        x = np.array(b, copy=True)
        ip, ix, dv = self.U.indptr, self.U.indices, self.U.data
        for i in range(self.n - 1, -1, -1):
            for k in range(ip[i], ip[i + 1]):
                x[i] = x[i] - dv[k] * x[ix[k]]
            x[i] = x[i] * self.dinv[i]
        return x

    @property
    def nnz(self):
        return int(self.L.nnz + self.U.nnz + self.n)


class ARMSLevel:
    """One reduction level of ARMS.

    Attributes
    ----------
    n, nB : int
        Size of the level matrix and of its ``B`` block.
    D1, D2 : ndarray or None
        Row and column scaling applied before reordering.
    p, q : ndarray
        ddPQ row and column permutations (row ``i`` goes to ``p[i]``).
    L, U : csr_matrix
        ILU factors of ``B`` (L strict lower with unit diagonal, U strict
        upper); ``piv`` holds the diagonal of U.
    E, F : csr_matrix
        Off-diagonal blocks of the scaled, permuted level matrix.
    """

    def __init__(self, n, nB, D1, D2, p, q, fac, E, F):
        self.n = n
        self.nB = nB
        self.D1 = D1
        self.D2 = D2
        self.p = p
        self.q = q
        self._fac = fac
        self.E = E
        self.F = F

    L = property(lambda self: self._fac.L)
    U = property(lambda self: self._fac.U)
    piv = property(lambda self: self._fac.piv)

    @property
    def nnz(self):
        return self._fac.nnz + self.E.nnz + self.F.nnz


class ARMSLastLevel:
    """ILU factorization of the last Schur complement.

    Attributes
    ----------
    n : int
    D1, D2 : ndarray or None
        Scaling.
    p, q : ndarray or None
        ddPQ permutations (None if the last level is not reordered).
    L, U, piv :
        ILUT/ILUTP factors; columns of U are in pivoted order.
    colperm : ndarray or None
        For ILUTP, ``colperm[k]`` is the column (of the reordered matrix)
        that was moved to position ``k``.
    npivots : int
        Number of column interchanges made by ILUTP.
    """

    def __init__(self, n, D1, D2, p, q, fac, colperm, npivots):
        self.n = n
        self.D1 = D1
        self.D2 = D2
        self.p = p
        self.q = q
        self._fac = fac
        self.colperm = colperm
        self.npivots = npivots

    L = property(lambda self: self._fac.L)
    U = property(lambda self: self._fac.U)
    piv = property(lambda self: self._fac.piv)

    @property
    def nnz(self):
        return self._fac.nnz


class ARMSResult:
    """ARMS preconditioner returned by :func:`arms`.

    ``solve(b)`` (or calling the object) applies ``M^{-1} b``.

    Attributes
    ----------
    n : int
    nlev : int
        Number of reduction levels actually built.
    variant : {"itsol", "armsc"}
    last_solver : {"ilutp", "ilut", "spilu", "splu"}
        Actual solver used for the last block, including any fallback.
    levels : list
        Reduction levels. The ITSOL variant stores old-to-new permutations
        and original E/F blocks. The armsC variant stores new-to-old
        permutations and the transformed E/F blocks.
    last : object
        Factorization of the final Schur complement.
    dtype : numpy dtype
    params : dict
        Requested parameters with defaults expanded.
    """

    def __init__(self, n, levels, last, dtype, params, last_solver):
        self.n = n
        self.levels = levels
        self.last = last
        self.dtype = dtype
        self.params = params
        self.variant = params["variant"]
        self.last_solver = last_solver

    @property
    def nlev(self) -> int:
        return len(self.levels)

    @property
    def nnz(self) -> int:
        return int(sum(lv.nnz for lv in self.levels) + self.last.nnz)

    def _check_b(self, b):
        b = np.asarray(b)
        if b.ndim not in (1, 2) or b.shape[0] != self.n:
            raise ValueError(f"b must have shape ({self.n},) or ({self.n}, k); got {b.shape}")
        if not np.all(np.isfinite(b)):
            raise ValueError("b contains non-finite values")
        dtype = np.result_type(self.dtype, b.dtype, np.float64)
        return b.astype(dtype, copy=True)

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """Apply the preconditioner: return ``M^{-1} b``.

        ``b`` may be a vector of length n or an (n, k) array.
        """
        x = self._check_b(b)
        return self._apply(x, ref=False)

    def _solve_reference(self, b):
        """Same as :meth:`solve` but with the triangular solves done row by
        row in exactly the order of ITSOL's ``Lsol``/``Usol``.  Used by the
        tests to compare with the C reference to the last bit."""
        x = self._check_b(b)
        return self._apply(x, ref=True)

    def _lu(self, fac, ref):
        return (fac.lsolve_ref, fac.usolve_ref) if ref else (fac.lsolve, fac.usolve)

    def _apply(self, x, ref):
        if self.n == 0:
            return x
        two_d = x.ndim == 2
        first = 0
        # descend
        for lv in self.levels:
            seg = x[first : first + lv.n]
            if lv.D1 is not None:
                seg *= lv.D1[:, None] if two_d else lv.D1
            work = np.empty_like(seg)
            work[lv.p] = seg
            lsol, usol = self._lu(lv._fac, ref)
            y1 = lsol(work[: lv.nB])
            z1 = usol(y1)
            seg[: lv.nB] = y1
            seg[lv.nB :] = work[lv.nB :] - lv.E @ z1
            first += lv.nB
        # last level
        last = self.last
        seg = x[first:]
        if last.D1 is not None:
            seg *= last.D1[:, None] if two_d else last.D1
        work = seg.copy()
        if last.p is not None:
            work[last.p] = seg
        lsol, usol = self._lu(last._fac, ref)
        y = usol(lsol(work))
        if last.colperm is not None:
            tmp = np.empty_like(y)
            tmp[last.colperm] = y
            y = tmp
        if last.q is not None:
            y = y[last.q]
        if last.D2 is not None:
            y = y * (last.D2[:, None] if two_d else last.D2)
        seg[:] = y
        # ascend
        for lv in reversed(self.levels):
            first -= lv.nB
            seg = x[first : first + lv.n]
            lsol, usol = self._lu(lv._fac, ref)
            x2 = seg[lv.nB :]
            work1 = seg[: lv.nB] - lsol(lv.F @ x2)
            work = np.empty_like(seg)
            work[: lv.nB] = usol(work1)
            work[lv.nB :] = x2
            seg[:] = work[lv.q]
            if lv.D2 is not None:
                seg *= lv.D2[:, None] if two_d else lv.D2
        return x

    def __call__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        return self.solve(b)

    def to_linear_operator(self) -> LinearOperator:
        """Return ``M^{-1}`` as a scipy LinearOperator."""
        return LinearOperator((self.n, self.n), matvec=self.solve, matmat=self.solve, dtype=self.dtype)

    def __repr__(self) -> str:
        sizes = ", ".join(f"{lv.n}->{lv.n - lv.nB}" for lv in self.levels)
        return (
            f"ARMSResult(variant={self.variant!r}, n={self.n}, nlev={self.nlev}, levels=[{sizes}], "
            f"last={self.last.n}, last_solver={self.last_solver!r}, nnz={self.nnz}, dtype={self.dtype})"
        )


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def _expand(name, value, default, kind):
    if value is None:
        value = default
    if np.isscalar(value):
        vals = [value] * 7
    else:
        vals = list(value)
        if len(vals) != 7:
            raise ValueError(f"{name} must be a scalar or a sequence of 7 values")
    check = check_int if kind == "int" else check_real
    return [check(v, f"{name}[{i}]") for i, v in enumerate(vals)]


def arms(
    A: Union[spmatrix, npt.ArrayLike],
    nlev: Optional[int] = None,
    *,
    droptol: Union[float, Sequence[float], None] = None,
    lfil: Union[int, Sequence[int], None] = None,
    variant: str = "itsol",
    **options: Any,
) -> ARMSResult:
    """
    Build an ARMS preconditioner with ddPQ (diagonal dominance) orderings.

    Pass options after nlev by name. The earlier armsC and ITSOL interfaces
    assigned different meanings to the third positional argument.

    Parameters
    ----------
    A : sparse matrix or array-like, shape (n, n)
        Square finite input. The ITSOL variant requires nonzero rows.
    variant : {"itsol", "armsc"}, default "itsol"
        The default uses ITSOL arms2 dropping, scaling and optional column
        pivoting. The armsC variant uses :func:`ilut` for reduction, then
        :func:`superlu` or :func:`ilut` on the last Schur complement.
    nlev : int, optional
        Maximum number of reductions, default 10 for ITSOL or 4 for armsC.
    droptol, lfil : scalar or sequence, optional
        Drop tolerances and row fill limits, expanded as described below.
    **options
        Additional keyword arguments specific to each variant.

    ITSOL options
    -------------
    nlev : int, default 10
        Maximum number of reduction levels. Fewer are built when the Schur
        complement becomes no larger than ``bsize`` or when the ordering puts
        every remaining row in ``B``. ``nlev=0`` gives a plain (scaled,
        reordered) ILUT/ILUTP of ``A``.
    droptol : float or sequence of 7 floats, optional
        Drop tolerances, in the order of ITSOL ``arms2``:

        0. L of B: multipliers with ``|l| <= droptol[0]`` are dropped
           (absolute).
        1. U of B: ``|u| <= droptol[1] * |pivot|`` dropped.
        2. ``L^{-1} F``: ``|w| <= droptol[2] * |pivot|`` dropped.
        3. ``E U^{-1}``: ``|g| <= droptol[3]`` dropped (absolute).
        4. Schur complement rows: ``|s| <= droptol[4] * max^2 / (sum * m)``
           dropped (``max``, ``sum`` over the ``m`` entries of the row).
        5. L of the last level: absolute, as 0.
        6. U of the last level: relative to ``|pivot|`` (ILUT) or to the
           mean modulus of the row (ILUTP).

        A scalar is used for all seven. Default: the ITSOL 2 driver values
        ``1e-3 * (1.6, 1.6, 1.6, 1.6, 0.004, 0.004, 0.004)``.
    lfil : int or sequence of 7 ints, optional
        Maximum number of entries kept per row, in the same order: L, U
        (counting the diagonal), ``L^{-1}F``, ``E U^{-1}``, Schur complement,
        last L, last U (counting the diagonal). Entries 1, 4 and 6 must be at
        least 1. Default: ``50 * (nnz(A) // n)``, as the ITSOL 2 driver.
    tol_dd : float, default 0.7
        Diagonal-dominance tolerance of the ddPQ ordering (``tolind`` in
        ITSOL); see :func:`ddpq_ordering`. Must be in [0, 1].
    bsize : int, default 30
        Stop reducing once the level matrix has at most ``bsize`` rows
        (``bsize >= n`` is treated as ``n - 1``, as in ITSOL).
    scale : bool, default True
        Row and column 1-norm scaling at every level and at the last level.
    last_ordering : bool, default True
        Reorder the last Schur complement with ddPQ (tolerance 0).
    last_pivot : bool, default True
        Use ILUTP (column pivoting) for the last level instead of ILUT.
    permtol : float, default 0.99
        ILUTP pivoting tolerance: columns are swapped when
        ``permtol * |a_ij| > |a_ii|``. Must be in (0, 1].
    pq_scan : {"c", "matlab"}, default "c"
        How the ddPQ ordering scans each candidate row, at every level and
        at the last level: row maximum first as ITSOL ``preSel`` (``"c"``),
        or column order as MATLAB ``PQ.m`` (``"matlab"``). Both are
        independent of the storage order of the input; see
        :func:`ddpq_ordering`.
    dtype : numpy dtype, optional
        Working precision (real or complex). Default: dtype of ``A``
        (integers become float64).

    armsC options
    -------------
    tol_ind : float, default 0.2
        Diagonal dominance tolerance for ddPQ in [0, 1].
    pq_scan : {"matlab", "c"}, default "matlab"
        Scan order for ddPQ.
    droptol, lfil : scalar or sequence of 3, defaults 1e-2 and 100
        Partial ILUT parameters for B, E/F and the Schur complement.
    droptol_last, lfil_last : float, int, defaults 1e-3 and 100
        Final drop tolerance and ILUT fill limit.
    min_block : int, default 0
        Stop when fewer than this many pivots were selected.
    last : {"superlu", "ilut"}, default "superlu"
        SuperLU uses ``spilu``, or ``splu`` if ``droptol_last=0``. On failure,
        retry with complete LU, then ILUT, warning on fallback. Complex
        SuperLU factorizations run in a separate process with a 60-second
        timeout per attempt. The exported L and U factors are applied by
        SchurILU triangular solves.
    drop_fill : bool, default False
        Skip small new fill entries during partial or final ILUT.

    Returns
    -------
    ARMSResult
        Inspect ``last_solver`` for the actual final solver.

    Examples
    --------
    >>> from schurilu import arms, fgmres
    >>> from schurilu.utils import fd3d
    >>> import numpy as np
    >>> A = fd3d(20, 20, 1)
    >>> M = arms(A)
    >>> x, info = fgmres(A, np.ones(A.shape[0]), M=M, tol=1e-8)
    """
    if not isinstance(variant, str):
        raise ValueError("variant must be 'itsol' or 'armsc'")
    if variant == "itsol":
        return _arms_itsol(A, 10 if nlev is None else nlev, droptol, lfil, **options)
    if variant == "armsc":
        from schurilu.preconditioners._armsc import _armsc

        return _armsc(
            A,
            4 if nlev is None else nlev,
            1e-2 if droptol is None else droptol,
            100 if lfil is None else lfil,
            **options,
        )
    raise ValueError(f"variant must be 'itsol' or 'armsc', got {variant!r}")


def _arms_itsol(
    A: Union[spmatrix, npt.ArrayLike],
    nlev: int,
    droptol: Union[float, Sequence[float], None],
    lfil: Union[int, Sequence[int], None],
    *,
    tol_dd: float = 0.7,
    bsize: int = 30,
    scale: bool = True,
    last_ordering: bool = True,
    last_pivot: bool = True,
    permtol: float = 0.99,
    pq_scan: str = "c",
    dtype: Optional[npt.DTypeLike] = None,
) -> ARMSResult:
    if dtype is not None and np.dtype(dtype).kind not in "fc":
        raise TypeError(f"dtype must be a floating or complex type, got {dtype}")
    A = ensure_csr(A, finite=True)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, got shape {A.shape}")
    dt = np.dtype(get_dtype(A, dtype))
    if dt.kind not in "fc":
        raise TypeError(f"unsupported dtype {dt}")
    A = A.astype(dt, copy=True)
    A.eliminate_zeros()
    A.sort_indices()
    n = A.shape[0]
    if not np.all(np.isfinite(A.data)):
        raise ValueError("A contains non-finite values")
    nlev = check_int(nlev, "nlev")
    bsize = check_int(bsize, "bsize")
    tol_dd = check_real(tol_dd, "tol_dd")
    if tol_dd > 1:
        raise ValueError("tol_dd must be in [0, 1]")
    permtol = check_real(permtol, "permtol")
    if not 0 < permtol <= 1:
        raise ValueError("permtol must be in (0, 1]")
    if not isinstance(pq_scan, str) or pq_scan not in ("matlab", "c"):
        raise ValueError(f"pq_scan must be 'matlab' or 'c', got {pq_scan!r}")
    for name, v in (("scale", scale), ("last_ordering", last_ordering), ("last_pivot", last_pivot)):
        if not isinstance(v, (bool, np.bool_)):
            raise TypeError(f"{name} must be a bool, got {v!r}")
    nnz_per_row = A.nnz // n if n else 1
    droptol = _expand("droptol", droptol, tuple(1e-3 * c for c in _ITSOL_DROPCOEF), "real")
    lfil = _expand("lfil", lfil, 50 * max(nnz_per_row, 1), "int")
    for k in (1, 4, 6):
        if lfil[k] < 1:
            raise ValueError(f"lfil[{k}] must be >= 1 (it counts the diagonal), got {lfil[k]}")
    if n and np.any(np.diff(A.indptr) == 0):
        bad = int(np.flatnonzero(np.diff(A.indptr) == 0)[0])
        raise ValueError(f"A has a zero row (row {bad}); ARMS needs every row nonzero")

    last_solver = "ilutp" if last_pivot else "ilut"
    params = {
        "variant": "itsol",
        "nlev": nlev,
        "droptol": tuple(droptol),
        "lfil": tuple(lfil),
        "tol_dd": tol_dd,
        "bsize": bsize,
        "scale": bool(scale),
        "last_ordering": bool(last_ordering),
        "last_pivot": bool(last_pivot),
        "permtol": permtol,
        "pq_scan": pq_scan,
    }
    empty = csr_matrix((0, 0), dtype=dt)
    if n == 0:
        fac = _TriFactors(empty, np.zeros(0, dt), np.zeros(0, dt), empty)
        last = ARMSLastLevel(0, None, None, None, None, fac, None, 0)
        return ARMSResult(0, [], last, dt, params, last_solver)

    bsize_eff = bsize if bsize < n else n - 1
    S = A
    levels: List[ARMSLevel] = []
    for _ in range(nlev):
        nA = S.shape[0]
        if nA <= bsize_eff:
            break
        D1 = D2 = None
        Ss = S
        if scale:
            D1, Ss = _row_scale(Ss)
            D2, Ss = _col_scale(Ss)
        p, q, nB = ddpq_ordering(Ss, tol_dd, pq_scan)
        nC = nA - nB
        if nB == 0 or nC == 0:
            break  # level abandoned; S stays unscaled
        P = _permute(Ss, p, q)
        B = P[:nB, :nB].tocsr()
        F = P[:nB, nB:].tocsr()
        E = P[nB:, :nB].tocsr()
        C = P[nB:, nB:].tocsr()
        for M_ in (B, F, E, C):
            M_.sort_indices()
        L, piv, dinv, U, S = _pilu(B, F, E, C, droptol, lfil, dt)
        levels.append(ARMSLevel(nA, nB, D1, D2, p, q, _TriFactors(L, piv, dinv, U), E, F))

    nS = S.shape[0]
    D1 = D2 = None
    Ss = S
    if scale:
        D1, Ss = _row_scale(Ss)
        D2, Ss = _col_scale(Ss)
    p = q = None
    if last_ordering:
        p, q, _ = ddpq_ordering(Ss, 0.0, pq_scan)
        Ss = _permute(Ss, p, q)
    L, piv, dinv, U, colperm, npiv = _ilut_last(
        Ss, droptol[5], droptol[6], lfil[5], lfil[6], bool(last_pivot), permtol, dt
    )
    last = ARMSLastLevel(nS, D1, D2, p, q, _TriFactors(L, piv, dinv, U), colperm, npiv)
    return ARMSResult(n, levels, last, dt, params, last_solver)
