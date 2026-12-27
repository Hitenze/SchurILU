# SPDX-License-Identifier: LGPL-2.1-only
"""SchurCheb distributed over MPI processes (mpi4py).

Same method as :func:`schurilu.eigen.schurcheb` (T. Xu, A. P. Austin,
V. Kalantzis, Y. Saad, "A Parallel Algorithm for Computing Partial Spectral
Factorizations of Matrix Pencils via Chebyshev Approximation", SIAM J. Sci.
Comput. 2024, doi:10.1137/22M1501155), with the two levels of parallelism
described in that paper:

* the ``nnode`` Chebyshev nodes are independent, so the ``p`` processes form
  ``ncol`` columns and each column treats a contiguous range of nodes;
* inside a column, the ``nrow = p / ncol`` processes share the domain
  decomposition: the ``ndom`` subdomains are split into ``nrow`` groups, and
  each process owns one group's interior unknowns (its diagonal blocks of
  ``A_B - sigma M_B`` and their sparse LU) and the interface unknowns that
  belong to that group's subdomains.

An interior unknown is coupled only to unknowns of its own subdomain, so the
interior solve and the extension of the Schur eigenvectors are local; the
Schur complement product only exchanges neighbouring interface values inside
the column.  The Schur eigenvectors are computed with a distributed
thick-restart Lanczos.  At the end all node vectors are redistributed by rows
over all processes, orthonormalized with distributed two-pass Gram-Schmidt,
and the projected pencil is assembled with global sums and solved on rank 0.

The partition is the sequential one (same ``ndom``, ``partition`` and
``seed``), and the Krylov start vector of each node is generated from
``(seed, node index)`` in the original numbering, so any number of processes
and any ``ncol`` build the same search space; results agree with each other
to rounding error.

With ``layout`` the caller supplies local rows. Only the unweighted
partition graph is gathered centrally, numeric panels are exchanged
directly, and output vectors return to the caller's row ownership.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from schurilu import backend as _backend
from schurilu.distributed import RowLayout
from schurilu.eigen._kernels import csr_matvec
from schurilu.eigen._params import check_int, check_interval, check_pencil, check_positive
from schurilu.eigen._result import DDQualityWarning, EigResult
from schurilu.eigen._schurcheb._dd import (
    DomainDecomposition, _labels, _pattern, _user_partition, anchor)
from schurilu.eigen._schurcheb._inexact import interior_options, make_shifted
from schurilu.eigen._schurcheb._interior import clear_of_poles, coupled_rows, interior_modes
from schurilu.eigen._schurcheb._structure import ShiftStructure
from schurilu.eigen._schurcheb.solver import (
    MODE_MARGIN, _min_eig_interior, chebyshev_nodes, edge_slack, projection_bytes, residual_scale, row_sum_norm,
    warn_residuals, warn_truncated)
from schurilu.eigen.mpi._schurcheb_comm import (
    Grid, agree, allgather_rows, alltoall_blocks, collect_error, get_comm, local_operators, mpi,
    root_eigh, split_range, sum_all)
from schurilu.eigen.mpi._row_result import RowEigResult
from schurilu.eigen.mpi._schur_rows import ReturnRows, checked_rows, group_panels
from schurilu.eigen.mpi._schurcheb_linalg import (
    dorthonormalize, dtrlan, projected_pair, symmetric_inplace)

__all__ = ["schurcheb", "SchurCheb"]

_PARTITIONS = ("auto", "kway", "spectral")
_KRYLOV = ("trlan", "arpack")
_ORTH = ("mgs", "cholqr")


# --------------------------------------------------------------------------
# Global layout (computed on rank 0, broadcast)
# --------------------------------------------------------------------------
@dataclass
class _Layout:
    perm: np.ndarray          # parallel order -> original index
    dom_ptr: np.ndarray       # interior blocks of the kept subdomains, parallel order
    n_interior: int
    grp_dom: np.ndarray       # (nrow+1,) subdomains of group g: grp_dom[g]:grp_dom[g+1]
    grp_int: np.ndarray       # (nrow+1,) interior rows of group g (offsets in the interior)
    grp_if: np.ndarray        # (nrow+1,) interface rows of group g (offsets in the interface)
    canon: np.ndarray         # (n_interface,) rank of each interface unknown by original index
    ndom: int                 # number of subdomains asked for (after raising to nrow)

    @property
    def n(self) -> int:
        return self.perm.size

    @property
    def n_interface(self) -> int:
        return self.n - self.n_interior


def _group_of_labels(sizes: np.ndarray, nrow: int) -> np.ndarray:
    """Contiguous, size-balanced grouping of the labels in order."""
    total = float(sizes.sum())
    if total == 0:
        return np.zeros(sizes.size, dtype=np.int64)
    mid = np.cumsum(sizes) - 0.5 * sizes
    return np.minimum(nrow - 1, (nrow * mid / total).astype(np.int64))


def _build_layout(A: sp.csr_matrix, M: Optional[sp.csr_matrix], ndom: int, nrow: int,
                  partition, seed: int) -> _Layout:
    n = A.shape[0]
    G = _pattern(A, M)
    coo = G.tocoo()
    user = not isinstance(partition, str)
    if user:
        dd = _user_partition(A, M, partition)
        dom = np.full(n, -1, dtype=np.int64)
        dom[dd.perm[:dd.n_interior]] = np.repeat(np.arange(dd.ndom), np.diff(dd.dom_ptr))
        interface = dom < 0
        labels = dom
        ulab: np.ndarray = np.arange(dd.ndom)
        sizes: np.ndarray = np.diff(dd.dom_ptr).astype(np.float64)
    else:
        labels = (np.zeros(n, dtype=np.int64) if ndom == 1
                  else _labels(G, ndom, partition, seed))
        cut = labels[coo.row] != labels[coo.col]
        interface = np.zeros(n, dtype=bool)
        interface[coo.row[cut]] = True
        if not interface.any():
            interface[anchor(labels)] = True
        ulab, counts = np.unique(labels, return_counts=True)
        sizes = counts.astype(np.float64)
    grp_of_lab = dict(zip(ulab.tolist(), _group_of_labels(sizes, nrow).tolist()))

    owner = np.full(n, -1, dtype=np.int64)
    inner = ~interface
    owner[inner] = [grp_of_lab[int(l)] for l in labels[inner]]
    if user:
        # an interface unknown goes to the group of the interior unknowns it touches
        e = inner[coo.row] & interface[coo.col]
        r, c = coo.row[e], coo.col[e]
        owner[c] = owner[r]
        bad = owner[c] != owner[r]
        if np.any(bad):
            raise ValueError("an interface unknown of the given partition couples to interior "
                             "unknowns of subdomains in different process groups; use a "
                             "string partition or ncol = number of processes")
        counts = np.bincount(owner[interface & (owner >= 0)], minlength=nrow)
        for v in np.flatnonzero(interface & (owner < 0)):
            g = int(np.argmin(counts))
            owner[v] = g
            counts[g] += 1
    else:
        owner[interface] = [grp_of_lab[int(l)] for l in labels[interface]]

    order = []
    dom_ptr = [0]
    grp_dom = [0]
    grp_int = [0]
    for g in range(nrow):
        for d in ulab[[grp_of_lab[int(l)] == g for l in ulab]]:
            idx = np.flatnonzero((labels == d) & inner)
            if idx.size == 0:
                continue
            order.append(idx)
            dom_ptr.append(dom_ptr[-1] + idx.size)
        grp_dom.append(len(dom_ptr) - 1)
        grp_int.append(dom_ptr[-1])
    n_int = dom_ptr[-1]
    if n_int == 0:
        raise ValueError("the domain decomposition has no interior unknowns; use a smaller ndom")
    grp_if = [0]
    for g in range(nrow):
        idx = np.flatnonzero(interface & (owner == g))
        order.append(idx)
        grp_if.append(grp_if[-1] + idx.size)
    perm = np.concatenate(order).astype(np.int64)
    iface = perm[n_int:]
    canon = np.empty(iface.size, dtype=np.int64)
    canon[np.argsort(iface, kind="stable")] = np.arange(iface.size)
    return _Layout(perm, np.asarray(dom_ptr, dtype=np.int64), int(n_int),
                   np.asarray(grp_dom, dtype=np.int64), np.asarray(grp_int, dtype=np.int64),
                   np.asarray(grp_if, dtype=np.int64), canon, int(ndom))


def _bcast_layout(world, A, M, ndom, nrow, partition, seed) -> _Layout:
    lay: Optional[_Layout] = None
    err: Optional[BaseException] = None
    if world.rank == 0:
        try:
            lay = _build_layout(A, M, ndom, nrow, partition, seed)
        except Exception as exc:  # noqa: BLE001 - re-raised on all ranks
            err = exc
    if world.size > 1:
        err_all = world.bcast(None if err is None else (type(err).__name__, str(err)), root=0)
        if err_all is not None:
            if err is not None:
                raise err
            name, text = err_all
            raise (ValueError(text) if name == "ValueError"
                   else RuntimeError(f"rank 0 failed: {name}: {text}"))
        lay = world.bcast(lay, root=0)
    elif err is not None:
        raise err
    assert lay is not None
    return lay


# --------------------------------------------------------------------------
# Local pieces on one process (one subdomain group)
# --------------------------------------------------------------------------
class _LocalSplit:
    """This process's blocks: interior ``B``, ``F`` (interior x own interface),
    and its interface rows of ``C`` with columns over the whole interface.

    ``B, MB, F, MF, C, MC, dd`` have the meaning of
    :class:`schurilu.eigen._schurcheb._schur.SplitPencil` restricted to the group,
    so the sequential :class:`ShiftedSchur` does the interior LU, solves and
    extension.
    """

    def __init__(self, Ap, Mp, lay: _Layout, group: int, col_comm):
        ni, nc = lay.n_interior, lay.n_interface
        b0, b1 = int(lay.grp_int[group]), int(lay.grp_int[group + 1])
        c0, c1 = int(lay.grp_if[group]), int(lay.grp_if[group + 1])
        self.b0, self.b1, self.c0, self.c1 = b0, b1, c0, c1
        nb, ncl = b1 - b0, c1 - c0
        self.nb, self.nc_loc = nb, ncl
        self.B = Ap[:nb, b0:b1].tocsc()
        Frow = Ap[:nb, ni:].tocsr()
        # The partition graph ignores explicitly stored zeros.
        Frow.eliminate_zeros()
        self.F = Frow[:, c0:c1].tocsr()
        if self.F.nnz != Frow.nnz:  # pragma: no cover - guaranteed by the layout
            raise RuntimeError("interior unknowns couple to another group's interface")
        Crow = Ap[nb:, ni:].tocsr()
        if Mp is None:
            self.MB = sp.identity(nb, format="csc")
            self.MF = sp.csr_matrix((nb, ncl))
            MCrow = sp.csr_matrix((np.ones(ncl), (np.arange(ncl), np.arange(c0, c1))),
                                  shape=(ncl, nc))
        else:
            self.MB = Mp[:nb, b0:b1].tocsc()
            self.MF = Mp[:nb, ni + c0:ni + c1].tocsr()
            MCrow = Mp[nb:, ni:].tocsr()
        d0, d1 = int(lay.grp_dom[group]), int(lay.grp_dom[group + 1])
        local_ptr = lay.dom_ptr[d0:d1 + 1] - b0
        self.dd = DomainDecomposition(np.arange(nb + ncl, dtype=np.int64),
                                      local_ptr.astype(np.int64), nb)
        if_owner = np.repeat(np.arange(lay.grp_if.size - 1), np.diff(lay.grp_if))
        (self.C, self.MC), self.halo = local_operators(
            [Crow, MCrow], np.arange(c0, c1, dtype=np.int64), if_owner, col_comm)
        self.structure = ShiftStructure(self)
        self.canon = lay.canon[c0:c1]


class _DistSchur:
    """``S(sigma)`` on the interface rows of one group (collective over the column)."""

    def __init__(self, loc: _LocalSplit, sigma: float, backend: str,
                 interior: Optional[Dict[str, Any]] = None):
        self.loc = loc
        # interior solves of the group's subdomains (exact LU, or ILU/GMRES)
        self.S = make_shifted(loc, sigma, backend, interior)
        self.Cs = self.S.Cs
        self.backend = backend
        self.matvecs = 0

    def matvec(self, z: np.ndarray) -> np.ndarray:
        self.matvecs += 1
        be = self.backend
        zz = np.concatenate([z, self.loc.halo.exchange(z)])
        S = self.S
        # A failed interior solve must reach the other owners before any
        # of them enter the next Krylov reduction.
        error = None
        try:
            y = S.solve_B(csr_matvec(S.Fs, z, be))
            result = csr_matvec(self.Cs, zz, be) - csr_matvec(S.FsT, y, be)
            if not np.isfinite(result).all():
                raise FloatingPointError(f"nonfinite Schur product at sigma={S.sigma:g}")
        except Exception as exc:
            error = exc
        agree(self.loc.halo.comm, error)
        return result

    def extend(self, Z: np.ndarray) -> np.ndarray:
        return self.S.extend(Z)



@dataclass
class _Setup:
    lay: _Layout
    loc: _LocalSplit
    pieces: List[np.ndarray]
    rows: np.ndarray
    A: sp.csr_matrix
    M: Optional[sp.csr_matrix]
    halo: Any
    output: Optional[ReturnRows]


def _resolve_ncol(p: int, ncol: Optional[int], nnode: int) -> int:
    if ncol is None:
        return max(d for d in range(1, p + 1) if p % d == 0 and d <= nnode)
    ncol = check_int(ncol, "ncol", 1)
    if p % ncol:
        raise ValueError(f"the number of processes ({p}) must be divisible by ncol ({ncol})")
    if ncol > nnode:
        raise ValueError(f"ncol ({ncol}) must not exceed nnode ({nnode})")
    return ncol


class SchurCheb:
    """Distributed SchurCheb; reorders once per process grid, solves several intervals.

    Every process constructs the object and calls :meth:`solve` collectively.
    With a RowLayout pass explicit local rows of shape (layout.nloc, layout.n)
    with global columns. The result retains local vectors in that layout.
    Otherwise pass full matrices and receive replicated vectors.

    Parameters as :class:`schurilu.eigen.SchurCheb`, plus

    comm : mpi4py communicator, default layout.comm or ``MPI.COMM_WORLD``.
    layout : row ownership for local explicit input, optional.
    ncol : number of process columns over the Chebyshev nodes (C++ ``ncol``);
        ``nprocs / ncol`` processes share each node's domain decomposition.
        Defaults to one for local input and otherwise the largest divisor of
        the number of processes that is at most ``nnode``.
    """

    def __init__(self, A: Any, M: Optional[Any] = None, *, ndom: int = 8,
                 partition: Union[str, Tuple[Any, Any]] = "auto", seed: int = 0,
                 backend: Optional[str] = None, comm: Any = None,
                 ncol: Optional[int] = None, layout: Optional[RowLayout] = None) -> None:
        self.comm = layout.comm if isinstance(layout, RowLayout) else get_comm(comm)
        self.layout = layout
        error = None
        try:
            if layout is not None:
                if not isinstance(layout, RowLayout):
                    raise TypeError("layout must be a RowLayout")
                if comm is not None and comm != layout.comm:
                    raise ValueError("comm must match layout.comm")
                if ncol is None:
                    ncol = 1
            self.ndom = check_int(ndom, "ndom", 1)
            if isinstance(partition, str) and partition not in _PARTITIONS:
                raise ValueError(f"partition must be one of {_PARTITIONS} or (perm, dom_ptr)")
            self.partition = partition
            self.seed = check_int(seed, "seed", 0)
            self.backend = _backend._resolve(backend)
            if ncol is not None:
                ncol = check_int(ncol, "ncol", 1)
                if self.comm.size % ncol:
                    raise ValueError(f"the number of processes ({self.comm.size}) must be "
                                     f"divisible by ncol ({ncol})")
        except Exception as exc:
            error = exc
        agree(self.comm, error)
        self.ncol = ncol
        options = (layout is not None, M is not None, self.ndom, self.seed, self.backend, ncol,
                   self.partition if isinstance(self.partition, str) else None)
        if any(o != options for o in self.comm.allgather(options)):
            raise ValueError("SchurCheb setup options must agree on all ranks")

        if layout is not None:
            self.A, self.M, self._graph = checked_rows(A, M, layout)
            self.n = layout.n
        else:
            error = None
            try:
                self.A, self.M = check_pencil(A, M)
            except Exception as exc:
                error = exc
            agree(self.comm, error)
            self.n = self.A.shape[0]
            if any(n != self.n for n in self.comm.allgather(self.n)):
                raise ValueError("matrix sizes must agree on all ranks")
            self._graph = None
        self._setups: Dict[Tuple[int, int], _Setup] = {}
        self._grids: Dict[int, Grid] = {}

    def free(self) -> None:
        """Release the sub-communicators of the process grids (collective, optional)."""
        for g in self._grids.values():
            g.free()
        self._grids.clear()
        self._setups.clear()

    # -- set up ---------------------------------------------------------------
    def _setup(self, grid: Grid, ndom: int) -> _Setup:
        key = (grid.nrow, ndom)
        if key not in self._setups:
            world = self.comm
            A, M = (self.A, self.M) if self.layout is None else (self._graph, None)
            lay = _bcast_layout(world, A, M, ndom, grid.nrow, self.partition, self.seed)
            panel, mass = group_panels(self.A, self.M, self.layout, lay, grid)
            loc = _LocalSplit(panel, mass, lay, grid.group, grid.col)
            # The node basis is distributed across the columns once per
            # solve. Its row assignment and projection halo depend only on
            # the partition and process grid, so prepare them once.
            bptr = split_range(loc.nb, grid.ncol)
            cptr = split_range(loc.nc_loc, grid.ncol)
            pieces = [np.r_[bptr[j]:bptr[j + 1], loc.nb + cptr[j]:loc.nb + cptr[j + 1]]
                      for j in range(grid.ncol)]
            take = pieces[grid.column]
            rows = np.r_[loc.b0:loc.b1, lay.n_interior + loc.c0:lay.n_interior + loc.c1][take]
            owner = _row_owner(lay, grid)
            (Al, Ml), halo = local_operators([panel[take], None if mass is None else mass[take]],
                                              rows, owner, grid.all)
            output = (None if self.layout is None else
                      ReturnRows(self.layout, lay, rows, owner, grid.all))
            self._setups[key] = _Setup(lay, loc, pieces, rows, Al, Ml, halo, output)
        return self._setups[key]

    def _check_dd(self, grid: Grid, st: _Setup, b: float) -> _Setup:
        MPI = mpi()

        def lam_min(s: _Setup) -> float:
            exc = None
            try:
                local = _min_eig_interior(s.loc)
            except Exception as error:
                exc = error
            err = collect_error(self.comm, exc)
            if err is not None:
                raise err
            return self.comm.allreduce(local, op=MPI.MIN)

        ndom = st.lay.ndom
        for _ in range(3):
            if lam_min(st) > b:
                return st
            if not isinstance(self.partition, str):
                break
            ndom *= 2
            if ndom >= self.n:
                break
            try:
                st = self._setup(grid, ndom)
            except ValueError:    # no interior unknowns are left
                break
        lam = lam_min(st)
        if lam <= b:
            warnings.warn(f"the interior blocks have an eigenvalue {lam:g} <= b = {b:g}; "
                          "the Schur complement may have poles in [a, b]", DDQualityWarning,
                          stacklevel=4)
        return st

    # -- solve ----------------------------------------------------------------
    def solve(self, a: float = 0.0, b: float = 2.0, neig: int = 20, *, nnode: int = 8,
              m: Optional[int] = None, check_dd: bool = False, krylov: str = "trlan",
              maxiter: int = 100, tol: float = 1e-8, orth: str = "mgs", orth_block: int = 32,
              node_vectors: Optional[int] = None,
              eigvecs: bool = True, residuals: bool = True, verbose: int = 0,
              interior_solver: str = "lu", interior_tol: Optional[float] = 1e-12,
              interior_maxiter: int = 500, interior_restart: int = 50,
              ilu_droptol: float = 1e-2, ilu_fill: int = 100,
              max_projected_bytes: Optional[int] = None,
              residual_tol: float = 1e-5) -> Union[EigResult, RowEigResult]:
        """Return the eigenpairs in ``[a, b]`` among the ``neig`` smallest Ritz pairs.

        Collective over ``comm``. With a layout the result is a RowEigResult.
        ``interior_solver`` and its options are those of the serial
        :meth:`schurilu.eigen.SchurCheb.solve`.
        """
        world = self.comm
        error = None
        try:
            interior = interior_options(interior_solver, interior_tol, interior_maxiter,
                                        interior_restart, ilu_droptol, ilu_fill)
            a, b = check_interval((a, b), "[a, b]")
            neig = check_int(neig, "neig", 1)
            nnode = check_int(nnode, "nnode", 1)
            if m is not None:
                m = check_int(m, "m", 1)
            if krylov not in _KRYLOV:
                raise ValueError(f"krylov must be one of {_KRYLOV}")
            if orth not in _ORTH:
                raise ValueError(f"orth must be one of {_ORTH}")
            maxiter = check_int(maxiter, "maxiter", 1)
            tol = check_positive(tol, "tol")
            orth_block = check_int(orth_block, "orth_block", 1)
            if node_vectors is not None:
                node_vectors = check_int(node_vectors, "node_vectors", 1)
            if max_projected_bytes is not None:
                max_projected_bytes = check_int(max_projected_bytes, "max_projected_bytes")
            residual_tol = check_positive(residual_tol, "residual_tol")
        except Exception as exc:
            error = exc
        agree(world, error)
        options = (a, b, neig, nnode, m, check_dd, krylov, maxiter, tol, orth, orth_block,
                   node_vectors, eigvecs, residuals, interior, max_projected_bytes, residual_tol)
        if any(v != options for v in world.allgather(options)):
            raise ValueError("SchurCheb solve options must agree on all ranks")
        ncol = _resolve_ncol(world.size, self.ncol, nnode)
        nrow = world.size // ncol
        if krylov == "arpack" and nrow > 1:
            raise ValueError("krylov='arpack' needs the whole interface on one process; "
                             "use krylov='trlan' or ncol = number of processes")
        if ncol not in self._grids:
            self._grids[ncol] = Grid.create(world, ncol)
        grid = self._grids[ncol]
        return self._solve(grid, a, b, neig, nnode, m, check_dd, krylov, maxiter, tol,
                           orth, orth_block, node_vectors, eigvecs, residuals, verbose,
                           interior, max_projected_bytes, residual_tol)

    def _solve(self, grid: Grid, a, b, neig, nnode, m, check_dd, krylov, maxiter, tol,
               orth, orth_block, node_vectors, eigvecs, residuals, verbose,
               interior=None, max_projected_bytes=None, residual_tol=1e-5) -> Union[EigResult, RowEigResult]:
        world = self.comm
        talk = verbose and world.rank == 0
        times: Dict[str, float] = {}
        t0 = time.perf_counter()
        ndom = max(self.ndom, grid.nrow)
        st = self._setup(grid, ndom)
        if check_dd:
            st = self._check_dd(grid, st, b)
        times["setup"] = time.perf_counter() - t0
        lay, loc = st.lay, st.loc
        n, ni, nc = lay.n, lay.n_interior, lay.n_interface
        neig = min(neig, n)
        nvec = 2 * neig if node_vectors is None else check_int(node_vectors, "node_vectors", 1)
        nvec = max(nvec, neig)
        isolver = "lu" if not interior else interior["solver"]
        nodes_ptr = split_range(nnode, grid.ncol)
        my_nodes = range(int(nodes_ptr[grid.column]), int(nodes_ptr[grid.column + 1]))

        # -- interior modes out of reach of the interface vectors -----------
        t0 = time.perf_counter()
        exc = None
        try:
            low = _group_modes(grid, loc, a, b, nvec, isolver)
        except Exception as e:  # noqa: BLE001 - shared with every process below
            exc = e
        err = collect_error(world, exc)
        if err is not None:
            raise err
        poles, modes = _mode_columns(grid, loc, low, nvec)
        blocks: List[np.ndarray] = [modes]
        MPI = mpi()
        # Row sums of a symmetric matrix give its 1-norm. S(sigma) has its units.
        size_a, size_m = (1. if X is None else float(world.allreduce(row_sum_norm(X), op=MPI.MAX))
                          for X in (st.A, st.M))
        node_tol = tol * min(max(abs(a), abs(b)) * size_m, size_a) if krylov == "trlan" else tol
        shifts = clear_of_poles(chebyshev_nodes(a, b, nnode), poles, b - a)
        times["interior_modes"] = time.perf_counter() - t0

        # -- each column: its Chebyshev nodes -------------------------------
        t0 = time.perf_counter()
        matvecs = 0
        unconverged: List[float] = []
        istats = np.zeros(4, dtype=np.int64)    # interior solves, iterations, failures, ILU nnz
        err = None
        for inode in my_nodes:
            sigma = float(shifts[inode])
            exc = None
            try:
                S = _DistSchur(loc, sigma, self.backend, interior)
            except Exception as e:  # noqa: BLE001 - shared with the column below
                exc = e
            err = collect_error(grid.col, exc)
            if err is not None:
                break
            exc = None
            try:
                X, ok = self._solve_node(grid, S, inode, nc, neig, m, krylov, maxiter, node_tol, nvec)
                if not np.isfinite(X).all():
                    raise FloatingPointError(f"nonfinite node vectors at sigma={sigma:g}")
            except Exception as e:
                exc = e
            err = collect_error(grid.col, exc)
            if err is not None:
                break
            blocks.append(X)
            matvecs += S.matvecs
            sst = getattr(S.S, "stats", None)
            if sst is not None:
                istats[:3] += [sst["solves"], sst["iterations"], sst["failures"]]
                istats[3] = max(istats[3], sst["ilu_nnz"])
            if not ok:
                unconverged.append(sigma)
            if verbose and grid.group == 0:
                print(f"schurcheb[column {grid.column}]: node sigma={sigma:.6g} done "
                      f"({S.matvecs} Schur matvecs{'' if ok else ', NOT converged'})",
                      flush=True)
        err = collect_error(world, err)
        if err is not None:
            raise err
        times["nodes"] = time.perf_counter() - t0
        local_values = matvecs * loc.halo.n_need
        matvecs = int(grid.row.allreduce(matvecs))
        istat_info = None
        if isolver != "lu":
            tot = world.allreduce(istats[:3], op=MPI.SUM)
            istat_info = dict(solves=int(tot[0]), iterations=int(tot[1]), failures=int(tot[2]),
                              maxiter=interior["maxiter"], restart=interior["restart"],
                              ilu_nnz=int(world.allreduce(int(istats[3]), op=MPI.MAX)))
            if istat_info["failures"]:
                warnings.warn(f"{istat_info['failures']} interior GMRES solves did not reach "
                              "interior_tol. Check interior_maxiter, ilu_droptol and interior_tol",
                              RuntimeWarning, stacklevel=3)
        unconverged = sorted(set(u for lst in grid.row.allgather(unconverged) for u in lst),
                             key=lambda s: int(np.flatnonzero(shifts == s)[0]))
        if unconverged:
            warnings.warn(f"the Schur complement eigensolver did not converge at shifts "
                          f"{unconverged}; results may be less accurate", RuntimeWarning,
                          stacklevel=3)

        # -- redistribute: rows of every group over the columns -------------
        t0 = time.perf_counter()
        Xcol = np.hstack(blocks)
        X = np.hstack(alltoall_blocks(grid.row, [Xcol[idx] for idx in st.pieces]))
        times["redistribute"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        Q = dorthonormalize(grid.all, X, n, method=orth, block=orth_block)
        times["orth"] = time.perf_counter() - t0

        # -- Rayleigh-Ritz ----------------------------------------------------
        t0 = time.perf_counter()
        r = Q.shape[1]
        required = projection_bytes(r, max_projected_bytes)
        QQ = np.vstack([Q, st.halo.exchange(Q)])
        AQ = st.A @ QQ
        MQ = Q if st.M is None else st.M @ QQ
        G, H, width = projected_pair(grid.all, Q, AQ, MQ, orth_block)
        times["project"] = time.perf_counter() - t0
        kk = min(neig, r)
        if kk < neig:
            warnings.warn(f"the search space has rank {r} < neig = {neig}", RuntimeWarning,
                          stacklevel=3)
        w, Y = root_eigh(grid.all, lambda: sla.eigh(
            symmetric_inplace(G, width).T, symmetric_inplace(H, width).T,
            subset_by_index=[0, min(kk, r - 1)], overwrite_a=True, overwrite_b=True))
        beyond, w, Y = w[kk:], w[:kk], Y[:, :kk]
        times["projected_solve"] = time.perf_counter() - t0 - times["project"]
        R = AQ @ Y - (MQ @ Y) * w
        res_all = np.sqrt(sum_all(grid.all, np.einsum("ij,ij->j", R, R)))
        QY = Q @ Y
        MY = MQ @ Y
        length, mass = np.sqrt(sum_all(grid.all, np.stack([np.einsum("ij,ij->j", X, X)
                                                           for X in (QY, MY)])))
        times["rayleigh_ritz"] = time.perf_counter() - t0

        slack = edge_slack(a, b, size_a, length)
        inside = (w >= a - slack) & (w <= b + slack)
        V = Vall = None
        if eigvecs:
            # all neig Ritz vectors, as the serial info["ritz_vectors"]
            t0 = time.perf_counter()
            if st.output is not None:
                Vall = st.output.apply(QY)
            else:
                Vp = allgather_rows(grid.all, st.rows, QY, n)
                Vall = np.empty_like(Vp)
                Vall[lay.perm] = Vp
            V = Vall[:, inside]
            times["gather"] = time.perf_counter() - t0
        errors = res_all / residual_scale(a, b, size_a, length, mass)
        nconv = int(np.count_nonzero(errors[inside] <= residual_tol))
        warn_residuals(errors[inside], residual_tol, 3)
        truncated = bool(np.any(beyond <= b + slack[-1]))
        if truncated:
            warn_truncated(neig, 3)
        shifts_info = world.allgather(loc.structure.report())
        counts = world.allgather((local_values, st.halo.n_need * r,
                                  st.output.halo.n_need * kk if eigvecs and st.output else 0))
        received = [sum(parts) for parts in zip(*counts)]
        times = {k: float(world.allreduce(v, op=MPI.MAX)) for k, v in times.items()}
        if talk:
            print(f"schurcheb: {world.size} processes = {grid.ncol} columns x {grid.nrow} "
                  f"groups; {int(inside.sum())} eigenvalues in [{a:g}, {b:g}]", flush=True)
        info: Dict[str, Any] = {
            "ritz_values": w,
            "backend": self.backend,
            "ritz_residuals": res_all,
            "ritz_vectors": Vall,
            "interior_solver": isolver,
            "interior": istat_info,
            "ndom": int(lay.dom_ptr.size - 1),
            "nnode": nnode,
            "shifts": shifts,
            "perm": lay.perm,
            "dom_ptr": lay.dom_ptr,
            "n_interior": ni,
            "n_interface": nc,
            "basis_rank": r,
            "projected_bytes": required,
            "projection_block_rows": width,
            "shift_structure": {k: sum(row[k] for row in shifts_info) for k in shifts_info[0]},
            "matvecs": matvecs,
            "unconverged_shifts": unconverged,
            "relative_residuals": errors[inside],
            "residual_tol": residual_tol,
            "nconv": nconv,
            "truncated": truncated,
            "converged": (nconv == np.count_nonzero(inside) and not unconverged and kk == neig
                          and not truncated and not (istat_info and istat_info["failures"])),
            "times": times,
            "nprocs": world.size,
            "ncol": grid.ncol,
            "nrow": grid.nrow,
            "group_dom_ptr": lay.grp_dom,
            "group_interior_rows": np.diff(lay.grp_int),
            "group_interface_rows": np.diff(lay.grp_if),
            "halo_values": dict(interface=received[0], projection=received[1],
                                output=received[2]),
            "nodes_ptr": nodes_ptr,
        }
        res = res_all[inside].copy() if residuals else None
        if self.layout is not None:
            info.update(row_distributed=True, ritz_vectors=None, local_ritz_vectors=Vall)
            return RowEigResult(w[inside].copy(), V, res, info, self.layout)
        return EigResult(w[inside].copy(), V, res, info)

    def _solve_node(self, grid: Grid, S: _DistSchur, inode: int, nc: int, neig: int,
                    m: Optional[int], krylov: str, maxiter: int, tol: float, nvec: int):
        """Extended Schur eigenvectors of one node (local rows: interior, then interface)."""
        loc = S.loc
        k = min(neig, nc)
        mm = 2 * neig if m is None else m
        mm = min(max(mm, k + 1), nc)
        rng = np.random.default_rng([self.seed, inode])
        canon = loc.canon

        def rand() -> np.ndarray:
            return rng.random(nc)[canon]

        v0 = rand()
        if krylov == "arpack" and k < nc - 1 and mm > k:
            from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

            op = LinearOperator((nc, nc), matvec=S.matvec, dtype=np.float64)
            ok = True
            try:
                _, Z = eigsh(op, k=k, which="SA", ncv=mm, tol=tol, maxiter=maxiter * mm, v0=v0)
            except ArpackNoConvergence as exc:
                Z, ok = exc.eigenvectors, False
        else:
            res = dtrlan(grid.col, S.matvec, loc.nc_loc, nc, k, which="SA", m=mm,
                         maxiter=maxiter, tol=tol, v0=v0, rand=rand, nreturn=nvec)
            Z, ok = res.eigenvectors, res.converged
        return np.vstack([S.extend(Z), Z]), ok


def _group_modes(grid: Grid, loc: _LocalSplit, a: float, b: float, limit: int, solver: str):
    """Interior modes of this process's share of its group's subdomains."""
    ptr = loc.dd.dom_ptr
    mine = [np.arange(ptr[j], ptr[j + 1]) for j in range(grid.column, len(ptr) - 1, grid.ncol)]
    idx = np.concatenate(mine) if mine else np.zeros(0, dtype=np.int64)
    F, MF = loc.F[idx], sp.csr_matrix(loc.MF)[idx]
    width = b - a
    w, X = interior_modes(loc.B.tocsr()[idx][:, idx], loc.MB.tocsr()[idx][:, idx],
                          coupled_rows(F, MF), b + MODE_MARGIN * width, width, limit,
                          solver == "lu")
    return idx, w, X


def _mode_columns(grid: Grid, loc: _LocalSplit, low, limit: int):
    """All mode values, and the lowest modes with one column on all groups of a process column."""
    idx, w, X = low
    everyone = grid.all.allgather(w)
    rank = np.repeat(np.arange(len(everyone)), [len(v) for v in everyone])
    place = np.concatenate([np.arange(len(v)) for v in everyone])
    values = np.concatenate(everyone)
    pick = np.argsort(values, kind="stable")[:limit]
    keep = np.sort(place[pick[rank[pick] == grid.all.rank]])
    counts = grid.col.allgather(len(keep))
    first = sum(counts[:grid.col.rank])
    out = np.zeros((loc.nb + loc.nc_loc, sum(counts)))
    out[idx, first:first + len(keep)] = X[:, keep].toarray()
    return values, out


def _row_owner(lay: _Layout, grid: Grid) -> np.ndarray:
    """Rank in ``grid.all`` owning each row (parallel order) after redistribution."""
    owner = np.empty(lay.n, dtype=np.int64)
    ni = lay.n_interior
    for g in range(grid.nrow):
        b0, b1 = int(lay.grp_int[g]), int(lay.grp_int[g + 1])
        c0, c1 = int(lay.grp_if[g]), int(lay.grp_if[g + 1])
        bp = split_range(b1 - b0, grid.ncol)
        cp = split_range(c1 - c0, grid.ncol)
        for j in range(grid.ncol):
            owner[b0 + bp[j]:b0 + bp[j + 1]] = g * grid.ncol + j
            owner[ni + c0 + cp[j]:ni + c0 + cp[j + 1]] = g * grid.ncol + j
    return owner


def schurcheb(A: Any, M: Optional[Any] = None, a: float = 0.0, b: float = 2.0,
              neig: int = 20, ndom: int = 8, nnode: int = 8, m: Optional[int] = None, *,
              comm: Any = None, ncol: Optional[int] = None, layout: Optional[RowLayout] = None,
              partition: Union[str, Tuple[Any, Any]] = "auto", check_dd: bool = False,
              krylov: str = "trlan", maxiter: int = 100, tol: float = 1e-8,
              orth: str = "mgs", orth_block: int = 32, node_vectors: Optional[int] = None,
              eigvecs: bool = True, residuals: bool = True, seed: int = 0, verbose: int = 0,
              backend: Optional[str] = None, interior_solver: str = "lu",
              interior_tol: Optional[float] = 1e-12, interior_maxiter: int = 500,
              interior_restart: int = 50, ilu_droptol: float = 1e-2,
              ilu_fill: int = 100, max_projected_bytes: Optional[int] = None,
              residual_tol: float = 1e-5) -> Union[EigResult, RowEigResult]:
    """Eigenvalues of the pencil ``(A, M)`` in ``[a, b]`` by SchurCheb on MPI processes.

    Same arguments, defaults and result as :func:`schurilu.eigen.schurcheb`, plus
    ``comm`` (default ``MPI.COMM_WORLD``) and ``ncol`` (process columns over the
    Chebyshev nodes; see :class:`SchurCheb`).  Collective: call it on every
    process of ``comm`` with the same options. Set layout to a RowLayout for
    explicit local input rows and a RowEigResult. Otherwise each process passes
    the whole matrices and receives the whole result. ``ndom`` is raised to at least
    ``nprocs / ncol``.  ``krylov="arpack"`` needs ``ncol = nprocs``.

    Run with, for example, ``mpiexec -n 4 python script.py``.
    """
    solver = SchurCheb(A, M, ndom=ndom, partition=partition, seed=seed, backend=backend,
                       comm=comm, ncol=ncol, layout=layout)
    try:
        return solver.solve(a, b, neig, nnode=nnode, m=m, check_dd=check_dd, krylov=krylov,
                            maxiter=maxiter, tol=tol, orth=orth, orth_block=orth_block,
                            node_vectors=node_vectors, eigvecs=eigvecs, residuals=residuals,
                            verbose=verbose, interior_solver=interior_solver,
                            interior_maxiter=interior_maxiter, interior_restart=interior_restart,
                            interior_tol=interior_tol, ilu_droptol=ilu_droptol,
                            ilu_fill=ilu_fill, max_projected_bytes=max_projected_bytes,
                            residual_tol=residual_tol)
    finally:
        solver.free()
