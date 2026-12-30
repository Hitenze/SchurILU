# SPDX-License-Identifier: LGPL-2.1-only
"""Parallel (MPI) EVSL-style spectrum slicing.

Two levels of parallelism, as proposed for the parallel EVSL in R. Li, Y. Xi,
L. Erlandson, Y. Saad, "The Eigenvalues Slicing Library (EVSL): Algorithms,
Implementation, and Software", SIAM J. Sci. Comput. 41(4) (2019), section 2.6,
and as done in the pEVSL package by the same group:

1. the processes are split into ``ngroups`` groups and the spectrum slices are
   dealt out to the groups (each slice is solved by exactly one group);
2. inside a group the matrix rows are split into contiguous blocks, and the
   filter applications, inner products and Rayleigh-Ritz steps are done
   collectively by the group.

The spectrum bounds are computed by the first group, the density of states
probes are shared by all groups, and the eigenpairs of all slices are merged
(copies from neighbouring slices removed) and sent to every process.

This module is written from the papers; it contains no code from pEVSL.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp

from schurilu import backend as _backend
from schurilu.distributed import _messages
from schurilu.eigen._evsl._dos import ProbeCounts, moment_dos
from schurilu.eigen._evsl._refine import check_refinement, refine_pairs
from schurilu.eigen._evsl.solver import (_GENERALIZED, _STANDARD, _check_options, _merge,
                                      _method_name, _original_pairs, _SliceSolver, cut_slices,
                                      drop_copies, edge_slack, mass_size, residual_limit,
                                      slice_limit, spectral_range)
from schurilu.eigen._params import check_int, check_interval, check_pencil, check_positive
from schurilu.eigen._result import EigResult
from schurilu.eigen._shift import ShiftSolver, shift_options
from schurilu.eigen.mpi._evsl_comm import Layout, allsum, bcast_array, quiet_wait, root_call
from schurilu.eigen.mpi._schurcheb_comm import agree
# The bounds and the slice solvers are the sequential ones, run on a DPencil
# (row-distributed vectors); serial_bounds is the same function on rank 0's
# sequential pencil of M.
from schurilu.eigen._evsl._dos import lanczos_bounds
from schurilu.eigen._evsl._dos import lanczos_bounds as serial_bounds
from schurilu.eigen._evsl._ops import Pencil
from schurilu.eigen.mpi._evsl_dos import (DistInvSqrtB, kpm_moments, lanczos_dos,
                                            lanczos_quadrature)
from schurilu.eigen.mpi._evsl_ops import DPencil, plan_group
from schurilu.eigen.mpi._inputs import collective_hermitian, input_layout
from schurilu.eigen.mpi._interval import solve_rows
from schurilu.eigen.mpi._row_pencil import make_pencil
from schurilu.eigen.mpi._row_result import RowEigResult

__all__ = ["evsl"]


def MPI_UNDEFINED() -> int:
    from mpi4py import MPI
    return MPI.UNDEFINED


def MPI_COMM_NULL() -> Any:
    from mpi4py import MPI
    return MPI.COMM_NULL


def _share_matrix(comm: Any, X: Any, name: str) -> Any:
    """Use ``X`` as given on every process, or send rank 0's copy where it is ``None``.

    Every process takes the same decision (raising included), so none of them
    is left waiting in a collective call.
    """
    missing = comm.allgather(X is None)
    if not any(missing):
        return X
    if all(missing):
        return None
    if missing[0]:
        raise ValueError(f"{name} must be given on rank 0 (or on every process)")
    X0 = _messages.bcast(comm, root_call(comm, lambda: sp.csr_matrix(X)))
    return X0 if X is None else X


def _sync(comm: Any, exc: Optional[BaseException]) -> None:
    """End of a phase where some processes worked alone: wait (sleeping), then
    raise on every process if any of them failed, so that a failure on one
    process cannot leave the others waiting in the next collective call."""
    quiet_wait(comm)
    agree(comm, exc)


def evsl(A: Any, M: Optional[Any] = None, a: float = 0.0, b: float = 1.0,
         method: str = "PLanN", nslices: int = 1, *, comm: Any = None,
         ngroups: Optional[int] = None, tol: Optional[float] = None,
         bounds: Optional[Tuple[float, float]] = None, dos: Optional[str] = None,
         dos_deg: Optional[int] = None, dos_nvec: Optional[int] = None,
         nev: Optional[int] = None, nev_factor: float = 1.2, mlan: Optional[int] = None,
         max_its: Optional[int] = None, damping: Optional[int] = None,
         thresh_int: Optional[float] = None, thresh_ext: Optional[float] = None,
         max_deg: int = 10000, filter_deg: int = 0, num_poles: int = 1, pole_pow: int = 2,
         diag_scale: bool = True, eigvecs: bool = True,
         seed: int = 0, verbose: int = 0,
         backend: Optional[str] = None, refinement: str = "none",
         rational: str = "power", pole_rule: str = "midpoint", ls_beta: float = 0.01,
         solve_shift: Any = None, shift_tol: Optional[float] = None, v0: Any = None,
         bsolve: Any = None, bsqrt: Any = None, bsolve_tol: Optional[float] = None,
         bsolve_deg: Optional[int] = None, n: Optional[int] = None,
         group_operator: Any = None,
         hermitian: bool = False) -> Union[EigResult, RowEigResult]:
    """All eigenpairs of ``(A, M)`` with eigenvalues in ``[a, b]``, on the processes of ``comm``.

    Set ``hermitian=True`` on every rank for Hermitian problems. This uses
    complex128 vectors in original coordinates and requires solve_shift
    callbacks to handle both conjugate poles.

    A float64 or complex128 row operator returns a RowEigResult, with distributed vectors.
    Products, v0, bsolve, bsqrt and solve_shift operate on local rows.
    The default mass solve for row operators uses Chebyshev polynomials
    with bsolve_tol=1e-12 and bsolve_deg=200. Rational filters require
    solve_shift. The row path always uses the original pencil coordinates.

    Explicit matrices return an EigResult with full vectors. Supplying
    hermitian=True, v0, n or custom mass options defaults to one group.
    With multiple groups, supply v0 on rank zero and define callbacks on
    all ranks. Full-vector bsolve and solve_shift execute on the leaders.

    ``comm``
        mpi4py communicator (default ``MPI.COMM_WORLD``). Every process calls
        this function with the same arguments. ``A`` and ``M`` are full
        matrices on every process, or on rank 0 only (``None`` elsewhere).
    ``ngroups``
        number of process groups; slices are dealt out to the groups and each
        group splits the matrix rows among its processes. Defaults to one
        group with a row operator or the explicit options listed above.
        Otherwise defaults to min(nslices, comm size) for full inputs.
    ``group_operator``
        For row operators, a collective factory on the parent communicator.
        Given a group RowLayout, return A, (A, M) or a mapping with A and
        optional M, bsolve, solve_shift bound to that layout. Without a factory,
        multiple groups call redistribute(layout) on both original operators.

    For explicit matrices, ``info`` adds ``nprocs``, ``ngroups``, ``group_sizes``,
    ``slice_groups`` (the group of each slice), ``working_sizes`` (how many
    processes of each group split the rows; 1 means the group's first process
    did the group's work alone, as for generalized problems with rational
    filters or when a sparse LU of ``M`` costs less than a distributed
    Chebyshev series) and
    ``bsolve`` (how each group applied ``M^{-1}``: ``"direct"`` sparse LU,
    ``"cheb"`` Chebyshev series in ``M``, ``"none"`` for ``M=None``).
    """
    comm, layout = input_layout(A, comm)
    hermitian = collective_hermitian(comm, hermitian)
    size, rank = comm.Get_size(), comm.Get_rank()
    extended = hermitian or layout is not None or comm.bcast(
        any(v is not None for v in (v0, n, bsolve, bsqrt, bsolve_tol, bsolve_deg)), root=0)
    err = None
    try:
        method = _method_name(method)
        shift_tol = shift_options(method, solve_shift, shift_tol)
        refinement = check_refinement(refinement)
        if rational not in ("power", "ls"):
            raise ValueError("rational must be 'power' or 'ls'")
        if pole_rule not in ("midpoint", "gauss"):
            raise ValueError("pole_rule must be 'midpoint' or 'gauss'")
        ls_beta = check_positive(ls_beta, "ls_beta")
        a, b = check_interval((a, b), "[a, b]")
        nslices = check_int(nslices, "nslices", 1)
        if ngroups is None:
            ngroups = 1 if extended else min(nslices, size)
        ngroups = check_int(ngroups, "ngroups", 1)
        if ngroups > min(nslices, size):
            raise ValueError(f"ngroups must be at most min(nslices, comm size) = "
                             f"{min(nslices, size)}, got {ngroups}")
        if group_operator is not None and (layout is None or not callable(group_operator)):
            raise ValueError("group_operator requires row input and a callable factory")
        if layout is not None and (ngroups > 1 or group_operator is not None):
            if group_operator is None and any(
                    op is not None and not callable(getattr(op, "redistribute", None))
                    for op in (A, M)):
                raise ValueError("multiple groups need group_operator or redistribute(layout)")
            if solve_shift is not None or (method.startswith("R") and group_operator is None):
                raise ValueError("supply a group solve_shift through group_operator")
        if bounds is not None:
            bounds = check_interval(bounds, "bounds")
        if dos is not None and dos not in ("kpm", "lanczos"):
            raise ValueError("dos must be 'kpm' or 'lanczos'")
        if dos_deg is not None:
            dos_deg = check_int(dos_deg, "dos_deg", 1)
        if dos_nvec is not None:
            dos_nvec = check_int(dos_nvec, "dos_nvec", 1)
        if tol is not None:
            tol = check_positive(tol, "tol")
        (nev, nev_factor, mlan, max_its, damping, thresh_int, thresh_ext, max_deg, filter_deg,
         num_poles, pole_pow) = _check_options(nev, nev_factor, mlan, max_its, damping,
                                              thresh_int, thresh_ext, max_deg, filter_deg,
                                              num_poles, pole_pow)
        algorithm = _SliceSolver(method, nev, nev_factor, mlan, max_its, damping, thresh_int,
                                 thresh_ext, max_deg, filter_deg, num_poles, pole_pow, rational,
                                 pole_rule, ls_beta)
        seed = check_int(seed, "seed", 0)
        backend = _backend._resolve(backend)
    except Exception as error:
        err = error
    agree(comm, err)
    assert ngroups is not None and backend is not None
    options = (a, b, algorithm, nslices, ngroups, bounds, tol, dos, dos_deg, dos_nvec, seed,
               backend, diag_scale, refinement, eigvecs, solve_shift is not None, shift_tol,
               group_operator is not None)
    if any(v != options for v in comm.allgather(options)):
        raise ValueError("EVSL options must agree on all ranks")

    if extended:
        dp_rows, root = make_pencil(A, M, comm, n, seed, backend, bsolve, bsqrt,
                                     1e-12 if bsolve_tol is None else bsolve_tol,
                                     200 if bsolve_deg is None else bsolve_deg,
                                     hermitian=hermitian)
        return solve_rows(dp_rows, root, algorithm, a=a, b=b, nslices=nslices, tol=tol,
                          bounds=bounds, dos=dos, dos_deg=dos_deg, dos_nvec=dos_nvec,
                          verbose=verbose, refinement=refinement, eigvecs=eigvecs, v0=v0,
                          solve_shift=solve_shift, shift_tol=shift_tol, sources=(A, M), bsolve=bsolve,
                          ngroups=ngroups, group_operator=group_operator)

    A = _share_matrix(comm, A, "A")
    M = _share_matrix(comm, M, "M")
    err = None
    try:
        A, M = check_pencil(A, M)
    except Exception as error:
        err = error
    agree(comm, err)
    if any(shape != A.shape for shape in comm.allgather(A.shape)):
        raise ValueError("matrix shapes must agree on all ranks")
    opts = dict((_GENERALIZED if M is not None else _STANDARD)[method])
    dos = opts["dos"] if dos is None else dos
    dos_deg = opts["dos_deg"] if dos_deg is None else check_int(dos_deg, "dos_deg", 1)
    dos_nvec = opts["dos_nvec"] if dos_nvec is None else check_int(dos_nvec, "dos_nvec", 1)
    times: Dict[str, float] = {}
    t_all = time.perf_counter()

    n = A.shape[0]
    dscale = None
    As, Ms = A, M
    if M is not None and diag_scale and shift_tol is None:
        d = M.diagonal()
        if np.all(d > 0):
            dscale = 1.0 / np.sqrt(d)
            D = sp.diags(dscale)
            As = (D @ A @ D).tocsr()
            Ms = (D @ M @ D).tocsr()

    lay = Layout(comm, ngroups, nslices)
    work = None
    try:
        # Spectrum of M alone, for the Chebyshev M^{-1} (groups of more than
        # one process) and the M^{-1/2} start vectors of Lanczos DOS: a short
        # Lanczos run on rank 0 with the sequential code.
        is_rational = method.startswith("R")
        bbounds: Any = None
        if Ms is not None and (dos == "lanczos" or (lay.group_sizes.max() > 1 and not is_rational)):
            t0 = time.perf_counter()
            bb, exc = None, None
            if rank == 0:
                try:
                    bb = serial_bounds(Pencil(Ms, backend=backend), lanm=50, maxit=200,
                                       tol=1e-10, rng=np.random.default_rng([seed, 4]))
                except Exception as e:  # noqa: BLE001 - re-raised on every process
                    exc = e
            _sync(comm, exc)
            bbounds = comm.bcast(bb, root=0)
            times["bbounds"] = time.perf_counter() - t0

        # How each group works: rows split over its processes, or all on its
        # first process (see plan_group).
        t0 = time.perf_counter()
        exc = None
        try:
            split, mode, lu = plan_group(lay.group, As, Ms, is_rational, bbounds)
        except Exception as e:  # noqa: BLE001 - re-raised on every process
            exc = e
        agree(comm, exc)
        if split or lay.gsize == 1:
            work = lay.group
        else:
            work = lay.group.Split(0 if lay.is_leader else MPI_UNDEFINED(), lay.grank)
        active = lay.is_leader or split
        dp: Any = None
        if active:
            dp = DPencil(As, Ms, work, backend)
            if dscale is not None:
                dp.residual_scale = 1.0 / dp.dist.local(dscale)
            dp.setup_bsolve(mode, bbounds, lu)
            if shift_tol is not None and lay.is_leader:
                dp.shift_solver = ShiftSolver(A, M, solve_shift, shift_tol)
        times["setup"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if bounds is None:
            lb, exc = None, None
            if lay.group_id == 0 and active:
                try:
                    lb = lanczos_bounds(dp, lanm=50, maxit=200, tol=1e-8,
                                        rng=np.random.default_rng([seed, 0]))
                except Exception as e:  # noqa: BLE001 - re-raised on every process
                    exc = e
            _sync(comm, exc)
            lmin, lmax = comm.bcast(lb, root=0)
        else:
            lmin, lmax = bounds
        lmin, lmax = spectral_range(lmin, lmax, a, b)
        times["bounds"] = time.perf_counter() - t0
        mass = mass_size(M, np.random.default_rng([seed, 5]).standard_normal(n))
        mass = comm.bcast(mass, root=0)
        limit = residual_limit(tol, opts["tol"], a, b, lmin, lmax, mass)
        allowed = limit / mass
        mass, tol = mass if tol is None else 0., limit
        algorithm = replace(algorithm, mass=mass, error=allowed)
        info: Dict[str, Any] = dict(method=method, backend=backend, lmin=lmin, lmax=lmax,
                                    tol=tol, generalized=M is not None, times=times,
                                    dtype="float64", hermitian=False, seed=seed,
                                    dos_deg=dos_deg, dos_nvec=0, ecount_stderr=0.,
                                    nprocs=size, ngroups=ngroups,
                                    group_sizes=lay.group_sizes.copy(),
                                    slice_groups=lay.slice_group.copy())
        lead = comm.allgather((mode, work.Get_size() if active else 0) if lay.is_leader else None)
        info["bsolve"] = [lead[r][0] for r in lay.leader_of_group]
        info["working_sizes"] = np.array([lead[r][1] for r in lay.leader_of_group])
        if shift_tol is not None:
            info["shift_solver"] = dict(application="group_root", shifts=[],
                                        method="callback" if solve_shift is not None else "sparse_lu",
                                        tolerance=shift_tol)
        slack = edge_slack(lmin, lmax)
        if b < lmin - slack or a > lmax + slack:
            info.update(ecount=0.0, slices=np.array([a, b]), slice_results=[], dos=dos,
                        matvecs=int(allsum(comm, dp.matvecs if lay.is_leader else 0)),
                        solves=int(allsum(comm, dp.solves if lay.is_leader else 0)))
            empty = np.zeros((n, 0))
            info["refinement"] = refine_pairs(refinement, A, M, np.zeros(0), empty, np.zeros(0),
                                               info["slices"], tol, 0.)[3]
            return EigResult(np.zeros(0), empty if eigvecs else None, np.zeros(0), info)
        aa, bb_ = max(a, lmin), min(b, lmax)

        # Density of states: probe i is computed by group i % ngroups.
        t0 = time.perf_counter()
        probes = [i for i in range(dos_nvec) if i % ngroups == lay.group_id]
        counts = ProbeCounts(n, lmin, lmax, aa, bb_, dos, dos_deg, opts["kpm_damping"], dos_nvec)
        exc = None
        if dos == "kpm":
            mom = np.zeros(dos_deg + 1)
            if active:
                try:
                    mom = kpm_moments(dp, lmin, lmax, dos_deg, probes, seed, counts)
                except Exception as e:  # noqa: BLE001 - re-raised on every process
                    exc = e
            _sync(comm, exc)
            mom = allsum(comm, mom if lay.is_leader else np.zeros_like(mom))
            D_ = moment_dos(n, lmin, lmax, mom, dos_nvec, opts["kpm_damping"])
        else:
            quad = []
            if active:
                try:
                    isq = DistInvSqrtB(dp, bbounds) if Ms is not None else None
                    quad = lanczos_quadrature(dp, dos_deg, probes, seed, isq, counts)
                except Exception as e:  # noqa: BLE001 - re-raised on every process
                    exc = e
            _sync(comm, exc)
            allq = _messages.allgather(comm, quad if lay.is_leader else [])
            D_ = lanczos_dos(n, lmin, lmax, dos_deg, [q for part in allq for q in part])
        # Each probe's scalar contribution is already reduced within one
        # group. Preserve probe order and count each group exactly once.
        if not lay.is_leader:
            counts.values.fill(0.)
        counts.values = allsum(comm, counts.values)
        sl, exc = None, None
        if rank == 0:
            try:
                ecount = D_.count(aa, bb_)
                npts = 100 * nslices if dos == "lanczos" else int(10 * max(ecount, 1.0))
                slices = cut_slices(D_, a, b, lmin, lmax, nslices, npts)
                sl = (ecount, slices)
            except Exception as e:  # noqa: BLE001 - re-raised on every process
                exc = e
        agree(comm, exc)
        ecount, slices = comm.bcast(sl, root=0)
        times["dos"] = time.perf_counter() - t0
        info.update(ecount=ecount, ecount_stderr=counts.stderr(), dos_nvec=dos_nvec,
                    slices=slices, dos=dos)
        if verbose and rank == 0:
            print(f"evsl[mpi {size} procs, {ngroups} groups]: bounds [{lmin:.6g}, {lmax:.6g}], "
                  f"estimated count {ecount:.1f}, slices {np.array2string(slices, precision=6)}")

        # Slices of this group.
        t0 = time.perf_counter()
        mine: List[Any] = []
        exc = None
        try:
            for i in (lay.my_slices if active else []):
                rng = np.random.default_rng([seed, 2, i])
                rec, V = algorithm.run(dp, i, slices, lmin, lmax, D_, ecount, rng, tol)
                X = dp.dist.gather_root(V)
                if lay.is_leader:
                    mine.append((i, rec.eigenvalues, X, rec))
                    if verbose:
                        sa, sb = rec.interval
                        print(f"evsl[group {lay.group_id}]: slice {i + 1}/{nslices} "
                              f"[{sa:.6g}, {sb:.6g}] filter degree {rec.filter_degree}, "
                              f"{len(rec.eigenvalues)} eigenvalues, {rec.matvecs} steps")
        except Exception as e:  # noqa: BLE001 - re-raised on every process
            exc = e
        times["slices"] = time.perf_counter() - t0
        _sync(comm, exc)
        matvecs = int(allsum(comm, dp.matvecs if lay.is_leader else 0))
        solves = int(allsum(comm, dp.solves if lay.is_leader else 0))
        if shift_tol is not None:
            local = dp.shift_solver.report()["shifts"] if lay.is_leader else []
            info["shift_solver"]["shifts"] = [
                dict(rec, group=int(lay.group_of_rank[i]))
                for i, records in enumerate(comm.allgather(local)) for rec in records]

        # Merge on rank 0, then send the result to everybody.
        t0 = time.perf_counter()
        parts = _messages.gather(comm, mine)
        payload, exc = None, None
        arrays: List[np.ndarray] = []
        if rank == 0:
            try:
                got = sorted((p for part in parts for p in part), key=lambda t: t[0])
                srecs = [g[3] for g in got]
                tol = max(slice_limit(tol, mass, rec.filter_degree, rec.interval, lmin, lmax)
                          for rec in srecs)
                lam, X = _merge(As, (lambda Y: Y) if Ms is None else (lambda Y: Ms @ Y),
                                [g[1] for g in got], [g[2] for g in got], n,
                                max(abs(lmin), abs(lmax)))
                inside = (lam >= a - slack) & (lam <= b + slack)
                lam, X, res = _original_pairs(A, M, lam[inside], X[:, inside], dscale,
                                              tol, srecs, slack, a, b)
                lam, X, res = drop_copies(A, M, lam, X, res, tol)
                lam, X, res, report = refine_pairs(refinement, A, M, lam, X, res, slices,
                                                    tol, slack)
                payload = (srecs, report, tol)
                arrays = [np.ascontiguousarray(lam), np.ascontiguousarray(res)]
                if eigvecs:
                    arrays.append(np.ascontiguousarray(X))
            except Exception as e:  # noqa: BLE001 - re-raised on every process
                exc = e
        _sync(comm, exc)
        srecs, info["refinement"], info["tol"] = comm.bcast(payload, root=0)
        lam = bcast_array(comm, arrays[0] if rank == 0 else None)
        res = bcast_array(comm, arrays[1] if rank == 0 else None)
        X = bcast_array(comm, arrays[2] if rank == 0 else None) if eigvecs else None
        times["merge"] = time.perf_counter() - t0
        times["total"] = time.perf_counter() - t_all
        for rec in srecs:
            if not rec.converged:
                warnings.warn(f"EVSL {method}: slice [{rec.interval[0]!r}, {rec.interval[1]!r}] "
                              "stopped before convergence, eigenvalues can be missing",
                              RuntimeWarning, stacklevel=2)
        info.update(slice_results=srecs, matvecs=matvecs, solves=solves)
        return EigResult(lam, X, res, info)
    finally:
        if work is not None and work is not lay.group and work != MPI_COMM_NULL():
            work.Free()
        lay.free()
