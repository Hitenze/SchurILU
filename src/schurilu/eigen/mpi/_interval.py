# SPDX-License-Identifier: LGPL-2.1-only
"""EVSL with local operator inputs and distributed basis and output vectors."""

from __future__ import annotations

import time
import warnings
from dataclasses import replace

import numpy as np

from schurilu.eigen._evsl._dos import lanczos_bounds
from schurilu.eigen._evsl._operators import _real_output
from schurilu.eigen._evsl._refine import refine_pairs
from schurilu.eigen._evsl.solver import (
    _GENERALIZED, _STANDARD, _merge, _original_pairs, cut_slices, drop_copies, edge_slack,
    mass_size, residual_limit, slice_limit, spectral_range)
from schurilu.eigen._hermitian import complex_output
from schurilu.eigen._params import scaled_start
from schurilu.eigen._result import EigResult
from schurilu.eigen.mpi._evsl_comm import root_call
from schurilu.eigen.mpi._row_result import RowEigResult
from schurilu.eigen.mpi._slice_groups import solve_groups
from schurilu.eigen.mpi.spectrum import _moments, _quadrature
from schurilu.eigen.spectrum import _density


def _start(dp, v0):
    layout = dp.layout
    if dp.row_input:
        layout.require_same(v0 is not None, "v0 presence")
    elif dp.comm.bcast(v0 is not None, root=0):
        v0 = layout.scatter(v0)
    else:
        return None
    if v0 is None:
        return None

    def validate():
        if dp.dtype.kind == "c":
            return complex_output(v0, "v0", dp.nloc)
        v = _real_output(v0, "v0")
        if v.shape not in ((dp.nloc,), (dp.nloc, 1)):
            raise ValueError(f"v0 must have {dp.nloc} local entries")
        return v.ravel()

    return scaled_start(layout.checked("v0", validate), layout)


def _estimate(dp, info, a, b, nslices, deg, nvec, damping):
    """Keep probes distributed. Only scalar quadrature data is replicated."""
    lo, hi = info["lmin"], info["lmax"]
    method = info["dos"]
    sig = (hi - lo) / (2 * min(deg, dp.n)) if method == "lanczos" else None
    density = _density(dp, None, _quadrature, _moments, method=method, seed=dp.seed,
                       bounds=(lo, hi), npts=2, interval=None, deg=deg, msteps=deg,
                       nvec=nvec, damping=damping, sigma=sig)
    left, right = max(a, lo), min(b, hi)

    def partition():
        count = density.count(left, right)
        stderr = density.count_stderr(left, right)
        npts = 100 * nslices if method == "lanczos" else int(10 * max(count, 1.))
        cuts = cut_slices(density, a, b, lo, hi, nslices, npts)
        return count, stderr, cuts

    ecount, err, slices = dp.comm.bcast(root_call(dp.comm, partition), root=0)
    info.update(ecount=ecount, ecount_stderr=err, slices=slices, dos_nvec=nvec, dos_deg=deg)
    return density


def _solve_slices(dp, indices, algorithm, info, density, v0, verbose):
    records, vectors = [], []
    for i in indices:
        rng = np.random.default_rng([dp.seed, 2, i])
        rec, X = algorithm.run(dp, i, info["slices"], info["lmin"], info["lmax"], density,
                               info["ecount"], rng, info["tol"], v0)
        records.append(rec)
        vectors.append(X)
        if verbose and dp.layout.rank == 0:
            print(f"EVSL slice {i + 1} {rec.interval}, {len(rec.eigenvalues)} eigenvalues, "
                  f"{rec.matvecs} steps")
    return records, vectors


def solve_rows(dp, root, algorithm, *, a, b, nslices, tol, bounds, dos, dos_deg, dos_nvec,
               verbose, refinement, eigvecs, v0, solve_shift, shift_tol, sources, bsolve,
               ngroups, group_operator):
    """Collective row solve, optionally assembling final vectors for explicit inputs."""
    start = time.perf_counter()
    method = algorithm.method
    opts = (_GENERALIZED if dp.generalized else _STANDARD)[method]
    layout = dp.layout
    v0 = _start(dp, v0)
    grouped = ngroups > 1 or group_operator is not None
    if method.startswith("R") and not grouped:
        dp.setup_shift(root, solve_shift, shift_tol)
    if bounds is None:
        bounds = lanczos_bounds(dp, rng=np.random.default_rng([dp.seed, 0]))
    lo, hi = spectral_range(bounds[0], bounds[1], a, b)
    size = mass_size(dp.B, layout.random(dp.seed) - .5, layout.dot)
    limit = residual_limit(tol, opts["tol"], a, b, lo, hi, size)
    algorithm = replace(algorithm, mass=size if tol is None else 0., error=limit / size)
    size, tol = algorithm.mass, limit
    times = dict(bounds=time.perf_counter() - start, dos=0., slices=0.)
    info = dict(method=method, backend=dp.backend, lmin=lo, lmax=hi, tol=tol,
                hermitian=dp.dtype.kind == "c", dtype=dp.dtype.name,
                generalized=dp.generalized, times=times, seed=dp.seed,
                nprocs=layout.size, ngroups=ngroups, row_distributed=dp.row_input,
                group_sizes=np.array([layout.size]), working_sizes=np.array([layout.size]),
                slice_groups=np.zeros(nslices, dtype=int), bsolve=[dp.bsolve_mode],
                dos=dos or opts["dos"], dos_deg=dos_deg or opts["dos_deg"], dos_nvec=0,
                ecount=0., ecount_stderr=0., slices=np.array([a, b]))
    slack = edge_slack(lo, hi)
    if b < lo - slack or a > hi + slack:
        records, vectors = [], []
        if grouped:
            sizes = np.bincount(np.arange(layout.size) * ngroups // layout.size)
            info.update(group_sizes=sizes, working_sizes=np.zeros(ngroups, dtype=int),
                        slice_groups=np.empty(0, dtype=int), bsolve=[], group_info=[])
    else:
        t = time.perf_counter()
        density = _estimate(dp, info, a, b, nslices, dos_deg or opts["dos_deg"],
                            dos_nvec or opts["dos_nvec"], opts["kpm_damping"])
        times["dos"] = time.perf_counter() - t
        t = time.perf_counter()
        if grouped:
            records, vectors = solve_groups(
                dp, sources, group_operator, ngroups, algorithm, info, density, v0, verbose,
                shift_tol, _solve_slices, root=root, bsolve=bsolve, solve_shift=solve_shift)
        else:
            records, vectors = _solve_slices(dp, range(nslices), algorithm, info,
                                             density, v0, verbose)
        times["slices"] = time.perf_counter() - t

    t = time.perf_counter()
    info["tol"] = tol = max([tol] + [slice_limit(tol, size, r.filter_degree, r.interval, lo, hi)
                                     for r in records])
    lam, X = _merge(dp.A, dp.bmul, [r.eigenvalues for r in records], vectors, dp.nloc,
                    max(abs(lo), abs(hi)), layout)
    inside = (lam >= a - slack) & (lam <= b + slack)
    lam, X, res = _original_pairs(dp.A, dp.B, lam[inside], X[:, inside], None, tol,
                                  records, slack, a, b, layout)
    lam, X, res = drop_copies(dp.A, dp.B, lam, X, res, tol, layout)
    lam, X, res, report = refine_pairs(refinement, dp.A, dp.B, lam, X, res, info["slices"],
                                       tol, slack, layout)
    if dp.shift_solver is not None:
        shifts = dp.shift_solver.report()
        if dp.row_input:
            shifts["application"] = "collective"
        info["shift_solver"] = shifts
    if eigvecs and not dp.row_input:
        X = layout.allgather(X)
    times.update(merge=time.perf_counter() - t, total=time.perf_counter() - start)
    info.update(dp.stats, slice_results=records, refinement=report, matvecs=dp.matvecs,
                solves=dp.solves, nconv=len(lam), converged=all(r.converged for r in records))
    for rec in records:
        if not rec.converged:
            warnings.warn(f"EVSL {method} slice {rec.interval} stopped before convergence, "
                          "eigenvalues can be missing",
                          RuntimeWarning, stacklevel=3)
    if dp.row_input:
        return RowEigResult(lam, X if eigvecs else None, res, info, layout)
    return EigResult(lam, X if eigvecs else None, res, info)
