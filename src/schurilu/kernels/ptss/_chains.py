"""Collective scheduling for independent local MAGI runs."""

from __future__ import annotations

import hashlib
import pickle
from importlib import import_module

import numpy as np

from . import magi
from ._common import integer


def _fingerprint(system, times, observations, options):
    """Compare replicated inputs without sending observations or callbacks."""
    digest = hashlib.sha256()

    def field(key, value):
        if value is None:
            digest.update(repr((key, None)).encode())
            return
        a = np.asarray(value)
        if a.dtype.kind not in "bifuSU":
            raise TypeError(f"expected numeric or string input for {key}")
        digest.update(repr((key, a.dtype.str, a.shape)).encode())
        digest.update(np.ascontiguousarray(a).view(np.uint8))

    if isinstance(system, str):
        field("system", system)
    else:
        for name in ("name", "n_dims", "n_params", "cpp_ode_id",
                     "theta_lower", "theta_upper", "x_lower", "x_upper"):
            field(name, getattr(system, name))
    field("times", times)
    field("observations", observations)
    for name, value in sorted(options.items()):
        field(name, value)
    return digest.digest()


def _solve_one(system, times, obs, seed, threads, options):
    # Load the extension first so the controller sees its BLAS/OpenMP runtime.
    magi._native()
    try:
        controller = import_module("threadpoolctl")
    except ImportError as exc:
        raise ImportError("MPI MAGI chains require threadpoolctl for CPU limits") from exc
    with controller.threadpool_limits(limits={"blas": 1, "openmp": threads}):
        return magi.solve(system, times, obs, seed=seed, **options)


def _check(comm, error):
    failures = comm.allgather(error)
    for rank, message in enumerate(failures):
        if message is not None:
            raise RuntimeError(f"MAGI failed on rank {rank} in {message}")


def run_chains(system, times, obs, comm, n_chains, seed, threads, gather, root, options):
    if comm.Is_inter():
        raise ValueError("MAGI chains require an MPI intracommunicator")
    rank, size = comm.Get_rank(), comm.Get_size()
    error = settings = None
    try:
        n_chains = integer(n_chains, "n_chains", 1)
        seed = integer(seed, "seed")
        threads = integer(threads, "threads_per_rank", 1)
        root = integer(root, "root")
        if root >= size:
            raise ValueError("root is outside the communicator")
        if not isinstance(gather, (bool, np.bool_)):
            raise TypeError("gather must be a boolean")
        settings = (n_chains, seed, threads, bool(gather), root,
                    _fingerprint(system, times, obs, options))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    inputs = comm.allgather((error, settings))
    for owner, (message, _) in enumerate(inputs):
        if message is not None:
            raise ValueError(f"invalid MAGI input on rank {owner}: {message}")
    if any(item != settings for _, item in inputs):
        raise ValueError("all ranks must use identical MAGI data, options and chain settings")

    results = {}
    for start in range(0, n_chains, size):
        chain_id = start + rank
        packet = error = None
        if chain_id < n_chains:
            # PTSS uses nonnegative 31-bit seeds in both HMC backends.
            chain_seed = (seed + chain_id) % (1 << 31)
            try:
                result = _solve_one(system, times, obs, chain_seed, threads, options)
                if gather:
                    # Serialize before the collective so local failures propagate.
                    # The adapter's transposed views would duplicate state samples.
                    packet = pickle.dumps(result.native, protocol=5)
                else:
                    results[chain_id] = result
            except Exception as exc:
                error = f"chain {chain_id}: {type(exc).__name__}: {exc}"
        _check(comm, error)
        if gather:
            packets = comm.gather(packet, root=root)
            if rank == root:
                try:
                    for i, data in enumerate(packets):
                        if data is not None:
                            results[start + i] = magi.MagiResult._from_native(pickle.loads(data))
                except Exception as exc:
                    error = f"chain result collection: {type(exc).__name__}: {exc}"
            _check(comm, error)
    return results
