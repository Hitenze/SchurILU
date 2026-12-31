"""A process that runs out of memory in any step takes the others along."""

import itertools

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import kernels
from schurilu.distributed import RowLayout
from schurilu.kernels._distributed import DistributedKernel


class Fragile(np.ndarray):
    """Results of these arrays are of this class too, and one of them fails."""

    left = -1

    def _count(self):
        if Fragile.left > 0:
            Fragile.left -= 1
            if not Fragile.left:
                raise MemoryError("out of memory")

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        self._count()
        plain = [x.view(np.ndarray) if isinstance(x, Fragile) else x for x in inputs]
        if out is not None:
            kwargs["out"] = tuple(x.view(np.ndarray) if isinstance(x, Fragile) else x for x in out)
        result = getattr(ufunc, method)(*plain, **kwargs)
        if out is not None:
            return out[0]
        return result.view(Fragile) if isinstance(result, np.ndarray) else result

    def __array_function__(self, func, types, args, kwargs):
        self._count()
        return super().__array_function__(func, types, args, kwargs)

    def astype(self, *args, **kwargs):
        self._count()
        return super().astype(*args, **kwargs)

    def copy(self, *args, **kwargs):
        self._count()
        return super().copy(*args, **kwargs)


def fragile(P):
    """Make the stored factors fragile."""
    for name, x in vars(P).items():
        if type(x) is np.ndarray and x.dtype.kind == "f":
            setattr(P, name, x.view(Fragile))
    return P


BUILD = {"nystrom": lambda K: kernels.nystrom(K, 6), "fsai": lambda K: kernels.fsai(K, 3),
         "AFN": lambda K: kernels.AFN(K, 6, neighbors=3), "afn": lambda K: kernels.afn(K, 6)}
ACTIONS = {"solve": lambda P, B: P.solve(B), "product": lambda P, B: P @ B,
           "factor": lambda P, B: P.factor(B),
           "inverse": lambda P, B: P.factor(B, inverse_transpose=True),
           "derivative": lambda P, B: P.derivative("length_scale"),
           "build": None, "differential": None}


@pytest.mark.parametrize("kind", BUILD)
@pytest.mark.parametrize("action", ACTIONS)
def test_every_process_reports_the_failure(kind, action, monkeypatch):
    comm = MPI.COMM_WORLD
    rows = RowLayout.from_global_size(40, comm=comm)
    X, B = rows.random(seed=1, columns=2), rows.random(seed=2, columns=3)
    K = kernels.matrix(X, length_scale=.3, noise=1e-3, layout=rows)
    P = BUILD[kind](K)
    for name in ("block", "local_blocks"):
        method = getattr(DistributedKernel, name)
        monkeypatch.setattr(DistributedKernel, name, lambda *args, _call=method, **options:
                            _call(*args, **options).view(Fragile))
    if action == "build":
        def run():
            BUILD[kind](K)
    elif action == "differential":
        D = fragile(P.derivative("length_scale"))
        fragile(P)

        def run():
            D @ B
    else:
        fragile(P)

        def run():
            ACTIONS[action](P, B)

    for k in itertools.count(1):
        error = None
        Fragile.left = k if comm.rank == comm.size - 1 else -1
        try:
            run()
        except MemoryError as exc:
            error = exc
        finally:
            left, Fragile.left = Fragile.left, -1
        failed = comm.allgather(error is not None)
        assert len(set(failed)) == 1
        if not failed[0]:
            assert comm.bcast(left, root=comm.size - 1) > 0
            break
    assert k > (0 if kind == "fsai" else 1)
