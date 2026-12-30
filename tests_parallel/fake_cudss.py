"""The part of nvmath.bindings.cudss that SchurILU calls, on CPU memory with SciPy.

It follows the cuDSS 1.0 documentation: matching with scaling is on by default and excludes Schur
mode, without it pivots come from the same diagonal block, pivots below an absolute threshold are
replaced, the forward solve leaves the reduced right-hand side in the last entries, and the other
entries are in an internal order. A data object keeps the stream of its analysis and accepts no call
after an error. The Schur flags and S have the integer type of the matrix.
"""
import ctypes
import enum
import functools

import numpy as np
import scipy.linalg as la
from scipy import sparse

ConfigParam = enum.IntEnum("ConfigParam", "MATCHING_ALG SCHUR_MODE", start=0)
DataParam = enum.IntEnum(
    "DataParam", "INFO NPIVOTS LU_NNZ USER_SCHUR_INDICES SCHUR_SHAPE SCHUR_MATRIX", start=0)
MatchingAlg = enum.IntEnum("MatchingAlg", {"NONE": 0, "AUTO": 6})
MatrixType = enum.IntEnum("MatrixType", {"GENERAL": 0})
MatrixViewType = enum.IntEnum("MatrixViewType", {"FULL": 0})
IndexBase = enum.IntEnum("IndexBase", {"ZERO": 0})
Layout = enum.IntEnum("Layout", {"COL_MAJOR": 0})


class cuDSSError(Exception):
    pass


class Phase(enum.IntEnum):
    ANALYSIS = 3
    FACTORIZATION = 4
    SOLVE_FWD_PERM = 16
    SOLVE_FWD = 32
    SOLVE_DIAG = 64
    SOLVE_BWD = 128
    SOLVE_BWD_PERM = 256
    SOLVE = 1008


TYPES = {0: np.float32, 1: np.float64, 4: np.complex64, 5: np.complex128, 10: np.int32, 24: np.int64}
objects: dict = {}
fail_next: list = []  # error texts for the next calls of execute
used_streams: list = []  # the stream of each phase that ran
_triangular = functools.partial(la.solve_triangular, check_finite=False)
BLOCK = 8  # without matching, pivots come from the diagonal block only
_next = iter(range(1, 10**9))


def _new(kind, **values):
    key = next(_next)
    objects[key] = dict(kind=kind, **values)
    return key


def _get(key, kind):
    item = objects[key]
    assert item["kind"] == kind
    return item


def _drop(key, kind):
    _get(key, kind)
    del objects[key]


def _view(pointer, size, dtype):
    dtype = np.dtype(dtype)
    if not size:
        return np.empty(0, dtype=dtype)
    assert pointer
    return np.frombuffer((ctypes.c_char * (size * dtype.itemsize)).from_address(pointer), dtype=dtype)


def get_property(which):
    return (1, 0, 0)[which]


def create():
    return _new("handle", stream=None)


def config_create():
    return _new("config", matching=int(MatchingAlg.AUTO), schur=0)


def data_create(handle):
    _get(handle, "handle")
    return _new("data", stage=0)


def destroy(handle):
    _drop(handle, "handle")


def config_destroy(config):
    _drop(config, "config")


def data_destroy(handle, data):
    _get(handle, "handle")
    _drop(data, "data")


def set_stream(handle, stream):
    _get(handle, "handle")["stream"] = stream


def config_set(config, name, pointer, size):
    assert size == 4
    key = {ConfigParam.MATCHING_ALG: "matching", ConfigParam.SCHUR_MODE: "schur"}[name]
    _get(config, "config")[key] = int(_view(pointer, 1, np.int32)[0])


def matrix_create_csr(rows, cols, nnz, start, end, col, values, offset_type, index_type,
                      value_type, mtype, mview, base):
    assert end == mtype == mview == base == 0
    return _new("csr", rows=rows, cols=cols, nnz=nnz, dtype=TYPES[value_type],
                integers=(offset_type, index_type),
                start=_view(start, rows + 1, TYPES[offset_type]),
                col=_view(col, nnz, TYPES[index_type]), values=_view(values, nnz, TYPES[value_type]))


def matrix_create_dn(rows, cols, ld, pointer, value_type, layout):
    assert ld >= rows and layout == Layout.COL_MAJOR
    return _new("dense", rows=rows, cols=cols, ld=ld, pointer=pointer, dtype=TYPES[value_type])


def matrix_set_values(matrix, pointer):
    _get(matrix, "dense")["pointer"] = pointer


def matrix_destroy(matrix):
    assert objects[matrix]["kind"] in ("csr", "dense")
    del objects[matrix]


def data_set(handle, data, name, pointer, size):
    assert name == DataParam.USER_SCHUR_INDICES
    _get(data, "data")["marks"] = _view(pointer, size, np.uint8).copy()


def data_get(handle, data, name, pointer, size, written):
    data = _get(data, "data")
    assert data["stage"] == 2
    if name == DataParam.SCHUR_MATRIX:
        target = _get(int(_view(pointer, 1, np.int64)[0]), "csr")
        if target["integers"] != data["integers"]:
            raise cuDSSError("INVALID_VALUE (3)")
        S = data["S"]
        target["start"][:], target["col"][:], target["values"][:] = S.indptr, S.indices, S.data
        return
    value = {
        DataParam.INFO: lambda: np.array([data["info"]], np.int32),
        DataParam.NPIVOTS: lambda: np.array([data["npivots"]], data["index"]),
        DataParam.LU_NNZ: lambda: np.array([data["nnz"]], np.int64),
        DataParam.SCHUR_SHAPE: lambda: np.array([*data["S"].shape, data["S"].nnz], np.int64),
    }[name]()
    assert size == value.nbytes
    _view(pointer, len(value), value.dtype)[:] = value
    _view(written, 1, np.uint64)[0] = size


def _block(matrix):
    rows = _view(matrix["pointer"], matrix["ld"] * matrix["cols"], matrix["dtype"])
    return rows.reshape(matrix["cols"], matrix["ld"])[:, :matrix["rows"]].T


def _lu(B, limit, block):
    """LU with pivots from the same diagonal block only. Pivots below limit are replaced."""
    lu, n = B.copy(), len(B)
    order, replaced = np.arange(n), 0
    if block >= n:
        with np.errstate(all="ignore"):
            lu, swaps = la.lapack.get_lapack_funcs(("getrf",), (B,))[0](B)[:2]
        for i, j in enumerate(swaps):
            order[[i, j]] = order[[j, i]]
        small = np.abs(lu.diagonal()) < limit
        lu[small, small] = limit
        return lu, order, int(small.sum())
    with np.errstate(all="ignore"):
        for j in range(n):
            p = j + int(np.argmax(np.abs(lu[j:(j // block + 1) * block, j])))
            if p != j:
                lu[[j, p]], order[[j, p]] = lu[[p, j]], order[[p, j]]
            if not abs(lu[j, j]) >= limit:
                lu[j, j] = limit
                replaced += 1
            lu[j + 1:, j] /= lu[j, j]
            lu[j + 1:, j + 1:] -= np.outer(lu[j + 1:, j], lu[j, j + 1:])
    return lu, order, replaced


def _factor(data, config, A):
    matching = config["matching"] != MatchingAlg.NONE
    assert not (config["schur"] and matching), "NOT_SUPPORTED"
    B = sparse.csr_matrix((A["values"], A["col"], A["start"]), shape=(A["rows"], A["cols"]))
    assert B.has_canonical_format
    n = B.shape[0]
    marks = data["marks"].view(A["col"].dtype) if config["schur"] else np.zeros(n, np.int32)
    assert len(marks) == n
    inner, outer = np.flatnonzero(marks == 0), np.flatnonzero(marks)
    inner = np.random.default_rng(n).permutation(inner)
    D = B.toarray()
    real = np.finfo(D.dtype).dtype.type
    r, c = np.ones(n, real), np.ones(n, real)
    if matching:
        largest = np.abs(D).max(axis=1)
        r = 1 / np.where(largest > 0, largest, 1).astype(real)
        largest = np.abs(r[:, None] * D).max(axis=0)
        c = 1 / np.where(largest > 0, largest, 1).astype(real)
        D = r[:, None] * D * c
    BB, F = D[np.ix_(inner, inner)], D[np.ix_(inner, outer)]
    E, C = D[np.ix_(outer, inner)], D[np.ix_(outer, outer)]
    limit = 1e-5 if np.finfo(D.dtype).bits == 32 else 1e-13
    lu, order, npivots = _lu(BB, limit, len(BB) if matching else BLOCK)
    Fw = _triangular(lu, F[order], lower=True, unit_diagonal=True) if F.size else F
    Ew = _triangular(lu.T, E.T, lower=True).T if E.size else E
    data.update(lu=lu, order=order, inner=inner, outer=outer, r=r, c=c, Fw=Fw, Ew=Ew, info=0,
                npivots=npivots, nnz=np.count_nonzero(lu), index=A["start"].dtype,
                S=sparse.csr_matrix(C - Ew @ Fw))


@np.errstate(all="ignore")  # the library returns inf and nan without a warning
def execute(handle, phase, config, data, matrix, solution, rhs):
    stream = _get(handle, "handle")["stream"]
    assert stream is not None and not _get(data, "data").get("failed")
    if fail_next:
        _get(data, "data")["failed"] = True
        raise cuDSSError(fail_next.pop(0))
    config, data, A = _get(config, "config"), _get(data, "data"), _get(matrix, "csr")
    x, b = _block(_get(solution, "dense")), _block(_get(rhs, "dense"))
    assert x.shape == b.shape == (A["rows"], x.shape[1])
    if phase == Phase.ANALYSIS:
        data.update(stage=1, stream=stream, integers=A["integers"])
        used_streams.append(stream)
        return
    used_streams.append(data["stream"])
    if phase == Phase.FACTORIZATION:
        assert data["stage"] == 1
        _factor(data, config, A)
        data["stage"] = 2
        return
    assert data["stage"] == 2 and not np.shares_memory(x, b)
    lu, inner, outer = data["lu"], data["inner"], data["outer"]
    m = len(inner)

    def forward(v):
        w = _triangular(lu, (data["r"][:, None] * v)[inner][data["order"]], lower=True,
                                unit_diagonal=True)
        return np.concatenate((w, v[outer] - data["Ew"] @ w))

    def backward(w):
        out = np.empty_like(w)
        out[inner] = _triangular(lu, w[:m] - data["Fw"] @ w[m:])
        out[outer] = w[m:]
        return data["c"][:, None] * out

    if phase == Phase.SOLVE:
        assert not config["schur"]
        x[:] = backward(forward(b))
    elif phase == Phase.SOLVE_FWD_PERM | Phase.SOLVE_FWD:
        x[:] = forward(b)
    elif phase == Phase.SOLVE_BWD | Phase.SOLVE_BWD_PERM:
        x[:] = backward(b)
    else:
        raise AssertionError(f"unexpected phase {phase}")
