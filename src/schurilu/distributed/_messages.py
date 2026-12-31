"""MPI messages of any size.

MPI-3 counts are 32-bit. mpi4py's pickled collectives count bytes, so they
fail at 2 GiB per rank, or per root for a gather, and a failure on one rank
leaves the others waiting. The functions here send small objects inside one
pickled collective and move large ones in pieces.
"""

from __future__ import annotations

import pickle
from contextlib import contextmanager
from typing import Any, List

import numpy as np

PIECE = 1 << 30    # bytes in one message, and in the objects of one collective
SMALL = 1 << 12    # bytes of an object that alltoall copies into a collective
TAG = 7301


@contextmanager
def row_type(width: int, itemsize: int = 8):
    """Datatype of `width` consecutive items. Counts in rows stay small."""
    from mpi4py import MPI

    kind = MPI.BYTE.Create_contiguous(width * itemsize).Commit()
    try:
        yield kind
    finally:
        kind.Free()


def _pieces(buffer):
    view = memoryview(buffer).cast("B") if len(buffer) else memoryview(b"")
    return [view[i:i + PIECE] for i in range(0, len(view), PIECE)]


def bcast_buffer(comm: Any, x: np.ndarray, root: int = 0) -> None:
    """Broadcast a contiguous array in place."""
    from mpi4py import MPI

    if x.size:
        for piece in _pieces(x.reshape(-1).view(np.uint8)):
            comm.Bcast([piece, len(piece), MPI.BYTE], root=root)


class _Packed:
    """A pickled object whose arrays stay outside the pickle."""

    def __init__(self, obj):
        self.arrays: List[Any] = []
        data = pickle.dumps(obj, protocol=5, buffer_callback=self.arrays.append)
        self.frames = [memoryview(data)] + [b.raw() for b in self.arrays]
        self.sizes = [f.nbytes for f in self.frames]

    def header(self, limit):
        """The content of a small object, or the sizes of a large one."""
        small = sum(self.sizes) <= limit
        return small, [bytearray(f) for f in self.frames] if small else self.sizes


def _unpack(frames):
    return pickle.loads(frames[0], buffers=frames[1:])


def _allocate(headers):
    """Buffers for the objects that are announced by sizes, by rank."""
    return {r: [bytearray(n) for n in h[1]]
            for r, h in enumerate(headers) if h is not None and not h[0]}


def _transfer(comm, outgoing, received):
    """Send the frames of each packed object. Receive the others in their buffers."""
    from mpi4py import MPI

    requests = [comm.Irecv([p, len(p), MPI.BYTE], r, TAG)
                for r, frames in received.items() for f in frames for p in _pieces(f)]
    requests += [comm.Isend([p, len(p), MPI.BYTE], r, TAG)
                 for r, packed in outgoing.items() for f in packed.frames for p in _pieces(f)]
    MPI.Request.Waitall(requests)


def _objects(headers, received):
    return [None if h is None else _unpack(h[1] if h[0] else received[r])
            for r, h in enumerate(headers)]


def _complete(comm, headers, outgoing):
    received = _allocate(headers)
    _transfer(comm, outgoing, received)
    return _objects(headers, received)


def alltoall(comm: Any, objects) -> List[Any]:
    """Exchange objects. A rank that runs out of memory raises the error on all."""
    from ._layout import _checked

    def pack():
        packed = [_Packed(x) for x in objects]
        headers = [x.header(min(SMALL, PIECE // comm.size)) for x in packed]
        return headers, {r: x for r, x in enumerate(packed) if not headers[r][0]}

    headers, outgoing = _checked(comm, "exchange", pack)
    headers = comm.alltoall(headers)
    received = _checked(comm, "exchange", _allocate, headers)
    _transfer(comm, outgoing, received)
    return _checked(comm, "exchange", _objects, headers, received)


def gather(comm: Any, obj: Any, root: int = 0):
    packed = _Packed(obj)
    header = packed.header(PIECE // comm.size)
    headers = comm.gather(header, root=root)
    out = _complete(comm, headers or [], {} if header[0] else {root: packed})
    return out if comm.rank == root else None


def scatter(comm: Any, objects, root: int = 0):
    headers, outgoing = None, {}
    if comm.rank == root:
        packed = [_Packed(x) for x in objects]
        headers = [x.header(PIECE // comm.size) for x in packed]
        outgoing = {r: x for r, x in enumerate(packed) if not headers[r][0]}
    header = comm.scatter(headers, root=root)
    return _complete(comm, [header if r == root else None for r in range(comm.size)],
                     outgoing)[root]


def allgather(comm: Any, obj: Any) -> List[Any]:
    packed = _Packed(obj)
    out = []
    for r, (small, frames) in enumerate(comm.allgather(packed.header(PIECE // comm.size))):
        if not small:
            frames = packed.frames if r == comm.rank else [bytearray(n) for n in frames]
            for frame in frames:
                bcast_buffer(comm, np.frombuffer(frame, np.uint8), root=r)
        out.append(_unpack([bytearray(f) for f in frames] if r == comm.rank else frames))
    return out


def bcast(comm: Any, obj: Any, root: int = 0) -> Any:
    packed = _Packed(obj) if comm.rank == root else None
    small, frames = comm.bcast(packed.header(PIECE) if packed else None, root=root)
    if packed:
        frames = packed.frames
    elif not small:
        frames = [bytearray(n) for n in frames]
    if not small:
        for frame in frames:
            bcast_buffer(comm, np.frombuffer(frame, np.uint8), root=root)
    return obj if packed else _unpack(frames)
