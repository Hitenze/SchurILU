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
TAG = 7301


def error_text(error: BaseException) -> str:
    """str(error), also if a user's exception cannot be formatted."""
    try:
        return str(error)
    except Exception:
        return "no readable message"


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


def _transfer(comm, outgoing, incoming):
    """Send the frames of each packed object. Receive those announced by sizes."""
    from mpi4py import MPI

    received = {r: [bytearray(n) for n in sizes] for r, sizes in incoming.items()}
    requests = [comm.Irecv([p, len(p), MPI.BYTE], r, TAG)
                for r, frames in received.items() for f in frames for p in _pieces(f)]
    requests += [comm.Isend([p, len(p), MPI.BYTE], r, TAG)
                 for r, packed in outgoing.items() for f in packed.frames for p in _pieces(f)]
    MPI.Request.Waitall(requests)
    return received


def _complete(comm, headers, outgoing):
    frames = {r: h[1] for r, h in enumerate(headers) if h is not None and h[0]}
    frames.update(_transfer(comm, outgoing, {
        r: h[1] for r, h in enumerate(headers) if h is not None and not h[0]}))
    return [_unpack(frames[r]) if r in frames else None for r in range(comm.size)]


def alltoall(comm: Any, objects) -> List[Any]:
    packed = [_Packed(x) for x in objects]
    headers = [x.header(PIECE // comm.size) for x in packed]
    outgoing = {r: x for r, x in enumerate(packed) if not headers[r][0]}
    return _complete(comm, comm.alltoall(headers), outgoing)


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
