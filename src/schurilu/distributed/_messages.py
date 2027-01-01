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
SMALL = 1 << 12    # mean bytes of the arrays that alltoall copies into a collective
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


def _checked(comm, stage, func):
    """Run local work. No rank may leave while the others wait for its messages."""
    from ._layout import _checked

    return _checked(comm, stage, func)


def _messages(frames):
    """The pieces of the frames for each rank."""
    return [(r, p) for r, parts in frames.items() for f in parts for p in _pieces(f)]


def _complete(comm, headers, outgoing):
    from mpi4py import MPI

    def buffers():
        received = {r: [bytearray(n) for n in h[1]]
                    for r, h in enumerate(headers) if h is not None and not h[0]}
        return received, _messages(received), _messages({r: x.frames for r, x in outgoing.items()})

    received, incoming, sent = _checked(comm, "message buffers", buffers)
    requests = [comm.Irecv([p, len(p), MPI.BYTE], r, TAG) for r, p in incoming]
    requests += [comm.Isend([p, len(p), MPI.BYTE], r, TAG) for r, p in sent]
    MPI.Request.Waitall(requests)
    frames = {r: h[1] for r, h in enumerate(headers) if h is not None and h[0]}
    frames.update(received)
    return _checked(comm, "message contents", lambda: [
        _unpack(frames[r]) if r in frames else None for r in range(comm.size)])


def alltoall(comm: Any, objects) -> List[Any]:
    """Exchange objects. Large ones are point-to-point messages, so comm should be private."""
    def pack():
        packed = [_Packed(x) for x in objects]
        limit = PIECE // comm.size
        return packed, [x.header(min(SMALL * len(x.frames), limit)) for x in packed]

    packed, headers = _checked(comm, "message packing", pack)
    outgoing = {r: x for r, x in enumerate(packed) if not headers[r][0]}
    return _complete(comm, comm.alltoall(headers), outgoing)


def gather(comm: Any, obj: Any, root: int = 0):
    def pack():
        packed = _Packed(obj)
        return packed, packed.header(PIECE // comm.size)

    packed, header = _checked(comm, "message packing", pack)
    headers = comm.gather(header, root=root)
    out = _complete(comm, headers or [], {} if header[0] else {root: packed})
    return out if comm.rank == root else None


def scatter(comm: Any, objects, root: int = 0):
    def pack():
        if comm.rank != root:
            return None, {}
        packed = [_Packed(x) for x in objects]
        headers = [x.header(PIECE // comm.size) for x in packed]
        return headers, {r: x for r, x in enumerate(packed) if not headers[r][0]}

    headers, outgoing = _checked(comm, "message packing", pack)
    header = comm.scatter(headers, root=root)
    return _complete(comm, [header if r == root else None for r in range(comm.size)],
                     outgoing)[root]


def allgather(comm: Any, obj: Any) -> List[Any]:
    def pack():
        packed = _Packed(obj)
        return packed, packed.header(PIECE // comm.size)

    packed, header = _checked(comm, "message packing", pack)
    headers = comm.allgather(header)

    # Every rank keeps its own copy, so that no result shares memory with obj.
    def buffers():
        return [frames if small else [bytearray(f) for f in packed.frames] if r == comm.rank
                else [bytearray(n) for n in frames] for r, (small, frames) in enumerate(headers)]

    received = _checked(comm, "message buffers", buffers)
    for r, (small, _) in enumerate(headers):
        if not small:
            for frame in received[r]:
                bcast_buffer(comm, np.frombuffer(frame, np.uint8), root=r)
    return _checked(comm, "message contents", lambda: [_unpack(frames) for frames in received])


def bcast(comm: Any, obj: Any, root: int = 0) -> Any:
    def pack():
        packed = _Packed(obj) if comm.rank == root else None
        return packed, packed.header(PIECE) if packed else None

    packed, header = _checked(comm, "message packing", pack)
    small, sizes = comm.bcast(header, root=root)
    if small:
        frames = sizes
    else:
        frames = _checked(comm, "message buffers", lambda: (
            packed.frames if packed else [bytearray(n) for n in sizes]))
        for frame in frames:
            bcast_buffer(comm, np.frombuffer(frame, np.uint8), root=root)
    return _checked(comm, "message contents", lambda: obj if packed else _unpack(frames))
