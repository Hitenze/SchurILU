"""Exchange of the vector rows that a rank reads from its neighbours."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._layout import RowLayout, _mpi

TAG = 7302

_keyval = None
_predefined: Dict[Any, Any] = {}


def _free(comm, keyval, private):
    if not _mpi().Is_finalized():
        private.Free()


def private_comm(comm: Any) -> Any:
    """The library's duplicate of comm, made collectively on first use.

    Messages on it cannot match receives of the application. It is freed
    together with comm.
    """
    global _keyval
    MPI = _mpi()
    if comm == MPI.COMM_WORLD or comm == MPI.COMM_SELF:
        key = comm == MPI.COMM_SELF
        if key not in _predefined:
            _predefined[key] = comm.Dup()
        return _predefined[key]
    if _keyval is None:
        _keyval = MPI.Comm.Create_keyval(delete_fn=_free)
    private = comm.Get_attr(_keyval)
    if private is None:
        private = comm.Dup()
        comm.Set_attr(_keyval, private)
    return private


def _routes(ranks, counts):
    ends = np.cumsum(counts)
    return [(int(r), int(ends[r] - counts[r]), int(ends[r])) for r in ranks if counts[r]]


class Halo:
    """Who sends which rows to whom, for sorted global row numbers `ghosts`.

    `positions` are the local rows other ranks read, grouped by rank. The
    buffers are allocated once for the widest row seen, so that a product
    does not allocate before its messages are complete.
    """

    def __init__(self, layout: RowLayout, ghosts: np.ndarray, device: Any = None,
                 gpu_aware: bool = False):
        MPI = _mpi()
        self.layout = layout
        self.comm = comm = private_comm(layout.comm)
        self.device = device
        # MPI reads and writes the card itself. CPU rows need no such option.
        self.direct = gpu_aware and device is not None and device.type == "cuda"
        self.nghost = len(ghosts)

        def requests():
            wanted = np.diff(np.searchsorted(ghosts, layout.offsets)).astype(np.int64)
            return wanted, np.empty(comm.size, dtype=np.int64)

        wanted, given = layout.checked("ghost rows", requests)
        comm.Alltoall([wanted, MPI.INT64_T], [given, MPI.INT64_T])
        ranks = range(comm.size)
        self.receives: List[Tuple[int, int, int]] = _routes(ranks, wanted)
        self.sends: List[Tuple[int, int, int]] = _routes(ranks, given)
        self.positions: np.ndarray = layout.checked(
            "exchange plan", lambda: np.empty(int(given.sum()), dtype=np.int64))
        pending = [comm.Irecv([self.positions[a:b], MPI.INT64_T], r, TAG)
                   for r, a, b in self.sends]
        pending += [comm.Isend([ghosts[a:b], MPI.INT64_T], r, TAG) for r, a, b in self.receives]
        MPI.Request.Waitall(pending)
        self.positions -= layout.start
        self._width = 0
        self._ghost: Any = None
        self._send: Any = None
        self.index: Any = None
        if device is not None:
            self.index = layout.checked("exchange plan", self._to_device, self.positions)

    def _to_device(self, a):
        import torch
        return torch.from_numpy(a).to(self.device)

    def reserve(self, width: int) -> None:
        """Make room for rows of `width` bytes. Collective when the width grows."""
        if width > self._width:
            self._ghost, self._send = self.layout.checked("exchange buffers", self._allocate, width)
            self._width = width

    def _allocate(self, width):
        sizes = self.nghost * width, len(self.positions) * width
        if self.device is None:
            return tuple(np.empty(n, dtype=np.uint8) for n in sizes)
        import torch
        if self.direct:
            return tuple(torch.empty(n, dtype=torch.uint8, device=self.device) for n in sizes)
        pin = self.device.type == "cuda"
        return tuple(torch.empty(n, dtype=torch.uint8, pin_memory=pin) for n in sizes)

    def view(self, x: Any, ghost: bool) -> Any:
        """The ghost or the send buffer as rows like those of x."""
        n = self.nghost if ghost else len(self.positions)
        shape = (n,) + tuple(x.shape[1:])
        count = n * row_items(x)
        buffer = self._ghost if ghost else self._send
        size = x.itemsize if self.device is None else x.element_size()
        return buffer[:count * size].view(x.dtype).reshape(shape)

    def pack(self, x: Any) -> None:
        """Copy the rows of x that other ranks read to the send buffer."""
        if x is not None and len(self.positions):
            out = self.view(x, ghost=False)
            if self.index is not None:
                out.copy_(x.index_select(0, self.index).resolve_conj())
            elif x.flags.c_contiguous:
                np.take(x, self.positions, axis=0, out=out, mode="clip")
            else:    # np.take would first copy all rows
                out[...] = x[self.positions]
        self.finish_kernels()

    def finish_kernels(self) -> None:
        """Wait until no kernel uses the buffers of a GPU-aware MPI. Raises earlier GPU errors."""
        if self.direct:
            import torch
            torch.cuda.synchronize(self.device)

    def send(self, x: Any, width: int) -> Tuple[List[Any], Optional[Exception]]:
        """Pack and post. Return the messages and a failure, to raise once they are complete.

        The neighbours wait for the messages also if this rank fails, or has
        no x to send and passes None.
        """
        failure = None
        try:
            self.pack(x)
        except Exception as exc:
            failure = exc
        return self.start(width), failure

    def start(self, width: int, reverse: bool = False) -> List[Any]:
        """Post the messages for rows of `width` bytes, ghost rows to owners if reverse.

        Kernels must have finished with the buffers.
        """
        MPI = _mpi()
        if not self.sends and not self.receives:
            return []
        source, target = (self._send, self.sends), (self._ghost, self.receives)
        if reverse:
            source, target = target, source
        kind = MPI.BYTE.Create_contiguous(width).Commit()
        buf, routes = target
        pending = [self.comm.Irecv([_bytes(buf, a*width, b*width), b - a, kind], r, TAG)
                   for r, a, b in routes]
        buf, routes = source
        pending += [self.comm.Isend([_bytes(buf, a*width, b*width), b - a, kind], r, TAG)
                    for r, a, b in routes]
        kind.Free()    # MPI keeps the type until the messages are complete
        return pending


def _bytes(buffer, a, b):
    part = buffer[a:b]
    # A host tensor shares its memory with the array.
    if isinstance(part, np.ndarray) or part.device.type != "cpu":
        return part
    return part.numpy()


def row_items(x: Any) -> int:
    return int(np.prod(x.shape[1:], dtype=np.int64))
