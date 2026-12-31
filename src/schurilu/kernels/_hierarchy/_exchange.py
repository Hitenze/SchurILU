"""Collective schedules for sparse row permutations and tree edges."""
from __future__ import annotations

from typing import Any

import numpy as np

import schurilu


def _bytes(data):
    if isinstance(data, np.ndarray):
        return data.nbytes
    if isinstance(data, (list, tuple)):
        return sum(_bytes(x) for x in data)
    return 0


class Team:
    """A serial or MPI team. Counters exclude local transfers and message headers."""

    def __init__(self, rows):
        self.rows = rows
        self.rank = 0 if rows is None else rows.rank
        self.size = 1 if rows is None else rows.size
        self.sent = self.received = 0

    def checked(self, name, fn, *args):
        if self.rows is None:
            return fn(*args)
        return self.rows.checked(name, fn, *args)

    def same(self, value, name):
        if self.rows is not None:
            self.rows.require_same(value, name)

    def maximum(self, value):
        return value if self.rows is None else self.rows.max(value)

    def total(self, value):
        return value if self.rows is None else self.rows.sum(value)

    def all(self, payload):
        if self.size == 1:
            return [payload]
        received = schurilu.distributed._messages.allgather(self.rows.comm, payload)
        self.sent += (self.size-1)*_bytes(payload)
        self.received += sum(_bytes(v) for r, v in enumerate(received) if r != self.rank)
        return received

    def exchange(self, payload):
        if self.size == 1:
            return payload
        comm = schurilu.distributed._halo.private_comm(self.rows.comm)
        received = schurilu.distributed._messages.alltoall(comm, payload)
        self.sent += sum(_bytes(v) for r, v in enumerate(payload) if r != self.rank)
        self.received += sum(_bytes(v) for r, v in enumerate(received) if r != self.rank)
        return received


class IndexExchange:
    """Fetch indexed rows from their contiguous owners. No global row table."""

    def __init__(self, team, offsets, ids):
        self.team = team
        self.nloc = offsets[team.rank+1] - offsets[team.rank]
        self.length = len(ids)

        def requests():
            owners = np.searchsorted(offsets, ids, side="right") - 1
            loc = [np.flatnonzero(owners == i) for i in range(team.size)]
            return loc, [ids[w] - offsets[i] for i, w in enumerate(loc)]
        self.loc, request = team.checked("row routing", requests)
        self.supply = team.exchange(request)

    def pull(self, values):
        outgoing = self.team.checked("route rows", lambda: [values[i] for i in self.supply])
        replies = self.team.exchange(outgoing)

        def unpack():
            out = np.empty((self.length, *values.shape[1:]), dtype=values.dtype)
            for idx, data in zip(self.loc, replies):
                out[idx] = data
            return out
        return self.team.checked("receive rows", unpack)

    def invert_permutation(self, values):
        """Inverse of pull when each global ID was requested exactly once."""
        outgoing = self.team.checked("return rows", lambda: [values[i] for i in self.loc])
        replies = self.team.exchange(outgoing)

        def unpack():
            out = np.empty((self.nloc, *values.shape[1:]), dtype=values.dtype)
            for idx, data in zip(self.supply, replies):
                out[idx] = data
            return out
        return self.team.checked("restore rows", unpack)

    @property
    def nbytes(self):
        return _bytes(self.loc) + _bytes(self.supply)


class Route:
    """Deduplicate node requests once. Reverse traffic sums contributions."""

    def __init__(self, team, owners, requested):
        self.team = team

        def requests():
            result: list[list[int]] = [[] for _ in range(team.size)]
            for key in sorted(set(requested)):
                result[owners[key]].append(key)
            return result
        self.need = team.checked("tree edges", requests)
        self.supply = team.exchange(self.need)

    def pull(self, values):
        def pack():
            return [[values[t] for t in keys] for keys in self.supply]
        replies = self.team.exchange(self.team.checked("tree sends", pack))
        return {t: y for ids, block in zip(self.need, replies) for t, y in zip(ids, block)}

    def push(self, contributions):
        def pack():
            return [[contributions[t] for t in keys] for keys in self.need]
        replies = self.team.exchange(self.team.checked("tree returns", pack))

        def add():
            result: dict[int, Any] = {}
            for keys, block in zip(self.supply, replies):
                for t, y in zip(keys, block):
                    result[t] = result[t] + y if t in result else y
            return result
        return self.team.checked("tree contribution sum", add)
