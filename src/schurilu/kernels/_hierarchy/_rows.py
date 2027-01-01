"""Hierarchies distributed over MPI rows."""
from __future__ import annotations

from schurilu.distributed import RowOperator
from .._distributed import _digest
from ._operator import _HSS, _Methods


class DistributedHierarchy(_Methods, RowOperator):
    """Original layout at the API boundary, spatial ownership within the tree."""

    def __init__(self, source, storage, options):
        self._initialize(source, storage, options)
        super().__init__(source.layout, self._forward, matmat=self._forward,
                         rmatvec=self._reverse, rmatmat=self._reverse, dtype=source.dtype)
        # Bound methods stored in the object would keep it, and its blocks,
        # alive after its last reference.
        del self._mv, self._mm, self._rmv, self._rmm
        facts = [float(options[k]) for k in ("compression_tol", "leaf_size", "sample_size")]
        rank = options["max_rank"]
        self._key = _digest({}, (source._key, storage, *facts, None if rank is None else int(rank),
                                 float(options.get("eta", 0.))))

    _mv = _mm = _Methods._forward
    _rmv = _rmm = _Methods._reverse

    def redistribute(self, layout):
        """Build a fresh distributed representation on each requested subgroup."""
        source = self.source.redistribute(layout)
        return self.layout.checked("subgroup hierarchy", type(self), source,
                                   self.storage, self._options)


class DistributedHSS(_HSS, DistributedHierarchy):
    """HSS with locally owned ULV factors."""
