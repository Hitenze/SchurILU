"""
Reordering module for matrix permutations and graph partitioning.

This module provides k-way and spectral graph partitioning methods for creating
multilevel domain decomposition orderings, and fill-reducing orderings
(RCM, AMD, nested dissection) and the ddPQ ordering.
"""

from schurilu.reordering.ordering import (
    rcm,
    amd,
    nested_dissection,
    reorder,
    permute,
)
from schurilu.reordering.ddpq import ddpq
from schurilu.reordering.kway import (
    kway_partition,
    multilevel_partition_kway,
    partition_edge_cut,
)

from schurilu.reordering.spectral import (
    unweighted_laplacian,
    connected_components,
    spectral_kway,
    multilevel_partition,
)

__all__ = [
    "unweighted_laplacian",
    "connected_components",
    "spectral_kway",
    "multilevel_partition",
    "kway_partition",
    "multilevel_partition_kway",
    "partition_edge_cut",
    "rcm",
    "amd",
    "nested_dissection",
    "reorder",
    "permute",
    "ddpq",
]
