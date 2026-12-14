"""
Reordering module for matrix permutations and graph partitioning.

This module provides spectral graph partitioning methods for creating
multilevel domain decomposition orderings, and fill-reducing orderings
(RCM, AMD, nested dissection).
"""

from schurilu.reordering.ordering import (
    rcm,
    amd,
    nested_dissection,
    reorder,
    permute,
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
    "rcm",
    "amd",
    "nested_dissection",
    "reorder",
    "permute",
]
