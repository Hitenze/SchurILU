"""Row-distributed linear algebra. MPI is loaded when constructing a layout."""

from ._layout import RowLayout
from ._operator import RowOperator, as_row_operator
from ._pcg import pcg
from ._statistics import lanczos_tridiagonal, pcg_snapshots

__all__ = ["RowLayout", "RowOperator", "as_row_operator", "pcg",
           "lanczos_tridiagonal", "pcg_snapshots"]
