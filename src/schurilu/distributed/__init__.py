"""Row-distributed linear algebra. MPI is loaded when constructing a layout."""

from ._device import device
from ._layout import RowLayout
from ._matrix import DistributedMatrix, matrix
from ._operator import RowOperator, as_row_operator
from ._pcg import pcg
from ._schur import schur
from ._schwarz import block_jacobi, ras
from ._statistics import lanczos_tridiagonal, pcg_snapshots

__all__ = ["RowLayout", "RowOperator", "as_row_operator", "matrix", "DistributedMatrix",
           "device", "pcg", "block_jacobi", "ras", "schur", "lanczos_tridiagonal", "pcg_snapshots"]
