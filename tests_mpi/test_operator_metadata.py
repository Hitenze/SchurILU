# SPDX-License-Identifier: LGPL-2.1-only

import numpy as np
import pytest

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator

pytest.importorskip("mpi4py")


@pytest.mark.parametrize("hermitian", [False, True])
def test_rank_local_symmetry_refusal_reaches_all(hermitian):
    layout = RowLayout.from_global_size(6)
    A = RowOperator(layout, lambda x: x, dtype=np.complex128 if hermitian else float)
    attr = "is_hermitian" if hermitian else "is_symmetric"
    if not layout.rank:
        setattr(A, attr, False)
    with pytest.raises(ValueError, match=attr):
        eigen.mpi.evsl(A, hermitian=hermitian)
    with pytest.raises(ValueError, match=attr):
        eigen.mpi.spectral_density(A, hermitian=hermitian)
