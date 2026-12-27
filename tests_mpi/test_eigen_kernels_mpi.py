import pytest
pytest.importorskip("mpi4py")

from schurilu.distributed import RowLayout
from tests._kernel_spectrum import check_general, check_hermitian, check_intervals


def test_generalized_extreme_and_near():
    check_hermitian(RowLayout.from_global_size(23))


def test_distributed_derivative_adjoint():
    check_general(RowLayout.from_global_size(23))


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI"])
def test_kernel_subgroups_preserve_ownership(method, monkeypatch):
    rows = RowLayout.from_global_size(23)

    def forbidden(*args):
        raise AssertionError("group products must use locally owned arrays")

    monkeypatch.setattr(RowLayout, "gather", forbidden)
    monkeypatch.setattr(RowLayout, "allgather", forbidden)
    check_intervals(method, rows)
