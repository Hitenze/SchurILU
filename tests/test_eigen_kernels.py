import pytest

from ._kernel_spectrum import check_general, check_hermitian, check_intervals


@pytest.mark.parametrize("engine", ["scipy", "torch"])
def test_generalized_extreme_and_near(engine):
    if engine == "torch":
        pytest.importorskip("torch")
    check_hermitian(engine=engine)


def test_left_and_right_coordinate_modes():
    check_general()


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI"])
def test_two_kernel_slices(method):
    check_intervals(method)
