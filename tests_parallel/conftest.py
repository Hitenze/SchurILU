import pytest
import torch


@pytest.fixture
def two_threads():
    """Run with at least two torch threads; one thread uses the serial kernels."""
    before = torch.get_num_threads()
    torch.set_num_threads(max(2, before))
    try:
        yield
    finally:
        torch.set_num_threads(before)
