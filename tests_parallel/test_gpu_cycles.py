"""Parts of the solvers for an Apple GPU that need none."""
import numpy as np
import pytest
import torch

from schurilu.gpu import _krylov

from test_gpu_solvers import Script, canceling


def test_cycles_that_make_the_residual_larger():
    """In single precision no other solver goes on, so the next cycles can make up for it."""
    def solve(*changes, limit=100, patience=np.inf, setbacks=2., rounding=0.):
        cycles = Script(1., *[(5, .01, d) for d in changes], rounding=rounding)
        cycles.patience, cycles.setbacks = patience, setbacks
        return _krylov._iterate(cycles, cycles, 0., lambda exponent: .1, limit, None)

    assert solve(3., -1.95) == (3. - 1.95, 0, 10)
    assert solve(3., 3., -4.95) == (3. + 3. - 4.95, 0, 15)
    assert solve(3., 3., 3.) == (0., None, 15)    # x is the best one, not the last
    assert solve(3., -.2, limit=10) == (0., 10, 10)
    assert solve(.5, 3., 3., 3.) == (.5, None, 20)
    assert solve(np.inf) == (0., None, 5)
    assert solve(3., -1.95, patience=1000) == (0., None, 5)
    # As for FGMRES, which goes on until x is as good as it can be or the steps are used.
    assert solve(3., 3., 3., -7.95, setbacks=np.inf) == (9. - 7.95, 0, 20)
    assert solve(*[3.] * 6, limit=30, setbacks=np.inf) == (0., 30, 30)
    assert solve(.5, 3., -2., .2, limit=20, setbacks=np.inf) == (.5, 20, 20)
    assert solve(3., -2.25, rounding=.5, setbacks=np.inf) == (.75, None, 10)
    assert solve(3., np.inf, setbacks=np.inf) == (0., None, 10)


@pytest.mark.parametrize("view", [lambda r: torch.stack((r, -r), 1)[:, 0], lambda r: r[:1].expand(4),
                                  lambda r: torch.complex(-r, -r).conj().imag])
def test_results_of_a_preconditioner_are_contiguous(view):
    """The kernels read the memory of a tensor without its strides or a pending change of sign."""
    r = torch.tensor([1., .5, -.5, .25])
    z = _krylov._Action(view, torch.device("cpu"))(r)
    assert z.is_contiguous() and not z.is_neg() and torch.equal(z, view(r))


def test_residual_norm_with_cancellation():
    A, x = canceling()
    assert (A @ x)[0] == 0
    for first in (0., 1., 1. + 2.**-20):
        norm = _krylov._residual_norm(A.astype(np.float32), np.array([first, 1, 1, 1, 1]), x, 1e-9)
        assert norm == abs(first - 1)
