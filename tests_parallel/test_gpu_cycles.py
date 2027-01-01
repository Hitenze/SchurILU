"""Parts of the solvers for an Apple GPU that need none."""
import numpy as np

from schurilu.gpu import _krylov

from test_gpu_solvers import Script


def test_cycles_that_make_the_residual_larger():
    """In single precision no other solver goes on, so two cycles can fail before the next ones help."""
    def solve(*changes, limit=100, patience=np.inf):
        cycles = Script(1., *[(5, .01, d) for d in changes])
        cycles.patience = patience
        return _krylov._iterate(cycles, cycles, 0., lambda exponent: .1, limit, None)

    assert solve(3., -1.95) == (3. - 1.95, 0, 10)
    assert solve(3., 3., -4.95) == (3. + 3. - 4.95, 0, 15)
    assert solve(3., 3., 3.) == (0., None, 15)    # x is the best one, not the last
    assert solve(3., -.2, limit=10) == (0., 10, 10)
    assert solve(.5, 3., 3., 3.) == (.5, None, 20)
    assert solve(np.inf) == (0., None, 5)
    assert solve(3., -1.95, patience=1000) == (0., None, 5)
