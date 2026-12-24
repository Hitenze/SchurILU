import numpy as np
import pytest

import schurilu as si
from tests.conftest import assert_same, fd3d

BACKENDS = ["python"] + (["cpp"] if si.backend.compiled_available() else [])
A = fd3d(9, 8).tocsr().astype(float)
OPTIONS = {
    "pcg": [{}, {"maxiter": 3}, {"method": "pseudo"}, {"method": "block", "block_size": 2}],
    "fgmres": [{}, {"restart": 4}, {"method": "pseudo"}, {"deflation": "rank", "block_size": 2}],
    "fgmrez": [{}, {"restart": 4, "atol": 1e-3}, {"method": "pseudo"}, {"deflation": "restart"}],
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", OPTIONS)
@pytest.mark.parametrize("shape", [(72,), (72, 1), (72, 4)])
def test_same_as_the_direct_call(backend, solver, shape):
    b = np.random.default_rng(1).standard_normal(shape)
    M = si.fsai0(A)
    for options in OPTIONS[solver]:
        for x0 in (None, b / 9):
            old, new = [], []
            direct = getattr(si, solver)
            x, info = direct(A, b, x0, M, tol=1e-8, callback=old.append, backend=backend, **options)
            y, info2 = si.solve(A, b, x0, M, solver=solver, tol=1e-8, callback=new.append,
                                backend=backend, **options)
            assert type(info) is type(info2)
            for first, second in ((x, y), (info, info2), (old, new)):
                # The compiled pcg does not use BLAS.
                assert_same(first, second, backend == "python" or solver != "pcg")


def test_errors():
    b = np.ones(72)
    with pytest.raises(TypeError, match="solver"):
        si.solve(A, b)
    for name in ("cg", "auto", "block_pcg", None, []):
        with pytest.raises(ValueError, match='solver must be one of "pcg", "fgmres", "fgmrez"'):
            si.solve(A, b, solver=name)
    for name, option in [("pcg", "restart"), ("pcg", "deflation"), ("fgmres", "rtol"), ("fgmrez", "X0")]:
        with pytest.raises(TypeError, match=f"solver \"{name}\" has no option '{option}'"):
            si.solve(A, b, solver=name, **{option: 3})
    with pytest.raises(ValueError, match="block_size"):
        si.solve(A, b, solver="pcg", method="pseudo", block_size=4)
