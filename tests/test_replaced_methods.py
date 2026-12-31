"""A solve that the user has replaced must not silently go back to that of the package."""
import functools
from typing import Any

import numpy as np
import pytest
from scipy import sparse

import schurilu as si
from schurilu._operators import has_own_solve
from schurilu.utils import fd3d

BACKENDS = ["python"] + (["cpp"] if si.backend.compiled_available() else [])
METHODS = {
    "ilu0": si.ilu0,
    "ilutp": si.ilutp,
    "fsai0": si.fsai0,
    "gemslr": si.GeMSLR,
    "arms": lambda A, **options: si.arms(A, 2, **options),
    "armsc": lambda A, **options: si.arms(A, 2, variant="armsc", **options),
    "two levels": lambda A, **options: (
        lambda F: F.with_schur_solver(si.ilut(F.S, **options)))(si.ilut(A, nB=40, **options)),
}


def doubled(solve):
    """A decorated solve, which has the name and the module of the original."""
    @functools.wraps(solve)
    def wrapper(*args):
        return 2 * solve(*args)

    return wrapper


def by_decorator(M, other):
    M.solve = doubled(M.solve)


def by_other_object(M, other):
    M.solve = other.solve


def by_partial(M, other):
    M.solve = functools.partial(lambda solve, b: 2 * solve(b), M.solve)


def by_class(M, other):
    cls = type(M)
    M.__class__ = type("Derived", (cls,), {"solve": doubled(cls.solve)})


REPLACED = [by_decorator, by_other_object, by_partial, by_class]


def factors(name, replace, backend):
    A = fd3d(8, 8)
    M: Any = METHODS[name](A, backend=backend)
    plain: Any = METHODS[name](A, backend=backend)
    assert has_own_solve(M)
    replace(M, METHODS[name](2 * A, backend=backend))
    return A, M, plain


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("replace", REPLACED)
@pytest.mark.parametrize("name", METHODS)
def test_solvers_call_the_replaced_solve(name, replace, backend):
    A, M, plain = factors(name, replace, backend)
    assert not has_own_solve(M) and has_own_solve(plain)
    b = np.random.default_rng(0).standard_normal((64, 2))
    assert np.abs(M.solve(b) - plain.solve(b)).max() > 0.01

    class Callback:
        solve = staticmethod(M.solve)

    for solver in (si.fgmres, si.pcg):
        for rhs in (b[:, 0], b):
            results = [solver(A, rhs, M=P, maxiter=3, tol=0., backend=backend)[0]
                       for P in (M, Callback(), plain)]
            np.testing.assert_allclose(results[0], results[1], rtol=0, atol=1e-12)
    if name != "fsai0":    # the others are not symmetric
        return
    weights = [si.lanczos_tridiagonal(A, b[:, 0], M=P, m=1, backend=backend).weight
               for P in (M, Callback(), plain)]
    np.testing.assert_allclose(weights[0], weights[1], rtol=1e-12)
    assert abs(weights[0] / weights[2] - 1) > 0.1


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("replace", REPLACED)
def test_replaced_solves_inside_other_factors(replace, backend):
    A = fd3d(8, 8)
    F = si.ilut(A, nB=40, backend=backend)
    G: Any = si.GeMSLR(A, backend=backend)
    C = si.arms(A, 2, variant="armsc", backend=backend)
    b = np.random.default_rng(0).standard_normal(64)

    def parts():
        inner = si.ilut(F.S, backend=backend)
        yield inner, F.with_schur_solver(inner)
        yield G.levels[0]["ilu_B"], G
        yield G.levels[-1]["ilu_C"], G
        yield C.last, C

    for part, M in parts():
        x = M.solve(b)
        kept = part.solve
        replace(part, si.ilut(np.eye(part.n) * 3, backend=backend))
        y = M.solve(b)
        assert np.abs(x - y).max() > 1e-3
        if replace is by_class:
            part.__class__ = type(part).__mro__[1]
        else:
            del part.solve
        assert part.solve == kept
        np.testing.assert_array_equal(M.solve(b), x)


@pytest.mark.parametrize("backend", BACKENDS)
def test_methods_replaced_in_the_class(monkeypatch, backend):
    A = fd3d(8, 8)
    M = si.fsai0(A, backend=backend)
    b = np.ones(64)
    x = si.pcg(A, b, M=M, maxiter=3, tol=0., backend=backend)[0]
    monkeypatch.setattr(si.FSAI0Result, "solve", doubled(si.FSAI0Result.solve))
    assert not has_own_solve(M)
    monkeypatch.undo()
    assert has_own_solve(M)
    np.testing.assert_array_equal(si.pcg(A, b, M=M, maxiter=3, tol=0., backend=backend)[0], x)


def test_schur_solver_given_as_a_method():
    """The method that was given counts, not the one that its object has now."""
    A = fd3d(8, 8)
    F = si.ilut(A, nB=40)
    inner: Any = si.ilut(F.S)
    solve = inner.solve
    b = np.ones(64)
    expected = F.with_schur_solver(inner).solve(b)
    inner.solve = doubled(solve)
    np.testing.assert_allclose(F.with_schur_solver(solve).solve(b), expected, rtol=1e-13)
    assert np.abs(F.with_schur_solver(inner).solve(b) - expected).max() > 1e-3


def test_derived_classes_with_the_same_solve():
    class Named(si.ILUResult):
        name = "a"

        def __init__(self, F, name):
            super().__init__(F.L, F.D, F.U)
            self.name = name

    F = si.ilu0(fd3d(8, 8))
    assert has_own_solve(Named(F, "b"))
    assert not has_own_solve(sparse.identity(3))
