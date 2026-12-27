"""Availability of the public modules with or without optional providers."""
import subprocess
import sys

import numpy as np
import pytest

import schurilu as si


def test_lazy_modules():
    # Reuse the active search path for source trees and isolated wheel tests.
    script = """
import sys
sys.path[:] = %r
import schurilu as si
public = {'distributed', 'eigen', 'estimators', 'gp', 'kernels'}
assert public <= set(si.__all__) & set(dir(si))
assert all('schurilu.' + name not in sys.modules for name in public)
for name in sorted(public):
    module = getattr(si, name)
    assert module is sys.modules['schurilu.' + name]
    assert all(hasattr(module, attr) for attr in module.__all__)
assert not {'torch', 'mpi4py', 'ptss', 'higp'} & sys.modules.keys()
""" % sys.path
    subprocess.run([sys.executable, "-I", "-c", script], check=True, timeout=60)
    with pytest.raises(AttributeError):
        getattr(si, "unknown_package")


def test_gaussian_process_entry_points():
    X = np.linspace(0., 1., 11)[:, None]
    K = si.kernels.matrix(X, length_scale=.18, noise=.1)
    y = np.sin(2*np.pi*X[:, 0])
    model = si.gp.fit_regressor(K, y)
    assert isinstance(model, si.gp.GPRegressor)
    assert isinstance(model.predict(X), si.gp.RegressionPrediction)
    clf = si.gp.fit_classifier(K, (y > 0).astype(int))
    assert isinstance(clf, si.gp.GPClassifier)
    assert isinstance(clf.predict(X), si.gp.ClassPrediction)
