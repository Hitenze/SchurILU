"""Submodules that load on first use."""
import subprocess
import sys

import pytest

import schurilu as si


def test_lazy_modules():
    # Reuse the active search path for source trees and isolated wheel tests.
    script = """
import sys
sys.path[:] = %r
import schurilu as si
for name in ('distributed', 'eigen', 'kernels', 'estimators', 'gp'):
    assert name in si.__all__ and name in dir(si)
    assert 'schurilu.' + name not in sys.modules
    module = getattr(si, name)
    assert module is sys.modules['schurilu.' + name]
    assert all(hasattr(module, attr) for attr in module.__all__)
assert not {'torch', 'mpi4py'} & sys.modules.keys()
""" % sys.path
    subprocess.run([sys.executable, "-I", "-c", script], check=True, timeout=60)
    with pytest.raises(AttributeError):
        getattr(si, "unknown_package")
