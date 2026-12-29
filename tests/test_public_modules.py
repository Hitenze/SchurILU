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
assert 'distributed' in si.__all__ and 'distributed' in dir(si)
assert 'schurilu.distributed' not in sys.modules
module = si.distributed
assert module is sys.modules['schurilu.distributed']
assert all(hasattr(module, name) for name in module.__all__)
assert not {'torch', 'mpi4py'} & sys.modules.keys()
""" % sys.path
    subprocess.run([sys.executable, "-I", "-c", script], check=True, timeout=60)
    with pytest.raises(AttributeError):
        getattr(si, "unknown_package")
