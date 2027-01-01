import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
COMPILER = shutil.which("c++") or ""


@pytest.mark.skipif(sys.platform == "win32" or not COMPILER, reason="needs a C++ compiler")
def test_native_limits(tmp_path):
    program = tmp_path / "limits"
    subprocess.run([COMPILER, "-std=c++17", "-O1", "-pthread", f"-I{HERE.parent / 'src' / 'cpp'}",
                    str(HERE / "native_limits.cpp"), "-o", str(program)], check=True, timeout=300)
    done = subprocess.run([str(program)], timeout=60, stdout=subprocess.PIPE)
    assert done.returncode == 0, done.stdout
