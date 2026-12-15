import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

import schurilu as si


@pytest.fixture
def stress():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "stress.py"
    spec = importlib.util.spec_from_file_location("stress", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_helmholtz_shift(stress):
    A = stress.build(dict(kind="helmholtz2d", n=10))
    eigenvalues = np.linalg.eigvalsh(A.real.toarray())
    assert eigenvalues[0] < 0 < eigenvalues[-1]


def test_solver_status(stress, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("bad operator")

    monkeypatch.setattr(si, "fgmres", fail)
    spec = dict(kind="tiny", n=1)
    rec = stress.run_case(spec, "ilu0", "python")
    assert rec["status"] == "error" and rec["message"] == "bad operator"
    assert rec["info"] is None and rec["its"] == 0
    monkeypatch.setattr(si, "fgmres", lambda *args, **kwargs: (np.zeros(1), 1))
    rec = stress.run_case(spec, "ilu0", "python")
    assert rec["status"] == "unconverged" and rec["info"] == 1


def test_python_limit(stress, tmp_path, monkeypatch):
    monkeypatch.setattr(si.backend, "compiled_available", lambda: False)
    monkeypatch.setattr(stress, "ladder", lambda n: [dict(kind="tiny", n=2)])
    path = tmp_path / "out.jsonl"
    monkeypatch.setattr(sys, "argv", ["stress", "--python-max-n", "1", "--out", str(path)])
    monkeypatch.setattr(stress.subprocess, "run", lambda *a, **k: pytest.fail("oversize run"))
    stress.main()
    assert path.read_text() == ""
