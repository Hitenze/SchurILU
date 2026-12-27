"""The agent skill in skills/ is valid and its timing script runs."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).parents[1] / "skills" / "schurilu-experiments"
pytestmark = pytest.mark.skipif(not SKILL.is_dir(), reason="the skill is only in the repository")


def test_frontmatter_and_links():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    header = text.split("---\n")[1]
    fields = dict(line.split(": ", 1) for line in header.splitlines())
    assert fields["name"] == SKILL.name
    assert 0 < len(fields["description"]) <= 1024
    for link in re.findall(r"\]\((?!https?://)([^)]+)\)", text):
        assert (SKILL / link).is_file(), link


def test_script(tmp_path):
    out = tmp_path / "result.json"
    methods = ["scipy gmres + spilu", "schurilu fgmres + ilut, rcm"]
    command = [sys.executable, str(SKILL / "scripts" / "bench.py"), "--matrix", "convdiff:6",
               "--rhs", "2", "--repeats", "5", "--checks", "1", "--out", str(out), "--only", *methods]
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True)
    if "Another benchmark is running" in done.stdout:
        pytest.skip("another benchmark is running on this machine")
    assert done.returncode == 0, done.stdout
    report = json.loads(out.read_text())
    assert list(report["methods"]) == methods
    for method in report["methods"].values():
        assert "error" not in method, method
        assert len(method["runs"]) == 5
        assert max(run["residual"] for run in method["runs"]) <= 1e-8
        kept = sorted(run["total"] for run in method["runs"])[1:-1]
        assert method["total"] == pytest.approx(sum(kept) / 3)
