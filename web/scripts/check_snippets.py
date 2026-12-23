"""Run every Python example in the documentation.

Each ```python block in web/src runs in a fresh interpreter with the
installed schurilu package. A block preceded by <!-- no-run --> is skipped.
A ```text block preceded by <!-- output --> right after a Python block must
match that block's standard output exactly.

    python web/scripts/check_snippets.py [pages...]
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"
FENCE = re.compile(r"^(?P<indent> *)(?P<fence>`{3,})(?P<info>[^`]*)$")


def blocks(path: Path):
    """Yield (line, language, code, marker) for each fenced block."""
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    marker = None
    while i < len(lines):
        m = FENCE.match(lines[i])
        if not m:
            stripped = lines[i].strip()
            if stripped in ("<!-- no-run -->", "<!-- output -->"):
                marker = stripped
            elif stripped:
                marker = None
            i += 1
            continue
        fence, info, start = m["fence"], m["info"].strip(), i + 1
        language = info.split()[0] if info else ""
        body = []
        i += 1
        while i < len(lines) and lines[i].strip() != fence:
            body.append(lines[i][len(m["indent"]):])
            i += 1
        yield start, language, "\n".join(body) + "\n", marker
        marker = None
        i += 1


def main(argv: list[str]) -> int:
    pages = [Path(p).resolve() for p in argv] or sorted(ROOT.rglob("*.md"))
    failures = ran = 0
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="ignore")
    with tempfile.TemporaryDirectory() as work:
        for page in pages:
            previous = None
            for line, language, code, marker in blocks(page):
                where = f"{page.relative_to(ROOT.parent)}:{line}"
                if language == "text" and marker == "<!-- output -->" and previous is not None:
                    if previous != code:
                        failures += 1
                        print(f"FAIL {where}: output differs\n--- expected\n{code}--- got\n{previous}")
                    previous = None
                    continue
                previous = None
                if language not in ("python", "py") or marker == "<!-- no-run -->":
                    continue
                ran += 1
                result = subprocess.run(
                    [sys.executable, "-c", code], cwd=work, env=env,
                    capture_output=True, text=True, timeout=600,
                )
                if result.returncode:
                    failures += 1
                    print(f"FAIL {where}\n{result.stderr[-2000:]}")
                else:
                    previous = result.stdout
                    print(f"ok   {where}")
    print(f"{ran} examples, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
