"""A child forked after the parent used PyTorch's threads runs serially, whichever
SchurILU module the parent imported before the fork."""

import os
import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent("""
    import os, sys
    import numpy as np
    import torch
    import {before}
    torch.set_num_threads(4)
    a = torch.randn(1000, 1000)
    (a @ a).sum()  # start torch's pool in the parent
    pid = os.fork()
    if pid == 0:
        import scipy.sparse as sp
        import schurilu as si
        import schurilu.parallel as sip
        from schurilu.utils import fd3d
        A = sp.csr_matrix(fd3d(30, 30, 30))
        M = sip.ilu0(A, ordering="nd")
        x, info = si.fgmres(A, np.ones(A.shape[0]), M=M, tol=1e-8)
        ok = sip._runtime.forked() and sip._runtime.team_size() == 1 and info == 0
        os._exit(0 if ok else 3)
    _, status = os.waitpid(pid, 0)
    sys.exit(os.waitstatus_to_exitcode(status))
""")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is unavailable")
@pytest.mark.parametrize("before", ["schurilu", "schurilu.parallel"])
def test_child_imports_parallel_after_fork(before):
    run = subprocess.run([sys.executable, "-c", SCRIPT.format(before=before)],
                         timeout=120, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
