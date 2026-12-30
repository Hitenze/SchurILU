"""One GPU per rank."""

from __future__ import annotations

from typing import Any

from ._layout import _checked, _comm, _mpi


def device(comm: Any = None) -> str:
    """Name the GPU of this rank, for example "cuda:1". Collective.

    The ranks on one machine take its visible GPUs in turn. With more ranks
    than GPUs some ranks share one.
    """
    comm = _comm(comm)

    def count():
        try:
            import torch
        except ImportError as exc:
            raise ImportError("dist.device requires PyTorch with CUDA") from exc
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if not n:
            reason = ("this PyTorch is a CPU build. Install a CUDA build from pytorch.org"
                      if torch.version.cuda is None else "PyTorch finds no GPU")
            raise RuntimeError(f"no CUDA device: {reason}")
        return n

    n = _checked(comm, "GPU selection", count)
    machine = comm.Split_type(_mpi().COMM_TYPE_SHARED)
    rank = machine.rank
    machine.Free()
    return f"cuda:{rank % n}"
