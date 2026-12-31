"""Let CPU tensors behave like those of a card, for machines without one."""
import numpy as np
import torch
from torch.overrides import TorchFunctionMode, resolve_name

CREATE = {"tensor", "as_tensor", "empty", "zeros", "ones", "full", "arange",
          "sparse_csr_tensor"}
MOVES = {"cpu", "to", "copy_", "_to_copy"}


def tensors_in(values):
    for x in values:
        if isinstance(x, torch.Tensor):
            yield x
        elif isinstance(x, (list, tuple)):
            yield from tensors_in(x)


class Card(TorchFunctionMode):
    """Within this context a tensor is on the card, unless it was made in host memory.

    Host tensors come from `.cpu()` and from functions without `device=`. As with CUDA, NumPy
    reads host tensors only, and an operation takes tensors of one side, except for copies and
    for host scalars.
    """

    def __enter__(self):
        # Modes do not see from_numpy.
        self.from_numpy = plain = torch.from_numpy

        def from_numpy(a):
            x = plain(a)
            setattr(x, "_host", True)
            return x

        torch.from_numpy = from_numpy
        return super().__enter__()

    def __exit__(self, *exc):
        torch.from_numpy = self.from_numpy
        return super().__exit__(*exc)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        given = list(tensors_in((*args, *kwargs.values())))
        host = [getattr(x, "_host", False) for x in given]
        if name in ("numpy", "__array__") and not all(host):
            raise TypeError("can't convert cuda:0 device type tensor to numpy")
        sides = {h for h, x in zip(host, given) if x.ndim or not h}
        if name not in MOVES and len(sides) > 1:
            raise RuntimeError(f"{resolve_name(func) or name}: tensors on two devices")
        out = func(*args, **kwargs)
        if name == "cpu":
            on_host, out = True, out.clone()
        elif name == "to" and (kwargs.get("device") is not None or any(
                isinstance(a, (str, torch.device)) for a in args[1:])):
            on_host, out = False, out.clone() if host[0] else out
        elif name == "copy_":
            on_host = host[0]
        elif name in CREATE and kwargs.get("device") is None and (not given or all(host)):
            on_host = True
        elif name in CREATE:
            on_host = False
        else:
            on_host = bool(host) and all(host)
        for x in tensors_in((out,)):
            if on_host or getattr(x, "_host", False):
                setattr(x, "_host", on_host)
        return out


def refuses(func):
    """Whether func fails as it would on a card."""
    try:
        with Card():
            func()
    except (TypeError, RuntimeError):
        return True
    return False


def check():
    """The rules above, on their own."""
    x = torch.ones(3)

    def host(a):
        return torch.from_numpy(a)

    assert refuses(lambda: np.asarray(x)) and refuses(x.numpy)
    assert refuses(lambda: x + host(np.ones(3))) and refuses(lambda: x[None] @ host(np.ones(3)))
    assert not refuses(lambda: np.asarray(x.cpu()) + (x * 2).cpu().numpy())
    assert not refuses(lambda: x * torch.as_tensor(np.ones(3), device="cpu"))
    assert not refuses(lambda: x.copy_(host(np.ones(3))))
    assert not refuses(lambda: (x.sum() * 2).item())
    assert refuses(lambda: np.asarray(torch.as_tensor(np.ones(3), device="cpu")))
