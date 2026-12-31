"""Run the kernel tests of tests/ here too, where Torch is installed for their Torch cases."""
import importlib.util
from pathlib import Path

for _name in ("test_kernels", "test_kernel_partial_range", "test_kernel_afn", "test_kernel_fsai",
              "test_kernel_hss", "test_kernel_providers"):
    _path = Path(__file__).parents[1] / "tests" / f"{_name}.py"
    _spec = importlib.util.spec_from_file_location(f"shared_{_name}", _path)
    assert _spec and _spec.loader
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    globals().update({f"{k}_of_{_name[5:]}" if k.startswith("test_") else k: v
                      for k, v in vars(_module).items()
                      if k.startswith("test_") or hasattr(v, "_pytestfixturefunction")})
