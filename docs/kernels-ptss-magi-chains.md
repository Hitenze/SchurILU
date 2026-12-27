# Running independent MAGI chains with MPI

`magi.solve_chains` assigns complete [MAGI](kernels-ptss-magi.md) chains to
MPI ranks. Each rank supplies the **full observations and initial state** and
builds its own PTSS operators for each assigned chain. A single chain stays on
one process. Its peak memory requirement still has to fit there.

In addition to PTSS and a matching MPI launcher, install `mpi4py` and
`threadpoolctl` with `python -m pip install ".[chains]"` from a checkout.
Only this chain driver loads the thread controller. Save the
following example as `chains.py`. It uses short chains to check execution.

```python
from mpi4py import MPI
import numpy as np
from schurilu.kernels.ptss import magi

comm = MPI.COMM_WORLD
t = np.linspace(0., 2., 11)
x = np.exp(-.6 * t)[:, None]
ode = magi.ode_system(
    "decay", n_dims=1, n_params=1, theta_lower=[.05], theta_upper=[2.],
    f=lambda x, p, t: -p[0] * x,
    jac_x=lambda x, p, t: np.full((len(t), 1, 1), -p[0]),
    jac_theta=lambda x, p, t: -x[:, :, None],
)
local = magi.solve_chains(
    ode, t, x, comm=comm, n_chains=5, seed=62, backend="cpp",
    theta_init=[.6], x_init=x, amplitude=1.2, length_scale=.7,
    noise=.005, use_fixed_sigma=True, n_samples=8, n_warmup=4,
    hmc_step_size=.001, hmc_n_leapfrog=3,
)
for chain_id, draw in local.items():
    print(comm.rank, chain_id, draw.theta_mean(), draw.accept_rate)
```

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 mpiexec -n 2 python chains.py
```

Every rank enters the call, including idle ones. Rank `r` handles chains
`r, r + comm.size, …` while their zero-based IDs are below `n_chains`.
The seed is `(seed + chain_id) % 2**31`. With the same backend, settings and
input data, replay any one chain by passing that seed to `magi.solve`. Its GP
initialization uses the chain seed unless `initialization_seed` is supplied.

By default only local results are retained in a dictionary keyed by chain ID.
Use `gather=True, root=0` to collect all chains on the chosen root, returning
an empty dictionary elsewhere. This sends all samples and diagnostics, and
requires enough memory for the full collection and temporary serialized data.
For large jobs it is usually cheaper to keep chains local and communicate
summaries.

The driver compares data and settings by digest before scheduling work. For
custom systems it checks names, dimensions and bounds. Supply equivalent
callbacks on every process, without MPI collectives inside them. Each round
synchronizes errors before the next round or gather. Catchable failures include
the rank and chain ID. A process crash or a blocking native call requires an
external launcher timeout.

The default limits recognized BLAS and OpenMP libraries to one thread per
process during inference, then restores their settings. `threads_per_rank`
raises the OpenMP limit while BLAS stays at one. Reserve enough cores when
combining ranks and threads. Set the launcher environment as above to limit
startup overhead and libraries outside the controller's scope.
