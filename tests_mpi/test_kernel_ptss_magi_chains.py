"""Independent MAGI chain scheduling with replicated inputs."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu.kernels.ptss import _chains, magi


COMM = MPI.COMM_WORLD
SIZE = COMM.Get_size()
RANK = COMM.Get_rank()
TIMES = np.linspace(0., 1., 8)
OBS = np.exp(-.6 * TIMES)[:, None]


def stub(system, times, obs, seed, threads, options):
    native = SimpleNamespace(tvec=times, x_samples=obs.T[None, :],
                             theta_samples=np.array([[seed, RANK, threads]]),
                             s_samples=np.zeros((1, 1)), log_probs=np.zeros(1),
                             accept_rate=.5)
    return magi.MagiResult._from_native(native)


@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize("n", [1, 2 * SIZE + 1])
def test_assignment_idle_ranks_and_wraparound(monkeypatch, gather, n):
    monkeypatch.setattr(_chains, "_solve_one", stub)
    root, seed = SIZE - 1, 2**31 - 1
    out = magi.solve_chains("fhn", TIMES, OBS, comm=COMM, n_chains=n, seed=seed,
                            gather=gather, root=root, threads_per_rank=2)
    ids = (range(n) if RANK == root else []) if gather else range(RANK, n, SIZE)
    assert list(out) == list(ids)
    for i, result in out.items():
        np.testing.assert_equal(result.x_samples[0], OBS)
        np.testing.assert_equal(result.theta_samples[0], [(seed + i) % 2**31, i % SIZE, 2])


@pytest.mark.parametrize("failure", ["sampling", "serialization", "unpacking"])
def test_failure_reaches_every_rank(monkeypatch, failure):
    def broken(*args):
        result = stub(*args)
        if RANK == SIZE - 1:
            if failure == "sampling":
                raise FloatingPointError("stalled chain")
            if failure == "serialization":
                result.native.callback = lambda: None
            if failure == "unpacking":
                del result.native.x_samples
        return result

    monkeypatch.setattr(_chains, "_solve_one", broken)
    with pytest.raises(RuntimeError) as caught:
        magi.solve_chains("fhn", TIMES, OBS, comm=COMM, n_chains=SIZE + 1, gather=True)
    messages = COMM.allgather(str(caught.value))
    assert len(set(messages)) == 1
    if failure == "sampling":
        assert f"chain {SIZE - 1}" in messages[0]
    elif failure == "unpacking":
        assert "result collection" in messages[0]


def test_collective_invalid_options():
    for kw in [dict(seed=-1 if RANK == 0 else 0), dict(root=SIZE),
               dict(threads_per_rank=0), dict(gather=1)]:
        with pytest.raises(ValueError, match="rank 0"):
            magi.solve_chains("fhn", TIMES, OBS, comm=COMM, n_chains=1, **kw)


@pytest.mark.skipif(SIZE == 1, reason="cross-rank mismatch")
def test_collective_mismatch():
    for key, value in [("gather", RANK == 0), ("seed", RANK), ("n_warmup", 10 + RANK)]:
        with pytest.raises(ValueError, match="identical"):
            magi.solve_chains("fhn", TIMES, OBS, comm=COMM, n_chains=1, **{key: value})
    with pytest.raises(ValueError, match="identical"):
        magi.solve_chains("fhn", TIMES, OBS + RANK, comm=COMM, n_chains=1)


def test_native_serial_replay_and_thread_limits(monkeypatch):
    pytest.importorskip("ptss.magi")
    controller = pytest.importorskip("threadpoolctl")
    system = magi.ode_system(
        "decay", n_dims=1, n_params=1, theta_lower=[.05], theta_upper=[2.],
        f=lambda x, p, t: -p[0] * x,
        jac_x=lambda x, p, t: np.full((len(t), 1, 1), -p[0]),
        jac_theta=lambda x, p, t: -x[:, :, None],
    )
    options = dict(backend="cpp", linear_backend="dense", amplitude=1.2, length_scale=.7,
                   noise=.005, use_fixed_sigma=True, n_samples=4, n_warmup=2,
                   hmc_step_size=.001, hmc_n_leapfrog=3, x_init=OBS, theta_init=[.6])
    single = magi.solve

    def limits():
        return {q["filepath"]: q["num_threads"] for q in controller.threadpool_info()
                if q["user_api"] in ("blas", "openmp")}

    before = limits()
    observed = []

    def record(*args, **kwargs):
        observed.append(limits())
        return single(*args, **kwargs)

    monkeypatch.setattr(magi, "solve", record)
    local = magi.solve_chains(system, TIMES, OBS, comm=COMM, n_chains=SIZE + 1, seed=62,
                              **options)
    combined = magi.solve_chains(system, TIMES, OBS, comm=COMM, n_chains=SIZE + 1,
                                 seed=62, gather=True, root=SIZE - 1, **options)
    assert limits() == before
    assert observed and all(v == 1 for item in observed for v in item.values())
    assert list(local) == list(range(RANK, SIZE + 1, SIZE))
    assert list(combined) == (list(range(SIZE + 1)) if RANK == SIZE - 1 else [])
    with controller.threadpool_limits(limits=1):
        for i, result in {**local, **combined}.items():
            ref = single(system, TIMES, OBS, seed=62 + i, **options)
            assert result.diagnostics["seed"] == 62 + i
            np.testing.assert_equal(result.theta_samples, ref.theta_samples)
            np.testing.assert_equal(result.x_samples, ref.x_samples)
            np.testing.assert_equal(result.log_probs, ref.log_probs)
