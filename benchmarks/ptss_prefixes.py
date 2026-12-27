"""Compare public PCG samples and every projected quadrature to PTSS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import schurilu as si
import ptss
from schurilu import kernels
from schurilu.kernels import ptss as adapters


def relative(a, b):
    return float(np.linalg.norm(a-b)) / max(float(np.linalg.norm(b)), 1.e-30)


def trial(kind, kid, ell, fill):
    rng = np.random.default_rng(33)
    n, count, base, depth, noise = 384, 3, 4, 8, .075
    x = rng.uniform(size=(n, 2))
    B = np.ascontiguousarray(rng.normal(size=(count, n)))
    opts = dict(data=np.ascontiguousarray(x.T), l=ell, f=1., s=noise,
                kernel_type=kid, nthreads=1, seed=5)
    km = ptss.krnlmat.setup(**opts, use_h2=0)
    pre = ptss.precond.setup_afn(**opts, rank=24, lfil=fill)
    P = adapters.preconditioner(x, kind=kind, length_scale=ell, noise=noise, rank=24, lfil=fill, nthreads=1)
    exact = kernels.matrix(x, kind=kind, length_scale=ell, noise=noise, block_size=128)
    torch_K = kernels.matrix(x, kind=kind, engine='torch', length_scale=ell, noise=noise, block_size=128)

    # PTSS snapshots use independent recurrences for the right hand sides.
    # Check SchurILU's pseudo-block PCG at exactly the same depths.
    snaps = ptss.pcg_ptss(km, B, minits=base, maxits=depth, precond=pre,
                          pdf=np.ones(depth), nsamples=32, seed=51, n_prev=count)
    levels = sorted(set(int(j) for j in snaps.samples))
    assert levels == list(range(base+1, depth+1)), levels
    np.testing.assert_allclose(snaps.prob, 1 / (depth-base))
    # This call supplies the fully reorthogonalized tridiagonal reference.
    ref = ptss.pcg_ptss(km, B, minits=depth, maxits=depth+1, precond=pre, reorth=depth+1)
    result = {"n":n, "nrhs":count, "sample_depths":levels,
              "ell":ell, "noise":noise, "rank":24, "lfil":fill}
    for name, A in [("scipy", exact), ("torch", torch_K)]:
        data = si.pcg_snapshots(A, B.T, M=P, base=base, maxiter=depth,
                                depths=snaps.samples.astype(int), tol=1.e-15)
        sol, _ = si.pcg(A, B.T, M=P, method='pseudo', maxiter=depth, tol=1.e-15)
        iterates = {base:data.x_base.T, depth:sol.T}
        prev, diff = data.x_prev.transpose(0,2,1), data.x_diff.transpose(0,2,1)
        # With a uniform distribution over the four distinct depths, the
        # exact expectation of the correction recovers the finite final step.
        chosen = [int(np.flatnonzero(snaps.samples == j)[0]) for j in levels]
        estimate = iterates[base] + np.mean(diff[chosen]/snaps.prob[chosen, None, None], axis=0)
        stats = {"x_base_rel":relative(iterates[base],snaps.x_base),
                 "x_prev_rel":relative(prev,snaps.x_prev),
                 "x_diff_rel":relative(diff,snaps.x_diff),
                 "finite_mean_rel":relative(estimate,iterates[depth])}
        np.testing.assert_allclose(iterates[base], snaps.x_base, atol=1.e-8, rtol=1.e-8)
        np.testing.assert_allclose(prev, snaps.x_prev, atol=1.e-8, rtol=1.e-8)
        np.testing.assert_allclose(diff, snaps.x_diff, atol=1.e-8, rtol=1.e-8)
        np.testing.assert_allclose(estimate, iterates[depth], atol=1.e-11)
        terr, qerr, rerr = [], [], []
        for b, T in zip(B, ref.T):
            res = si.lanczos_tridiagonal(A, b, M=P, m=depth)
            d, e = res.d, res.e
            assert d.size == depth and e.size == depth-1
            tri = np.diag(d) + np.diag(e,1) + np.diag(e,-1)
            # Orientation of Lanczos basis vectors can flip off-diagonal signs.
            comp = np.diag(d) + np.diag(abs(e),1) + np.diag(abs(e),-1)
            aligned = np.diag(T.diagonal()) + np.diag(abs(T.diagonal(1)),1) + np.diag(abs(T.diagonal(-1)),-1)
            terr.append(relative(comp, aligned))
            ritz = si.planczos(A, b, M=P, m=depth)
            rerr.append(relative(ritz, np.linalg.eigvalsh(tri)))
            # The first row of the small eigenvectors determines the weights.
            for k in range(1, depth+1):
                for fn in (np.log, np.reciprocal):
                    value = float(res.quadrature(fn,k=k,normalized=True))
                    truth = float(ptss.lanczos_quadrature(T, fn, k=k))
                    qerr.append(abs(value - truth)/max(1.,abs(truth)))
        stats.update({"max_T_rel":max(terr), "max_public_ritz_rel":max(rerr),
                      "max_scaled_quadrature_error":max(qerr), "quadratures":len(qerr)})
        assert max(qerr) < 1.e-8 and max(rerr) < 1.e-10 and max(terr) < 1.e-7, stats
        result[name] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data = {"backend": si.get_backend(), "gaussian": trial("gaussian", 1, .12, 0),
            "matern32":trial("matern32", 2, .19, 10)}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
