"""Change the rank of the GeMSLR correction with the hierarchy held fixed."""

import matplotlib.pyplot as plt
import numpy as np

import schurilu as si
from schurilu.utils import fd3d


def main():
    A = fd3d(10, 10, 10, shift=.2)
    n = A.shape[0]
    b = A @ np.random.default_rng(42).standard_normal(n)
    bnorm = np.linalg.norm(b)
    base = si.GeMSLR(A, nlev=3, k=4, droptol=1e-3, rank_k=0)
    corrected = si.GeMSLR(A, p=base.p, lev_ptr=base.lev_ptr, droptol=1e-3, rank_k=10)
    methods = [
        ("ILU(0)", si.ilu0(A)),
        ("ILUT", si.ilut(A, droptol=1e-3, lfil=20)),
        ("GeMSLR, rank 0", base),
        ("GeMSLR, rank 10", corrected),
    ]

    fig, (curve, pattern) = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    print("Method              Entries    Fill    Steps   Relative residual    Info")
    for name, M in methods:
        history = []
        x, info = si.fgmres(A, b, M=M, tol=1e-10, maxiter=300, restart=30, callback=history.append)
        rho = np.linalg.norm(b - A @ x) / bnorm
        count = si.factor_nnz(M)
        print(f"{name:18} {count:8} {count / A.nnz:7.2f} {len(history):7} {rho:19.3e} {info:7}")
        curve.semilogy(np.arange(1, len(history) + 1), np.asarray(history) / bnorm, label=name)
    curve.set(xlabel="Inner iteration", ylabel="Relative residual estimate", title="FGMRES(30)")
    curve.grid(alpha=.25)
    curve.legend()
    pattern.spy(A[base.p][:, base.p], markersize=.35)
    pattern.set_title(f"GeMSLR ordering ({base.partition})")
    for cut in base.lev_ptr[1:-1]:
        pattern.axhline(cut - .5, color="#b84f19", linewidth=1.)
        pattern.axvline(cut - .5, color="#b84f19", linewidth=1.)
    fig.savefig("gemslr_comparison.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
