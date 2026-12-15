"""Compare fill, iteration counts and true residuals on one linear system."""

import matplotlib.pyplot as plt
import numpy as np

import schurilu as si
from schurilu.utils import fd3d


def main():
    A = fd3d(10, 10, 10)
    b = A @ np.random.default_rng(42).standard_normal(A.shape[0])
    bnorm = np.linalg.norm(b)
    methods = [
        ("No preconditioner", None),
        ("ILU(0)", si.ilu0(A)),
        ("ILU(2)", si.iluk(A, lfil=2)),
        ("ILUT", si.ilut(A, droptol=1e-3, lfil=15)),
    ]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    print("Method               Fill    Steps   Relative residual    Info")
    for name, M in methods:
        history = []
        x, info = si.fgmres(A, b, M=M, tol=1e-10, maxiter=200, restart=30, callback=history.append)
        rho = np.linalg.norm(b - A @ x) / bnorm
        fill = si.factor_nnz(M) / A.nnz if M is not None else 0.
        print(f"{name:18} {fill:6.2f} {len(history):7} {rho:19.3e} {info:7}")
        steps = np.arange(1, len(history) + 1)
        ax.semilogy(steps, np.asarray(history) / bnorm, label=name)
    ax.set(xlabel="Inner iteration", ylabel="Relative residual estimate", title="FGMRES(30)")
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig("gmres_convergence.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
