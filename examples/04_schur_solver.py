import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

import schurilu as si
from schurilu.utils import fd3d


def main():
    side = 32
    A = fd3d(side, side)
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    interface = np.arange(A.shape[0]) % side == side // 2
    p = np.r_[np.flatnonzero(~interface), np.flatnonzero(interface)]
    f = si.ilu0(si.permute(A, p), nB=int(np.count_nonzero(~interface)))
    S = f.S
    assert S is not None
    print(f"Interface size {S.shape[0]}, stored entries {S.nnz}, backend {f.backend}")
    print("Interface solver      Steps   Relative residual    Info")
    for name, solve in [("Diagonal", diags(1 / S.diagonal())), ("Direct", splu(S.tocsc()))]:
        M = f.with_schur_solver(solve, p=p)
        history: list[float] = []
        x, info = si.fgmres(A, b, M=M, restart=30, tol=1e-6, callback=history.append)
        rho = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
        print(f"{name:18} {len(history):7} {rho:19.3e} {info:7}")


if __name__ == "__main__":
    main()
