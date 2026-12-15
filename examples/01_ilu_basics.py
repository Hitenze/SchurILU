"""Compare level-based and threshold-based fill on the same Poisson grid."""

import matplotlib.pyplot as plt
from scipy.sparse import eye

import schurilu as si
from schurilu.utils import fd3d


def main():
    A = fd3d(12, 12)
    factors = [
        ("Input", None),
        ("ILU(0)", si.ilu0(A)),
        ("ILU(1)", si.iluk(A, lfil=1)),
        ("ILU(2)", si.iluk(A, lfil=2)),
        ("ILUT, τ = 0.01", si.ilut(A, droptol=1e-2, lfil=10)),
        ("ILUT, τ = 0.001", si.ilut(A, droptol=1e-3, lfil=10)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5), constrained_layout=True)
    for ax, (label, M) in zip(axes.flat, factors):
        if M is None:
            ax.spy(A, color="#334155", markersize=1.4)
            entries = A.nnz
        else:
            ax.spy(M.L, color="#006e78", markersize=1.4, precision="present")
            ax.spy(M.U, color="#b84f19", markersize=1.4, precision="present")
            ax.spy(eye(M.n), color="#334155", markersize=1.4)
            entries = si.factor_nnz(M)
        ax.set_title(f"{label}    {entries:,} entries    {entries / A.nnz:.2f}×")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Poisson grid • lower factor in teal, upper factor in orange")
    fig.savefig("ilu_sparsity.png", dpi=180)
    plt.show()


if __name__ == "__main__":
    main()
