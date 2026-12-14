"""
GeMSLR - General Multilevel Schur Low-Rank Preconditioner.

This module implements the GeMSLR preconditioner which combines:
1. Multilevel domain decomposition
2. ILU factorization on interior blocks
3. Low-rank correction for Schur complement approximation
"""

from __future__ import annotations

from typing import Optional, List, Tuple, Callable, Any, Dict, Union
import warnings
import numpy as np
import numpy.typing as npt
from scipy.linalg import eigvals, schur
from scipy.sparse import csr_matrix, issparse, spmatrix
from scipy.sparse.linalg import LinearOperator

from schurilu.preconditioners.ilut import ilut
from schurilu.preconditioners.iluk import iluk
from schurilu.reordering import multilevel_partition


def _dominant_real_schur(H, target):
    """Real Schur subspace for the largest-magnitude eigenvalues."""
    T, Q = schur(H, output="real")
    keep = min(target, len(T))
    if 0 < keep < len(T):
        radii = np.sort(abs(eigvals(T)))[::-1]
        boundary = radii[keep - 1]
        slack = 8 * np.finfo(T.dtype).eps * boundary

        def selected(real, imag):
            return np.hypot(real, imag) >= boundary - slack

        T, rotation, count = schur(T, output="real", sort=selected)
        Q = Q @ rotation
        if count > keep and radii[0] > boundary + slack:
            def larger(real, imag):
                return np.hypot(real, imag) > boundary + slack

            T, rotation, _ = schur(T, output="real", sort=larger)
            Q = Q @ rotation
        if T[keep, keep - 1] != 0:
            keep += 1
    return T[:keep, :keep], Q[:, :keep]


def arnoldi(
    matvec: Callable[[npt.NDArray[Any]], npt.NDArray[Any]],
    n: int,
    neig: int = 5,
    neig_keep: Optional[int] = None,
    tol: float = 1e-12,
    maxiter: int = 600,
    orthtol: float = 1e-16,
) -> Tuple[npt.NDArray[Any], npt.NDArray[Any], int, int]:
    """
    Arnoldi iteration with deflation to find dominant eigenvalues.

    Parameters
    ----------
    matvec : callable
        Function that computes matrix-vector product A*v.
    n : int
        Size of the matrix.
    neig : int, optional
        Target number of eigenvalues to find. Default is 5.
    neig_keep : int, optional
        Target number to keep, rounded up at a real conjugate-pair boundary.
        Default is the same as neig.
    tol : float, optional
        Absolute invariant-subspace residual tolerance for early stopping.
        Default is 1e-12.
    maxiter : int, optional
        Maximum number of Arnoldi iterations. Default is 600.
    orthtol : float, optional
        Orthogonalization tolerance. Default is 1e-16.

    Returns
    -------
    V : ndarray
        Matrix of Ritz vectors (n x m), orthonormal columns.
    H : ndarray
        Real quasi-triangular Schur form (m x m).
    m : int
        Number of retained Ritz values.
    converged : int
        Total number of iterations performed.
    """
    if neig_keep is None:
        neig_keep = neig

    neig_keep = min(neig_keep, neig)

    if n == 0:
        return np.zeros((0, 0)), np.zeros((0, 0)), 0, 0

    # Limit iterations to matrix size
    maxiter = min(maxiter, n)
    neig = min(neig, n)
    neig_keep = min(neig_keep, n)

    # Initialize
    m = min(neig + 10, maxiter, n)  # Krylov subspace dimension
    # Basis vectors are stored as rows so that each one is contiguous.
    V = np.zeros((m + 1, n))
    H = np.zeros((m + 1, m))

    # Random starting vector
    v0 = np.random.randn(n)
    V[0] = v0 / np.linalg.norm(v0)

    alpha = 1.0 / np.sqrt(2.0)  # Re-orthogonalization threshold
    tits = 0
    check_interval = 10

    for i in range(m):
        tits += 1

        # Compute A*v
        V[i + 1] = matvec(V[i])

        # Store norm before orthogonalization
        normv = np.linalg.norm(V[i + 1])

        # Modified Gram-Schmidt
        for j in range(i + 1):
            h = np.dot(V[j], V[i + 1])
            H[j, i] = h
            V[i + 1] = V[i + 1] - h * V[j]

        # Re-orthogonalization if needed
        t = np.linalg.norm(V[i + 1])
        while t >= orthtol and t < alpha * normv:
            normv = t
            for j in range(i + 1):
                h = np.dot(V[j], V[i + 1])
                H[j, i] += h
                V[i + 1] = V[i + 1] - h * V[j]
            t = np.linalg.norm(V[i + 1])

        H[i + 1, i] = t

        final = t <= orthtol or i + 1 == m
        if not final:
            V[i + 1] /= t
        if final or ((i + 1) % check_interval == 0 and i + 1 >= neig):
            k = i + 1
            projected = H[:k, :k]
            if not final:
                _, Q = _dominant_real_schur(projected, neig)
                if t * np.linalg.norm(Q[-1, :]) > tol:
                    continue
            T, Q = _dominant_real_schur(projected, neig_keep)
            return V[:k].T @ Q, T, len(T), tits

    return V[:0].T, H[:0, :0], 0, tits


class GeMSLR:
    """
    GeMSLR - General Multilevel Schur Low-Rank Preconditioner.

    Combines multilevel domain decomposition, ILU factorization,
    and low-rank correction for the Schur complement.

    Parameters
    ----------
    A : sparse matrix
        Input matrix.
    p : ndarray, optional
        User-provided permutation. If None, spectral partitioning is used.
    lev_ptr : ndarray, optional
        Level pointers (required if p is provided).
    nlev : int, optional
        Number of levels (used if p is None). Default is 2.
    k : int, optional
        Number of partitions per level (used if p is None). Default is 4.
    minsep : int, optional
        Minimum separator size (used if p is None). Default is 16.
    ilu_type : str, optional
        ILU type: 'ilut' or 'iluk'. Default is 'ilut'.
    droptol : float, optional
        Drop tolerance for ILU. Default is 1e-2.
    lfil : int, optional
        Fill limit for ILU. Default is 100.
    level_k : int, optional
        Level of fill for ILUK. Default is 1.
    rank_k : int, optional
        Target rank for low-rank correction. Default is 5.
    theta : float, optional
        Shift on the unrepresented subspace, scaled by 1 / (1 - theta).
        Must differ from 1. Default is 0.0.
    arnoldi_tol : float, optional
        Tolerance for Arnoldi eigenvalue computation. Default is 1e-12.
    arnoldi_maxiter : int, optional
        Maximum Arnoldi iterations. Default is 600.

    Attributes
    ----------
    n : int
        Matrix dimension.
    nlev : int
        Number of levels.
    p : ndarray
        Permutation array.
    lev_ptr : ndarray
        Level pointers.
    """

    def __init__(
        self,
        A: Union[spmatrix, npt.ArrayLike],
        p: Optional[npt.NDArray[np.int64]] = None,
        lev_ptr: Optional[npt.NDArray[np.int64]] = None,
        nlev: int = 2,
        k: int = 4,
        minsep: int = 16,
        ilu_type: str = "ilut",
        droptol: float = 1e-2,
        lfil: int = 100,
        level_k: int = 1,
        rank_k: int = 5,
        theta: float = 0.0,
        arnoldi_tol: float = 1e-12,
        arnoldi_maxiter: int = 600,
    ) -> None:
        if not issparse(A):
            A = csr_matrix(A)

        self.A_orig = A.tocsr()
        self.n = A.shape[0]
        self.dtype = A.dtype

        # Store parameters
        self.ilu_type = ilu_type
        self.droptol = droptol
        self.lfil = lfil
        self.level_k = level_k
        self.rank_k = rank_k
        if theta == 1:
            raise ValueError("theta must differ from 1")
        self.theta = theta
        self._schur_scale = float(1 / (1.0 - theta))
        self.arnoldi_tol = arnoldi_tol
        self.arnoldi_maxiter = arnoldi_maxiter

        # Get or compute permutation
        if p is not None:
            if lev_ptr is None:
                raise ValueError("lev_ptr must be provided when p is given")
            self.p = np.asarray(p, dtype=np.int64)
            self.lev_ptr = np.asarray(lev_ptr, dtype=np.int64)
            self.nlev = len(lev_ptr) - 1
        else:
            self.p, self.lev_ptr, self.nlev = multilevel_partition(
                A, nlev=nlev, k=k, minsep=minsep
            )

        # Inverse permutation
        self.p_inv = np.zeros(self.n, dtype=np.int64)
        self.p_inv[self.p] = np.arange(self.n)

        # Permuted matrix
        self.A = self.A_orig[self.p, :][:, self.p].tocsr()

        # Build preconditioner
        self._setup()

    def _setup(self) -> None:
        """Build the multilevel ILU and low-rank corrections."""
        n = self.n
        nlev = self.nlev
        lev_ptr = self.lev_ptr
        A = self.A

        # Store level data
        self.levels: List[Dict[str, Any]] = []

        # Phase 1: ILU factorization on each level
        for levi in range(nlev - 1):
            n_s = lev_ptr[levi]
            n_e = lev_ptr[levi + 1]

            level = {}

            # Extract blocks
            # A_level = A[n_s:n, n_s:n]  # Full remaining matrix
            B = A[n_s:n_e, n_s:n_e]  # Interior block
            F = A[n_s:n_e, n_e:n]  # Upper-right coupling
            E = A[n_e:n, n_s:n_e]  # Lower-left coupling
            C = A[n_e:n, n_e:n]  # Schur complement region

            level["B"] = B.tocsr()
            level["F"] = F.tocsr()
            level["E"] = E.tocsr()
            level["C"] = C.tocsr()
            level["n_s"] = n_s
            level["n_e"] = n_e
            level["nB"] = n_e - n_s
            level["nC"] = n - n_e

            # ILU of B
            if self.ilu_type == "iluk":
                level["ilu_B"] = iluk(B, lfil=self.level_k)
            else:
                level["ilu_B"] = ilut(B, droptol=self.droptol, lfil=self.lfil)

            self.levels.append(level)

        # Last level: ILU of remaining block
        n_s = lev_ptr[nlev - 1]
        C_last = A[n_s:n, n_s:n]

        level_last = {}
        level_last["C"] = C_last.tocsr()
        level_last["n_s"] = n_s
        level_last["nC"] = n - n_s

        if self.ilu_type == "iluk":
            level_last["ilu_C"] = iluk(C_last, lfil=self.level_k)
        else:
            level_last["ilu_C"] = ilut(C_last, droptol=self.droptol, lfil=self.lfil)

        self.levels.append(level_last)

        # Phase 2: Build low-rank corrections (bottom-up)
        if self.rank_k > 0:
            for levi in range(nlev - 2, -1, -1):
                self._build_low_rank(levi)
        else:
            # No low-rank correction
            for levi in range(nlev - 1):
                level = self.levels[levi]
                nC = level["nC"]
                level["Z"] = np.zeros((nC, 0))
                level["G"] = np.zeros((0, 0))

    def _build_low_rank(self, levi: int) -> None:
        """Build low-rank correction for level levi."""
        level = self.levels[levi]
        nC = level["nC"]

        if nC == 0 or self.rank_k == 0:
            level["Z"] = np.zeros((nC, 0))
            level["G"] = np.zeros((0, 0))
            return

        rank_k = min(self.rank_k, nC)

        # Define the SCinv operator: x -> (I - S*C^{-1}) * x
        # Where S = C - E * B^{-1} * F is the exact Schur complement
        def SCinv(x):
            # y = x
            y = x.copy()

            # y1 = C^{-1} * x (solve with C using recursive solve)
            y1 = self._solve_C(x, levi + 1)

            # y = y - C * y1
            y = y - level["C"] @ y1

            # y1 = F * y1
            y1 = level["F"] @ y1

            # y1 = B^{-1} * y1
            y1 = level["ilu_B"].solve(y1)

            # y = y + E * y1
            y = y + level["E"] @ y1

            return y

        # Run Arnoldi to find eigenvalues of SCinv
        V, H, m, tits = arnoldi(
            SCinv,
            nC,
            neig=rank_k,
            neig_keep=rank_k,
            tol=self.arnoldi_tol,
            maxiter=self.arnoldi_maxiter,
        )

        if m == 0:
            level["Z"] = np.zeros((nC, 0))
            level["G"] = np.zeros((0, 0))
            return

        try:
            G = np.linalg.inv(np.eye(m) - H)
        except np.linalg.LinAlgError:
            warnings.warn(
                "Low-rank correction matrix (I - H) is singular; "
                "falling back to zero correction.",
                RuntimeWarning,
                stacklevel=2,
            )
            V = V[:, :0]
            G = H[:0, :0]

        level["Z"] = V  # Ritz vectors
        level["G"] = G  # Low-rank coefficient matrix

    def _solve_C(self, x: npt.NDArray[Any], levi: int) -> npt.NDArray[Any]:
        """
        Solve with C block at level levi (recursive).

        This is used during low-rank construction to approximate C^{-1}.
        """
        if levi >= self.nlev:
            return x

        level = self.levels[levi]

        if levi == self.nlev - 1:
            # Last level: direct ILU solve
            return level["ilu_C"].solve(x)
        else:
            # Recursive solve
            return self._solve_level(x, levi)

    def _solve_level(self, x: npt.NDArray[Any], levi: int) -> npt.NDArray[Any]:
        """
        Apply preconditioner solve at level levi.

        Implements the recursive GeMSLR solve:
        1. Split x into (xB, xC)
        2. zB = ILU(B)^{-1} * xB
        3. zC = xC - E * zB
        4. Apply the projected inverse on Z and the shift on its complement
        5. yC = solve_level(zC, levi+1)  (recursive)
        6. yB = zB - ILU(B)^{-1} * F * yC
        7. return (yB, yC)
        """
        if levi >= self.nlev:
            return x

        level = self.levels[levi]

        if levi == self.nlev - 1:
            # Last level: direct ILU solve
            return level["ilu_C"].solve(x)

        nB = level["nB"]

        # Split input
        xB = x[:nB]
        xC = x[nB:]

        # Solve with B
        zB = level["ilu_B"].solve(xB)

        # Update C part
        zC = xC - level["E"] @ zB

        # Apply low-rank correction
        Z = level["Z"]
        if Z.shape[1]:
            coefficients = Z.T @ zC
            corrected = Z @ (level["G"] @ coefficients)
            if Z.shape[1] < len(zC):
                omitted = zC - Z @ coefficients
                if self._schur_scale != 1:
                    omitted -= Z @ (Z.T @ omitted)
                corrected += self._schur_scale * omitted
        else:
            corrected = self._schur_scale * zC

        # Recursive solve with C
        yC = self._solve_level(corrected, levi + 1)

        # Back-substitute
        yB = zB - level["ilu_B"].solve(level["F"] @ yC)

        return np.concatenate([yB, yC])

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """
        Apply preconditioner: y = M^{-1} * b.

        Parameters
        ----------
        b : ndarray
            Input vector.

        Returns
        -------
        y : ndarray
            Preconditioned vector.
        """
        b = np.asarray(b).flatten()

        if len(b) != self.n:
            raise ValueError(f"Input size {len(b)} != matrix size {self.n}")

        # Apply permutation
        b_perm = b[self.p]

        # Solve in permuted space
        y_perm = self._solve_level(b_perm, 0)

        # Apply inverse permutation
        y = y_perm[self.p_inv]

        return y

    def __call__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """Make preconditioner callable for FGMRES compatibility."""
        return self.solve(b)

    def to_linear_operator(self) -> LinearOperator:
        """Convert to scipy LinearOperator."""
        return LinearOperator(
            shape=(self.n, self.n),
            matvec=self.solve,
            dtype=self.dtype
        )

    @property
    def nnz_ilu(self) -> int:
        """Total nonzeros in ILU factors."""
        total = 0
        for levi in range(self.nlev - 1):
            level = self.levels[levi]
            total += level["ilu_B"].nnz
        # Last level
        total += self.levels[-1]["ilu_C"].nnz
        return total

    @property
    def nnz_lowrank(self) -> int:
        """Total nonzeros in low-rank corrections."""
        total = 0
        for levi in range(self.nlev - 1):
            level = self.levels[levi]
            if "Z" in level:
                total += level["Z"].size + level["G"].size
        return total

    @property
    def nnz(self) -> int:
        """Total nonzeros in preconditioner."""
        return self.nnz_ilu + self.nnz_lowrank

    def fill_factor(self) -> float:
        """Compute fill factor relative to original matrix."""
        return self.nnz / self.A_orig.nnz

    def __repr__(self) -> str:
        s = f"GeMSLR(n={self.n}, nlev={self.nlev}"
        s += f", nnz_ilu={self.nnz_ilu}, nnz_lr={self.nnz_lowrank}"
        s += f", fill={self.fill_factor():.2f})"
        return s
