"""Owned dense near fields, skeleton couplings and nested basis sweeps."""
from __future__ import annotations

import numpy as np

from ._basis import NestedBasis
from ._exchange import Route


def _symmetric_part(A):
    # Add first to preserve subnormal entries. Only halve first where the
    # sum overflows, e.g. on a large but representable covariance diagonal.
    with np.errstate(over="ignore"):
        result = .5*(A + A.T)
    large = np.isinf(result)
    if large.any():
        result[large] = .5*A[large] + .5*A.T[large]
    return result


class Interactions:
    def __init__(self, basis, links, points, diagonal):
        self.team = basis.team
        self.links = links
        sources = (s for partners in links.values() for s in partners)
        self.route = Route(self.team, basis.tree.owners, sources)
        remote = self.route.pull(points)
        self.blocks: dict[tuple[int, int], np.ndarray] = {}
        self.nbytes = 0

        def evaluate():
            for t, partners in links.items():
                for s in partners:
                    X, Y = points[t], remote[s]
                    size = len(X)*len(Y)*8
                    basis.reserve(size)
                    self.nbytes += size
                    if diagonal and t == s:
                        block = basis.eval(X)
                    elif basis.eval.symmetric and s < t:
                        block = basis.eval(Y, X).T
                    else:
                        block = basis.eval(X, Y)
                    if diagonal and t == s and basis.eval.symmetric:
                        block = _symmetric_part(block)
                    if not np.isfinite(block).all():
                        raise FloatingPointError("nonfinite interaction block")
                    self.blocks[t, s] = block
        self.team.checked("hierarchy interaction blocks", evaluate)

    def apply(self, data, transpose, shift=0.):
        """``shift`` is added to the diagonal of the leaves, symmetric ones only."""
        if not transpose:
            remote = self.route.pull(data)

            def forward():
                out = {t:np.zeros_like(data[t]) for t in self.links}
                for (t, s), block in self.blocks.items():
                    if shift and t == s:
                        block = block.copy()
                        block.flat[::len(block)+1] += shift
                    out[t] += block @ remote[s]
                return out
            return self.team.checked("interaction product", forward)

        def backward():
            out: dict[int, np.ndarray] = {}
            for (t, s), block in self.blocks.items():
                term = block.T @ data[t]
                if s in out:
                    out[s] += term
                else:
                    out[s] = term
            return out
        res = self.route.push(self.team.checked("transposed interactions", backward))

        def complete():
            for t in self.links:
                if t not in res:
                    res[t] = np.zeros_like(data[t])
            return res
        return self.team.checked("transposed interactions", complete)


class Representation:
    """Store point blocks at leaves and interpolation matrices at owned nodes."""

    def __init__(self, K, storage, **options):
        N = NestedBasis(K, storage, **options)
        self.tree, self.team, self.bases = N.tree, N.team, N.bases
        leaves = {t:self.tree.X[self.tree.slice(t)] for t in self.tree.levels[-1]}
        self.near = Interactions(N, N.links.near, leaves, True)
        self.far = Interactions(N, N.links.far, N.skeletons, False)
        self.eval = N.eval
        self.symmetric = N.eval.symmetric
        self.shift = N.eval.shift
        self.sent = self.received = 0
        ranks = [b.rank for b in self.bases.values()]
        error = max([b.error for b in self.bases.values()] + [0.])
        caps = sum(int(b.capped) for b in self.bases.values())
        self.stats = dict(
            depth=self.tree.depth, total_leaves=self.tree.leaves,
            local_leaves=len(leaves), local_nodes=len(self.bases),
            local_tree_bytes=self.tree.nbytes, local_near_bytes=self.near.nbytes,
            local_coupling_bytes=self.far.nbytes, local_bytes=N.nbytes,
            local_basis_bytes=sum(b.transfer.nbytes for b in self.bases.values()),
            local_proxy_rows=N.peak_sample_rows, local_rank_max=max(ranks+[0]),
            ranks_by_level=tuple(tuple(self.bases[t].rank for t in level)
                                 for level in self.tree.levels),
            setup_sent_bytes=self.team.sent, setup_received_bytes=self.team.received,
            total_bytes=int(self.team.total(N.nbytes)),
            max_local_bytes=int(self.team.maximum(N.nbytes)),
            total_near_blocks=int(self.team.total(len(self.near.blocks))),
            total_coupling_blocks=int(self.team.total(len(self.far.blocks))),
            max_rank=int(self.team.maximum(max(ranks+[0]))),
            capped_nodes=int(self.team.total(caps)),
            resampled_nodes=int(self.team.total(len(N.refined))),
            largest_proxy_set=int(self.team.maximum(N.max_sample_size)),
            max_proxy_error=float(self.team.maximum(error)),
            dense_bytes=self.tree.n**2*K.dtype.itemsize)

    def _upward(self, leaves):
        tree = self.tree
        coeff: dict[int, np.ndarray] = {}
        for depth in range(tree.depth, -1, -1):
            child = tree.children[depth].pull(coeff) if depth < tree.depth else {}

            def project():
                for t in tree.levels[depth]:
                    x = leaves[t] if depth == tree.depth else np.vstack([child[2*t], child[2*t+1]])
                    coeff[t] = self.bases[t].transfer.T @ x
            self.team.checked("upward interpolation", project)
        return coeff

    def _downward(self, fields, leaves):
        tree = self.tree
        for depth, level in enumerate(tree.levels):
            def expand():
                values = {}
                for t in level:
                    basis = self.bases[t]
                    y = basis.transfer @ fields[t]
                    if depth == tree.depth:
                        leaves[t] += y
                    else:
                        values[2*t], values[2*t+1] = y[:basis.left], y[basis.left:]
                return values
            out = self.team.checked("downward interpolation", expand)
            if depth < tree.depth:
                incoming = tree.children[depth].push(out)
                for t, value in incoming.items():
                    fields[t] += value

    def product(self, B, transpose=False, shift=0.):
        team = self.team
        sent, received = team.sent, team.received
        X = self.tree.perm.pull(B)
        leaves = {t:X[self.tree.slice(t)] for t in self.tree.levels[-1]}
        coeff = self._upward(leaves)
        reverse = transpose and not self.symmetric
        fields = self.far.apply(coeff, reverse)
        result = self.near.apply(leaves, reverse, shift)
        self._downward(fields, result)

        def ordered():
            out = np.empty_like(X)
            for t, y in result.items():
                out[self.tree.slice(t)] = y
            return out
        Y = self.tree.perm.invert_permutation(self.team.checked("leaf rows", ordered))
        self.sent, self.received = team.sent-sent, team.received-received
        return Y
