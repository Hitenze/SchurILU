# Preconditioners over distributed rows

New after version 0.3.0. Each process factors a local matrix with any SchurILU
factorization. Three ways to combine the local factors are available for a
[distributed matrix](distributed.md).

```python
import schurilu as si
from schurilu import distributed as dist
from schurilu.utils import fd3d

full = fd3d(20, 20, 20)
rows = dist.RowLayout.from_global_size(full.shape[0])
A = dist.matrix(full[rows.rows], layout=rows)
b = rows.random(seed=1)

J = dist.block_jacobi(A, si.fsai0)
x, info = dist.pcg(A, b, M=J, tol=1e-8)

R = dist.ras(A, si.ilut, droptol=1e-3, lfil=50)
S = dist.schur(A, si.ilut, droptol=1e-3, lfil=50)
for M in (R, S):
    x, info = si.fgmres(A, b, M=M, tol=1e-8)
```

| Function | Local matrix | Exchange per solve | Krylov method |
|---|---|---|---|
| `block_jacobi(A, method)` | Diagonal block of the process | None | [`dist.pcg`](distributed-pcg.md) if the local solver is Hermitian positive definite, otherwise [`si.fgmres`](distributed-fgmres.md), or `si.fgmrez` for complex systems |
| `ras(A, method, overlap=1)` | Diagonal block and `overlap` layers of neighbouring rows | One | `si.fgmres` or `si.fgmrez` |
| `schur(A, method, inner=5, inner_tol=0)` | Diagonal block, interior unknowns first | One per inner step, and one more | `si.fgmres` or `si.fgmrez` |

`method` is `si.ilu0`, `iluk`, `ilut`, `ilutp`, `iluc`, `arms`, `GeMSLR`,
`superlu` or `fsai0`. All but `ilutp`, `iluc` and `superlu` also have a version in
`schurilu.parallel`, which uses the threads of each process. Any other keyword goes
to `method`. A function of your own receives a copy of the local CSR matrix, which it
may change, and returns an object with a `solve` method. On one process all three
equal `method(A)`.
If `A` is on a GPU, the function receives the local matrix there and the
vectors are tensors on that device. A Schur complement `S_i` arrives in the same
form.

The results have `solve(b)`, which takes the local rows of a vector or a block
and is collective, and `local`, the factors of the process. `shape` is global
and `layout` is the one of `A`. A solution has the shape of `b`. This includes
`(n_local, 1)`, where the factors themselves can return `(n_local,)`.
`dist.pcg` rejects `ras` and `schur`, because they are not symmetric.

## Restricted additive Schwarz

A layer consists of the rows that appear as columns in the rows already
present. The neighbours send these rows once, during the setup. A solve
collects the right-hand side on the overlap, solves with the local factors and
keeps the part that the process owns. `overlap=0` is block Jacobi. One layer
usually removes most of the extra iterations of block Jacobi.

## Schur complement

An unknown is an interface unknown if it is coupled to another process in
either direction. An interior unknown also joins the interface if its row or its
column has no entry left in `B_i` below, like some multipliers without a diagonal
entry. With the interior unknowns first, process `i` has

```text
A_i = [B_i F_i; E_i C_i],    S_i = C_i - E_i inv(B_i) F_i
```

and the interface unknowns of all processes solve `S_i y_i + sum_j E_ij y_j = g_i`,
where `E_ij` are entries of `A`. This system takes `inner` GMRES steps with the
local `S_i` as the preconditioner. Each process first divides its equations by about
the largest entry of its interface rows in `A`, so its coefficients can be much larger
than those of the others.
The result of GMRES depends nonlinearly on the right-hand side, so the outer method
must be flexible.

With a positive `inner_tol` the steps stop once the residual of all scaled equations
together falls by this factor. A process with small coefficients can dominate this
residual, and the other equations are then solved less accurately. If the coefficients
of the processes are of similar size, `inner_tol=1e-2` can save steps.
ParGeMSLR takes at most 5 steps. Its library has this tolerance by default, and the
`inputs` file of its parallel drivers sets `1e-12`. By default it does not scale the
equations.

`ilu0`, `iluk` and `ilut` form `S_i` by a partial factorization, and factor it
with the same method and options. Set `schur_method` to a function of `S_i` for
another choice. It needs a `method` with an `nB` argument:

```python
S = dist.schur(A, si.ilut, droptol=1e-3, schur_method=lambda C: si.iluk(C, 1))
```

The other methods factor both `B_i` and `A_i`. An inner step multiplies by `S_i`
with one solve with `B_i`. The interface part of a solve with `A_i` is a solve
with `S_i` and preconditions the step. The setup and a solve take up to twice as
long as with one factorization, so `ilu0`, `iluk` and `ilut` are cheaper.

`B_i` can be singular although `A_i` is not, for example in Stokes problems, where
the pressure inside a process is only determined up to a constant. The setup
therefore compares one solve with each block. If `B_i` cannot be factored or its solve
is much less accurate on any process, all processes multiply their equations by
`inv(S_i)` and use solves with `A_i` only. `ilu0`, `iluk`, `ilut` and your own partial
factorizations always need a regular `B_i`.

A method with an `nB` argument can also return its own partial factorization,
for example from a direct solver. It is called as `method(A_i, nB=nB, **options)`
with the number of interior unknowns and returns an object with

- `S` and `dtype`,
- `eliminate(b)`, which returns `(w, g)` with `g = b_C - E inv(B) b_B`,
- `back_substitute(w, y)`, which returns `[inv(B) (b_B - F y); y]`.

`w` only passes from one call to the other. The same method factors `S_i` or a
block without interface unknowns when it is called without `nB`.

## Choosing one

FGMRES(50) iterations to a relative residual of `1e-8` for a normally distributed `b`, with
`ilut(droptol=1e-2, lfil=20)` on 1, 2 and 4 processes. The rows are in their
original order and scaled by their largest entry, except for the grid. The grid
matrix is `fd3d(40, 40, 40)`, whose entries -1 at column minus row 1, -1, 40 and
-40 become -0.55, -1.45, -0.7 and -1.3.

| Matrix | One process | Block Jacobi | RAS | Schur |
|---|---|---|---|---|
| 40³ convection-diffusion | 18 | 28, 29 | 19, 20 | 18, 18 |
| af23560 | 34 | 63, 67 | 38, 43 | 38, 43 |
| sherman3 | 42 | 240, 449 | 72, 107 | 44, 47 |
| orsirr_1 | 30 | 228, 447 | 34, 43 | 59, 93 |

RAS costs little more than block Jacobi per iteration. On a 64³ grid with four
processes a Schur solve with five inner steps takes two to three times as long
as a RAS solve. With a few thousand unknowns the reductions of the inner steps
dominate, and the factor is about ten. Schur pays off when the coupling between
processes is strong. If it needs more iterations than RAS or does not converge,
try `inner=20`. If that does not help, the factors of `B_i` or `S_i` are poor, and RAS is
the better choice. This is common for saddle point problems with `ilu0`, `iluk` or
`ilut`.

A partition that keeps neighbours together helps all three: with
`schurilu.reordering.kway_partition` on four processes, sherman3 takes 102, 49
and 42 iterations.

## Errors

If the factorization or a solve fails on one process, every process raises the
same exception, which names the process. A result with NaN or Inf is an error
too. Factorization functions called with the distributed matrix itself, such as
`si.ilut(A)`, raise a `TypeError`.
