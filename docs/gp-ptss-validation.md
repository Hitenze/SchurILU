# Comparing SchurILU and PTSS Gaussian processes

[gp_ptss.py](../benchmarks/gp_ptss.py) fits a regressor, a binary classifier
and a three-class classifier at the same fixed kernel parameters. It uses
16 training points and five prediction points, including one that repeats a
training coordinate. It checks the public [SchurILU GP](gp-regression.md)
and [PTSS](kernels-ptss-gp.md) interfaces with a real PTSS extension.

After [installing PTSS](kernels-ptss.md), run the following from the repository
root. The extension logs to stdout, so the script writes its JSON report to
stderr or a specified file.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/gp_ptss.py --output gaussian.json
python benchmarks/gp_ptss.py --kind matern52 --engine torch --output torch.json
mpiexec -n 2 python benchmarks/gp_ptss.py --mpi --output rows.json
```

SchurILU uses a full coordinate basis for log determinants, 16 Lanczos
steps and a PCG tolerance of `1e-11`. Select `SCHURILU_BACKEND=python` or
`cpp` for the local solver. Kernel evaluation supports `scipy` and `torch`
for Gaussian, Matérn 3/2 and 5/2. For general Matérn with `nu=1.8` use
`--kind matern --engine scipy`. In MPI mode SchurILU distributes both
training and test rows. Rank zero runs dense PTSS after the collective work.
This small comparison replicates the original inputs for the reference.

## Matching losses and gradients

For a raw triple `r = (-.43, .72, -.93)`, the physical parameters are
`softplus(r)` in length scale, amplitude and noise variance order. The
kernel is `f² kℓ + s I`. The PTSS raw Jacobian is `sigmoid(r)` below the
linear branch at 20. SchurILU's loss functions return physical gradients.

- GPR uses one triple. Divide the PTSS raw gradient by the Jacobian.
  Compare the observation variance with `include_noise=True`.
- GPC uses `alpha=.01` and uncentered Dirichlet targets in both libraries.
  Repeat one triple for all PTSS classes to match the shared SchurILU
  kernel. PTSS divides the loss and gradients by the training count `n`.
  Multiply the PTSS loss by `n`. The matching physical gradient is
  `n * raw_gradient.reshape(-1, 3).sum(axis=0) / sigmoid(r)`.
  Perturb all tied triples together for the finite-difference check.

## Comparing class probabilities

[SchurILU classification](gp-classification.md) integrates latent logits
and takes the label with highest integrated probability. PTSS samples the
logits with the additional observation variance `s` and selects the label
with highest posterior mean. The training label variances belong only in
the training systems. PTSS returns class means and probabilities without
a variance array.

The script checks the latent variance with separate dense solves. A
36-node Gauss–Hermite rule per class integrates the softmax with both
variance choices. It checks SchurILU's probabilities against the latent
reference and PTSS's 32,768 samples against the noisy reference. SchurILU
uses order 64 for binary quadrature and 8,192 antithetic pairs for three
classes. The tolerance is six times the estimated standard error or
quadrature difference, plus `2e-8` for numerical integration.

Monte Carlo errors can vary across platforms. The program fails if the
mapped absolute errors exceed `2e-9` or the PTSS raw finite-difference
gradient error exceeds `2e-7`.
