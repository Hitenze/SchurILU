# Measuring covariance evaluation

The SciPy engine evaluates small low-dimensional neighborhoods in batches.
Larger blocks use compiled pairwise distances. Per-coordinate length scales
use weighted distances or the standardized Euclidean metric on older SciPy
versions. The Gaussian value uses squared distances directly. Extreme scales,
very small coordinate differences in derivatives and general Matérn kernels
retain a scaled `hypot` path.

`local_blocks` takes integer rows of sample IDs. It handles repeated IDs and
the same point observed at different sample IDs. For built-in SciPy kernels
it sizes batches so the temporary pairwise arrays fit in a tile. Gathering a
single wide point set can still require `width * dimension` coordinate values.
The requested result itself always occupies `batch_size * width**2` values.

## Measuring neighborhood and matrix products

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/kernels.py --engine scipy --dim 2 --n 1024 --rhs 4 \
    --width 16 --batch-size 128 --block-size 256 --cross --fsai --repeats 9
python benchmarks/kernels.py --engine scipy --dim 24 --n 512 --ard --rhs 4 \
    --width 16 --batch-size 128 --block-size 256 --cross --fsai --repeats 9
```

`--ard` uses a different scale per coordinate. `--cross` measures the product
with the first half of the target rows and all sources. `--fsai` times factor
construction with a previously chosen nearest-predecessor pattern, counting
the center in `--width`. The standalone neighborhood measurement uses random
indices. `--engine both` also measures the optional Torch backend. Add
`--compile` to include Torch compilation and separate first-call timings.

The timings include Python dispatch and allocation. They vary with machine
load, neighbor width, precision and the kernel profile.

## Compare time to a verified solution

Use the same numerical preconditioner and right-hand sides when varying
the evaluator. This example builds a rank-32 Nyström factor once from
SciPy signal blocks and reuses it for all solvers in the run.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/kernels.py \
  --n 1024 --dim 2 --threads 4 --compile --solve --rank 32 --rhs 3 \
  --cache-bytes 8388608 --repeats 11 --solve-repeats 3 --output costs.json
```

The JSON separates evaluator setup, first product, median warm product,
preconditioner setup, cache construction and PCG times. PCG checks the
iteration status in every run. The first solve also reports its step count
and maximum relative residual against the original SciPy operator.
Omit `--rank` for unpreconditioned solves. Compare the full cost of
building and using the cache with the expected number of solves before
any parameter changes.

## Include native direct products

Install [PTSS](kernels-ptss-direct.md) separately and add `--ptss` to
append the uncompressed `use_h2=0` engine. For a comparison of SciPy
and PTSS alone use `--engine scipy --ptss`. The PTSS package itself
imports Torch. Run each thread count in a new process. Use `--output`
to keep the report separate from native diagnostics on standard output.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python benchmarks/kernels.py --threads 1 --compile --ptss --cross \
  --n 1024 --dim 2 --rhs 3 --solve --rank 32 --repeats 11 --solve-repeats 3 \
  --output direct.json
```

`--threads` configures Torch and the PTSS OpenMP request. The report
records environment variables for BLAS and OpenMP. PTSS controls its tile
size internally and takes a scalar length scale. The adapter evaluates
indexed neighborhoods with SciPy and has no dense cache, so the native
row omits neighborhood, FSAI and cache timings. PTSS runs last because it
can change OpenMP settings. The SciPy reference and shared preconditioner
are built before the engine timings. A fixed block size for Torch and
SciPy does not imply the same workspace or strategy in PTSS.
