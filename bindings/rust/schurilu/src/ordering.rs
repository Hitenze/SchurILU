//! Fill-reducing orderings, pivoting permutations and graph partitions.
//!
//! Permutations are new-to-old: row `i` of the reordered matrix is row
//! `perm[i]` of the original. The graph functions use only the pattern of
//! the matrix, made symmetric without its diagonal.

use schurilu_sys as sys;

use crate::csr::AsCsr;
use crate::error::{Error, check};
use crate::scalar::Scalar;

fn square<T: Scalar, A: AsCsr<T>>(a: &A) -> Result<(sys::schurilu_csr, usize), Error> {
    let view = a.as_csr();
    if view.nrows() != view.ncols() {
        return Err(Error::invalid(format!(
            "matrix must be square, got {} x {}",
            view.nrows(),
            view.ncols()
        )));
    }
    Ok((view.raw(), view.nrows()))
}

fn permutation(n: usize, f: impl FnOnce(*mut i64) -> sys::schurilu_status) -> Result<Vec<i64>, Error> {
    let mut perm = vec![0i64; n];
    check(f(perm.as_mut_ptr()))?;
    Ok(perm)
}

/// Reverse Cuthill-McKee ordering, as `schurilu.rcm`.
///
/// ```
/// use schurilu::{CsrMatrix, ordering};
///
/// let a = CsrMatrix::from_triplets(3, 3, vec![(0, 0, 1.0), (0, 2, 1.0), (1, 1, 1.0), (2, 2, 1.0)])?;
/// let perm = ordering::rcm(&a)?;
/// assert_eq!(perm.len(), 3);
/// # Ok::<(), schurilu::Error>(())
/// ```
pub fn rcm<T: Scalar, A: AsCsr<T>>(a: &A) -> Result<Vec<i64>, Error> {
    let (raw, n) = square(a)?;
    // SAFETY: raw borrows a's arrays for the call; perm has room for n.
    permutation(n, |perm| unsafe { sys::schurilu_order_rcm(&raw, perm) })
}

/// Approximate minimum degree ordering, as `schurilu.amd`.
///
/// Rows denser than `max(16, dense * sqrt(n))` are ordered last; the
/// Python default for `dense` is 10.
pub fn amd<T: Scalar, A: AsCsr<T>>(a: &A, dense: f64) -> Result<Vec<i64>, Error> {
    let (raw, n) = square(a)?;
    // SAFETY: as in rcm.
    permutation(n, |perm| unsafe { sys::schurilu_order_amd(&raw, dense, perm) })
}

/// Nested dissection ordering, as `schurilu.nested_dissection`. Subgraphs
/// of at most `leaf_size` vertices (Python's default 256) are ordered by
/// minimum degree.
pub fn nested_dissection<T: Scalar, A: AsCsr<T>>(a: &A, leaf_size: usize) -> Result<Vec<i64>, Error> {
    let (raw, n) = square(a)?;
    let leaf = i64::try_from(leaf_size).unwrap_or(i64::MAX);
    // SAFETY: as in rcm.
    permutation(n, |perm| unsafe { sys::schurilu_order_nd(&raw, leaf, perm) })
}

/// Row and column permutations from [`Ddpq`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DdpqOrder {
    /// New-to-old row permutation.
    pub rows: Vec<i64>,
    /// New-to-old column permutation.
    pub cols: Vec<i64>,
    /// Size of the leading block whose pivots pass the dominance test.
    pub leading_block: usize,
}

/// Diagonally dominant pivoting permutations, as `schurilu.ddpq`.
#[derive(Debug, Clone, Copy)]
pub struct Ddpq {
    tol: f64,
    scan_c: bool,
}

impl Default for Ddpq {
    fn default() -> Self {
        Ddpq { tol: 0.1, scan_c: false }
    }
}

impl Ddpq {
    /// Tolerance 0.1 and the "matlab" row scan, the Python defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Rows whose dominance ratio is at least `tol` times the best one are
    /// candidates (`0 <= tol <= 1`).
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Scan each row starting from its pivot (`scan="c"`) instead of in
    /// stored order (`scan="matlab"`).
    pub fn with_c_scan(mut self, c_scan: bool) -> Self {
        self.scan_c = c_scan;
        self
    }

    /// Compute the permutations of a square matrix.
    pub fn compute<T: Scalar, A: AsCsr<T>>(&self, a: &A) -> Result<DdpqOrder, Error> {
        let (raw, n) = square(a)?;
        let (mut rows, mut cols, mut nb) = (vec![0i64; n], vec![0i64; n], 0i64);
        // SAFETY: raw borrows a's arrays; rows and cols have room for n.
        check(unsafe {
            sys::schurilu_ddpq(&raw, self.tol, self.scan_c.into(), rows.as_mut_ptr(), cols.as_mut_ptr(), &mut nb)
        })?;
        Ok(DdpqOrder { rows, cols, leading_block: nb as usize })
    }
}

/// Partitioning algorithm for [`Partitioner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PartitionMethod {
    /// Recursive bisection for fewer than 8 parts, otherwise direct k-way.
    #[default]
    Auto,
    /// Direct multilevel k-way partitioning.
    KWay,
    /// Recursive bisection.
    Recursive,
}

/// A multilevel ordering from [`Partitioner::multilevel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultilevelOrder {
    /// New-to-old permutation.
    pub perm: Vec<i64>,
    /// Offsets of the levels in `perm`: level `l` is
    /// `perm[level_ptr[l]..level_ptr[l + 1]]`.
    pub level_ptr: Vec<i64>,
    /// Offsets of the domains of the levels that have a separator.
    pub domain_ptr: Vec<i64>,
}

impl MultilevelOrder {
    /// Number of levels.
    pub fn levels(&self) -> usize {
        self.level_ptr.len() - 1
    }
}

/// Graph partitioning, as `schurilu.kway_partition` and
/// `schurilu.multilevel_partition_kway`.
#[derive(Debug, Clone, Copy)]
pub struct Partitioner {
    options: sys::schurilu_partition_options,
}

impl Default for Partitioner {
    fn default() -> Self {
        let mut options = std::mem::MaybeUninit::uninit();
        // SAFETY: the library fills every field.
        unsafe { sys::schurilu_partition_options_init(options.as_mut_ptr()) };
        // SAFETY: initialized above.
        Partitioner { options: unsafe { options.assume_init() } }
    }
}

impl Partitioner {
    /// The Python defaults: automatic method, imbalance 30/1000, 10
    /// refinement passes, one trial, seed 0.
    pub fn new() -> Self {
        Self::default()
    }

    /// Partitioning algorithm.
    pub fn with_method(mut self, method: PartitionMethod) -> Self {
        self.options.method = match method {
            PartitionMethod::Auto => sys::SCHURILU_PARTITION_AUTO,
            PartitionMethod::KWay => sys::SCHURILU_PARTITION_KWAY,
            PartitionMethod::Recursive => sys::SCHURILU_PARTITION_RECURSIVE,
        };
        self
    }

    /// Allowed part-size imbalance in thousandths (default 30).
    pub fn with_ufactor(mut self, ufactor: f64) -> Self {
        self.options.ufactor = ufactor;
        self
    }

    /// Refinement passes per level (default 10).
    pub fn with_refinement_passes(mut self, passes: usize) -> Self {
        self.options.niter = i64::try_from(passes).unwrap_or(i64::MAX);
        self
    }

    /// Independent trials; the smallest cut is kept (default 1).
    pub fn with_trials(mut self, trials: usize) -> Self {
        self.options.ncuts = i64::try_from(trials).unwrap_or(i64::MAX);
        self
    }

    /// Random seed (default 0).
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.options.seed = seed;
        self
    }

    /// Make every part connected (default false).
    pub fn with_contiguous(mut self, contiguous: bool) -> Self {
        self.options.contig = contiguous.into();
        self
    }

    /// Partition the graph of `a` into `k` parts; returns a label in
    /// `0..k` for each vertex.
    pub fn kway<T: Scalar, A: AsCsr<T>>(&self, a: &A, k: usize) -> Result<Vec<i64>, Error> {
        let (raw, n) = square(a)?;
        let k = i64::try_from(k).unwrap_or(i64::MAX);
        // SAFETY: as in rcm.
        permutation(n, |part| unsafe { sys::schurilu_kway_partition(&raw, k, &self.options, part) })
    }

    /// Order the graph of `a` in up to `levels` levels by repeated `k`-way
    /// partitioning; separators smaller than `min_separator` end the
    /// recursion (Python's defaults: 2 levels, k = 4, minimum 16).
    pub fn multilevel<T: Scalar, A: AsCsr<T>>(
        &self,
        a: &A,
        levels: usize,
        k: usize,
        min_separator: usize,
    ) -> Result<MultilevelOrder, Error> {
        let (raw, n) = square(a)?;
        if levels < 1 || k < 2 {
            return Err(Error::invalid("need levels >= 1 and k >= 2"));
        }
        // Each level but the last removes at least one vertex, so more than
        // n + 1 levels cannot occur; the result is the same.
        let levels = levels.min(n + 1);
        let domains = (levels - 1)
            .checked_mul(k)
            .and_then(|d| d.checked_add(1))
            .ok_or_else(|| Error::invalid("levels * k is too large"))?;
        let mut perm = vec![0i64; n];
        let mut level_ptr = vec![0i64; levels + 1];
        let mut domain_ptr = vec![0i64; domains];
        let (mut nlev, mut ndom) = (0i64, 0i64);
        let to_i64 = |v: usize| i64::try_from(v).unwrap_or(i64::MAX);
        // SAFETY: raw borrows a's arrays; the outputs have the documented room.
        check(unsafe {
            sys::schurilu_multilevel_kway(
                &raw,
                to_i64(levels),
                to_i64(k),
                to_i64(min_separator),
                &self.options,
                perm.as_mut_ptr(),
                level_ptr.as_mut_ptr(),
                &mut nlev,
                domain_ptr.as_mut_ptr(),
                &mut ndom,
            )
        })?;
        level_ptr.truncate(nlev as usize + 1);
        domain_ptr.truncate(ndom as usize);
        Ok(MultilevelOrder { perm, level_ptr, domain_ptr })
    }
}
