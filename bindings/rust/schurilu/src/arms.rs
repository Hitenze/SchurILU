//! ARMS, the algebraic recursive multilevel solver of ITSOL.

use std::marker::PhantomData;
use std::ptr;

use schurilu_sys as sys;

use crate::csr::AsCsr;
use crate::error::{Error, check};
use crate::factor::Handle;
use crate::operator::Operator;
use crate::scalar::Scalar;

/// ARMS (ITSOL variant): a multilevel reduction by diagonally dominant
/// independent sets, with ILUT or ILUTP on the last level.
///
/// The seven drop tolerances and fill limits apply, in order, to `L`, `U`,
/// `L^{-1} F`, `E U^{-1}`, the Schur complement, and the last level's `L`
/// and `U`. The preconditioner applies in double precision (`f64` or
/// [`Complex64`](crate::Complex64)), as in SchurILU's Python package.
///
/// Requires the `itsol` feature; see the crate documentation for its license.
#[derive(Debug, Clone)]
pub struct Arms {
    options: sys::schurilu_arms_options,
}

impl Default for Arms {
    fn default() -> Self {
        let mut options = sys::schurilu_arms_options::default();
        // SAFETY: the library fills a plain struct.
        unsafe { sys::schurilu_arms_options_init(&mut options) };
        Self { options }
    }
}

impl Arms {
    /// ARMS with the defaults of `schurilu.arms`.
    pub fn new() -> Self {
        Self::default()
    }

    /// At most `nlev` reduction levels (default 10).
    #[must_use]
    pub fn with_levels(mut self, nlev: usize) -> Self {
        self.options.nlev = i64::try_from(nlev).unwrap_or(i64::MAX);
        self
    }

    /// One drop tolerance for every stage.
    #[must_use]
    pub fn with_droptol(mut self, tol: f64) -> Self {
        self.options.droptol = [tol; 7];
        self
    }

    /// The seven drop tolerances.
    #[must_use]
    pub fn with_droptols(mut self, tols: [f64; 7]) -> Self {
        self.options.droptol = tols;
        self
    }

    /// One fill limit for every stage. The default is `50 * max(nnz / n, 1)`.
    #[must_use]
    pub fn with_lfil(mut self, lfil: usize) -> Self {
        self.options.lfil = [i64::try_from(lfil).unwrap_or(i64::MAX); 7];
        self
    }

    /// The seven fill limits.
    #[must_use]
    pub fn with_lfils(mut self, lfil: [usize; 7]) -> Self {
        self.options.lfil = lfil.map(|v| i64::try_from(v).unwrap_or(i64::MAX));
        self
    }

    /// The diagonal dominance threshold of the independent set ordering, in
    /// `[0, 1]` (default 0.7).
    #[must_use]
    pub fn with_tol_dd(mut self, tol: f64) -> Self {
        self.options.tol_dd = tol;
        self
    }

    /// Stop reducing once the remaining matrix has at most `bsize` rows
    /// (default 30).
    #[must_use]
    pub fn with_block_size(mut self, bsize: usize) -> Self {
        self.options.bsize = i64::try_from(bsize).unwrap_or(i64::MAX);
        self
    }

    /// The last level's column pivoting tolerance, in `(0, 1]` (default 0.99).
    #[must_use]
    pub fn with_permtol(mut self, permtol: f64) -> Self {
        self.options.permtol = permtol;
        self
    }

    /// Scale rows and columns at each level (default true).
    #[must_use]
    pub fn with_scaling(mut self, on: bool) -> Self {
        self.options.scale = on as i32;
        self
    }

    /// Reorder the last level too (default true).
    #[must_use]
    pub fn with_last_ordering(mut self, on: bool) -> Self {
        self.options.last_ordering = on as i32;
        self
    }

    /// Factor the last level with ILUTP rather than ILUT (default true).
    #[must_use]
    pub fn with_last_pivoting(mut self, on: bool) -> Self {
        self.options.last_pivot = on as i32;
        self
    }

    /// Scan the ordering candidates in MATLAB's order rather than ITSOL's C
    /// order (default false).
    #[must_use]
    pub fn with_matlab_scan(mut self, on: bool) -> Self {
        self.options.pq_scan_c = (!on) as i32;
        self
    }

    /// Factor `a`. Explicit zeros are dropped; every row must keep an entry.
    pub fn factor<T: Scalar, A: AsCsr<T>>(&self, a: &A) -> Result<ArmsFactor<T>, Error> {
        let raw = a.as_csr().raw();
        let mut out = ptr::null_mut();
        // SAFETY: `raw` borrows `a` for the duration of the call.
        check(unsafe { sys::schurilu_arms(&raw, &self.options, &mut out) })?;
        // SAFETY: the library returned a fresh handle with the matrix's dtype.
        let handle = unsafe { Handle::new::<T>(out)? };
        Ok(ArmsFactor { handle, solver: None, _scalar: PhantomData })
    }
}

/// An ARMS preconditioner.
pub struct ArmsFactor<T: Scalar> {
    handle: Handle,
    solver: Option<Operator<T::Wide>>,
    _scalar: PhantomData<T>,
}

// SAFETY: shared references only read the immutable factorization; the
// cached solver is reached only through `&mut self`.
unsafe impl<T: Scalar> Sync for ArmsFactor<T> {}

impl<T: Scalar> ArmsFactor<T> {
    /// The matrix order.
    pub fn n(&self) -> usize {
        self.handle.info.n as usize
    }

    /// The number of reduction levels before the last one.
    pub fn levels(&self) -> usize {
        self.handle.info.levels as usize
    }

    /// Stored entries in all levels, as the Python package counts them.
    pub fn nnz(&self) -> usize {
        self.handle.info.nnz as usize
    }

    /// Column interchanges on the last level.
    pub fn column_swaps(&self) -> usize {
        self.handle.info.column_swaps as usize
    }

    /// The preconditioner as a reusable operator in double precision.
    ///
    /// To precondition a single-precision Krylov solve as the Python package
    /// does, convert it with [`Operator::to_type`]: the factors are then
    /// rounded to the working type.
    pub fn operator(&self) -> Result<Operator<T::Wide>, Error> {
        self.handle.operator()
    }

    /// Apply the preconditioner to `b` (in double precision) and return the result.
    pub fn solve(&mut self, b: &[T::Wide]) -> Result<Vec<T::Wide>, Error> {
        let mut x = vec![T::Wide::default(); self.n()];
        self.solve_into(b, &mut x)?;
        Ok(x)
    }

    /// Apply the preconditioner to `b`, writing into `x`.
    pub fn solve_into(&mut self, b: &[T::Wide], x: &mut [T::Wide]) -> Result<(), Error> {
        crate::factor::solve_with(&self.handle, &mut self.solver, b, x)
    }
}

impl<T: Scalar> std::fmt::Debug for ArmsFactor<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArmsFactor")
            .field("n", &self.n())
            .field("levels", &self.levels())
            .field("nnz", &self.nnz())
            .finish()
    }
}
