//! Classical incomplete LU factorizations: ILU(0), ILU(k) and ILUT.

use std::ptr;

use schurilu_sys as sys;

use crate::csr::AsCsr;
use crate::error::{Error, check};
use crate::factor::IluFactor;
use crate::scalar::Scalar;

fn leading_block(nb: Option<usize>) -> Result<i64, Error> {
    match nb {
        None => Ok(-1),
        Some(nb) => i64::try_from(nb).map_err(|_| Error::invalid("leading block too large")),
    }
}

fn limit(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// ILU(0): an incomplete factorization on the sparsity pattern of `A`.
///
/// ```
/// use schurilu::{CsrMatrix, Ilu0};
///
/// let a = CsrMatrix::from_triplets(2, 2, [(0, 0, 4.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 3.0)])?;
/// let mut m = Ilu0::new().factor(&a)?;
/// let x = m.solve(&[1.0, 2.0])?;
/// assert!((4.0 * x[0] + x[1] - 1.0_f64).abs() < 1e-14);
/// # Ok::<(), schurilu::Error>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct Ilu0 {
    nb: Option<usize>,
    modified: bool,
}

impl Ilu0 {
    /// A complete, unmodified ILU(0).
    pub fn new() -> Self {
        Self::default()
    }

    /// Eliminate only the first `nb` unknowns and keep the Schur complement.
    #[must_use]
    pub fn with_leading_block(mut self, nb: usize) -> Self {
        self.nb = Some(nb);
        self
    }

    /// Add dropped fill to the diagonal (modified ILU) when `modified` is true.
    #[must_use]
    pub fn with_modified(mut self, modified: bool) -> Self {
        self.modified = modified;
        self
    }

    /// Factor `a`. The matrix must be square with canonical rows and finite values.
    pub fn factor<T: Scalar, A: AsCsr<T>>(&self, a: &A) -> Result<IluFactor<T>, Error> {
        let raw = a.as_csr().raw();
        let mut out = ptr::null_mut();
        // SAFETY: `raw` borrows `a` for the duration of the call.
        check(unsafe { sys::schurilu_ilu0(&raw, leading_block(self.nb)?, self.modified as i32, &mut out) })?;
        // SAFETY: the library returned a fresh handle with the matrix's dtype.
        unsafe { IluFactor::from_raw(out) }
    }
}

/// ILU(k): an incomplete factorization that keeps fill up to level `k`.
#[derive(Debug, Clone)]
pub struct Iluk {
    nb: Option<usize>,
    levels: [usize; 3],
    modified: bool,
}

impl Default for Iluk {
    fn default() -> Self {
        Self { nb: None, levels: [1; 3], modified: false }
    }
}

impl Iluk {
    /// ILU(1).
    pub fn new() -> Self {
        Self::default()
    }

    /// Keep fill up to level `k` everywhere.
    #[must_use]
    pub fn with_level(mut self, k: usize) -> Self {
        self.levels = [k; 3];
        self
    }

    /// Separate fill levels for the leading block, the couplings and the
    /// Schur complement of a partial factorization.
    #[must_use]
    pub fn with_levels(mut self, block: usize, coupling: usize, schur: usize) -> Self {
        self.levels = [block, coupling, schur];
        self
    }

    /// Eliminate only the first `nb` unknowns and keep the Schur complement.
    #[must_use]
    pub fn with_leading_block(mut self, nb: usize) -> Self {
        self.nb = Some(nb);
        self
    }

    /// Add dropped fill to the diagonal (modified ILU) when `modified` is true.
    #[must_use]
    pub fn with_modified(mut self, modified: bool) -> Self {
        self.modified = modified;
        self
    }

    /// Factor `a`. The matrix must be square with canonical rows and finite values.
    pub fn factor<T: Scalar, A: AsCsr<T>>(&self, a: &A) -> Result<IluFactor<T>, Error> {
        let raw = a.as_csr().raw();
        let levels = self.levels.map(limit);
        let mut out = ptr::null_mut();
        // SAFETY: `raw` borrows `a` and `levels` holds three values.
        check(unsafe {
            sys::schurilu_iluk(&raw, leading_block(self.nb)?, levels.as_ptr(), self.modified as i32, &mut out)
        })?;
        // SAFETY: the library returned a fresh handle with the matrix's dtype.
        unsafe { IluFactor::from_raw(out) }
    }
}

/// How ILUT scales its drop tolerance in each row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RowScale {
    /// The mean magnitude of the row's stored entries (default).
    #[default]
    Mean,
    /// The 2-norm of the row, the convention of SchurILU 0.1.
    L2,
}

/// Which lower-triangle values ILUT compares to the threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DropLower {
    /// The multipliers, after division by the pivot.
    Multiplier,
    /// The coefficients before division, so the decision is scale invariant (default).
    #[default]
    Coefficient,
}

/// ILUT: threshold dropping with a limit on the entries kept per row.
///
/// ```
/// use schurilu::{CsrMatrix, Ilut};
///
/// let a = CsrMatrix::from_triplets(3, 3, [
///     (0, 0, 4.0), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 4.0),
///     (1, 2, -1.0), (2, 1, -1.0), (2, 2, 4.0),
/// ])?;
/// let m = Ilut::new().with_droptol(1e-3).with_lfil(10).factor(&a)?;
/// assert_eq!(m.pivots_replaced(), 0);
/// # Ok::<(), schurilu::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Ilut {
    nb: Option<usize>,
    droptol: [f64; 3],
    lfil: [usize; 3],
    modified: bool,
    drop_fill: bool,
    drop_row: bool,
    row_scale: RowScale,
    drop_lower: DropLower,
}

impl Default for Ilut {
    fn default() -> Self {
        Self {
            nb: None,
            droptol: [1e-2; 3],
            lfil: [100; 3],
            modified: false,
            drop_fill: true,
            drop_row: true,
            row_scale: RowScale::Mean,
            drop_lower: DropLower::Coefficient,
        }
    }
}

impl Ilut {
    /// ILUT with drop tolerance `1e-2` and at most 100 entries per row.
    pub fn new() -> Self {
        Self::default()
    }

    /// Use the drop tolerance `tol` everywhere.
    #[must_use]
    pub fn with_droptol(mut self, tol: f64) -> Self {
        self.droptol = [tol; 3];
        self
    }

    /// Separate drop tolerances for the leading block, the couplings and the
    /// Schur complement of a partial factorization.
    #[must_use]
    pub fn with_droptols(mut self, block: f64, coupling: f64, schur: f64) -> Self {
        self.droptol = [block, coupling, schur];
        self
    }

    /// Keep at most `lfil` entries per row everywhere.
    #[must_use]
    pub fn with_lfil(mut self, lfil: usize) -> Self {
        self.lfil = [lfil; 3];
        self
    }

    /// Separate fill limits for the leading block, the couplings and the
    /// Schur complement.
    #[must_use]
    pub fn with_lfils(mut self, block: usize, coupling: usize, schur: usize) -> Self {
        self.lfil = [block, coupling, schur];
        self
    }

    /// Eliminate only the first `nb` unknowns and keep the Schur complement.
    #[must_use]
    pub fn with_leading_block(mut self, nb: usize) -> Self {
        self.nb = Some(nb);
        self
    }

    /// Add dropped fill to the diagonal (modified ILU) when `modified` is true.
    #[must_use]
    pub fn with_modified(mut self, modified: bool) -> Self {
        self.modified = modified;
        self
    }

    /// Drop small fill as it is created (default true). When false, small
    /// fill contributes to later updates before the row is filtered.
    #[must_use]
    pub fn with_drop_fill(mut self, drop_fill: bool) -> Self {
        self.drop_fill = drop_fill;
        self
    }

    /// Filter each completed row (default true). When false, the threshold
    /// only screens new fill, as in hypre.
    #[must_use]
    pub fn with_drop_row(mut self, drop_row: bool) -> Self {
        self.drop_row = drop_row;
        self
    }

    /// How the threshold scales with each row.
    #[must_use]
    pub fn with_row_scale(mut self, scale: RowScale) -> Self {
        self.row_scale = scale;
        self
    }

    /// Which lower-triangle values meet the threshold.
    #[must_use]
    pub fn with_drop_lower(mut self, rule: DropLower) -> Self {
        self.drop_lower = rule;
        self
    }

    /// Factor `a`. The matrix must be square with canonical rows and finite values.
    pub fn factor<T: Scalar, A: AsCsr<T>>(&self, a: &A) -> Result<IluFactor<T>, Error> {
        let raw = a.as_csr().raw();
        let options = sys::schurilu_ilut_options {
            nb: leading_block(self.nb)?,
            droptol: self.droptol,
            lfil: self.lfil.map(limit),
            modified: self.modified as i32,
            drop_fill: self.drop_fill as i32,
            drop_row: self.drop_row as i32,
            row_scale: match self.row_scale {
                RowScale::Mean => sys::SCHURILU_ROW_SCALE_MEAN,
                RowScale::L2 => sys::SCHURILU_ROW_SCALE_L2,
            },
            drop_lower: match self.drop_lower {
                DropLower::Multiplier => sys::SCHURILU_DROP_LOWER_MULTIPLIER,
                DropLower::Coefficient => sys::SCHURILU_DROP_LOWER_COEFFICIENT,
            },
            reserved: 0,
        };
        let mut out = ptr::null_mut();
        // SAFETY: `raw` borrows `a` for the duration of the call.
        check(unsafe { sys::schurilu_ilut(&raw, &options, &mut out) })?;
        // SAFETY: the library returned a fresh handle with the matrix's dtype.
        unsafe { IluFactor::from_raw(out) }
    }
}

/// The dropping rule of Crout ILU, as `drop` in `schurilu.iluc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum IlucDrop {
    /// Compare entries with the drop tolerance times the pivot's magnitude
    /// (rule `0`, alias `"itsol"`; default).
    #[default]
    Standard,
    /// Compare entries with the drop tolerance times the 2-norm of the
    /// original row or column (`"matlab"`). With unlimited fill this is
    /// MATLAB's Crout ILU.
    Matlab,
    /// Thresholds from the average magnitude of the current row and column
    /// (rule `1`).
    Average,
    /// Thresholds scaled by running estimates of the inverse factors' norms
    /// (rule `2`).
    InverseNorm,
    /// Inverse norm estimates whose entries are chosen as `+1` or `-1` to
    /// make the estimate grow (rule `3`).
    InverseNormSign,
    /// Inverse norm estimates with a greedy choice that looks at the whole
    /// current row or column (rule `4`).
    InverseNormGreedy,
}

/// Crout ILU with threshold dropping, computed in double precision.
///
/// Single precision inputs are factored in double precision and the factors
/// rounded back, as SchurILU's Python package does.
#[derive(Debug, Clone)]
pub struct Iluc {
    droptol: f64,
    lfil: Option<usize>,
    drop: IlucDrop,
    symmetrize_pattern: bool,
}

impl Default for Iluc {
    fn default() -> Self {
        Self { droptol: 1e-2, lfil: Some(100), drop: IlucDrop::Standard, symmetrize_pattern: false }
    }
}

impl Iluc {
    /// Crout ILU with drop tolerance `1e-2` and at most 100 entries per row.
    pub fn new() -> Self {
        Self::default()
    }

    /// The drop tolerance.
    #[must_use]
    pub fn with_droptol(mut self, tol: f64) -> Self {
        self.droptol = tol;
        self
    }

    /// Keep at most `lfil` entries per row and column of the factors.
    #[must_use]
    pub fn with_lfil(mut self, lfil: usize) -> Self {
        self.lfil = Some(lfil);
        self
    }

    /// Keep any number of entries.
    #[must_use]
    pub fn with_unlimited_fill(mut self) -> Self {
        self.lfil = None;
        self
    }

    /// The dropping rule.
    #[must_use]
    pub fn with_drop(mut self, rule: IlucDrop) -> Self {
        self.drop = rule;
        self
    }

    /// Factor on the pattern of `A + A^T` by adding explicit zeros.
    #[must_use]
    pub fn with_symmetrized_pattern(mut self, on: bool) -> Self {
        self.symmetrize_pattern = on;
        self
    }

    /// Factor `a`. The matrix must be square with canonical rows and finite values.
    pub fn factor<T: Scalar, A: AsCsr<T>>(&self, a: &A) -> Result<IluFactor<T>, Error> {
        let raw = a.as_csr().raw();
        let drop = match self.drop {
            IlucDrop::Standard => sys::SCHURILU_ILUC_DROP_STANDARD,
            IlucDrop::Matlab => sys::SCHURILU_ILUC_DROP_MATLAB,
            IlucDrop::Average => sys::SCHURILU_ILUC_DROP_AVERAGE,
            IlucDrop::InverseNorm => sys::SCHURILU_ILUC_DROP_INVNORM,
            IlucDrop::InverseNormSign => sys::SCHURILU_ILUC_DROP_INVNORM_SIGN,
            IlucDrop::InverseNormGreedy => sys::SCHURILU_ILUC_DROP_INVNORM_GREEDY,
        };
        let lfil = self.lfil.map_or(-1, limit);
        let mut out = ptr::null_mut();
        // SAFETY: `raw` borrows `a` for the duration of the call.
        check(unsafe {
            sys::schurilu_iluc(&raw, self.droptol, lfil, drop, self.symmetrize_pattern as i32, &mut out)
        })?;
        // SAFETY: the library returned a fresh handle with the matrix's dtype.
        unsafe { IluFactor::from_raw(out) }
    }
}

/// ILUT with column pivoting (ILUTP), from ITSOL.
///
/// Requires the `itsol` feature; see the crate documentation for its license.
#[cfg(feature = "itsol")]
#[derive(Debug, Clone)]
pub struct Ilutp {
    options: sys::schurilu_ilutp_options,
}

#[cfg(feature = "itsol")]
impl Default for Ilutp {
    fn default() -> Self {
        let mut options = sys::schurilu_ilutp_options::default();
        // SAFETY: the library fills a plain struct.
        unsafe { sys::schurilu_ilutp_options_init(&mut options) };
        Self { options }
    }
}

#[cfg(feature = "itsol")]
impl Ilutp {
    /// ILUTP with drop tolerance `1e-2`, 100 entries per row and pivoting
    /// tolerance `0.1`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Use the drop tolerance `tol` for both factors.
    #[must_use]
    pub fn with_droptol(mut self, tol: f64) -> Self {
        self.options.droptol = [tol; 2];
        self
    }

    /// Separate drop tolerances for `L` and `U`.
    #[must_use]
    pub fn with_droptols(mut self, lower: f64, upper: f64) -> Self {
        self.options.droptol = [lower, upper];
        self
    }

    /// Keep at most `lfil` entries per row of each factor.
    #[must_use]
    pub fn with_lfil(mut self, lfil: usize) -> Self {
        self.options.lfil = [limit(lfil); 2];
        self
    }

    /// Separate fill limits for `L` and `U`.
    #[must_use]
    pub fn with_lfils(mut self, lower: usize, upper: usize) -> Self {
        self.options.lfil = [limit(lower), limit(upper)];
        self
    }

    /// Swap columns when the diagonal is smaller than `permtol` times the
    /// largest candidate; 0 disables pivoting.
    #[must_use]
    pub fn with_permtol(mut self, permtol: f64) -> Self {
        self.options.permtol = permtol;
        self
    }

    /// Search only the first `mband` columns of each row for a pivot.
    #[must_use]
    pub fn with_mband(mut self, mband: usize) -> Self {
        self.options.mband = limit(mband);
        self
    }

    /// Factor `a`. The matrix must be square with canonical rows and finite values.
    pub fn factor<T: Scalar, A: AsCsr<T>>(&self, a: &A) -> Result<IluFactor<T>, Error> {
        let raw = a.as_csr().raw();
        let mut out = ptr::null_mut();
        // SAFETY: `raw` borrows `a` for the duration of the call.
        check(unsafe { sys::schurilu_ilutp(&raw, &self.options, &mut out) })?;
        // SAFETY: the library returned a fresh handle with the matrix's dtype.
        unsafe { IluFactor::from_raw(out) }
    }
}
