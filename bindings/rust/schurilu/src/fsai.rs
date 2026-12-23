//! Factorized sparse approximate inverses.

use std::marker::PhantomData;
use std::ptr;

use schurilu_sys as sys;

use crate::csr::{AsCsr, CsrView};
use crate::error::{Error, check};
use crate::factor::{Handle, solve_with};
use crate::operator::Operator;
use crate::scalar::Scalar;

/// FSAI(0): a factorized sparse approximate inverse `M = L^H L` of a
/// Hermitian positive definite matrix, with `L` on the lower pattern of `A`.
///
/// `A` must be Hermitian to within `64 eps` relative to its diagonal. The
/// factorization verifies positive definiteness when the diagonal is positive
/// and `A` is strictly or irreducibly diagonally dominant. Other matrices are
/// rejected with [`ErrorKind::Unsupported`](crate::ErrorKind::Unsupported)
/// unless [`with_assume_positive_definite`](Self::with_assume_positive_definite)
/// is set: SchurILU's Python package settles them with LAPACK, which this
/// crate does not use.
///
/// ```
/// use schurilu::{CsrMatrix, Fsai0};
///
/// let a = CsrMatrix::from_triplets(3, 3, [
///     (0, 0, 4.0), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 4.0),
///     (1, 2, -1.0), (2, 1, -1.0), (2, 2, 4.0),
/// ])?;
/// let mut m = Fsai0::new().factor(&a)?;
/// let z = m.solve(&[1.0, 1.0, 1.0])?;
/// # Ok::<(), schurilu::Error>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct Fsai0 {
    assume_positive_definite: bool,
}

impl Fsai0 {
    /// FSAI(0) with the positive definiteness check.
    pub fn new() -> Self {
        Self::default()
    }

    /// Skip the positive definiteness check when `assume` is true. A local
    /// block that is not positive definite still fails.
    #[must_use]
    pub fn with_assume_positive_definite(mut self, assume: bool) -> Self {
        self.assume_positive_definite = assume;
        self
    }

    /// Factor `a`. The matrix must be square with finite values.
    pub fn factor<T: Scalar, A: AsCsr<T>>(&self, a: &A) -> Result<FsaiFactor<T>, Error> {
        let raw = a.as_csr().raw();
        let mut out = ptr::null_mut();
        // SAFETY: `raw` borrows `a` for the duration of the call.
        check(unsafe { sys::schurilu_fsai0(&raw, self.assume_positive_definite as i32, &mut out) })?;
        // SAFETY: the library returned a fresh handle with the matrix's dtype.
        let handle = unsafe { Handle::new::<T>(out)? };
        Ok(FsaiFactor { handle, solver: None, _scalar: PhantomData })
    }
}

/// The factor `L` of an FSAI(0) inverse `M = L^H L`.
pub struct FsaiFactor<T: Scalar> {
    handle: Handle,
    solver: Option<Operator<T>>,
    _scalar: PhantomData<T>,
}

// SAFETY: shared references only read the immutable factorization; the
// cached solver is reached only through `&mut self`.
unsafe impl<T: Scalar> Sync for FsaiFactor<T> {}

impl<T: Scalar> FsaiFactor<T> {
    /// The matrix order.
    pub fn n(&self) -> usize {
        self.handle.info.n as usize
    }

    /// Stored entries in `L`.
    pub fn nnz(&self) -> usize {
        self.handle.info.nnz as usize
    }

    /// The lower triangular factor `L`, including its diagonal.
    pub fn lower(&self) -> CsrView<'_, T, i64> {
        self.handle.part(sys::SCHURILU_PART_L).expect("FSAI has L")
    }

    /// The preconditioner `x = L^H (L b)` as a reusable operator.
    pub fn operator(&self) -> Result<Operator<T>, Error> {
        self.handle.operator()
    }

    /// The same preconditioner acting in another type `U`.
    pub fn operator_in<U: Scalar>(&self) -> Result<Operator<U>, Error> {
        self.handle.operator()
    }

    /// Apply the preconditioner to `b` and return the result.
    pub fn solve(&mut self, b: &[T]) -> Result<Vec<T>, Error> {
        let mut x = vec![T::default(); self.n()];
        self.solve_into(b, &mut x)?;
        Ok(x)
    }

    /// Apply the preconditioner to `b`, writing into `x`.
    pub fn solve_into(&mut self, b: &[T], x: &mut [T]) -> Result<(), Error> {
        solve_with(&self.handle, &mut self.solver, b, x)
    }
}

impl<T: Scalar> std::fmt::Debug for FsaiFactor<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FsaiFactor").field("n", &self.n()).field("nnz", &self.nnz()).finish()
    }
}
