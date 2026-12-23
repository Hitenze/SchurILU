//! Incomplete factorizations computed by the kernels.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::{self, NonNull};

use schurilu_sys as sys;

use crate::csr::CsrView;
use crate::error::{Error, check};
use crate::operator::Operator;
use crate::scalar::Scalar;

/// An owned factorization handle and its summary.
pub(crate) struct Handle {
    raw: NonNull<sys::schurilu_factor>,
    pub(crate) info: sys::schurilu_factor_info,
}

// SAFETY: a factorization is immutable once computed and the C library allows
// concurrent reads of one handle.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl Handle {
    /// Take ownership of a handle, checking that its dtype is `T`.
    ///
    /// # Safety
    /// `raw` must be a valid factorization handle not owned elsewhere.
    pub(crate) unsafe fn new<T: Scalar>(raw: *mut sys::schurilu_factor) -> Result<Self, Error> {
        let raw = NonNull::new(raw).ok_or_else(|| Error::invalid("null factorization"))?;
        let mut info = sys::schurilu_factor_info::default();
        // SAFETY: `raw` is valid by the caller's contract.
        let status = unsafe { sys::schurilu_factor_get_info(raw.as_ptr(), &mut info) };
        let handle = Self { raw, info };
        check(status)?;
        debug_assert_eq!(handle.info.dtype, T::DTYPE);
        Ok(handle)
    }

    pub(crate) fn as_ptr(&self) -> *const sys::schurilu_factor {
        self.raw.as_ptr()
    }

    /// Borrow one CSR block, `None` if the factorization has no such block.
    pub(crate) fn part<T: Scalar>(&self, which: sys::schurilu_part) -> Option<CsrView<'_, T, i64>> {
        let mut view = sys::schurilu_csr {
            nrows: 0,
            ncols: 0,
            itype: 0,
            dtype: 0,
            indptr: ptr::null(),
            indices: ptr::null(),
            data: ptr::null(),
        };
        // SAFETY: the handle is valid; a failure only means the part is absent.
        if unsafe { sys::schurilu_factor_get_csr(self.as_ptr(), which, &mut view) } != sys::SCHURILU_OK {
            return None;
        }
        let (nrows, ncols) = (view.nrows as usize, view.ncols as usize);
        // SAFETY: views have INT64 indices and the factor's dtype; the arrays
        // live as long as the factorization.
        unsafe {
            let indptr = slice(view.indptr.cast::<i64>(), nrows + 1);
            let nnz = indptr[nrows] as usize;
            Some(CsrView::from_raw(
                nrows,
                ncols,
                indptr,
                slice(view.indices.cast::<i64>(), nnz),
                slice(view.data.cast::<T>(), nnz),
            ))
        }
    }

    /// The factorization's preconditioner acting in `U`.
    pub(crate) fn operator<U: Scalar>(&self) -> Result<Operator<U>, Error> {
        let mut op = ptr::null_mut();
        // SAFETY: the handle is valid and `op` receives a new handle.
        check(unsafe { sys::schurilu_op_from_factor(self.as_ptr(), U::DTYPE, &mut op) })?;
        // SAFETY: the library returned a fresh handle acting on U.
        unsafe { Operator::from_raw(op) }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle is owned and freed once.
        unsafe { sys::schurilu_factor_free(self.raw.as_ptr()) }
    }
}

/// Apply a factorization's preconditioner, creating and caching it on first use.
pub(crate) fn solve_with<T: Scalar>(
    handle: &Handle,
    solver: &mut Option<Operator<T>>,
    b: &[T],
    x: &mut [T],
) -> Result<(), Error> {
    if solver.is_none() {
        *solver = Some(handle.operator()?);
    }
    solver.as_mut().expect("solver was just created").apply(b, x)
}

/// An ILU(0), ILU(k), ILUT, ILUTP or Crout ILU factorization, complete or partial.
///
/// The factorization stores a unit lower factor `L` and a strict upper
/// factor `U` without their diagonals, plus the reciprocal pivots. A partial
/// factorization eliminates the first `nb` unknowns and also holds the
/// transformed coupling blocks `E inv(U_B)` and `inv(L_B) F` and the
/// approximate Schur complement `S`.
///
/// The arrays stay in the kernels' storage; the accessors borrow them
/// without copying.
pub struct IluFactor<T: Scalar> {
    handle: Handle,
    solver: Option<Operator<T>>,
    _scalar: PhantomData<T>,
}

// SAFETY: shared references only read the immutable factorization; the
// cached solver is reached only through `&mut self`.
unsafe impl<T: Scalar> Sync for IluFactor<T> {}

impl<T: Scalar> IluFactor<T> {
    /// Take ownership of a factorization handle with dtype `T`.
    ///
    /// # Safety
    /// `raw` must be a valid factorization handle not owned elsewhere.
    pub(crate) unsafe fn from_raw(raw: *mut sys::schurilu_factor) -> Result<Self, Error> {
        // SAFETY: forwarded from the caller.
        let handle = unsafe { Handle::new::<T>(raw)? };
        Ok(Self { handle, solver: None, _scalar: PhantomData })
    }

    /// The matrix order.
    pub fn n(&self) -> usize {
        self.handle.info.n as usize
    }

    /// The number of eliminated unknowns, `n` for a complete factorization.
    pub fn leading_block(&self) -> usize {
        self.handle.info.nb as usize
    }

    /// Whether this is a partial factorization with a Schur complement.
    pub fn is_partial(&self) -> bool {
        self.handle.info.nb < self.handle.info.n
    }

    /// Stored entries in `L`, `U` and `S`, as the Python package counts them.
    pub fn nnz(&self) -> usize {
        self.handle.info.nnz as usize
    }

    /// Zero or tiny pivots replaced during the factorization.
    pub fn pivots_replaced(&self) -> usize {
        self.handle.info.pivots_replaced as usize
    }

    /// The first row with a replaced pivot.
    pub fn first_pivot_replaced(&self) -> Option<usize> {
        usize::try_from(self.handle.info.first_pivot_replaced).ok()
    }

    /// Column interchanges made by ILUTP; zero for the other methods.
    pub fn column_swaps(&self) -> usize {
        self.handle.info.column_swaps as usize
    }

    /// The column permutation of an ILUTP factorization: the factors are
    /// those of `A[:, perm]`. `None` for the other methods.
    pub fn column_permutation(&self) -> Option<&[i64]> {
        let (mut perm, mut length) = (ptr::null::<i64>(), 0i64);
        // SAFETY: the handle is valid and the outputs are writable.
        let status = unsafe { sys::schurilu_factor_get_permutation(self.handle.as_ptr(), &mut perm, &mut length) };
        // SAFETY: on success the library returns `length` indices that live as
        // long as the factorization.
        (status == sys::SCHURILU_OK).then(|| unsafe { slice(perm, length as usize) })
    }

    /// The strict lower factor, `n x n`, with an implied unit diagonal.
    pub fn lower(&self) -> CsrView<'_, T, i64> {
        self.part(sys::SCHURILU_PART_L).expect("every factorization has L")
    }

    /// The strict upper factor, `n x n`. The pivots are in [`inverse_pivots`](Self::inverse_pivots).
    pub fn upper(&self) -> CsrView<'_, T, i64> {
        self.part(sys::SCHURILU_PART_U).expect("every factorization has U")
    }

    /// The approximate Schur complement of a partial factorization.
    pub fn schur(&self) -> Option<CsrView<'_, T, i64>> {
        self.part(sys::SCHURILU_PART_S)
    }

    /// The transformed lower coupling `E inv(U_B)` of a partial factorization.
    pub fn lower_coupling(&self) -> Option<CsrView<'_, T, i64>> {
        self.part(sys::SCHURILU_PART_E)
    }

    /// The transformed upper coupling `inv(L_B) F` of a partial factorization.
    pub fn upper_coupling(&self) -> Option<CsrView<'_, T, i64>> {
        self.part(sys::SCHURILU_PART_F)
    }

    /// The reciprocal pivots. The first [`leading_block`](Self::leading_block) entries are used.
    pub fn inverse_pivots(&self) -> &[T] {
        let (mut values, mut length) = (ptr::null::<c_void>(), 0i64);
        // SAFETY: the handle is valid and the outputs are writable.
        check(unsafe { sys::schurilu_factor_get_diagonal(self.handle.as_ptr(), &mut values, &mut length) })
            .expect("ILU factorizations have a diagonal");
        // SAFETY: the library returns `length` values of T that live as long
        // as the factorization.
        unsafe { slice(values.cast::<T>(), length as usize) }
    }

    fn part(&self, which: sys::schurilu_part) -> Option<CsrView<'_, T, i64>> {
        self.handle.part(which)
    }

    /// The preconditioner `x = U \ (L \ b)` on the leading block, identity on
    /// the remaining unknowns, as a reusable operator in the factor's type.
    pub fn operator(&self) -> Result<Operator<T>, Error> {
        self.operator_in::<T>()
    }

    /// The same preconditioner acting in another type `U`. The factor values
    /// are converted as NumPy casts them; a complex factorization cannot act
    /// in real arithmetic.
    pub fn operator_in<U: Scalar>(&self) -> Result<Operator<U>, Error> {
        self.handle.operator()
    }

    /// The two-level preconditioner of a partial factorization with a solver
    /// for its Schur complement, as `schurilu.TwoLevel` in Python:
    /// `z = L_B \ b_B`, `y = solver(b_C - E z)`, `x_B = U_B \ (z - F y)`,
    /// `x_C = y`.
    ///
    /// ```
    /// use schurilu::{CsrMatrix, Ilut, Operator};
    ///
    /// let n = 40;
    /// let mut t = Vec::new();
    /// for i in 0..n {
    ///     t.push((i, i, 4.0));
    ///     if i > 0 { t.push((i, i - 1, -1.0)); }
    ///     if i + 1 < n { t.push((i, i + 1, -1.0)); }
    /// }
    /// let a = CsrMatrix::from_triplets(n, n, t)?;
    /// let partial = Ilut::new().with_leading_block(30).factor(&a)?;
    /// // Solve the Schur complement with another ILUT.
    /// let inner = Ilut::new().factor(&partial.schur().unwrap())?.operator()?;
    /// let mut m: Operator<f64> = partial.with_schur_solver(&inner)?;
    /// let z = m.apply_vec(&vec![1.0; n])?;
    /// # Ok::<(), schurilu::Error>(())
    /// ```
    pub fn with_schur_solver<U: Scalar, S: Scalar>(&self, solver: &Operator<S>) -> Result<Operator<U>, Error> {
        let mut out = ptr::null_mut();
        // SAFETY: both handles are valid; `out` receives a new handle.
        check(unsafe { sys::schurilu_op_two_level(self.handle.as_ptr(), solver.as_ptr(), U::DTYPE, &mut out) })?;
        // SAFETY: the library returned a fresh handle acting on U.
        unsafe { Operator::from_raw(out) }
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

impl<T: Scalar> std::fmt::Debug for IluFactor<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IluFactor")
            .field("n", &self.n())
            .field("leading_block", &self.leading_block())
            .field("nnz", &self.nnz())
            .field("pivots_replaced", &self.pivots_replaced())
            .finish()
    }
}

/// Build a slice from a pointer that may be null when the length is zero.
///
/// # Safety
/// When `len > 0`, `data` must point to `len` valid values that outlive `'a`.
pub(crate) unsafe fn slice<'a, T>(data: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts(data, len) }
    }
}
