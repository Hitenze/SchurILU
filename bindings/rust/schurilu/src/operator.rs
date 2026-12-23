//! Linear operators: preconditioner applications and their compositions.

use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{self, NonNull};

use schurilu_sys as sys;

use crate::csr::AsCsr;
use crate::error::{Error, check};
use crate::scalar::Scalar;

/// A linear action `y = op(x)` on vectors of type `T`, evaluated entirely by
/// the C++ kernels.
///
/// An operator keeps scratch space between applications, so [`apply`] takes
/// `&mut self`. Operators share the storage of the factorization they come
/// from and stay valid after it is dropped.
///
/// [`apply`]: Operator::apply
pub struct Operator<T: Scalar> {
    raw: NonNull<sys::schurilu_op>,
    n: usize,
    _scalar: PhantomData<T>,
}

// SAFETY: an operator owns its handle and the C library allows a handle to
// move between threads; concurrent use is excluded by `&mut self`.
unsafe impl<T: Scalar> Send for Operator<T> {}

impl<T: Scalar> Operator<T> {
    /// Take ownership of a handle whose dtype is `T`.
    ///
    /// # Safety
    /// `raw` must be a valid operator handle acting on `T`, not owned elsewhere.
    pub(crate) unsafe fn from_raw(raw: *mut sys::schurilu_op) -> Result<Self, Error> {
        let raw = NonNull::new(raw).ok_or_else(|| Error::invalid("null operator"))?;
        let (mut n, mut dtype) = (0i64, 0);
        // SAFETY: `raw` is valid by the caller's contract.
        check(unsafe { sys::schurilu_op_get_shape(raw.as_ptr(), &mut n, &mut dtype) })?;
        debug_assert_eq!(dtype, T::DTYPE);
        Ok(Self { raw, n: n as usize, _scalar: PhantomData })
    }

    /// Build an operator with a C constructor that writes a handle to `out`.
    fn build(make: impl FnOnce(*mut *mut sys::schurilu_op) -> sys::schurilu_status) -> Result<Self, Error> {
        let mut out = ptr::null_mut();
        check(make(&mut out))?;
        // SAFETY: the constructor succeeded and returned a fresh handle in T.
        unsafe { Self::from_raw(out) }
    }

    pub(crate) fn as_ptr(&self) -> *const sys::schurilu_op {
        self.raw.as_ptr()
    }

    /// The identity on vectors of length `n`.
    pub fn identity(n: usize) -> Result<Self, Error> {
        let n = i64::try_from(n).map_err(|_| Error::invalid("order too large"))?;
        // SAFETY: plain values and a writable output.
        Self::build(|out| unsafe { sys::schurilu_op_identity(n, T::DTYPE, out) })
    }

    /// The product `y = A x` with a square sparse matrix, which is copied.
    /// Rows need not be sorted; duplicate entries are summed.
    pub fn matrix<U: Scalar, A: AsCsr<U>>(a: &A) -> Result<Self, Error> {
        let raw = a.as_csr().raw();
        // SAFETY: `raw` borrows `a` for the duration of the call.
        Self::build(|out| unsafe { sys::schurilu_op_from_csr(&raw, T::DTYPE, out) })
    }

    /// The product `y = A x` with a dense `n x n` matrix in row-major order,
    /// which is copied.
    pub fn dense<U: Scalar>(n: usize, values: &[U]) -> Result<Self, Error> {
        if n.checked_mul(n) != Some(values.len()) {
            return Err(Error::invalid(format!("a dense {n} x {n} matrix needs {} values", n * n)));
        }
        // SAFETY: `values` holds n * n values of U.
        Self::build(|out| unsafe {
            sys::schurilu_op_from_dense(n as i64, U::DTYPE, values.as_ptr().cast(), T::DTYPE, out)
        })
    }

    /// An action computed by a closure, `f(x, y)` writing `y`. A panic or a
    /// non-finite output makes the application fail. The closure may run on
    /// any thread that applies an operator built from this one.
    pub fn from_fn<F>(n: usize, f: F) -> Result<Self, Error>
    where
        F: Fn(&[T], &mut [T]) + Send + Sync + 'static,
    {
        struct Context<T, F> {
            n: usize,
            f: F,
            _scalar: PhantomData<fn() -> T>,
        }

        unsafe extern "C" fn call<T: Scalar, F: Fn(&[T], &mut [T])>(
            ctx: *mut c_void,
            x: *const c_void,
            y: *mut c_void,
        ) -> c_int {
            // SAFETY: ctx is the Context made below; the library passes two
            // non-overlapping vectors of n values of T.
            let ctx = unsafe { &*ctx.cast::<Context<T, F>>() };
            let (x, y) = unsafe {
                (
                    std::slice::from_raw_parts(x.cast::<T>(), ctx.n),
                    std::slice::from_raw_parts_mut(y.cast::<T>(), ctx.n),
                )
            };
            match catch_unwind(AssertUnwindSafe(|| (ctx.f)(x, y))) {
                Ok(()) => 0,
                Err(_) => 1,
            }
        }

        unsafe extern "C" fn release<T, F>(ctx: *mut c_void) {
            // SAFETY: ctx came from Box::into_raw below and is released once.
            drop(unsafe { Box::from_raw(ctx.cast::<Context<T, F>>()) });
        }

        let order = i64::try_from(n).map_err(|_| Error::invalid("order too large"))?;
        let ctx = Box::into_raw(Box::new(Context::<T, F> { n, f, _scalar: PhantomData })).cast::<c_void>();
        // SAFETY: the library takes ownership of ctx and calls `release`
        // exactly once, also when it fails.
        Self::build(|out| unsafe {
            sys::schurilu_op_from_callback(
                order,
                T::DTYPE,
                Some(call::<T, F>),
                ctx,
                Some(release::<T, F>),
                T::DTYPE,
                out,
            )
        })
    }

    /// `y = Q (inner (P x))` with optional permutations: the input is
    /// gathered as `rhs[i] = x[p[i]]` and the output scattered as
    /// `y[q[i]] = z[i]`. The permutations are copied.
    pub fn permuted<U: Scalar>(p: Option<&[i64]>, q: Option<&[i64]>, inner: &Operator<U>) -> Result<Self, Error> {
        for (name, v) in [("p", p), ("q", q)] {
            if v.is_some_and(|v| v.len() != inner.n) {
                return Err(Error::invalid(format!("{name} must have length {}", inner.n)));
            }
        }
        let p = p.map_or(ptr::null(), <[i64]>::as_ptr);
        let q = q.map_or(ptr::null(), <[i64]>::as_ptr);
        // SAFETY: p and q are null or hold n indices; inner is a valid handle.
        Self::build(|out| unsafe { sys::schurilu_op_permuted(p, q, inner.as_ptr(), T::DTYPE, out) })
    }

    /// The same operator acting in another type.
    pub fn to_type<U: Scalar>(&self) -> Result<Operator<U>, Error> {
        Operator::<U>::permuted(None, None, self)
    }

    /// The order of the operator.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Compute `y = op(x)`. Both slices must have length [`n`](Operator::n).
    pub fn apply(&mut self, x: &[T], y: &mut [T]) -> Result<(), Error> {
        if x.len() != self.n || y.len() != self.n {
            return Err(Error::invalid(format!(
                "vectors must have length {}, got {} and {}",
                self.n,
                x.len(),
                y.len()
            )));
        }
        // SAFETY: the handle is valid, both buffers hold n values of T and
        // cannot overlap because `y` is borrowed mutably.
        check(unsafe {
            sys::schurilu_op_apply(
                self.raw.as_ptr(),
                x.as_ptr().cast::<c_void>(),
                y.as_mut_ptr().cast::<c_void>(),
            )
        })
    }

    /// Return `op(x)` in a new vector.
    pub fn apply_vec(&mut self, x: &[T]) -> Result<Vec<T>, Error> {
        let mut y = vec![T::default(); self.n];
        self.apply(x, &mut y)?;
        Ok(y)
    }
}

impl<T: Scalar> Drop for Operator<T> {
    fn drop(&mut self) {
        // SAFETY: the handle is owned and freed once.
        unsafe { sys::schurilu_op_free(self.raw.as_ptr()) }
    }
}

impl<T: Scalar> std::fmt::Debug for Operator<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Operator").field("n", &self.n).finish()
    }
}
