//! Preconditioned Krylov solvers.

use std::any::Any;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::ptr;

use schurilu_sys as sys;

use crate::error::{Error, check};
use crate::operator::Operator;
use crate::scalar::Scalar;

/// How a Krylov solve ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The residual met the tolerance.
    Converged,
    /// The iteration limit was reached after this many iterations.
    MaxIterations(usize),
    /// Conjugate gradients met non-positive curvature at this iteration:
    /// the matrix or preconditioner is not positive definite.
    Breakdown(usize),
}

impl Outcome {
    fn from_info(info: i64) -> Self {
        match info {
            0 => Outcome::Converged,
            i if i < 0 => Outcome::Breakdown(i.unsigned_abs() as usize),
            i => Outcome::MaxIterations(i as usize),
        }
    }

    /// Whether the solve converged.
    pub fn converged(self) -> bool {
        self == Outcome::Converged
    }

    /// The `info` value the Python package returns: 0 on convergence, the
    /// iteration count at the limit, minus the iteration of a breakdown.
    pub fn info(self) -> i64 {
        match self {
            Outcome::Converged => 0,
            Outcome::MaxIterations(k) => k as i64,
            Outcome::Breakdown(k) => -(k as i64),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Settings {
    tol: f64,
    atol: f64,
    max_iter: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { tol: 1e-6, atol: 0.0, max_iter: 1000 }
    }
}

/// Restarted flexible GMRES, as `schurilu.fgmres`.
///
/// The iteration runs in the scalar type of its operators and vectors.
/// Python works in `complex128` whenever the data are complex; convert a
/// single-precision complex operator with [`Operator::to_type`] to match it.
///
/// ```
/// use schurilu::{CsrMatrix, Fgmres, Ilut, Operator};
///
/// let n = 100;
/// let mut t = Vec::new();
/// for i in 0..n {
///     t.push((i, i, 4.0));
///     if i > 0 { t.push((i, i - 1, -1.0)); }
///     if i + 1 < n { t.push((i, i + 1, -2.0)); }
/// }
/// let a = CsrMatrix::from_triplets(n, n, t)?;
/// let m = Ilut::new().with_droptol(1e-2).factor(&a)?.operator()?;
/// let a = Operator::matrix(&a)?;
///
/// let b = vec![1.0; n];
/// let mut x = vec![0.0; n];
/// let outcome = Fgmres::new().with_tol(1e-10).solve(&a, Some(&m), &b, &mut x)?;
/// assert!(outcome.converged());
/// # Ok::<(), schurilu::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Fgmres {
    settings: Settings,
    restart: usize,
}

impl Default for Fgmres {
    fn default() -> Self {
        Fgmres { settings: Settings::default(), restart: 20 }
    }
}

/// Preconditioned conjugate gradients for Hermitian positive definite
/// systems, as `schurilu.pcg`.
///
/// Python works in the common type of `b`, `A` and `M` (at least
/// `float32`); here the iteration runs in the operators' scalar type.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pcg {
    settings: Settings,
}

macro_rules! common_options {
    () => {
        /// Relative tolerance against the norm of `b` (default `1e-6`).
        pub fn with_tol(mut self, tol: f64) -> Self {
            self.settings.tol = tol;
            self
        }

        /// Absolute tolerance on the residual norm (default 0).
        pub fn with_atol(mut self, atol: f64) -> Self {
            self.settings.atol = atol;
            self
        }

        /// Maximum number of iterations (default 1000).
        pub fn with_max_iter(mut self, max_iter: usize) -> Self {
            self.settings.max_iter = max_iter;
            self
        }

        /// Solve `A x = b` with preconditioner `m` (`None`: none), starting
        /// from the guess in `x`, which receives the solution.
        pub fn solve<T: Scalar>(
            &self,
            a: &Operator<T>,
            m: Option<&Operator<T>>,
            b: &[T],
            x: &mut [T],
        ) -> Result<Outcome, Error> {
            run(self.restart_len(), self.settings, a, m, b, x, None)
        }

        /// As [`solve`](Self::solve), calling `progress` with the residual
        /// norm estimate after each iteration, as the Python `callback`.
        pub fn solve_with_progress<T: Scalar, P: FnMut(f64)>(
            &self,
            a: &Operator<T>,
            m: Option<&Operator<T>>,
            b: &[T],
            x: &mut [T],
            mut progress: P,
        ) -> Result<Outcome, Error> {
            run(self.restart_len(), self.settings, a, m, b, x, Some(&mut progress))
        }
    };
}

impl Fgmres {
    /// Default options: tolerance `1e-6`, 1000 iterations, restart 20.
    pub fn new() -> Self {
        Self::default()
    }

    /// Krylov subspace size before a restart (default 20).
    pub fn with_restart(mut self, restart: usize) -> Self {
        self.restart = restart;
        self
    }

    fn restart_len(&self) -> Option<usize> {
        Some(self.restart)
    }

    common_options!();
}

impl Pcg {
    /// Default options: tolerance `1e-6`, 1000 iterations.
    pub fn new() -> Self {
        Self::default()
    }

    fn restart_len(&self) -> Option<usize> {
        None
    }

    common_options!();
}

struct Progress<'a> {
    f: &'a mut dyn FnMut(f64),
    panic: Option<Box<dyn Any + Send>>,
}

unsafe extern "C" fn report(ctx: *mut c_void, norm: f64) {
    // SAFETY: ctx is the Progress this module passed, alive for the call.
    let p = unsafe { &mut *(ctx as *mut Progress<'_>) };
    if p.panic.is_none() {
        if let Err(e) = catch_unwind(AssertUnwindSafe(|| (p.f)(norm))) {
            p.panic = Some(e);
        }
    }
}

fn run<T: Scalar>(
    restart: Option<usize>,
    s: Settings,
    a: &Operator<T>,
    m: Option<&Operator<T>>,
    b: &[T],
    x: &mut [T],
    progress: Option<&mut dyn FnMut(f64)>,
) -> Result<Outcome, Error> {
    let n = a.n();
    if b.len() != n || x.len() != n {
        return Err(Error::invalid(format!(
            "b and x must have length {n}, got {} and {}",
            b.len(),
            x.len()
        )));
    }
    let mut o = sys::schurilu_krylov_options {
        tol: s.tol,
        atol: s.atol,
        maxiter: i64::try_from(s.max_iter).unwrap_or(i64::MAX),
        restart: restart.map_or(0, |r| i64::try_from(r).unwrap_or(i64::MAX)),
        progress: None,
        progress_ctx: ptr::null_mut(),
    };
    let mut state = progress.map(|f| Progress { f, panic: None });
    if let Some(p) = state.as_mut() {
        o.progress = Some(report);
        o.progress_ctx = p as *mut Progress<'_> as *mut c_void;
    }
    let mut info = 0i64;
    // SAFETY: the operators are live handles, b and x hold n values of T and
    // the progress context outlives the call.
    let status = unsafe {
        let solve = if restart.is_some() { sys::schurilu_fgmres } else { sys::schurilu_pcg };
        solve(
            a.as_ptr(),
            m.map_or(ptr::null(), Operator::as_ptr),
            T::DTYPE,
            b.as_ptr().cast(),
            x.as_mut_ptr().cast(),
            &o,
            &mut info,
        )
    };
    if let Some(panic) = state.and_then(|p| p.panic) {
        resume_unwind(panic);
    }
    check(status)?;
    Ok(Outcome::from_info(info))
}
