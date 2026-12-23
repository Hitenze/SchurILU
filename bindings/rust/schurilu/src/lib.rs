//! Incomplete LU and Schur complement preconditioners for sparse linear
//! systems.
//!
//! SchurILU's kernels are written in C++ and shared with its Python package.
//! This crate calls them through a C interface without copying matrices, so
//! a factorization computed here matches the Python package's compiled
//! backend entry for entry.
//!
//! ```
//! use schurilu::{CsrMatrix, Ilut};
//!
//! // A 1-D Laplacian.
//! let n = 50;
//! let mut triplets = Vec::new();
//! for i in 0..n {
//!     triplets.push((i, i, 2.0));
//!     if i > 0 { triplets.push((i, i - 1, -1.0)); }
//!     if i + 1 < n { triplets.push((i, i + 1, -1.0)); }
//! }
//! let a = CsrMatrix::from_triplets(n, n, triplets)?;
//!
//! let mut m = Ilut::new().with_droptol(1e-4).with_lfil(10).factor(&a)?;
//! let z = m.solve(&vec![1.0; n])?;
//! assert_eq!(z.len(), n);
//! # Ok::<(), schurilu::Error>(())
//! ```
#![warn(missing_docs)]

#[cfg(feature = "itsol")]
mod arms;
mod csr;
mod error;
mod factor;
mod fsai;
mod ilu;
mod krylov;
mod operator;
pub mod ordering;
mod scalar;

pub use csr::{AsCsr, CsrMatrix, CsrView};
pub use error::{Error, ErrorKind};
pub use factor::IluFactor;
pub use fsai::{Fsai0, FsaiFactor};
#[cfg(feature = "itsol")]
pub use arms::{Arms, ArmsFactor};
#[cfg(feature = "itsol")]
pub use ilu::Ilutp;
pub use ilu::{DropLower, Ilu0, Iluc, IlucDrop, Iluk, Ilut, RowScale};
pub use krylov::{Fgmres, Outcome, Pcg};
pub use num_complex::{Complex32, Complex64};
pub use operator::Operator;
pub use scalar::{CsrIndex, Scalar};

/// The version of the SchurILU kernels this crate was built with.
pub fn kernel_version() -> &'static str {
    // SAFETY: the library returns a static NUL-terminated string.
    unsafe { std::ffi::CStr::from_ptr(schurilu_sys::schurilu_version()) }
        .to_str()
        .unwrap_or("unknown")
}

/// Select how complex products contract a multiply-add.
///
/// SchurILU's Python extension mirrors NumPy's choice so that its C++ and
/// Python kernels agree bit for bit. Use this to reproduce the Python
/// extension's complex results exactly; the default is no contraction.
/// The setting is process-wide; change it only while no computation runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Contraction {
    /// Round every product separately (default).
    #[default]
    None,
    /// Fuse the first product of each real and imaginary part.
    First,
    /// Fuse the second product of each real and imaginary part.
    Second,
}

/// Set the complex contraction mode for `T`, which must be complex.
pub fn set_complex_contraction<T: Scalar>(mode: Contraction) -> Result<(), Error> {
    let mode = match mode {
        Contraction::None => schurilu_sys::SCHURILU_CONTRACTION_NONE,
        Contraction::First => schurilu_sys::SCHURILU_CONTRACTION_FIRST,
        Contraction::Second => schurilu_sys::SCHURILU_CONTRACTION_SECOND,
    };
    // SAFETY: plain values; the library validates them.
    error::check(unsafe { schurilu_sys::schurilu_set_complex_contraction(T::DTYPE, mode) })
}
