//! Scalar and index types accepted by the kernels.

use num_complex::{Complex32, Complex64};
use schurilu_sys as sys;

mod sealed {
    pub trait Sealed {}
}

/// A working type of the kernels: `f32`, `f64`, [`Complex32`] or [`Complex64`].
///
/// Complex values use the interleaved layout shared with C, C++ and NumPy.
pub trait Scalar: sealed::Sealed + Copy + Default + PartialEq + Send + Sync + 'static {
    /// The real type of the same precision.
    type Real: Scalar;
    /// The double precision type of the same kind: `f64` or [`Complex64`].
    type Wide: Scalar;
    #[doc(hidden)]
    const DTYPE: sys::schurilu_dtype;
}

macro_rules! scalar {
    ($t:ty, $real:ty, $wide:ty, $code:expr) => {
        impl sealed::Sealed for $t {}
        impl Scalar for $t {
            type Real = $real;
            type Wide = $wide;
            const DTYPE: sys::schurilu_dtype = $code;
        }
    };
}

scalar!(f32, f32, f64, sys::SCHURILU_FLOAT32);
scalar!(f64, f64, f64, sys::SCHURILU_FLOAT64);
scalar!(Complex32, f32, Complex64, sys::SCHURILU_COMPLEX64);
scalar!(Complex64, f64, Complex64, sys::SCHURILU_COMPLEX128);

mod index_sealed {
    pub trait Sealed {}
}

/// An index type for compressed sparse rows: `i32`, `i64` or `usize`.
///
/// Indices are passed to the kernels without conversion. `usize` maps to the
/// signed integer of the same width, so its values must fit that type.
pub trait CsrIndex: index_sealed::Sealed + Copy + Send + Sync + 'static {
    #[doc(hidden)]
    const ITYPE: sys::schurilu_itype;
    /// Convert to `usize`. Panics on a negative index.
    fn to_usize(self) -> usize;
}

impl index_sealed::Sealed for i32 {}
impl CsrIndex for i32 {
    const ITYPE: sys::schurilu_itype = sys::SCHURILU_INT32;
    fn to_usize(self) -> usize {
        usize::try_from(self).expect("negative index")
    }
}

impl index_sealed::Sealed for i64 {}
impl CsrIndex for i64 {
    const ITYPE: sys::schurilu_itype = sys::SCHURILU_INT64;
    fn to_usize(self) -> usize {
        usize::try_from(self).expect("negative index")
    }
}

impl index_sealed::Sealed for usize {}
impl CsrIndex for usize {
    const ITYPE: sys::schurilu_itype = if usize::BITS == 64 {
        sys::SCHURILU_INT64
    } else {
        sys::SCHURILU_INT32
    };
    fn to_usize(self) -> usize {
        self
    }
}
