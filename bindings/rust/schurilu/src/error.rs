//! Errors reported by SchurILU.

use std::ffi::CStr;
use std::fmt;

use schurilu_sys as sys;

/// The category of a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// An argument is invalid: a bad size, a malformed matrix or a non-finite value.
    InvalidArgument,
    /// Memory allocation failed.
    OutOfMemory,
    /// The computation failed on the data, for example with NaN or Inf.
    Numerical,
    /// The request is valid but not supported.
    Unsupported,
    /// A user callback reported failure.
    Callback,
    /// An unexpected internal error.
    Internal,
}

/// An error from SchurILU, with a description from the kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    message: String,
}

impl Error {
    pub(crate) fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into() }
    }

    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidArgument, message)
    }

    /// The category of the failure.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// The description of the failure.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// Convert a status code into a result, reading the thread's last error.
pub(crate) fn check(status: sys::schurilu_status) -> Result<(), Error> {
    if status == sys::SCHURILU_OK {
        return Ok(());
    }
    let kind = match status {
        sys::SCHURILU_ERROR_INVALID_ARGUMENT => ErrorKind::InvalidArgument,
        sys::SCHURILU_ERROR_OUT_OF_MEMORY => ErrorKind::OutOfMemory,
        sys::SCHURILU_ERROR_NUMERICAL => ErrorKind::Numerical,
        sys::SCHURILU_ERROR_UNSUPPORTED => ErrorKind::Unsupported,
        sys::SCHURILU_ERROR_CALLBACK => ErrorKind::Callback,
        _ => ErrorKind::Internal,
    };
    // SAFETY: the library returns a NUL-terminated string owned by the thread.
    let message = unsafe { CStr::from_ptr(sys::schurilu_last_error()) };
    Err(Error::new(kind, message.to_string_lossy()))
}
