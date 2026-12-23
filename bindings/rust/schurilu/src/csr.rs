//! Compressed sparse row matrices.

use std::ffi::c_void;

use schurilu_sys as sys;

use crate::error::Error;
use crate::scalar::{CsrIndex, Scalar};

/// A borrowed compressed sparse row matrix.
///
/// Row `i` stores the column indices `indices[indptr[i]..indptr[i + 1]]` and
/// the matching values in `data`. Factorizations require canonical rows:
/// column indices strictly increasing within each row. The kernels validate
/// the structure on every call.
#[derive(Debug, Clone, Copy)]
pub struct CsrView<'a, T, I = usize> {
    nrows: usize,
    ncols: usize,
    indptr: &'a [I],
    indices: &'a [I],
    data: &'a [T],
}

impl<'a, T: Scalar, I: CsrIndex> CsrView<'a, T, I> {
    /// Borrow CSR arrays. Checks that the array lengths agree with the shape;
    /// the kernels check the index values.
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: &'a [I],
        indices: &'a [I],
        data: &'a [T],
    ) -> Result<Self, Error> {
        if indptr.len() != nrows + 1 {
            return Err(Error::invalid("indptr must have nrows + 1 entries"));
        }
        let nnz = indptr[nrows].to_usize();
        if indices.len() < nnz || data.len() < nnz {
            return Err(Error::invalid("indices and data must hold indptr[nrows] entries"));
        }
        if indices.len() != data.len() {
            return Err(Error::invalid("indices and data lengths differ"));
        }
        Ok(Self { nrows, ncols, indptr, indices, data })
    }

    /// Build a view from parts the kernels produced, which are known to be valid.
    pub(crate) fn from_raw(
        nrows: usize,
        ncols: usize,
        indptr: &'a [I],
        indices: &'a [I],
        data: &'a [T],
    ) -> Self {
        Self { nrows, ncols, indptr, indices, data }
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.indptr[self.nrows].to_usize()
    }

    /// Row pointers, `nrows + 1` entries.
    pub fn indptr(&self) -> &'a [I] {
        self.indptr
    }

    /// Column indices of the stored entries.
    pub fn indices(&self) -> &'a [I] {
        self.indices
    }

    /// Values of the stored entries.
    pub fn data(&self) -> &'a [T] {
        self.data
    }

    /// The stored entries of row `i` as `(column, value)` pairs.
    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, T)> + 'a {
        let range = self.indptr[i].to_usize()..self.indptr[i + 1].to_usize();
        let (indices, data) = (self.indices, self.data);
        range.map(move |k| (indices[k].to_usize(), data[k]))
    }

    pub(crate) fn raw(&self) -> sys::schurilu_csr {
        sys::schurilu_csr {
            nrows: self.nrows as i64,
            ncols: self.ncols as i64,
            itype: I::ITYPE,
            dtype: T::DTYPE,
            indptr: self.indptr.as_ptr().cast::<c_void>(),
            indices: self.indices.as_ptr().cast::<c_void>(),
            data: self.data.as_ptr().cast::<c_void>(),
        }
    }
}

/// An owned compressed sparse row matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix<T, I = usize> {
    nrows: usize,
    ncols: usize,
    indptr: Vec<I>,
    indices: Vec<I>,
    data: Vec<T>,
}

impl<T: Scalar, I: CsrIndex> CsrMatrix<T, I> {
    /// Take ownership of CSR arrays. Checks the array lengths as [`CsrView::new`].
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: Vec<I>,
        indices: Vec<I>,
        data: Vec<T>,
    ) -> Result<Self, Error> {
        CsrView::new(nrows, ncols, &indptr, &indices, &data)?;
        Ok(Self { nrows, ncols, indptr, indices, data })
    }

    /// Borrow the matrix.
    pub fn view(&self) -> CsrView<'_, T, I> {
        CsrView::from_raw(self.nrows, self.ncols, &self.indptr, &self.indices, &self.data)
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.view().nnz()
    }

    /// Return the arrays `(indptr, indices, data)`.
    pub fn into_parts(self) -> (Vec<I>, Vec<I>, Vec<T>) {
        (self.indptr, self.indices, self.data)
    }
}

impl<T: Scalar> CsrMatrix<T, usize> {
    /// Assemble a matrix from `(row, column, value)` triplets. Entries are
    /// sorted by column within each row and duplicates are summed, so the
    /// result is canonical.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: impl IntoIterator<Item = (usize, usize, T)>,
    ) -> Result<Self, Error>
    where
        T: std::ops::Add<Output = T>,
    {
        let mut entries: Vec<(usize, usize, T)> = triplets.into_iter().collect();
        if entries.iter().any(|&(i, j, _)| i >= nrows || j >= ncols) {
            return Err(Error::invalid("triplet index out of range"));
        }
        entries.sort_by_key(|&(i, j, _)| (i, j));
        let mut indptr = vec![0usize; nrows + 1];
        let mut indices = Vec::with_capacity(entries.len());
        let mut data: Vec<T> = Vec::with_capacity(entries.len());
        let mut last: Option<(usize, usize)> = None;
        for (i, j, v) in entries {
            if last == Some((i, j)) {
                let end = data.len() - 1;
                data[end] = data[end] + v;
            } else {
                indices.push(j);
                data.push(v);
                indptr[i + 1] += 1;
                last = Some((i, j));
            }
        }
        for i in 0..nrows {
            indptr[i + 1] += indptr[i];
        }
        Ok(Self { nrows, ncols, indptr, indices, data })
    }
}

/// Matrices the kernels can read without copying.
pub trait AsCsr<T: Scalar> {
    /// The index type of the stored arrays.
    type Index: CsrIndex;
    /// Borrow the matrix in compressed sparse row form.
    fn as_csr(&self) -> CsrView<'_, T, Self::Index>;
}

impl<T: Scalar, I: CsrIndex> AsCsr<T> for CsrMatrix<T, I> {
    type Index = I;
    fn as_csr(&self) -> CsrView<'_, T, I> {
        self.view()
    }
}

impl<T: Scalar, I: CsrIndex> AsCsr<T> for CsrView<'_, T, I> {
    type Index = I;
    fn as_csr(&self) -> CsrView<'_, T, I> {
        *self
    }
}

impl<T: Scalar, A: AsCsr<T> + ?Sized> AsCsr<T> for &A {
    type Index = A::Index;
    fn as_csr(&self) -> CsrView<'_, T, A::Index> {
        (**self).as_csr()
    }
}
