//! Raw bindings to SchurILU's C interface, `bindings/c/include/schurilu.h`.
//!
//! This crate compiles SchurILU's C++ kernels and exposes the C functions
//! unchanged. Use the [`schurilu`](https://docs.rs/schurilu) crate for a safe
//! Rust API. Every declaration here mirrors the header; see it for the
//! contract of each function.
#![no_std]
#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_int, c_void};

pub type schurilu_status = i32;
pub const SCHURILU_OK: schurilu_status = 0;
pub const SCHURILU_ERROR_INVALID_ARGUMENT: schurilu_status = 1;
pub const SCHURILU_ERROR_OUT_OF_MEMORY: schurilu_status = 2;
pub const SCHURILU_ERROR_NUMERICAL: schurilu_status = 3;
pub const SCHURILU_ERROR_UNSUPPORTED: schurilu_status = 4;
pub const SCHURILU_ERROR_CALLBACK: schurilu_status = 5;
pub const SCHURILU_ERROR_INTERNAL: schurilu_status = 6;

pub type schurilu_dtype = i32;
pub const SCHURILU_FLOAT32: schurilu_dtype = 1;
pub const SCHURILU_FLOAT64: schurilu_dtype = 2;
pub const SCHURILU_COMPLEX64: schurilu_dtype = 3;
pub const SCHURILU_COMPLEX128: schurilu_dtype = 4;

pub type schurilu_itype = i32;
pub const SCHURILU_INT32: schurilu_itype = 1;
pub const SCHURILU_INT64: schurilu_itype = 2;

pub type schurilu_contraction = i32;
pub const SCHURILU_CONTRACTION_NONE: schurilu_contraction = 0;
pub const SCHURILU_CONTRACTION_FIRST: schurilu_contraction = 1;
pub const SCHURILU_CONTRACTION_SECOND: schurilu_contraction = 2;

pub type schurilu_factor_kind = i32;
pub const SCHURILU_KIND_ILU: schurilu_factor_kind = 1;
pub const SCHURILU_KIND_ILUTP: schurilu_factor_kind = 2;
pub const SCHURILU_KIND_FSAI: schurilu_factor_kind = 3;
pub const SCHURILU_KIND_ARMS: schurilu_factor_kind = 4;

pub type schurilu_row_scale = i32;
pub const SCHURILU_ROW_SCALE_MEAN: schurilu_row_scale = 0;
pub const SCHURILU_ROW_SCALE_L2: schurilu_row_scale = 1;

pub type schurilu_drop_lower = i32;
pub const SCHURILU_DROP_LOWER_MULTIPLIER: schurilu_drop_lower = 0;
pub const SCHURILU_DROP_LOWER_COEFFICIENT: schurilu_drop_lower = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct schurilu_ilutp_options {
    pub droptol: [f64; 2],
    pub lfil: [i64; 2],
    pub permtol: f64,
    pub mband: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct schurilu_arms_options {
    pub nlev: i64,
    pub droptol: [f64; 7],
    pub lfil: [i64; 7],
    pub tol_dd: f64,
    pub bsize: i64,
    pub permtol: f64,
    pub scale: i32,
    pub last_ordering: i32,
    pub last_pivot: i32,
    pub pq_scan_c: i32,
}

pub type schurilu_iluc_drop = i32;
pub const SCHURILU_ILUC_DROP_MATLAB: schurilu_iluc_drop = -1;
pub const SCHURILU_ILUC_DROP_STANDARD: schurilu_iluc_drop = 0;
pub const SCHURILU_ILUC_DROP_AVERAGE: schurilu_iluc_drop = 1;
pub const SCHURILU_ILUC_DROP_INVNORM: schurilu_iluc_drop = 2;
pub const SCHURILU_ILUC_DROP_INVNORM_SIGN: schurilu_iluc_drop = 3;
pub const SCHURILU_ILUC_DROP_INVNORM_GREEDY: schurilu_iluc_drop = 4;

pub type schurilu_part = i32;
pub const SCHURILU_PART_L: schurilu_part = 1;
pub const SCHURILU_PART_U: schurilu_part = 2;
pub const SCHURILU_PART_S: schurilu_part = 3;
pub const SCHURILU_PART_E: schurilu_part = 4;
pub const SCHURILU_PART_F: schurilu_part = 5;

pub const SCHURILU_ABI_VERSION: i32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct schurilu_csr {
    pub nrows: i64,
    pub ncols: i64,
    pub itype: schurilu_itype,
    pub dtype: schurilu_dtype,
    pub indptr: *const c_void,
    pub indices: *const c_void,
    pub data: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct schurilu_factor_info {
    pub kind: schurilu_factor_kind,
    pub dtype: schurilu_dtype,
    pub n: i64,
    pub nb: i64,
    pub nnz: i64,
    pub pivots_replaced: i64,
    pub first_pivot_replaced: i64,
    pub column_swaps: i64,
    pub levels: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct schurilu_ilut_options {
    pub nb: i64,
    pub droptol: [f64; 3],
    pub lfil: [i64; 3],
    pub modified: i32,
    pub drop_fill: i32,
    pub drop_row: i32,
    pub row_scale: schurilu_row_scale,
    pub drop_lower: schurilu_drop_lower,
    pub reserved: i32,
}

/// Opaque factorization handle.
#[repr(C)]
pub struct schurilu_factor {
    _private: [u8; 0],
}

/// Opaque operator handle.
#[repr(C)]
pub struct schurilu_op {
    _private: [u8; 0],
}

/// A user action `y = f(ctx, x)`; returns 0 on success.
pub type schurilu_callback =
    Option<unsafe extern "C" fn(ctx: *mut c_void, x: *const c_void, y: *mut c_void) -> c_int>;
/// Called with `ctx` once no operator uses a callback.
pub type schurilu_release = Option<unsafe extern "C" fn(ctx: *mut c_void)>;

pub const SCHURILU_PARTITION_AUTO: i32 = -1;
pub const SCHURILU_PARTITION_KWAY: i32 = 0;
pub const SCHURILU_PARTITION_RECURSIVE: i32 = 1;

/// Graph partitioning options.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct schurilu_partition_options {
    pub method: i32,
    pub ufactor: f64,
    pub niter: i64,
    pub ncuts: i64,
    pub seed: u64,
    pub contig: i32,
}

/// Called after each Krylov iteration with the residual norm estimate.
pub type schurilu_progress = Option<unsafe extern "C" fn(ctx: *mut c_void, residual_norm: f64)>;

/// Krylov solver options.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct schurilu_krylov_options {
    pub tol: f64,
    pub atol: f64,
    pub maxiter: i64,
    pub restart: i64,
    pub progress: schurilu_progress,
    pub progress_ctx: *mut c_void,
}

unsafe extern "C" {
    pub fn schurilu_abi_version() -> i32;
    pub fn schurilu_version() -> *const c_char;
    pub fn schurilu_last_error() -> *const c_char;
    pub fn schurilu_set_complex_contraction(
        dtype: schurilu_dtype,
        mode: schurilu_contraction,
    ) -> schurilu_status;

    pub fn schurilu_ilu0(
        a: *const schurilu_csr,
        nb: i64,
        modified: i32,
        out: *mut *mut schurilu_factor,
    ) -> schurilu_status;
    pub fn schurilu_iluk(
        a: *const schurilu_csr,
        nb: i64,
        lfil: *const i64,
        modified: i32,
        out: *mut *mut schurilu_factor,
    ) -> schurilu_status;
    pub fn schurilu_ilut_options_init(options: *mut schurilu_ilut_options);
    pub fn schurilu_ilut(
        a: *const schurilu_csr,
        options: *const schurilu_ilut_options,
        out: *mut *mut schurilu_factor,
    ) -> schurilu_status;
    pub fn schurilu_ilutp_options_init(options: *mut schurilu_ilutp_options);
    pub fn schurilu_ilutp(
        a: *const schurilu_csr,
        options: *const schurilu_ilutp_options,
        out: *mut *mut schurilu_factor,
    ) -> schurilu_status;
    pub fn schurilu_has_itsol_methods() -> i32;
    pub fn schurilu_arms_options_init(options: *mut schurilu_arms_options);
    pub fn schurilu_arms(
        a: *const schurilu_csr,
        options: *const schurilu_arms_options,
        out: *mut *mut schurilu_factor,
    ) -> schurilu_status;
    pub fn schurilu_factor_get_permutation(
        factor: *const schurilu_factor,
        perm: *mut *const i64,
        length: *mut i64,
    ) -> schurilu_status;
    pub fn schurilu_fsai0(
        a: *const schurilu_csr,
        assume_positive_definite: i32,
        out: *mut *mut schurilu_factor,
    ) -> schurilu_status;
    pub fn schurilu_iluc(
        a: *const schurilu_csr,
        droptol: f64,
        lfil: i64,
        drop: schurilu_iluc_drop,
        symmetrize_pattern: i32,
        out: *mut *mut schurilu_factor,
    ) -> schurilu_status;

    pub fn schurilu_factor_free(factor: *mut schurilu_factor);
    pub fn schurilu_factor_get_info(
        factor: *const schurilu_factor,
        info: *mut schurilu_factor_info,
    ) -> schurilu_status;
    pub fn schurilu_factor_get_csr(
        factor: *const schurilu_factor,
        part: schurilu_part,
        view: *mut schurilu_csr,
    ) -> schurilu_status;
    pub fn schurilu_factor_get_diagonal(
        factor: *const schurilu_factor,
        values: *mut *const c_void,
        length: *mut i64,
    ) -> schurilu_status;

    pub fn schurilu_op_from_factor(
        factor: *const schurilu_factor,
        dtype: schurilu_dtype,
        out: *mut *mut schurilu_op,
    ) -> schurilu_status;
    pub fn schurilu_op_identity(n: i64, dtype: schurilu_dtype, out: *mut *mut schurilu_op) -> schurilu_status;
    pub fn schurilu_op_from_csr(
        a: *const schurilu_csr,
        dtype: schurilu_dtype,
        out: *mut *mut schurilu_op,
    ) -> schurilu_status;
    pub fn schurilu_op_from_dense(
        n: i64,
        value_dtype: schurilu_dtype,
        values: *const c_void,
        dtype: schurilu_dtype,
        out: *mut *mut schurilu_op,
    ) -> schurilu_status;
    pub fn schurilu_op_from_callback(
        n: i64,
        callback_dtype: schurilu_dtype,
        f: schurilu_callback,
        ctx: *mut c_void,
        release: schurilu_release,
        dtype: schurilu_dtype,
        out: *mut *mut schurilu_op,
    ) -> schurilu_status;
    pub fn schurilu_op_permuted(
        p: *const i64,
        q: *const i64,
        inner: *const schurilu_op,
        dtype: schurilu_dtype,
        out: *mut *mut schurilu_op,
    ) -> schurilu_status;
    pub fn schurilu_op_two_level(
        partial: *const schurilu_factor,
        schur_solver: *const schurilu_op,
        dtype: schurilu_dtype,
        out: *mut *mut schurilu_op,
    ) -> schurilu_status;
    pub fn schurilu_op_free(op: *mut schurilu_op);
    pub fn schurilu_op_get_shape(
        op: *const schurilu_op,
        n: *mut i64,
        dtype: *mut schurilu_dtype,
    ) -> schurilu_status;
    pub fn schurilu_op_apply(
        op: *mut schurilu_op,
        x: *const c_void,
        y: *mut c_void,
    ) -> schurilu_status;

    pub fn schurilu_krylov_options_init(options: *mut schurilu_krylov_options);
    pub fn schurilu_fgmres(
        a: *const schurilu_op,
        m: *const schurilu_op,
        dtype: schurilu_dtype,
        b: *const c_void,
        x: *mut c_void,
        options: *const schurilu_krylov_options,
        info: *mut i64,
    ) -> schurilu_status;
    pub fn schurilu_pcg(
        a: *const schurilu_op,
        m: *const schurilu_op,
        dtype: schurilu_dtype,
        b: *const c_void,
        x: *mut c_void,
        options: *const schurilu_krylov_options,
        info: *mut i64,
    ) -> schurilu_status;

    pub fn schurilu_order_rcm(a: *const schurilu_csr, perm: *mut i64) -> schurilu_status;
    pub fn schurilu_order_amd(a: *const schurilu_csr, dense: f64, perm: *mut i64) -> schurilu_status;
    pub fn schurilu_order_nd(a: *const schurilu_csr, leaf_size: i64, perm: *mut i64) -> schurilu_status;
    pub fn schurilu_ddpq(
        a: *const schurilu_csr,
        tol: f64,
        scan_c: i32,
        p: *mut i64,
        q: *mut i64,
        nb: *mut i64,
    ) -> schurilu_status;
    pub fn schurilu_partition_options_init(options: *mut schurilu_partition_options);
    pub fn schurilu_kway_partition(
        a: *const schurilu_csr,
        k: i64,
        options: *const schurilu_partition_options,
        part: *mut i64,
    ) -> schurilu_status;
    pub fn schurilu_multilevel_kway(
        a: *const schurilu_csr,
        nlev: i64,
        k: i64,
        minsep: i64,
        options: *const schurilu_partition_options,
        perm: *mut i64,
        lev_ptr: *mut i64,
        levels: *mut i64,
        dom_ptr: *mut i64,
        ndom: *mut i64,
    ) -> schurilu_status;
}
