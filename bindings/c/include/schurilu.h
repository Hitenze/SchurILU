/*
 * SchurILU C interface.
 *
 * A stable C ABI over SchurILU's C++ kernels. Every language binding
 * (Rust, Julia, WebAssembly) goes through these functions, so they all run
 * the same compiled kernels with the same floating-point semantics as the
 * Python package's compiled backend.
 *
 * Conventions
 * - Every function that can fail returns a schurilu_status. On failure,
 *   schurilu_last_error() describes the problem for the calling thread.
 * - Matrices are borrowed: the library reads them during the call and never
 *   keeps the pointers. Factors and operators are opaque handles that own
 *   their storage; release them with the matching *_free function.
 * - Complex values are stored as interleaved (real, imaginary) pairs, the
 *   layout of C99 _Complex, std::complex, num_complex and NumPy.
 * - A handle may be used from one thread at a time. Operators keep scratch
 *   space between applications.
 */
#ifndef SCHURILU_H
#define SCHURILU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(SCHURILU_BUILDING_SHARED)
#define SCHURILU_API __declspec(dllexport)
#elif defined(SCHURILU_SHARED)
#define SCHURILU_API __declspec(dllimport)
#else
#define SCHURILU_API
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define SCHURILU_API __attribute__((visibility("default")))
#else
#define SCHURILU_API
#endif

/** Version of this ABI. Incremented on incompatible changes. */
#define SCHURILU_ABI_VERSION 1

/* ------------------------------------------------------------------------ */
/* Status codes, scalar and index types                                      */
/* ------------------------------------------------------------------------ */

typedef int32_t schurilu_status;
enum {
    SCHURILU_OK = 0,
    /** An argument is invalid: a null pointer, a bad size or a malformed matrix. */
    SCHURILU_ERROR_INVALID_ARGUMENT = 1,
    /** Memory allocation failed. */
    SCHURILU_ERROR_OUT_OF_MEMORY = 2,
    /** The computation failed on the data: NaN or Inf, a failed local factorization. */
    SCHURILU_ERROR_NUMERICAL = 3,
    /** The request is valid but not supported, such as a complex operator in a real solve. */
    SCHURILU_ERROR_UNSUPPORTED = 4,
    /** A user callback reported failure. */
    SCHURILU_ERROR_CALLBACK = 5,
    /** An unexpected internal error. */
    SCHURILU_ERROR_INTERNAL = 6
};

typedef int32_t schurilu_dtype;
enum {
    SCHURILU_FLOAT32 = 1,
    SCHURILU_FLOAT64 = 2,
    SCHURILU_COMPLEX64 = 3,
    SCHURILU_COMPLEX128 = 4
};

typedef int32_t schurilu_itype;
enum {
    SCHURILU_INT32 = 1,
    SCHURILU_INT64 = 2
};

/** Version of the library binary, which may be newer than the header. */
SCHURILU_API int32_t schurilu_abi_version(void);

/** Version string of the SchurILU kernels, such as "0.2.0". */
SCHURILU_API const char *schurilu_version(void);

/**
 * Describe the last failure on the calling thread. The string stays valid
 * until the next call into the library from the same thread.
 */
SCHURILU_API const char *schurilu_last_error(void);

/**
 * Complex products may contract a multiply-add, as NumPy does on some
 * platforms. SchurILU's Python extension mirrors NumPy so that its C++ and
 * Python kernels agree bit for bit. Select the same mode here to reproduce
 * the Python extension exactly. The default is SCHURILU_CONTRACTION_NONE.
 * The setting is process-wide; change it only while no computation runs.
 */
typedef int32_t schurilu_contraction;
enum {
    SCHURILU_CONTRACTION_NONE = 0,
    SCHURILU_CONTRACTION_FIRST = 1,
    SCHURILU_CONTRACTION_SECOND = 2
};

/** Set the contraction mode for one complex type (COMPLEX64 or COMPLEX128). */
SCHURILU_API schurilu_status schurilu_set_complex_contraction(schurilu_dtype dtype,
                                                              schurilu_contraction mode);

/* ------------------------------------------------------------------------ */
/* Sparse matrices                                                           */
/* ------------------------------------------------------------------------ */

/**
 * A borrowed compressed sparse row matrix.
 *
 * indptr has nrows + 1 entries, starting at 0 and nondecreasing. indices and
 * data have indptr[nrows] entries. Factorizations require canonical rows:
 * column indices strictly increasing within each row.
 */
typedef struct schurilu_csr {
    int64_t nrows;
    int64_t ncols;
    schurilu_itype itype;
    schurilu_dtype dtype;
    const void *indptr;
    const void *indices;
    const void *data;
} schurilu_csr;

/* ------------------------------------------------------------------------ */
/* Factorizations                                                            */
/* ------------------------------------------------------------------------ */

typedef struct schurilu_factor schurilu_factor;

typedef int32_t schurilu_factor_kind;
enum {
    /** ILU(0), ILU(k), ILUT or Crout ILU, complete or partial. */
    SCHURILU_KIND_ILU = 1,
    /** ILUT with column pivoting. */
    SCHURILU_KIND_ILUTP = 2,
    /** Factorized sparse approximate inverse. */
    SCHURILU_KIND_FSAI = 3,
    /** Algebraic recursive multilevel solver. */
    SCHURILU_KIND_ARMS = 4
};

/** Summary of a factorization. */
typedef struct schurilu_factor_info {
    schurilu_factor_kind kind;
    schurilu_dtype dtype;
    /** Matrix order. */
    int64_t n;
    /** Number of eliminated unknowns. Equal to n for a complete factorization. */
    int64_t nb;
    /** Stored entries, as reported by the Python package's nnz attribute. */
    int64_t nnz;
    /** Zero or tiny pivots replaced during the factorization. */
    int64_t pivots_replaced;
    /** First row with a replaced pivot, or -1. */
    int64_t first_pivot_replaced;
    /** Column interchanges (ILUTP). */
    int64_t column_swaps;
    /** Reduction levels (ARMS). */
    int64_t levels;
} schurilu_factor_info;

/** ILU(0): keep the sparsity pattern of A. nb < 0 selects a complete factorization. */
SCHURILU_API schurilu_status schurilu_ilu0(const schurilu_csr *a, int64_t nb, int32_t modified,
                                           schurilu_factor **out);

/**
 * ILU(k): keep fill up to level lfil[0] in the leading block, lfil[1] in the
 * coupling blocks and lfil[2] in the Schur complement.
 */
SCHURILU_API schurilu_status schurilu_iluk(const schurilu_csr *a, int64_t nb,
                                           const int64_t lfil[3], int32_t modified,
                                           schurilu_factor **out);

typedef int32_t schurilu_row_scale;
enum { SCHURILU_ROW_SCALE_MEAN = 0, SCHURILU_ROW_SCALE_L2 = 1 };

typedef int32_t schurilu_drop_lower;
enum { SCHURILU_DROP_LOWER_MULTIPLIER = 0, SCHURILU_DROP_LOWER_COEFFICIENT = 1 };

/** ILUT options. Initialize with schurilu_ilut_options_init. */
typedef struct schurilu_ilut_options {
    /** Unknowns to eliminate; negative for a complete factorization. Default -1. */
    int64_t nb;
    /** Drop tolerances for the leading block, the couplings and the Schur complement. Default 1e-2. */
    double droptol[3];
    /** Entries kept per row in the same three parts. Default 100. */
    int64_t lfil[3];
    /** Compensate the diagonal for dropped entries. Default 0. */
    int32_t modified;
    /** Drop small fill as it is created. Default 1. */
    int32_t drop_fill;
    /** Filter each completed row. Default 1. */
    int32_t drop_row;
    /** Threshold scale: mean magnitude (default) or 2-norm of the row. */
    schurilu_row_scale row_scale;
    /** Compare lower multipliers (default) or coefficients to the threshold. */
    schurilu_drop_lower drop_lower;
    int32_t reserved;
} schurilu_ilut_options;

SCHURILU_API void schurilu_ilut_options_init(schurilu_ilut_options *options);

/** ILUT with column pivoting (ILUTP) options. */
typedef struct schurilu_ilutp_options {
    double droptol[2]; /**< drop tolerances for L and U (default 1e-2) */
    int64_t lfil[2];   /**< entries kept per row of L and U (default 100), clamped to n */
    double permtol;    /**< pivoting tolerance; 0 disables pivoting (default 0.1) */
    int64_t mband;     /**< columns searched for a pivot; < 0 means n (default -1) */
} schurilu_ilutp_options;

/** Fill an ilutp options struct with the Python package's defaults. */
SCHURILU_API void schurilu_ilutp_options_init(schurilu_ilutp_options *options);

/**
 * ILUT with column pivoting: factors of A[:, perm] (complete only). Part of
 * the ITSOL-derived methods licensed separately; returns
 * SCHURILU_ERROR_UNSUPPORTED in builds without them.
 */
SCHURILU_API schurilu_status schurilu_ilutp(const schurilu_csr *a,
                                            const schurilu_ilutp_options *options,
                                            schurilu_factor **out);

/** ARMS (ITSOL variant) options; the seven droptol and lfil entries apply to
 *  L, U, L^{-1}F, EU^{-1}, the Schur complement, and the last L and U. */
typedef struct schurilu_arms_options {
    int64_t nlev;       /**< maximum reduction levels (default 10) */
    double droptol[7];  /**< default 1e-3 * (1.6, 1.6, 1.6, 1.6, 0.004, 0.004, 0.004) */
    int64_t lfil[7];    /**< entries kept; < 0 means 50 * max(nnz / n, 1) (default) */
    double tol_dd;      /**< diagonal dominance threshold of the ordering, in [0, 1] (0.7) */
    int64_t bsize;      /**< stop reducing at this size (default 30) */
    double permtol;     /**< last-level pivoting tolerance, in (0, 1] (default 0.99) */
    int32_t scale;      /**< scale rows and columns at each level (default 1) */
    int32_t last_ordering; /**< reorder the last level too (default 1) */
    int32_t last_pivot; /**< factor the last level with ILUTP rather than ILUT (default 1) */
    int32_t pq_scan_c;  /**< 1: C scan order of ITSOL (default); 0: MATLAB order */
} schurilu_arms_options;

/** Fill an ARMS options struct with the Python package's defaults. */
SCHURILU_API void schurilu_arms_options_init(schurilu_arms_options *options);

/**
 * ARMS, as schurilu.arms(variant="itsol"). Explicit zeros are dropped and
 * every row must keep an entry. Its natural dtype is FLOAT64 for real input
 * and COMPLEX128 for complex, as ARMSResult.solve applies it. An operator in
 * a narrower dtype rounds the factors to it, as Python does when ARMS
 * preconditions a single-precision Krylov solve. Part of the ITSOL-derived
 * methods; returns
 * SCHURILU_ERROR_UNSUPPORTED in builds without them.
 */
SCHURILU_API schurilu_status schurilu_arms(const schurilu_csr *a, const schurilu_arms_options *options,
                                           schurilu_factor **out);

/** Whether this build includes ILUTP and ARMS (1) or not (0). */
SCHURILU_API int32_t schurilu_has_itsol_methods(void);

/**
 * FSAI(0): the factorized sparse approximate inverse M = L^H L of a
 * Hermitian positive definite matrix, on the lower pattern of A. A must be
 * Hermitian to within 64 eps relative to its diagonal. Positive definiteness
 * is verified when A has a positive diagonal and is strictly or irreducibly
 * diagonally dominant; otherwise the call fails with
 * SCHURILU_ERROR_UNSUPPORTED unless assume_positive_definite is nonzero (the
 * Python package settles that case with LAPACK, which this library does not
 * use). A non-positive local block fails with SCHURILU_ERROR_NUMERICAL.
 */
SCHURILU_API schurilu_status schurilu_fsai0(const schurilu_csr *a, int32_t assume_positive_definite,
                                            schurilu_factor **out);

/** Crout ILU dropping rules, as in schurilu.iluc. */
typedef int32_t schurilu_iluc_drop;
enum {
    SCHURILU_ILUC_DROP_MATLAB = -1,       /**< MATLAB ilu('crout') rule */
    SCHURILU_ILUC_DROP_STANDARD = 0,      /**< ITSOL rule (default) */
    SCHURILU_ILUC_DROP_AVERAGE = 1,
    SCHURILU_ILUC_DROP_INVNORM = 2,
    SCHURILU_ILUC_DROP_INVNORM_SIGN = 3,
    SCHURILU_ILUC_DROP_INVNORM_GREEDY = 4
};

/**
 * Crout ILU (complete factorization only). Real and complex single precision
 * inputs are factored in double precision and the factors rounded back, as
 * the Python package does. lfil < 0 means no limit; larger values are
 * clamped to n. symmetrize_pattern adds explicit zeros so the pattern of A
 * becomes the pattern of A + A^T.
 */
SCHURILU_API schurilu_status schurilu_iluc(const schurilu_csr *a, double droptol, int64_t lfil,
                                           schurilu_iluc_drop drop, int32_t symmetrize_pattern,
                                           schurilu_factor **out);

/** Threshold ILU with separate drop and fill limits for B, E/F and S. */
SCHURILU_API schurilu_status schurilu_ilut(const schurilu_csr *a,
                                           const schurilu_ilut_options *options,
                                           schurilu_factor **out);

/** Release a factorization. Accepts NULL. */
SCHURILU_API void schurilu_factor_free(schurilu_factor *factor);

SCHURILU_API schurilu_status schurilu_factor_get_info(const schurilu_factor *factor,
                                                      schurilu_factor_info *info);

typedef int32_t schurilu_part;
enum {
    /** Strict lower factor, n x n, unit diagonal implied. */
    SCHURILU_PART_L = 1,
    /** Strict upper factor, n x n; the pivots are in the diagonal array. */
    SCHURILU_PART_U = 2,
    /** Approximate Schur complement, (n - nb) x (n - nb). */
    SCHURILU_PART_S = 3,
    /** Transformed lower coupling E inv(U_B), (n - nb) x nb. */
    SCHURILU_PART_E = 4,
    /** Transformed upper coupling inv(L_B) F, nb x (n - nb). */
    SCHURILU_PART_F = 5
};

/**
 * View one part of a factorization without copying. The view has INT64
 * indices and the factor's dtype, and stays valid until the factor is freed.
 * Partial-factorization parts (S, E, F) of a complete factorization fail.
 */
SCHURILU_API schurilu_status schurilu_factor_get_csr(const schurilu_factor *factor,
                                                     schurilu_part part, schurilu_csr *view);

/** View the reciprocal pivots (length n; the first nb entries are used). */
SCHURILU_API schurilu_status schurilu_factor_get_diagonal(const schurilu_factor *factor,
                                                          const void **values, int64_t *length);

/** View the column permutation of an ILUTP factorization (length n). */
SCHURILU_API schurilu_status schurilu_factor_get_permutation(const schurilu_factor *factor,
                                                             const int64_t **perm,
                                                             int64_t *length);

/* ------------------------------------------------------------------------ */
/* Operators                                                                 */
/* ------------------------------------------------------------------------ */

/**
 * A linear action y = op(x) on vectors of one dtype: a matrix-vector product,
 * a preconditioner, or a composition. Operators share the storage of the
 * factors and operators they are built from, so those handles may be freed
 * in any order.
 */
typedef struct schurilu_op schurilu_op;

/**
 * The inverse action of a factorization, in the given dtype. Pass 0 for the
 * factor's natural dtype. Factor values are converted to a requested dtype
 * as NumPy would cast them; complex factors cannot act in real arithmetic.
 */
SCHURILU_API schurilu_status schurilu_op_from_factor(const schurilu_factor *factor,
                                                     schurilu_dtype dtype, schurilu_op **out);

/** The identity on vectors of length n. */
SCHURILU_API schurilu_status schurilu_op_identity(int64_t n, schurilu_dtype dtype, schurilu_op **out);

/**
 * y = A x for a square sparse matrix, which is copied. Rows need not be
 * sorted; duplicates are summed in stored order. dtype 0 means A's dtype.
 */
SCHURILU_API schurilu_status schurilu_op_from_csr(const schurilu_csr *a, schurilu_dtype dtype,
                                                  schurilu_op **out);

/** y = A x for a dense row-major n x n matrix of type value_dtype, which is copied. */
SCHURILU_API schurilu_status schurilu_op_from_dense(int64_t n, schurilu_dtype value_dtype,
                                                    const void *values, schurilu_dtype dtype,
                                                    schurilu_op **out);

/**
 * A user action y = f(ctx, x) on vectors of length n and type
 * callback_dtype. The callback returns 0 on success; a nonzero return or a
 * non-finite output makes the calling function fail with
 * SCHURILU_ERROR_CALLBACK. Used in another dtype, vectors are converted.
 * Operators composed from this one share the callback; release (may be
 * NULL) is called with ctx once the last of them is freed, or right away if
 * this function fails. f may be called from any thread that applies one of
 * those operators.
 */
typedef int (*schurilu_callback)(void *ctx, const void *x, void *y);
typedef void (*schurilu_release)(void *ctx);
SCHURILU_API schurilu_status schurilu_op_from_callback(int64_t n, schurilu_dtype callback_dtype,
                                                       schurilu_callback f, void *ctx,
                                                       schurilu_release release,
                                                       schurilu_dtype dtype, schurilu_op **out);

/**
 * y = Q (inner (P x)) for optional permutations: rhs[i] = x[p[i]], then
 * y[q[i]] = z[i]. Either array may be NULL; both are copied. With both NULL
 * the result is inner itself in the requested dtype, at no extra cost.
 */
SCHURILU_API schurilu_status schurilu_op_permuted(const int64_t *p, const int64_t *q,
                                                  const schurilu_op *inner, schurilu_dtype dtype,
                                                  schurilu_op **out);

/**
 * The two-level preconditioner of a partial ILU factorization (nb < n) with
 * a solver for its Schur complement, as schurilu.TwoLevel:
 * z = L_B \ b_B, y = solver(b_C - E z), x_B = U_B \ (z - F y), x_C = y.
 * dtype 0 means the result type of the factor and the solver.
 */
SCHURILU_API schurilu_status schurilu_op_two_level(const schurilu_factor *partial,
                                                   const schurilu_op *schur_solver,
                                                   schurilu_dtype dtype, schurilu_op **out);

SCHURILU_API void schurilu_op_free(schurilu_op *op);

/** Order and dtype of an operator. */
SCHURILU_API schurilu_status schurilu_op_get_shape(const schurilu_op *op, int64_t *n,
                                                   schurilu_dtype *dtype);

/** Compute y = op(x). x and y have op's order and dtype and must not overlap. */
SCHURILU_API schurilu_status schurilu_op_apply(schurilu_op *op, const void *x, void *y);

/* ------------------------------------------------------------------------ */
/* Orderings and partitions                                                 */
/*                                                                          */
/* The graph functions use only the pattern of the square matrix a, made    */
/* symmetric without its diagonal; a->data may be NULL. Permutations are    */
/* new-to-old: row i of the reordered matrix is row perm[i] of a.           */
/* Output arrays are caller-allocated.                                      */
/* ------------------------------------------------------------------------ */

/** Reverse Cuthill-McKee ordering into perm[n] (schurilu.rcm). */
SCHURILU_API schurilu_status schurilu_order_rcm(const schurilu_csr *a, int64_t *perm);

/**
 * Approximate minimum degree ordering into perm[n] (schurilu.amd). Rows
 * denser than max(16, dense * sqrt(n)) are ordered last; Python's default
 * dense is 10. dense is clamped to [0, n].
 */
SCHURILU_API schurilu_status schurilu_order_amd(const schurilu_csr *a, double dense, int64_t *perm);

/** Nested dissection ordering into perm[n] (schurilu.nested_dissection; default leaf_size 256). */
SCHURILU_API schurilu_status schurilu_order_nd(const schurilu_csr *a, int64_t leaf_size, int64_t *perm);

/**
 * Diagonally dominant row and column permutations (schurilu.ddpq): p[n]
 * and q[n] new-to-old, and nb, the size of the leading block whose pivots
 * pass the dominance test. Uses the values, after canonicalizing a and
 * removing explicit zeros. tol is in [0, 1] (Python's default 0.1);
 * scan_c selects the "c" row scan instead of the "matlab" one (default).
 */
SCHURILU_API schurilu_status schurilu_ddpq(const schurilu_csr *a, double tol, int32_t scan_c, int64_t *p,
                                           int64_t *q, int64_t *nb);

/** Partitioning algorithm. */
typedef enum schurilu_partition_method {
    SCHURILU_PARTITION_AUTO = -1,     /**< recursive bisection when k < 8, else k-way */
    SCHURILU_PARTITION_KWAY = 0,
    SCHURILU_PARTITION_RECURSIVE = 1
} schurilu_partition_method;

/** Graph partitioning options. */
typedef struct schurilu_partition_options {
    int32_t method;   /**< a schurilu_partition_method (default AUTO) */
    double ufactor;   /**< allowed imbalance, in thousandths (default 30) */
    int64_t niter;    /**< refinement passes (default 10) */
    int64_t ncuts;    /**< independent trials, best kept (default 1) */
    uint64_t seed;    /**< random seed (default 0) */
    int32_t contig;   /**< nonzero: make parts connected (default 0) */
} schurilu_partition_options;

/** Fill partition options with the Python package's defaults. */
SCHURILU_API void schurilu_partition_options_init(schurilu_partition_options *options);

/** Partition the graph of a into k parts: part[n] receives labels in [0, k) (schurilu.kway_partition). */
SCHURILU_API schurilu_status schurilu_kway_partition(const schurilu_csr *a, int64_t k,
                                                     const schurilu_partition_options *options, int64_t *part);

/**
 * Multilevel ordering by repeated k-way partitioning
 * (schurilu.multilevel_partition_kway). perm[n] is new-to-old; lev_ptr,
 * with room for nlev + 1 entries, receives levels + 1 offsets of the
 * levels in perm. dom_ptr (optional, room for 1 + k * (nlev - 1) entries)
 * receives ndom offsets of the domains. Python's defaults: nlev 2, k 4,
 * minsep 16.
 */
SCHURILU_API schurilu_status schurilu_multilevel_kway(const schurilu_csr *a, int64_t nlev, int64_t k,
                                                      int64_t minsep, const schurilu_partition_options *options,
                                                      int64_t *perm, int64_t *lev_ptr, int64_t *levels,
                                                      int64_t *dom_ptr, int64_t *ndom);

/* ------------------------------------------------------------------------ */
/* Krylov solvers                                                           */
/* ------------------------------------------------------------------------ */

/** Called after each iteration with the current residual norm estimate. */
typedef void (*schurilu_progress)(void *ctx, double residual_norm);

/** Krylov solver options. */
typedef struct schurilu_krylov_options {
    double tol;         /**< relative tolerance, against ||b|| (default 1e-6) */
    double atol;        /**< absolute tolerance (default 0) */
    int64_t maxiter;    /**< iteration limit (default 1000) */
    int64_t restart;    /**< FGMRES restart length (default 20); ignored by PCG */
    schurilu_progress progress; /**< optional; NULL by default */
    void *progress_ctx;
} schurilu_krylov_options;

/** Fill a Krylov options struct with the Python package's defaults. */
SCHURILU_API void schurilu_krylov_options_init(schurilu_krylov_options *options);

/**
 * Solve A x = b by restarted flexible GMRES with right preconditioner M
 * (NULL: none), as schurilu.fgmres does with the compiled backend: the same
 * iteration in working type dtype (0: A's dtype), the same rescaling of
 * explicit matrices with extreme entries, residuals checked in double
 * precision. b and x have type dtype; x holds the initial guess on entry and
 * the solution on return. info receives 0 on convergence, otherwise the
 * number of iterations used. The stopping threshold uses ||b|| computed by
 * this library, where Python uses BLAS nrm2; the two may differ in the last
 * bit.
 */
SCHURILU_API schurilu_status schurilu_fgmres(const schurilu_op *A, const schurilu_op *M,
                                             schurilu_dtype dtype, const void *b, void *x,
                                             const schurilu_krylov_options *options, int64_t *info);

/**
 * Solve a Hermitian positive definite system by preconditioned conjugate
 * gradients, as schurilu.pcg. info receives 0 on convergence, -k after a
 * breakdown at iteration k (non-positive curvature), otherwise the
 * iteration limit.
 */
SCHURILU_API schurilu_status schurilu_pcg(const schurilu_op *A, const schurilu_op *M, schurilu_dtype dtype,
                                          const void *b, void *x, const schurilu_krylov_options *options,
                                          int64_t *info);

#ifdef __cplusplus
}
#endif

#endif /* SCHURILU_H */
