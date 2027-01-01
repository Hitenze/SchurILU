// C ABI entry points. Argument checks, type dispatch and error handling live
// here; every kernel call goes through adapter.hpp.
#define SCHURILU_BUILDING_SHARED
#include "schurilu.h"

#include "adapter.hpp"

#include <new>
#include <string>
#include <variant>

using namespace schurilu_capi;

#ifndef SCHURILU_KERNEL_VERSION
#define SCHURILU_KERNEL_VERSION "0.2.0"
#endif

struct schurilu_factor {
    std::shared_ptr<const FactorBase> impl;
};

struct schurilu_op {
    NodePtr node;
    schurilu_dtype dtype = 0;
    std::variant<std::monostate, Action<float>, Action<double>, Action<c64>, Action<c128>> action;
};

namespace {

thread_local std::string last_error;

template <class F> schurilu_status guard(F &&body) noexcept {
    try {
        body();
        return SCHURILU_OK;
    } catch (const InvalidArgument &e) {
        last_error = e.what();
        return SCHURILU_ERROR_INVALID_ARGUMENT;
    } catch (const Unsupported &e) {
        last_error = e.what();
        return SCHURILU_ERROR_UNSUPPORTED;
    } catch (const CallbackFailure &e) {
        last_error = e.what();
        return SCHURILU_ERROR_CALLBACK;
    } catch (const std::bad_alloc &) {
        last_error = "out of memory";
        return SCHURILU_ERROR_OUT_OF_MEMORY;
    } catch (const std::length_error &e) {
        last_error = e.what();
        return SCHURILU_ERROR_OUT_OF_MEMORY;
    } catch (const std::exception &e) {
        last_error = e.what();
        return SCHURILU_ERROR_NUMERICAL;
    } catch (...) {
        last_error = "unknown error";
        return SCHURILU_ERROR_INTERNAL;
    }
}

template <class P> void require(P *pointer, const char *name) {
    if (!pointer) invalid(std::string(name) + " must not be null");
}

template <class F> decltype(auto) with_dtype(schurilu_dtype dtype, F &&f) {
    switch (dtype) {
    case SCHURILU_FLOAT32: return f(Tag<float>{});
    case SCHURILU_FLOAT64: return f(Tag<double>{});
    case SCHURILU_COMPLEX64: return f(Tag<c64>{});
    case SCHURILU_COMPLEX128: return f(Tag<c128>{});
    default: invalid("unknown dtype " + std::to_string(dtype));
    }
}

template <class F> decltype(auto) with_itype(schurilu_itype itype, F &&f) {
    switch (itype) {
    case SCHURILU_INT32: return f(Tag<std::int32_t>{});
    case SCHURILU_INT64: return f(Tag<std::int64_t>{});
    default: invalid("unknown index type " + std::to_string(itype));
    }
}

// Validate a matrix passed to a factorization and call f with the typed
// view; rows that are unsorted or hold duplicates are canonicalized first,
// as the Python package does.
template <class F> void with_factor_input(const schurilu_csr *a, F &&f) {
    require(a, "matrix");
    if (a->nrows != a->ncols) invalid("matrix must be square");
    with_dtype(a->dtype, [&](auto t) {
        using T = typename decltype(t)::type;
        with_itype(a->itype, [&](auto i) {
            using I = typename decltype(i)::type;
            auto in = borrow<T, I>(a->nrows, a->ncols, a->indptr, a->indices, a->data, true);
            if (in.canonical) {
                f(in);
            } else {
                const CsrOwned<T> sorted = canonicalize(in);
                f(view(sorted));
            }
        });
    });
}

idx_t leading_block(int64_t nb, idx_t n) {
    if (nb < 0) return n;
    if (nb > n) invalid("nb must be between 0 and n=" + std::to_string(n));
    return nb;
}

idx_t fill_limit(int64_t value, idx_t n, const char *name) {
    if (value < 0) invalid(std::string(name) + " must be >= 0");
    return std::min<idx_t>(value, n);
}

double tolerance(double value, const char *name) {
    if (!(value >= 0) || !std::isfinite(value))
        invalid(std::string(name) + " must be finite and >= 0");
    return value;
}

void store(schurilu_factor **out, std::shared_ptr<const FactorBase> f) {
    *out = new schurilu_factor{std::move(f)};
}

template <class T> Action<T> &action_of(schurilu_op *op) {
    if (!std::holds_alternative<Action<T>>(op->action)) op->action = op->node->make<T>();
    return std::get<Action<T>>(op->action);
}

}  // namespace

extern "C" {

int32_t schurilu_abi_version(void) { return SCHURILU_ABI_VERSION; }

const char *schurilu_version(void) { return SCHURILU_KERNEL_VERSION; }

const char *schurilu_last_error(void) { return last_error.c_str(); }

schurilu_status schurilu_set_complex_contraction(schurilu_dtype dtype,
                                                 schurilu_contraction mode) {
    return guard([&] {
        if (dtype != SCHURILU_COMPLEX64 && dtype != SCHURILU_COMPLEX128)
            invalid("contraction applies to COMPLEX64 or COMPLEX128");
        if (mode < SCHURILU_CONTRACTION_NONE || mode > SCHURILU_CONTRACTION_SECOND)
            invalid("unknown contraction mode");
        set_contraction(dtype, mode);
    });
}

// ----------------------------------------------------------------------------
// Factorizations

schurilu_status schurilu_ilu0(const schurilu_csr *a, int64_t nb, int32_t modified,
                              schurilu_factor **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        with_factor_input(a, [&](const auto &A) {
            store(out, run_ilu0(A, leading_block(nb, A.nrows), modified != 0));
        });
    });
}

schurilu_status schurilu_iluk(const schurilu_csr *a, int64_t nb, const int64_t lfil[3],
                              int32_t modified, schurilu_factor **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        require(lfil, "lfil");
        with_factor_input(a, [&](const auto &A) {
            const idx_t n = A.nrows;
            store(out, run_iluk(A, leading_block(nb, n), fill_limit(lfil[0], n, "lfil (B part)"),
                                fill_limit(lfil[1], n, "lfil (E/F part)"),
                                fill_limit(lfil[2], n, "lfil (S part)"), modified != 0));
        });
    });
}

void schurilu_ilut_options_init(schurilu_ilut_options *o) {
    if (!o) return;
    *o = schurilu_ilut_options{};
    o->nb = -1;
    o->droptol[0] = o->droptol[1] = o->droptol[2] = 1e-2;
    o->lfil[0] = o->lfil[1] = o->lfil[2] = 100;
    o->modified = 0;
    o->drop_fill = 1;
    o->drop_row = 1;
    o->row_scale = SCHURILU_ROW_SCALE_MEAN;
    o->drop_lower = SCHURILU_DROP_LOWER_COEFFICIENT;
}

schurilu_status schurilu_ilut(const schurilu_csr *a, const schurilu_ilut_options *options,
                              schurilu_factor **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        schurilu_ilut_options o;
        schurilu_ilut_options_init(&o);
        if (options) o = *options;
        if (o.row_scale != SCHURILU_ROW_SCALE_MEAN && o.row_scale != SCHURILU_ROW_SCALE_L2)
            invalid("row_scale must be MEAN or L2");
        if (o.drop_lower != SCHURILU_DROP_LOWER_MULTIPLIER &&
            o.drop_lower != SCHURILU_DROP_LOWER_COEFFICIENT)
            invalid("drop_lower must be MULTIPLIER or COEFFICIENT");
        const double tol[3] = {tolerance(o.droptol[0], "droptol (B part)"),
                               tolerance(o.droptol[1], "droptol (E/F part)"),
                               tolerance(o.droptol[2], "droptol (S part)")};
        with_factor_input(a, [&](const auto &A) {
            const idx_t n = A.nrows;
            const idx_t fill[3] = {fill_limit(o.lfil[0], n, "lfil (B part)"),
                                   fill_limit(o.lfil[1], n, "lfil (E/F part)"),
                                   fill_limit(o.lfil[2], n, "lfil (S part)")};
            store(out, run_ilut(A, leading_block(o.nb, n), tol, fill, o.modified != 0,
                                o.drop_fill != 0, o.drop_row != 0,
                                o.row_scale == SCHURILU_ROW_SCALE_L2,
                                o.drop_lower == SCHURILU_DROP_LOWER_COEFFICIENT));
        });
    });
}

schurilu_status schurilu_iluc(const schurilu_csr *a, double droptol, int64_t lfil,
                              schurilu_iluc_drop drop, int32_t symmetrize_pattern,
                              schurilu_factor **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        if (drop < SCHURILU_ILUC_DROP_MATLAB || drop > SCHURILU_ILUC_DROP_INVNORM_GREEDY)
            invalid("invalid iluc drop rule " + std::to_string(drop));
        const double tol = tolerance(droptol, "droptol");
        with_factor_input(a, [&](const auto &A) {
            const idx_t n = A.nrows;
            const idx_t limit = lfil < 0 ? n : std::min<idx_t>(lfil, n);
            store(out, run_iluc(A, tol, limit, drop, symmetrize_pattern != 0));
        });
    });
}

void schurilu_ilutp_options_init(schurilu_ilutp_options *o) {
    if (!o) return;
    *o = schurilu_ilutp_options{{1e-2, 1e-2}, {100, 100}, 0.1, -1};
}

void schurilu_arms_options_init(schurilu_arms_options *o) {
    if (!o) return;
    *o = schurilu_arms_options{};
    o->nlev = 10;
    const double coef[7] = {1.6, 1.6, 1.6, 1.6, 0.004, 0.004, 0.004};
    for (int k = 0; k < 7; ++k) {
        o->droptol[k] = 1e-3 * coef[k];
        o->lfil[k] = -1;
    }
    o->tol_dd = 0.7;
    o->bsize = 30;
    o->permtol = 0.99;
    o->scale = o->last_ordering = o->last_pivot = o->pq_scan_c = 1;
}

schurilu_status schurilu_arms(const schurilu_csr *a, const schurilu_arms_options *options,
                              schurilu_factor **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
#ifdef SCHURILU_WITH_ITSOL
        schurilu_arms_options o;
        schurilu_arms_options_init(&o);
        if (options) o = *options;
        if (o.nlev < 0) invalid("nlev must be >= 0");
        if (o.bsize < 0) invalid("bsize must be >= 0");
        ArmsParams prm;
        prm.nlev = o.nlev;
        prm.bsize = o.bsize;
        for (int k = 0; k < 7; ++k) {
            prm.droptol[k] = tolerance(o.droptol[k], "droptol");
            prm.lfil[k] = o.lfil[k];
        }
        prm.tol_dd = tolerance(o.tol_dd, "tol_dd");
        if (prm.tol_dd > 1) invalid("tol_dd must be in [0, 1]");
        if (!(o.permtol > 0 && o.permtol <= 1)) invalid("permtol must be in (0, 1]");
        prm.permtol = o.permtol;
        prm.scale = o.scale != 0;
        prm.last_ordering = o.last_ordering != 0;
        prm.last_pivot = o.last_pivot != 0;
        prm.scan_c = o.pq_scan_c != 0;
        with_factor_input(a, [&](const auto &A) { store(out, run_arms(A, prm)); });
#else
        (void)a;
        (void)options;
        throw Unsupported("this build of SchurILU does not include ARMS");
#endif
    });
}

int32_t schurilu_has_itsol_methods(void) {
#ifdef SCHURILU_WITH_ITSOL
    return 1;
#else
    return 0;
#endif
}

schurilu_status schurilu_ilutp(const schurilu_csr *a, const schurilu_ilutp_options *options,
                               schurilu_factor **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
#ifdef SCHURILU_WITH_ITSOL
        schurilu_ilutp_options o;
        schurilu_ilutp_options_init(&o);
        if (options) o = *options;
        const double tol[2] = {tolerance(o.droptol[0], "droptol (L)"),
                               tolerance(o.droptol[1], "droptol (U)")};
        const double permtol = tolerance(o.permtol, "permtol");
        with_factor_input(a, [&](const auto &A) {
            const idx_t n = A.nrows;
            const idx_t fill[2] = {fill_limit(o.lfil[0], n, "lfil (L)"),
                                   fill_limit(o.lfil[1], n, "lfil (U)")};
            const idx_t band = o.mband < 0 ? n : std::min<idx_t>(o.mband, n);
            store(out, run_ilutp(A, tol, fill, permtol, band));
        });
#else
        (void)a;
        (void)options;
        throw Unsupported("this build of SchurILU does not include ILUTP");
#endif
    });
}

schurilu_status schurilu_fsai0(const schurilu_csr *a, int32_t assume_positive_definite,
                               schurilu_factor **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        with_factor_input(a, [&](const auto &A) { store(out, run_fsai0(A, assume_positive_definite != 0)); });
    });
}

void schurilu_factor_free(schurilu_factor *factor) { delete factor; }

schurilu_status schurilu_factor_get_info(const schurilu_factor *factor,
                                         schurilu_factor_info *info) {
    return guard([&] {
        require(factor, "factor");
        require(info, "info");
        const FactorBase &f = *factor->impl;
        *info = schurilu_factor_info{f.kind,         f.dtype,
                                     f.n,            f.nb,
                                     f.nnz(),        f.pivots_replaced,
                                     f.first_pivot_replaced, f.column_swaps,
                                     f.levels};
    });
}

schurilu_status schurilu_factor_get_csr(const schurilu_factor *factor, schurilu_part part,
                                        schurilu_csr *view) {
    return guard([&] {
        require(factor, "factor");
        require(view, "view");
        PartView v{};
        if (!factor->impl->part(part, v)) invalid("this factorization has no such part");
        *view = schurilu_csr{v.nrows, v.ncols, SCHURILU_INT64, factor->impl->dtype,
                             v.ptr,   v.idx,   v.val};
    });
}

schurilu_status schurilu_factor_get_diagonal(const schurilu_factor *factor, const void **values,
                                             int64_t *length) {
    return guard([&] {
        require(factor, "factor");
        require(values, "values");
        require(length, "length");
        idx_t len = 0;
        if (!factor->impl->diagonal(values, &len)) invalid("this factorization has no diagonal");
        *length = len;
    });
}

schurilu_status schurilu_factor_get_permutation(const schurilu_factor *factor,
                                                const int64_t **perm, int64_t *length) {
    return guard([&] {
        require(factor, "factor");
        require(perm, "perm");
        require(length, "length");
        const idx_t *p = nullptr;
        idx_t len = 0;
        if (!factor->impl->permutation(&p, &len)) invalid("this factorization has no permutation");
        *perm = p;
        *length = len;
    });
}

// ----------------------------------------------------------------------------
// Operators

namespace {

// Wrap a node in a handle acting in dtype (0: the node's natural dtype).
void make_op(NodePtr node, schurilu_dtype dtype, schurilu_op **out) {
    const schurilu_dtype d = dtype ? dtype : node->natural;
    auto op = std::make_unique<schurilu_op>();
    op->node = std::move(node);
    op->dtype = d;
    // Instantiate now so that type errors surface here, not on first use.
    with_dtype(d, [&](auto t) { action_of<typename decltype(t)::type>(op.get()); });
    *out = op.release();
}

idx_t order(int64_t n) {
    if (n < 0) invalid("operator order must be >= 0");
    return n;
}

}  // namespace

schurilu_status schurilu_op_from_factor(const schurilu_factor *factor, schurilu_dtype dtype,
                                        schurilu_op **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        require(factor, "factor");
        make_op(factor->impl->node(), dtype, out);
    });
}

schurilu_status schurilu_op_identity(int64_t n, schurilu_dtype dtype, schurilu_op **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        with_dtype(dtype, [](auto) {});
        make_op(std::make_shared<IdentityNode>(order(n), dtype), dtype, out);
    });
}

schurilu_status schurilu_op_from_csr(const schurilu_csr *a, schurilu_dtype dtype, schurilu_op **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        require(a, "matrix");
        if (a->nrows != a->ncols) invalid("matrix must be square");
        NodePtr node;
        with_dtype(a->dtype, [&](auto t) {
            using T = typename decltype(t)::type;
            with_itype(a->itype, [&](auto i) {
                using I = typename decltype(i)::type;
                auto in = borrow<T, I>(a->nrows, a->ncols, a->indptr, a->indices, a->data, true);
                node = std::make_shared<MatrixNode<T>>(std::make_shared<const CsrOwned<T>>(copy(in)));
            });
        });
        make_op(std::move(node), dtype, out);
    });
}

schurilu_status schurilu_op_from_dense(int64_t n, schurilu_dtype value_dtype, const void *values,
                                       schurilu_dtype dtype, schurilu_op **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        const idx_t m = order(n);
        if (m > 0) require(values, "values");
        NodePtr node;
        with_dtype(value_dtype, [&](auto t) {
            using T = typename decltype(t)::type;
            const T *v = static_cast<const T *>(values);
            std::vector<T> copy(v, v + m * m);
            for (const T &x : copy)
                if (!finite(x)) invalid("matrix contains NaN or Inf entries");
            node = std::make_shared<DenseNode<T>>(m, std::move(copy));
        });
        make_op(std::move(node), dtype, out);
    });
}

schurilu_status schurilu_op_from_callback(int64_t n, schurilu_dtype callback_dtype, schurilu_callback f,
                                          void *ctx, schurilu_release release, schurilu_dtype dtype,
                                          schurilu_op **out) {
    // The node owns ctx from here on, also when a check below fails.
    std::shared_ptr<CallbackNode> node;
    const schurilu_status status = guard([&] {
        node = std::make_shared<CallbackNode>(0, SCHURILU_FLOAT64, f, ctx, release);
    });
    if (status != SCHURILU_OK) {
        if (release) release(ctx);
        return status;
    }
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        require(reinterpret_cast<void *>(f), "callback");
        with_dtype(callback_dtype, [](auto) {});
        node->n = order(n);
        node->natural = callback_dtype;
        make_op(std::move(node), dtype, out);
    });
}

schurilu_status schurilu_op_permuted(const int64_t *p, const int64_t *q, const schurilu_op *inner,
                                     schurilu_dtype dtype, schurilu_op **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        require(inner, "inner");
        // Without permutations this is the same operator, perhaps in another
        // dtype: share its node rather than adding a copying stage.
        if (!p && !q) return make_op(inner->node, dtype, out);
        const idx_t n = inner->node->n;
        auto perm = [&](const int64_t *v, const char *name) -> std::shared_ptr<const std::vector<idx_t>> {
            if (!v) return nullptr;
            return std::make_shared<const std::vector<idx_t>>(checked_permutation(v, n, name));
        };
        make_op(std::make_shared<PermuteNode>(perm(p, "p"), perm(q, "q"), inner->node), dtype, out);
    });
}

schurilu_status schurilu_op_two_level(const schurilu_factor *partial, const schurilu_op *schur_solver,
                                      schurilu_dtype dtype, schurilu_op **out) {
    return guard([&] {
        require(out, "out");
        *out = nullptr;
        require(partial, "partial");
        require(schur_solver, "schur_solver");
        make_op(two_level_node(partial->impl, schur_solver->node), dtype, out);
    });
}

void schurilu_op_free(schurilu_op *op) { delete op; }

schurilu_status schurilu_op_get_shape(const schurilu_op *op, int64_t *n, schurilu_dtype *dtype) {
    return guard([&] {
        require(op, "op");
        if (n) *n = op->node->n;
        if (dtype) *dtype = op->dtype;
    });
}

schurilu_status schurilu_op_apply(schurilu_op *op, const void *x, void *y) {
    return guard([&] {
        require(op, "op");
        if (op->node->n == 0) return;
        require(x, "x");
        require(y, "y");
        with_dtype(op->dtype, [&](auto t) {
            using T = typename decltype(t)::type;
            action_of<T>(op)(static_cast<const T *>(x), static_cast<T *>(y));
        });
    });
}

void schurilu_krylov_options_init(schurilu_krylov_options *o) {
    if (!o) return;
    *o = schurilu_krylov_options{1e-6, 0.0, 1000, 20, nullptr, nullptr};
}

namespace {

schurilu_status solve(const schurilu_op *A, const schurilu_op *M, schurilu_dtype dtype, const void *b,
                      void *x, const schurilu_krylov_options *options, bool gmres, int64_t *info) {
    return guard([&] {
        require(A, "A");
        schurilu_krylov_options o;
        schurilu_krylov_options_init(&o);
        if (options) o = *options;
        KrylovSettings s;
        s.tol = tolerance(o.tol, "tol");
        s.atol = tolerance(o.atol, "atol");
        if (o.maxiter < 0) invalid("maxiter must be >= 0");
        s.maxiter = o.maxiter;
        if (gmres && o.restart < 1) invalid("restart must be >= 1");
        s.restart = gmres ? o.restart : 0;
        s.progress = o.progress;
        s.ctx = o.progress_ctx;
        if (M && M->node->n != A->node->n) invalid("M and A must have the same order");
        const idx_t n = A->node->n;
        if (n > 0) {
            require(b, "b");
            require(x, "x");
        }
        with_dtype(dtype ? dtype : A->dtype, [&](auto t) {
            using T = typename decltype(t)::type;
            const idx_t result = krylov_solve<T>(A->node, M ? M->node : nullptr, static_cast<const T *>(b),
                                                 static_cast<T *>(x), s);
            if (info) *info = result;
        });
    });
}

}  // namespace

// ---------------------------------------------------------------------------
// Orderings and partitions
// ---------------------------------------------------------------------------

}  // extern "C"

namespace {

// Validate a square matrix whose values are not needed (data may be NULL)
// and call f with its symmetrized pattern graph.
template <class F> void with_pattern(const schurilu_csr *a, F &&f) {
    require(a, "matrix");
    if (a->nrows != a->ncols) invalid("matrix must be square");
    with_itype(a->itype, [&](auto i) {
        using I = typename decltype(i)::type;
        auto in = borrow<double, I>(a->nrows, a->ncols, a->indptr, a->indices, nullptr, false);
        f(pattern_graph(in));
    });
}

void copy_out(const std::vector<idx_t> &v, int64_t *out, const char *name) {
    if (!v.empty()) require(out, name);
    std::copy(v.begin(), v.end(), out);
}

schurilu::part::Options partition_options(const schurilu_partition_options *given, int64_t k,
                                          schurilu::part::Method &method) {
    schurilu_partition_options o;
    schurilu_partition_options_init(&o);
    if (given) o = *given;
    if (!(o.ufactor >= 0.0) || o.ufactor > 1e6) invalid("ufactor must be in [0, 1e6]");
    if (o.niter < 1) invalid("niter must be >= 1");
    if (o.ncuts < 1) invalid("ncuts must be >= 1");
    switch (o.method) {
    case SCHURILU_PARTITION_AUTO:
        method = k < 8 ? schurilu::part::Method::Recursive : schurilu::part::Method::KWay;
        break;
    case SCHURILU_PARTITION_KWAY: method = schurilu::part::Method::KWay; break;
    case SCHURILU_PARTITION_RECURSIVE: method = schurilu::part::Method::Recursive; break;
    default: invalid("unknown partition method");
    }
    schurilu::part::Options p;
    p.ufactor = o.ufactor;
    p.niter = o.niter;
    p.ncuts = o.ncuts;
    p.seed = o.seed;
    p.contig = o.contig != 0;
    return p;
}

}  // namespace

extern "C" {

schurilu_status schurilu_order_rcm(const schurilu_csr *a, int64_t *perm) {
    return guard([&] { with_pattern(a, [&](const auto &g) { copy_out(schurilu::order::rcm(g), perm, "perm"); }); });
}

schurilu_status schurilu_order_amd(const schurilu_csr *a, double dense, int64_t *perm) {
    return guard([&] {
        if (!std::isfinite(dense)) invalid("dense must be finite");
        with_pattern(a, [&](const auto &g) {
            const double d = std::min(std::max(dense, 0.0), double(g.n));
            copy_out(schurilu::order::Amd::run(g, d), perm, "perm");
        });
    });
}

schurilu_status schurilu_order_nd(const schurilu_csr *a, int64_t leaf_size, int64_t *perm) {
    return guard([&] {
        if (leaf_size < 1) invalid("leaf_size must be positive");
        with_pattern(a, [&](const auto &g) {
            copy_out(schurilu::order::NestedDissection::run(g, leaf_size), perm, "perm");
        });
    });
}

schurilu_status schurilu_ddpq(const schurilu_csr *a, double tol, int32_t scan_c, int64_t *p, int64_t *q,
                              int64_t *nb) {
    return guard([&] {
        if (!std::isfinite(tol) || tol < 0 || tol > 1) invalid("tol must be finite and in [0, 1]");
        with_factor_input(a, [&](const auto &A) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(A.val)>>;
            auto [pp, qq, b] = run_ddpq<T>(copy(A), tol, scan_c != 0);
            copy_out(pp, p, "p");
            copy_out(qq, q, "q");
            if (nb) *nb = b;
        });
    });
}

void schurilu_partition_options_init(schurilu_partition_options *o) {
    if (!o) return;
    *o = schurilu_partition_options{SCHURILU_PARTITION_AUTO, 30.0, 10, 1, 0, 0};
}

schurilu_status schurilu_kway_partition(const schurilu_csr *a, int64_t k, const schurilu_partition_options *options,
                                        int64_t *part) {
    return guard([&] {
        if (k < 1) invalid("k must be >= 1");
        schurilu::part::Method method;
        const auto opt = partition_options(options, k, method);
        with_pattern(a, [&](const auto &g) {
            copy_out(schurilu::part::partition(schurilu::part::unit_weights(g), k, method, opt), part, "part");
        });
    });
}

schurilu_status schurilu_multilevel_kway(const schurilu_csr *a, int64_t nlev, int64_t k, int64_t minsep,
                                         const schurilu_partition_options *options, int64_t *perm,
                                         int64_t *lev_ptr, int64_t *levels, int64_t *dom_ptr, int64_t *ndom) {
    return guard([&] {
        if (nlev < 1) invalid("nlev must be >= 1");
        if (k < 2) invalid("k must be >= 2");
        if (minsep < 0) invalid("minsep must be >= 0");
        schurilu::part::Method method;
        const auto opt = partition_options(options, k, method);
        with_pattern(a, [&](const auto &g) {
            auto r = schurilu::part::multilevel_order(g, nlev, k, minsep, method, opt);
            copy_out(r.perm, perm, "perm");
            copy_out(r.lev_ptr, lev_ptr, "lev_ptr");
            if (levels) *levels = int64_t(r.lev_ptr.size()) - 1;
            if (dom_ptr) std::copy(r.dom_ptr.begin(), r.dom_ptr.end(), dom_ptr);
            if (ndom) *ndom = int64_t(r.dom_ptr.size());
        });
    });
}

schurilu_status schurilu_fgmres(const schurilu_op *A, const schurilu_op *M, schurilu_dtype dtype,
                                const void *b, void *x, const schurilu_krylov_options *options,
                                int64_t *info) {
    return solve(A, M, dtype, b, x, options, true, info);
}

schurilu_status schurilu_pcg(const schurilu_op *A, const schurilu_op *M, schurilu_dtype dtype, const void *b,
                             void *x, const schurilu_krylov_options *options, int64_t *info) {
    return solve(A, M, dtype, b, x, options, false, info);
}

}  // extern "C"
