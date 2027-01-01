// Typed adapter between the C ABI and SchurILU's C++ kernels.
//
// This is the only file that includes the kernel headers in src/cpp or calls
// into them. The kernels are used unchanged; when their signatures change,
// only this file needs updating.
//
// Where SchurILU's Python package prepares arguments before calling a kernel
// (clamping fill limits, scaling for the Krylov solvers, composing
// preconditioners), this file reproduces that preparation so that every
// binding gets the Python package's results.
#pragma once

#include "common.hpp"
#include "ilu.hpp"
#include "fsai.hpp"
#include "iluc.hpp"
#include "krylov.hpp"
#include "ddpq.hpp"
#include "order.hpp"
#include "partition.hpp"
#ifdef SCHURILU_WITH_ITSOL
#include "arms.hpp"
#include "ilutp.hpp"
#endif
#include "operators.hpp"
#include "arms_solve.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace schurilu_capi {

using schurilu::idx_t;
using c64 = std::complex<float>;
using c128 = std::complex<double>;
template <class T> using Action = schurilu::Action<T>;
template <class T> using real_t = schurilu::real_t<T>;
template <class T> constexpr bool is_complex_v = schurilu::is_complex<T>::value;

// Error categories, mapped to status codes at the C boundary. Exceptions
// thrown by the kernels themselves count as numerical failures.
struct InvalidArgument : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct CallbackFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] inline void invalid(const std::string &message) { throw InvalidArgument(message); }

inline void one_vector(idx_t w) {
    if (w != 1) throw Unsupported("this operator applies to one vector at a time");
}

template <class T> struct Tag {
    using type = T;
};

// schurilu_dtype codes.
constexpr std::int32_t f32_code = 1, f64_code = 2, c64_code = 3, c128_code = 4;

template <class T> constexpr std::int32_t dtype_of() {
    if constexpr (std::is_same_v<T, float>) return f32_code;
    else if constexpr (std::is_same_v<T, double>) return f64_code;
    else if constexpr (std::is_same_v<T, c64>) return c64_code;
    else return c128_code;
}

// NumPy's result_type for two working types.
inline std::int32_t promote(std::int32_t a, std::int32_t b) {
    const bool complex = a >= c64_code || b >= c64_code;
    const bool dbl = a == f64_code || a == c128_code || b == f64_code || b == c128_code;
    return complex ? (dbl ? c128_code : c64_code) : (dbl ? f64_code : f32_code);
}

template <class A, class B> struct promoted {
    static constexpr bool complex = is_complex_v<A> || is_complex_v<B>;
    static constexpr bool dbl = std::is_same_v<real_t<A>, double> || std::is_same_v<real_t<B>, double>;
    using real = std::conditional_t<dbl, double, float>;
    using type = std::conditional_t<complex, std::complex<real>, real>;
};
template <class A, class B> using promote_t = typename promoted<A, B>::type;

// ---------------------------------------------------------------------------
// Sparse storage
// ---------------------------------------------------------------------------

// A borrowed CSR matrix with the caller's index type.
template <class T, class I> struct CsrIn {
    idx_t nrows = 0, ncols = 0;
    const I *ptr = nullptr;
    const I *col = nullptr;
    const T *val = nullptr;
    bool canonical = true;  // every row strictly increasing
    idx_t nnz() const { return idx_t(ptr[nrows]); }
};

// An owned CSR matrix with 64-bit indices, the layout the kernels produce.
template <class T> struct CsrOwned {
    idx_t nrows = 0, ncols = 0;
    std::vector<idx_t> ptr{0};
    std::vector<idx_t> idx;
    std::vector<T> val;

    idx_t nnz() const { return idx_t(idx.size()); }
    schurilu::Csr<T> kernel() const { return {nrows, ptr.data(), idx.data(), val.data()}; }
};

template <class T> inline bool finite(T x) { return schurilu::finite(x); }

// Validate a borrowed matrix the way the Python extension validates input:
// well-formed indptr, column indices in range and finite values. Rows that
// are not strictly increasing are allowed and recorded in `canonical`.
template <class T, class I>
CsrIn<T, I> borrow(idx_t nrows, idx_t ncols, const void *indptr, const void *indices,
                   const void *data, bool need_values = true) {
    if (nrows < 0 || ncols < 0) invalid("matrix dimensions must be nonnegative");
    if (!indptr) invalid("indptr must not be null");
    CsrIn<T, I> a;
    a.nrows = nrows;
    a.ncols = ncols;
    a.ptr = static_cast<const I *>(indptr);
    a.col = static_cast<const I *>(indices);
    a.val = static_cast<const T *>(data);
    if (a.ptr[0] != 0) invalid("indptr must start at 0");
    for (idx_t i = 0; i < nrows; ++i)
        if (a.ptr[i + 1] < a.ptr[i]) invalid("indptr must be non-decreasing");
    const idx_t nnz = a.nnz();
    if (nnz > 0 && !a.col) invalid("indices must not be null");
    if (nnz > 0 && need_values && !a.val) invalid("data must not be null");
    for (idx_t i = 0; i < nrows; ++i) {
        idx_t previous = -1;
        for (idx_t k = a.ptr[i]; k < idx_t(a.ptr[i + 1]); ++k) {
            const idx_t j = a.col[k];
            if (j < 0 || j >= ncols) invalid("column index out of range");
            if (j <= previous) a.canonical = false;
            previous = j;
        }
    }
    if (need_values && a.val)
        for (idx_t k = 0; k < nnz; ++k)
            if (!finite(a.val[k])) invalid("matrix contains NaN or Inf entries");
    return a;
}

template <class T, class I> CsrOwned<T> copy(const CsrIn<T, I> &a) {
    CsrOwned<T> m;
    m.nrows = a.nrows;
    m.ncols = a.ncols;
    m.ptr.assign(a.ptr, a.ptr + a.nrows + 1);
    m.idx.assign(a.col, a.col + a.nnz());
    m.val.assign(a.val, a.val + a.nnz());
    return m;
}

// Convert a scalar the way NumPy casts arrays: round each real part to the
// nearest representable value; real to complex sets a zero imaginary part.
template <class To, class From> inline To cast(From x) {
    if constexpr (std::is_same_v<To, From>) {
        return x;
    } else if constexpr (is_complex_v<To>) {
        using R = real_t<To>;
        if constexpr (is_complex_v<From>)
            return To(static_cast<R>(x.real()), static_cast<R>(x.imag()));
        else
            return To(static_cast<R>(x), R(0));
    } else {
        static_assert(!is_complex_v<From>, "complex values cannot be cast to a real type");
        return static_cast<To>(x);
    }
}

template <class To, class From> constexpr bool castable_v = is_complex_v<To> || !is_complex_v<From>;

template <class To, class From> std::vector<To> cast_all(const std::vector<From> &v) {
    std::vector<To> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = cast<To>(v[i]);
    return out;
}

template <class To, class From> CsrOwned<To> cast_csr(const CsrOwned<From> &a) {
    CsrOwned<To> m;
    m.nrows = a.nrows;
    m.ncols = a.ncols;
    m.ptr = a.ptr;
    m.idx = a.idx;
    m.val = cast_all<To>(a.val);
    return m;
}

template <class To, class From> [[noreturn]] void complex_to_real() {
    throw Unsupported("a complex operator cannot act in real arithmetic");
}

template <class T> using Wide = std::conditional_t<is_complex_v<T>, c128, double>;

// Sort each row and sum duplicate entries, as SchurILU's Python package
// canonicalizes input (schurilu.utils._canonical_csr): duplicates are added
// in at least double precision in stored order, then rounded to T. SciPy
// leaves the order of three or more duplicates of one entry unspecified.
template <class T, class I> CsrOwned<T> canonicalize(const CsrIn<T, I> &a) {
    using W = promote_t<Wide<T>, T>;
    CsrOwned<T> m;
    m.nrows = a.nrows;
    m.ncols = a.ncols;
    m.ptr.assign(1, 0);
    m.ptr.reserve(a.nrows + 1);
    std::vector<std::pair<idx_t, idx_t>> row;  // (column, position)
    for (idx_t i = 0; i < a.nrows; ++i) {
        row.clear();
        for (idx_t k = a.ptr[i]; k < idx_t(a.ptr[i + 1]); ++k) row.emplace_back(idx_t(a.col[k]), k);
        std::stable_sort(row.begin(), row.end(),
                         [](const auto &x, const auto &y) { return x.first < y.first; });
        for (size_t r = 0; r < row.size();) {
            const idx_t j = row[r].first;
            T value = a.val[row[r].second];
            if (r + 1 < row.size() && row[r + 1].first == j) {
                W sum = cast<W>(value);
                while (++r < row.size() && row[r].first == j) sum += cast<W>(a.val[row[r].second]);
                value = cast<T>(sum);
                if (!finite(value))
                    invalid("matrix contains NaN or Inf entries in the working precision");
            } else {
                ++r;
            }
            m.idx.push_back(j);
            m.val.push_back(value);
        }
        m.ptr.push_back(idx_t(m.idx.size()));
    }
    return m;
}

template <class T> CsrIn<T, idx_t> view(const CsrOwned<T> &m) {
    CsrIn<T, idx_t> a;
    a.nrows = m.nrows;
    a.ncols = m.ncols;
    a.ptr = m.ptr.data();
    a.col = m.idx.data();
    a.val = m.val.data();
    return a;
}

// Rows [first, last) of a, keeping columns [lo, hi) shifted by -lo, in their
// stored order. This reproduces SciPy's CSR slicing.
template <class T>
CsrOwned<T> slice(const CsrOwned<T> &a, idx_t first, idx_t last, idx_t lo, idx_t hi) {
    CsrOwned<T> out;
    out.nrows = last - first;
    out.ncols = hi - lo;
    out.ptr.assign(1, 0);
    out.ptr.reserve(out.nrows + 1);
    for (idx_t i = first; i < last; ++i) {
        for (idx_t k = a.ptr[i]; k < a.ptr[i + 1]; ++k) {
            const idx_t j = a.idx[k];
            if (j >= lo && j < hi) {
                out.idx.push_back(j - lo);
                out.val.push_back(a.val[k]);
            }
        }
        out.ptr.push_back(idx_t(out.idx.size()));
    }
    return out;
}

template <class T> CsrOwned<T> owned(schurilu::CsrBuilder<T> &&b, idx_t nrows, idx_t ncols) {
    CsrOwned<T> m;
    m.nrows = nrows;
    m.ncols = ncols;
    m.ptr = std::move(b.ptr);
    m.idx = std::move(b.idx);
    m.val = std::move(b.val);
    return m;
}

inline std::vector<idx_t> checked_permutation(const std::int64_t *p, idx_t n, const char *name) {
    std::vector<idx_t> out(p, p + n);
    std::vector<char> seen(n, 0);
    for (idx_t i = 0; i < n; ++i) {
        if (out[i] < 0 || out[i] >= n || seen[out[i]])
            invalid(std::string(name) + " must be a permutation of 0..n-1");
        seen[out[i]] = 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

// A recipe for a linear action that can be instantiated in any of the four
// working types, like the Python extension's operator descriptors.
// What the Krylov drivers need to know about an explicit matrix, as the
// Python package reads it from A.data (sparse) or A (dense).
struct MatrixInfo {
    idx_t stored = 0, ncols = 0;
    double first = 0;    // max(|re|, |im|) of the first stored value
    double largest = 0;  // max(|re|, |im|) over the stored values
};

struct Node;
using NodePtr = std::shared_ptr<const Node>;

struct Node {
    idx_t n = 0;
    std::int32_t natural = 0;  // schurilu_dtype the node acts in by default
    virtual ~Node() = default;
    // Explicit matrices (sparse or dense) report their values; the Krylov
    // drivers rescale them by powers of two, as the Python package does.
    virtual const MatrixInfo *matrix() const { return nullptr; }
    // Binary exponent of the largest component of |A| |x| (x given by its magnitudes), or
    // INT_MAX if the product overflows.
    virtual int product_exponent(const std::vector<double> &) const { return std::numeric_limits<int>::max(); }
    // The matrix with values cast to promote(dtype, work) and scaled by
    // 2^-exponent.
    virtual NodePtr scaled_matrix(std::int32_t, int) const { return nullptr; }
    virtual Action<float> f32() const = 0;
    virtual Action<double> f64() const = 0;
    virtual Action<c64> c64_() const = 0;
    virtual Action<c128> c128_() const = 0;

    template <class T> Action<T> make() const {
        if constexpr (std::is_same_v<T, float>) return f32();
        else if constexpr (std::is_same_v<T, double>) return f64();
        else if constexpr (std::is_same_v<T, c64>) return c64_();
        else return c128_();
    }
};

template <class Derived> struct NodeImpl : Node {
    Action<float> f32() const override { return self().template build<float>(); }
    Action<double> f64() const override { return self().template build<double>(); }
    Action<c64> c64_() const override { return self().template build<c64>(); }
    Action<c128> c128_() const override { return self().template build<c128>(); }

  private:
    const Derived &self() const { return static_cast<const Derived &>(*this); }
};

struct IdentityNode : NodeImpl<IdentityNode> {
    IdentityNode(idx_t order, std::int32_t dtype) {
        n = order;
        natural = dtype;
    }
    template <class T> Action<T> build() const {
        return [n = n](const T *x, T *y, idx_t w) { std::copy_n(x, n * w, y); };
    }
};

// np.ldexp on a real value, or SchurILU's scale_power2 on a complex one:
// ldexp(re) + 1j * ldexp(im), whose NumPy evaluation turns some signed
// zeros positive.
template <class T> T numpy_scale(T v, int e) {
    if constexpr (is_complex_v<T>) {
        using R = real_t<T>;
        const R re = std::ldexp(v.real(), e), im = std::ldexp(v.imag(), e);
        // 1j * im is (0 * im - 1 * 0) + (0 * 0 + 1 * im) j; adding re then adds
        // the real parts and adds 0 to the imaginary one.
        return T(re + (R(0) * im - R(0)), R(0) + (R(0) + im));
    } else {
        return std::ldexp(v, e);
    }
}

template <class T> double peak_of(T v) {
    return std::max(std::abs(double(std::real(v))), std::abs(double(std::imag(v))));
}

template <class Tm> MatrixInfo info_of(const std::vector<Tm> &values, idx_t ncols) {
    MatrixInfo m;
    m.stored = idx_t(values.size());
    m.ncols = ncols;
    if (!values.empty()) m.first = peak_of(values[0]);
    for (const Tm &v : values) m.largest = std::max(m.largest, peak_of(v));
    return m;
}

template <class F> int product_exponent_of(idx_t rows, F &&row) {
    double largest = 0;
    for (idx_t i = 0; i < rows; ++i) {
        const double v = row(i);
        if (!std::isfinite(v)) return std::numeric_limits<int>::max();
        largest = std::max(largest, v);
    }
    int e = 0;
    std::frexp(largest, &e);
    return e;
}

// Call f with promote_t<Tm, W> for the working type W named by a dtype code.
template <class Tm, class F> auto with_promoted(std::int32_t work, F &&f) {
    switch (work) {
    case f32_code: return f(Tag<promote_t<Tm, float>>{});
    case f64_code: return f(Tag<promote_t<Tm, double>>{});
    case c64_code: return f(Tag<promote_t<Tm, c64>>{});
    default: return f(Tag<promote_t<Tm, c128>>{});
    }
}

// y = A x for a sparse matrix, the Python extension's "csr" operator. The
// matrix values are cast to the working type.
template <class Tm> struct MatrixNode : NodeImpl<MatrixNode<Tm>> {
    std::shared_ptr<const CsrOwned<Tm>> a;
    MatrixInfo info;

    explicit MatrixNode(std::shared_ptr<const CsrOwned<Tm>> matrix)
        : a(std::move(matrix)), info(info_of(a->val, a->ncols)) {
        this->n = a->nrows;
        this->natural = dtype_of<Tm>();
    }

    const MatrixInfo *matrix() const override { return &info; }

    int product_exponent(const std::vector<double> &x) const override {
        return product_exponent_of(a->nrows, [&](idx_t i) {
            double sum = 0;
            for (idx_t k = a->ptr[i]; k < a->ptr[i + 1]; ++k) sum += double(std::abs(a->val[k])) * x[a->idx[k]];
            return sum;
        });
    }

    NodePtr scaled_matrix(std::int32_t work, int exponent) const override {
        return with_promoted<Tm>(work, [&](auto t) -> NodePtr {
            using Tl = typename decltype(t)::type;
            auto m = std::make_shared<CsrOwned<Tl>>(cast_csr<Tl>(*a));
            for (Tl &v : m->val) v = numpy_scale(v, -exponent);
            return std::make_shared<MatrixNode<Tl>>(std::move(m));
        });
    }

    template <class T> Action<T> build() const {
        if constexpr (!castable_v<T, Tm>) {
            complex_to_real<T, Tm>();
        } else if constexpr (std::is_same_v<T, Tm>) {
            return [m = a, k = a->kernel()](const T *x, T *y, idx_t w) { k(x, y, w); };
        } else {
            auto m = std::make_shared<const CsrOwned<T>>(cast_csr<T>(*a));
            return [m, k = m->kernel()](const T *x, T *y, idx_t w) { k(x, y, w); };
        }
    }
};

// y = A x for a dense row-major matrix, as the Python extension's "dense".
template <class Tm> struct DenseNode : NodeImpl<DenseNode<Tm>> {
    std::shared_ptr<const std::vector<Tm>> a;
    MatrixInfo info;

    DenseNode(idx_t order, std::vector<Tm> values)
        : a(std::make_shared<const std::vector<Tm>>(std::move(values))), info(info_of(*a, order)) {
        this->n = order;
        this->natural = dtype_of<Tm>();
    }

    const MatrixInfo *matrix() const override { return &info; }

    int product_exponent(const std::vector<double> &x) const override {
        return product_exponent_of(this->n, [&](idx_t i) {
            double sum = 0;
            for (idx_t j = 0; j < this->n; ++j) sum += double(std::abs((*a)[i * this->n + j])) * x[j];
            return sum;
        });
    }

    NodePtr scaled_matrix(std::int32_t work, int exponent) const override {
        return with_promoted<Tm>(work, [&](auto t) -> NodePtr {
            using Tl = typename decltype(t)::type;
            std::vector<Tl> v = cast_all<Tl>(*a);
            for (Tl &x : v) x = numpy_scale(x, -exponent);
            return std::make_shared<DenseNode<Tl>>(this->n, std::move(v));
        });
    }

    template <class T> Action<T> build() const {
        if constexpr (!castable_v<T, Tm>) {
            complex_to_real<T, Tm>();
        } else {
            std::shared_ptr<const std::vector<T>> values;
            if constexpr (std::is_same_v<T, Tm>) values = a;
            else values = std::make_shared<const std::vector<T>>(cast_all<T>(*a));
            return [values, n = this->n](const T *x, T *y, idx_t w) {
                one_vector(w);
                const T *v = values->data();
                for (idx_t i = 0; i < n; ++i) {
                    T sum = 0;
                    for (idx_t j = 0; j < n; ++j) sum += schurilu::mul(v[i * n + j], x[j]);
                    y[i] = sum;
                }
            };
        }
    }
};

// A user callback y = f(x) in a fixed dtype. Other working types convert
// the vectors, as the Python extension converts a callback's result.
using CallbackFn = int (*)(void *ctx, const void *x, void *y);
using ReleaseFn = void (*)(void *ctx);

struct CallbackNode : NodeImpl<CallbackNode> {
    CallbackFn fn;
    void *ctx;
    ReleaseFn release;

    CallbackNode(idx_t order, std::int32_t dtype, CallbackFn f, void *c, ReleaseFn r)
        : fn(f), ctx(c), release(r) {
        n = order;
        natural = dtype;
    }
    CallbackNode(const CallbackNode &) = delete;
    CallbackNode &operator=(const CallbackNode &) = delete;
    ~CallbackNode() override {
        if (release) release(ctx);
    }

    template <class V> static void check_output(const V *y, idx_t n) {
        for (idx_t i = 0; i < n; ++i)
            if (!finite(y[i])) throw CallbackFailure("operator callback returned NaN or Inf");
    }

    template <class Tc, class T> Action<T> typed() const {
        if constexpr (!castable_v<T, Tc>) {
            complex_to_real<T, Tc>();
        } else if constexpr (!castable_v<Tc, T>) {
            throw Unsupported("a real callback cannot act on complex vectors");
        } else if constexpr (std::is_same_v<T, Tc>) {
            return [fn = fn, ctx = ctx, n = n](const T *x, T *y, idx_t w) {
                one_vector(w);
                if (fn(ctx, x, y) != 0) throw CallbackFailure("operator callback failed");
                check_output(y, n);
            };
        } else {
            return [fn = fn, ctx = ctx, n = n, in = std::vector<Tc>(n), out = std::vector<Tc>(n)](
                       const T *x, T *y, idx_t w) mutable {
                one_vector(w);
                for (idx_t i = 0; i < n; ++i) in[i] = cast<Tc>(x[i]);
                if (fn(ctx, in.data(), out.data()) != 0) throw CallbackFailure("operator callback failed");
                check_output(out.data(), n);
                for (idx_t i = 0; i < n; ++i) y[i] = cast<T>(out[i]);
            };
        }
    }

    template <class T> Action<T> build() const {
        switch (natural) {
        case f32_code: return typed<float, T>();
        case f64_code: return typed<double, T>();
        case c64_code: return typed<c64, T>();
        default: return typed<c128, T>();
        }
    }
};

// rhs[i] = x[p[i]], z = inner(rhs), y[q[i]] = z[i], as one stage of the
// kernels' loop-based chain.
template <class T> Action<T> permuted(idx_t n, const idx_t *p, const idx_t *q, Action<T> inner) {
    std::vector<schurilu::Stage<T>> stage;
    stage.push_back(schurilu::order_stage<T>(n, p, q, {}));
    return schurilu::chain<T>(std::move(stage), std::move(inner));
}

// Optional row and column permutations around another operator, the Python
// extension's "permute": rhs[i] = x[p[i]], then y[q[i]] = z[i].
struct PermuteNode : NodeImpl<PermuteNode> {
    std::shared_ptr<const std::vector<idx_t>> p, q;
    NodePtr inner;

    PermuteNode(std::shared_ptr<const std::vector<idx_t>> rows,
                std::shared_ptr<const std::vector<idx_t>> cols, NodePtr op)
        : p(std::move(rows)), q(std::move(cols)), inner(std::move(op)) {
        n = inner->n;
        natural = inner->natural;
    }

    template <class T> Action<T> build() const {
        auto action = permuted<T>(n, p ? p->data() : nullptr, q ? q->data() : nullptr,
                                            inner->make<T>());
        return [p = p, q = q, action = std::move(action)](const T *x, T *y, idx_t w) mutable { action(x, y, w); };
    }
};

// ---------------------------------------------------------------------------
// Factorizations
// ---------------------------------------------------------------------------

struct PartView {
    idx_t nrows, ncols;
    const idx_t *ptr, *idx;
    const void *val;
};

constexpr std::int32_t kind_ilu = 1, kind_ilutp = 2, kind_fsai = 3, kind_arms = 4;
constexpr std::int32_t part_l = 1, part_u = 2, part_s = 3, part_e = 4, part_f = 5;

struct FactorBase : std::enable_shared_from_this<FactorBase> {
    std::int32_t kind = 0, dtype = 0;
    idx_t n = 0, nb = 0;
    idx_t pivots_replaced = 0, first_pivot_replaced = -1, column_swaps = 0, levels = 0;

    virtual ~FactorBase() = default;
    virtual idx_t nnz() const = 0;
    virtual bool part(std::int32_t, PartView &) const { return false; }
    virtual bool diagonal(const void **, idx_t *) const { return false; }
    virtual bool permutation(const idx_t **, idx_t *) const { return false; }
    virtual NodePtr node() const = 0;
};

template <class T> PartView view_of(const CsrOwned<T> &m) {
    return {m.nrows, m.ncols, m.ptr.data(), m.idx.data(), m.val.data()};
}

// Triangular solves with a unit lower L, strict upper U and reciprocal
// pivots D on the first k unknowns, the Python extension's "ilu" operator.
// The arrays are shared with the factorization that owns them.
template <class Tf> struct TriangleStore {
    std::shared_ptr<const void> owner;
    const CsrOwned<Tf> *L, *U;
    const std::vector<Tf> *D;
    idx_t n, k;
};

template <class T, class Tf> struct TriangleAction {
    std::shared_ptr<const void> keep;
    schurilu::Triangles<T> tri;
};

template <class T, class Tf> TriangleAction<T, Tf> triangles(const TriangleStore<Tf> &s) {
    if constexpr (!castable_v<T, Tf>) {
        complex_to_real<T, Tf>();
    } else if constexpr (std::is_same_v<T, Tf>) {
        return {s.owner, {s.n, s.k, s.L->kernel(), s.U->kernel(), s.D->data()}};
    } else {
        struct Cast {
            std::shared_ptr<const void> owner;
            std::vector<T> l, u, d;
        };
        auto c = std::make_shared<Cast>(
            Cast{s.owner, cast_all<T>(s.L->val), cast_all<T>(s.U->val), cast_all<T>(*s.D)});
        return {c,
                {s.n, s.k, {s.L->nrows, s.L->ptr.data(), s.L->idx.data(), c->l.data()},
                 {s.U->nrows, s.U->ptr.data(), s.U->idx.data(), c->u.data()}, c->d.data()}};
    }
}

template <class Tf> struct TriangleNode : NodeImpl<TriangleNode<Tf>> {
    TriangleStore<Tf> s;

    explicit TriangleNode(TriangleStore<Tf> store) : s(std::move(store)) {
        this->n = s.n;
        this->natural = dtype_of<Tf>();
    }

    template <class T> Action<T> build() const {
        auto t = triangles<T>(s);
        return [keep = t.keep, tri = t.tri](const T *x, T *y, idx_t w) { tri(x, y, w); };
    }
};

// ILU(0), ILU(k), ILUT and Crout ILU results, with the blocks that the
// Python package derives from the kernel output.
template <class Tf> struct IluFactor : FactorBase {
    CsrOwned<Tf> L, U, S, E, F;
    std::vector<Tf> D;

    idx_t nnz() const override { return L.nnz() + U.nnz() + (nb < n ? S.nnz() : 0); }

    bool part(std::int32_t which, PartView &v) const override {
        const CsrOwned<Tf> *m = nullptr;
        if (which == part_l) m = &L;
        else if (which == part_u) m = &U;
        else if (nb < n && which == part_s) m = &S;
        else if (nb < n && which == part_e) m = &E;
        else if (nb < n && which == part_f) m = &F;
        if (!m) return false;
        v = view_of(*m);
        return true;
    }

    bool diagonal(const void **values, idx_t *length) const override {
        *values = D.data();
        *length = idx_t(D.size());
        return true;
    }

    TriangleStore<Tf> store() const { return {shared_from_this(), &L, &U, &D, n, nb}; }

    NodePtr node() const override { return std::make_shared<TriangleNode<Tf>>(store()); }
};

// The two-level preconditioner of a partial factorization with a solver for
// the Schur complement, as schurilu.TwoLevel: z = L_B \ b_B,
// y = solver(b_C - E z), x_B = U_B \ (z - F y), with optional permutations.
template <class Tf> struct TwoLevelNode : NodeImpl<TwoLevelNode<Tf>> {
    std::shared_ptr<const IluFactor<Tf>> f;
    NodePtr inner;

    TwoLevelNode(std::shared_ptr<const IluFactor<Tf>> factor, NodePtr solver)
        : f(std::move(factor)), inner(std::move(solver)) {
        this->n = f->n;
        // TwoLevel.dtype: the result type of the factors and the solver.
        this->natural = promote(dtype_of<Tf>(), inner->natural);
    }

    template <class T> Action<T> build() const {
        if constexpr (!castable_v<T, Tf>) {
            complex_to_real<T, Tf>();
        } else {
            auto t = triangles<T>(f->store());
            std::shared_ptr<const CsrOwned<T>> E, F;
            if constexpr (std::is_same_v<T, Tf>) {
                E = std::shared_ptr<const CsrOwned<T>>(f, &f->E);
                F = std::shared_ptr<const CsrOwned<T>>(f, &f->F);
            } else {
                E = std::make_shared<const CsrOwned<T>>(cast_csr<T>(f->E));
                F = std::make_shared<const CsrOwned<T>>(cast_csr<T>(f->F));
            }
            const idx_t k = f->nb, m = f->n - f->nb;
            std::vector<schurilu::Stage<T>> stage;
            stage.push_back(schurilu::schur_stage<T>(t.tri, {m, E->ptr.data(), E->idx.data(), E->val.data()},
                                                     {k, F->ptr.data(), F->idx.data(), F->val.data()}, false));
            auto action = schurilu::chain<T>(std::move(stage), inner->make<T>());
            return [keep = t.keep, E, F, action = std::move(action)](const T *x, T *y, idx_t w) mutable {
                action(x, y, w);
            };
        }
    }
};

template <class T>
std::shared_ptr<IluFactor<T>> ilu_result(schurilu::Factor<T> &&r, idx_t n, idx_t nb) {
    auto f = std::make_shared<IluFactor<T>>();
    f->kind = kind_ilu;
    f->dtype = dtype_of<T>();
    f->n = n;
    f->nb = nb;
    f->L = owned(std::move(r.L), n, n);
    f->U = owned(std::move(r.U), n, n);
    if (nb < n) {
        f->S = owned(std::move(r.S), n - nb, n - nb);
        f->E = slice(f->L, nb, n, 0, nb);
        f->F = slice(f->U, 0, nb, nb, n);
    }
    f->D = std::move(r.D);
    f->pivots_replaced = r.npiv;
    f->first_pivot_replaced = r.first;
    return f;
}

// A kernel factorization computed in a wider type and rounded to T, as
// SchurILU's Python package does for Crout ILU.
template <class T, class W>
std::shared_ptr<IluFactor<T>> rounded_result(schurilu::Factor<W> &&r, idx_t n) {
    if constexpr (std::is_same_v<T, W>) {
        return ilu_result(std::move(r), n, n);
    } else {
        schurilu::Factor<T> out(n, n, 0);
        out.L.ptr = std::move(r.L.ptr);
        out.L.idx = std::move(r.L.idx);
        out.L.val = cast_all<T>(r.L.val);
        out.U.ptr = std::move(r.U.ptr);
        out.U.idx = std::move(r.U.idx);
        out.U.val = cast_all<T>(r.U.val);
        out.S.ptr = std::move(r.S.ptr);
        out.D = cast_all<T>(r.D);
        out.npiv = r.npiv;
        out.first = r.first;
        return ilu_result(std::move(out), n, n);
    }
}

// ---------------------------------------------------------------------------
// Krylov solvers
// ---------------------------------------------------------------------------

// NumPy's finfo constants: minexp is one less than C's min_exponent.
template <class R> constexpr int numpy_minexp = std::numeric_limits<R>::min_exponent - 1;
template <class R> constexpr int numpy_maxexp = std::numeric_limits<R>::max_exponent;
template <class R> constexpr int numpy_nmant = std::numeric_limits<R>::digits - 1;

inline int exponent_of(double largest) {
    int e = 0;
    std::frexp(largest, &e);
    return e;
}

template <class T> int vector_exponent(const T *v, idx_t n) {
    double largest = 0;
    for (idx_t i = 0; i < n; ++i) largest = std::max(largest, peak_of(v[i]));
    return exponent_of(largest);
}

inline int bit_length(idx_t v) {
    int bits = 0;
    for (std::uint64_t u = std::uint64_t(v); u; u >>= 1) ++bits;
    return bits;
}

struct KrylovSettings {
    double tol = 1e-6, atol = 0;
    idx_t maxiter = 1000, restart = 20;  // restart 0 selects PCG
    void (*progress)(void *, double) = nullptr;
    void *ctx = nullptr;
};

// schurilu.krylov._common.lift_matrix: rescale a matrix whose entries are so
// small that products would underflow. Returns the matrix and the exponent.
template <class T>
std::pair<NodePtr, int> lift_matrix(const NodePtr &A, int b_exp, bool tiny_rhs, const T *x, idx_t n) {
    using R = real_t<T>;
    const MatrixInfo *m = A->matrix();
    if (!m || m->stored == 0) return {A, 0};
    const int half = numpy_minexp<R> < 0 ? -((-numpy_minexp<R> + 1) / 2) : numpy_minexp<R> / 2;  // floor division
    if (!tiny_rhs && m->first >= std::ldexp(1.0, half)) return {A, 0};
    const int a_exp = exponent_of(m->largest);
    int exponent;
    if (a_exp <= half) exponent = half;
    else if (tiny_rhs) exponent = -numpy_nmant<R> - 2;
    else return {A, 0};
    const int x_exp = std::max(0, vector_exponent(x, n));
    const int room = numpy_maxexp<R> - (bit_length(m->ncols) + 2);
    int bound = a_exp + x_exp;
    if (x_exp && a_exp < room && bound > room + exponent) {
        std::vector<double> size(n);
        for (idx_t i = 0; i < n; ++i) size[i] = double(std::abs(x[i]));
        const int e = A->product_exponent(size);
        if (e != std::numeric_limits<int>::max()) bound = std::max(a_exp, e);
    }
    exponent = std::max({exponent, b_exp + numpy_minexp<R>, bound - room});
    if (exponent >= 0) return {A, 0};
    return {A->scaled_matrix(dtype_of<T>(), exponent), exponent};
}

// schurilu.krylov._common.iteration_matrix: scale a matrix with huge entries
// down so that Krylov vectors cannot overflow.
template <class T> std::pair<NodePtr, int> iteration_matrix(const NodePtr &A) {
    using R = real_t<T>;
    const MatrixInfo *m = A->matrix();
    if (!m || m->stored == 0) return {A, 0};
    const int headroom = 2 * bit_length(A->n) + 2;
    const int shift = exponent_of(m->largest) + headroom - numpy_maxexp<R>;
    if (shift <= 0) return {A, 0};
    return {A->scaled_matrix(dtype_of<T>(), shift), shift};
}

// fgmres (restart > 0) or pcg, as schurilu.fgmres and schurilu.pcg run them
// with the compiled backend, in working type T. x holds x0 on entry and the
// solution on return. Returns the kernel's info: 0 on convergence.
template <class T>
idx_t krylov_solve(const NodePtr &A, const NodePtr &M, const T *b, T *x, const KrylovSettings &s) {
    using R = real_t<T>;
    using W = Wide<T>;
    const idx_t n = A->n;
    for (idx_t i = 0; i < n; ++i)
        if (!finite(b[i])) invalid("b contains NaN or Inf");
    for (idx_t i = 0; i < n; ++i)
        if (!finite(x[i])) invalid("x0 contains NaN or Inf");

    // initial_state
    std::vector<W> scaled_b(b, b + n);
    const int b_exp = vector_exponent(scaled_b.data(), n);
    for (W &v : scaled_b) v = numpy_scale(v, -b_exp);
    int tol_exp = 0;
    const double tol_fraction = std::frexp(s.tol, &tol_exp);
    // Python takes this norm from BLAS nrm2; it sets only the stopping threshold.
    const double b_norm = schurilu::krylov::length(scaled_b.data(), n);
    const bool tiny_rhs = b_norm == 0 || b_exp <= numpy_minexp<R>;
    auto [lifted, shift] = lift_matrix<T>(A, b_exp, tiny_rhs, x, n);
    std::vector<T> rhs(b, b + n);
    double absolute = s.atol;
    if (shift) {
        for (T &v : rhs) v = numpy_scale(v, -shift);
        absolute = std::ldexp(absolute, -shift);
    }
    const schurilu::krylov::Tolerance tolerance{absolute, tol_fraction * b_norm, tol_exp + b_exp - shift};

    // iterate
    auto [work, matrix_shift] = iteration_matrix<T>(lifted);
    schurilu::krylov::System<T> sys{n, rhs.data(), work->template make<T>(),
                                    M ? M->make<T>() : Action<T>{},
                                    {}, tolerance, {}, matrix_shift};
    if (!std::is_same_v<T, W> || matrix_shift) sys.wide_A = lifted->template make<W>();
    if (s.progress) {
        sys.callback = [p = s.progress, ctx = s.ctx, shift = shift](double norm) {
            p(ctx, shift ? std::ldexp(norm, shift) : norm);
        };
    }
    if (n == 0) return 0;
    return s.restart ? schurilu::krylov::fgmres(sys, x, s.restart, s.maxiter)
                     : schurilu::krylov::pcg(sys, x, s.maxiter);
}

// ---------------------------------------------------------------------------
// Orderings and partitions
// ---------------------------------------------------------------------------

// The symmetrized off-diagonal pattern the ordering kernels work on. It is
// a set, so unsorted rows and duplicates give the same graph.
template <class I> schurilu::order::Graph pattern_graph(const CsrIn<double, I> &a) {
    return schurilu::order::symmetric_pattern<I>(a.nrows, a.ptr, a.col);
}

// schurilu.reordering.ddpq: magnitudes in double precision after removing
// explicit zeros, rows holding values beyond DBL_MAX / 2n scaled by
// DBL_MIN, then the kernel. Returns new-to-old p and q and the block size.
template <class T>
std::tuple<std::vector<idx_t>, std::vector<idx_t>, idx_t> run_ddpq(const CsrOwned<T> &a, double tol, bool scan_c) {
    using W = promote_t<T, double>;
    const idx_t n = a.nrows;
    std::vector<idx_t> ptr{0}, idx;
    std::vector<W> values;
    for (idx_t i = 0; i < n; ++i) {
        for (idx_t k = a.ptr[i]; k < a.ptr[i + 1]; ++k)
            if (a.val[k] != T(0)) {
                idx.push_back(a.idx[k]);
                values.push_back(cast<W>(a.val[k]));
            }
        ptr.push_back(idx_t(idx.size()));
    }
    const double bound = std::numeric_limits<double>::max() / double(2 * std::max<idx_t>(n, 1));
    for (idx_t i = 0; i < n; ++i) {
        bool large = false;
        for (idx_t k = ptr[i]; k < ptr[i + 1]; ++k)
            large = large || std::abs(std::real(values[k])) > bound || std::abs(std::imag(values[k])) > bound;
        if (large)
            for (idx_t k = ptr[i]; k < ptr[i + 1]; ++k) values[k] *= std::numeric_limits<double>::min();
    }
    std::vector<double> mag(values.size());
    for (size_t k = 0; k < values.size(); ++k) {
        if constexpr (is_complex_v<W>) mag[k] = std::hypot(values[k].real(), values[k].imag());
        else mag[k] = std::abs(values[k]);
    }
    auto [P, Q, nb] = schurilu::ddpq(n, ptr.data(), idx.data(), mag.data(), tol, scan_c);
    std::vector<idx_t> p(n), q(n);
    for (idx_t i = 0; i < n; ++i) {
        p[P[i]] = i;
        q[Q[i]] = i;
    }
    return {std::move(p), std::move(q), nb};
}

// ---------------------------------------------------------------------------
// Kernel calls
// ---------------------------------------------------------------------------

template <class T, class I>
std::shared_ptr<IluFactor<T>> run_ilu0(const CsrIn<T, I> &a, idx_t nb, bool modified) {
    return ilu_result(schurilu::ilu0<T, I>(a.nrows, nb, a.ptr, a.col, a.val, modified),
                      a.nrows, nb);
}

template <class T, class I>
std::shared_ptr<IluFactor<T>> run_iluk(const CsrIn<T, I> &a, idx_t nb, idx_t lb, idx_t lef,
                                       idx_t ls, bool modified) {
    return ilu_result(
        schurilu::iluk<T, I>(a.nrows, nb, a.ptr, a.col, a.val, lb, lef, ls, modified), a.nrows,
        nb);
}

template <class T, class I>
std::shared_ptr<IluFactor<T>> run_ilut(const CsrIn<T, I> &a, idx_t nb, const double tol[3],
                                       const idx_t fill[3], bool modified, bool drop_fill,
                                       bool drop_row, bool l2, bool coefficient) {
    return ilu_result(schurilu::ilut<T, I>(a.nrows, nb, a.ptr, a.col, a.val, tol[0], tol[1],
                                           tol[2], fill[0], fill[1], fill[2], modified,
                                           drop_fill, drop_row, l2, coefficient),
                      a.nrows, nb);
}

#ifdef SCHURILU_WITH_ITSOL
// ILUT with column pivoting: factors of A[:, perm]; the preconditioner is the
// Python package's ("permute", None, perm, ilu).
template <class Tf> struct IlutpFactor : FactorBase {
    CsrOwned<Tf> L, U;
    std::vector<Tf> D;
    std::vector<idx_t> perm;

    idx_t nnz() const override { return L.nnz() + U.nnz(); }

    bool part(std::int32_t which, PartView &v) const override {
        if (which == part_l) v = view_of(L);
        else if (which == part_u) v = view_of(U);
        else return false;
        return true;
    }

    bool diagonal(const void **values, idx_t *length) const override {
        *values = D.data();
        *length = idx_t(D.size());
        return true;
    }

    bool permutation(const idx_t **p, idx_t *length) const override {
        *p = perm.data();
        *length = idx_t(perm.size());
        return true;
    }

    NodePtr node() const override {
        auto self = shared_from_this();
        auto tri = std::make_shared<TriangleNode<Tf>>(TriangleStore<Tf>{self, &L, &U, &D, n, n});
        auto q = std::shared_ptr<const std::vector<idx_t>>(self, &perm);
        return std::make_shared<PermuteNode>(nullptr, std::move(q), std::move(tri));
    }
};

template <class T, class I>
std::shared_ptr<IlutpFactor<T>> run_ilutp(const CsrIn<T, I> &a, const double tol[2],
                                          const idx_t fill[2], double permtol, idx_t band) {
    const idx_t n = a.nrows;
    auto r = schurilu::ilutp<T, I>(n, a.ptr, a.col, a.val, tol[0], tol[1], fill[0], fill[1],
                                   permtol, band);
    auto f = std::make_shared<IlutpFactor<T>>();
    f->kind = kind_ilutp;
    f->dtype = dtype_of<T>();
    f->n = f->nb = n;
    f->L = owned(std::move(r.L), n, n);
    f->U = owned(std::move(r.U), n, n);
    f->D = std::move(r.D);
    f->perm = std::move(r.perm);
    f->column_swaps = r.swaps;
    f->pivots_replaced = r.zeros;
    f->first_pivot_replaced = r.first_zero;
    return f;
}
#endif

#ifdef SCHURILU_WITH_ITSOL
// ARMS (ITSOL variant), as schurilu.arms(variant="itsol") builds it with the
// compiled backend: a hierarchy of reductions and a last block factored by
// ILUT or ILUTP. The couplings E and F stay in the kernel's precision
// (double or complex double) when scaling is on; otherwise the Python package
// rounds them to the input type, and so does this adapter.
template <class Tf> struct ArmsStage {
    idx_t size = 0, k = 0;
    std::vector<double> d1, d2;
    std::vector<idx_t> p, q;
    CsrOwned<Tf> L, U;
    std::vector<Tf> D;
    CsrOwned<schurilu::arms::Scaled<Tf>> E, F;
};

template <class Tf> struct ArmsFactor : FactorBase {
    std::vector<ArmsStage<Tf>> stages;
    ArmsStage<Tf> last;
    std::vector<idx_t> colperm;  // empty without last-level pivoting
    bool scale = true;
    idx_t stored = 0;

    idx_t nnz() const override { return stored; }
    NodePtr node() const override;
};

template <class Tf> struct ArmsNode : NodeImpl<ArmsNode<Tf>> {
    std::shared_ptr<const ArmsFactor<Tf>> f;

    explicit ArmsNode(std::shared_ptr<const ArmsFactor<Tf>> factor) : f(std::move(factor)) {
        this->n = f->n;
        // ARMSResult.solve works in the result type of A, b and float64.
        this->natural = promote(dtype_of<Tf>(), f64_code);
    }

    template <class T> CsrOwned<T> coupling(const CsrOwned<schurilu::arms::Scaled<Tf>> &m) const {
        if (f->scale) return cast_csr<T>(m);
        return cast_csr<T>(cast_csr<Tf>(m));
    }

    // The scaling and ordering stage of a level, absent when it has neither
    // (ARMSResult._native's scaled()).
    template <class T>
    static void scaled(std::vector<schurilu::Stage<T>> &stages, const ArmsStage<Tf> &s, idx_t size) {
        if (s.p.empty() && s.d1.empty()) return;
        auto data = [](const auto &v) { return v.empty() ? nullptr : v.data(); };
        stages.push_back(schurilu::scale_stage<T>(size, data(s.p), data(s.q), data(s.d1), data(s.d2), {}));
    }

    template <class T> Action<T> build() const {
        if constexpr (!castable_v<T, Tf>) {
            complex_to_real<T, Tf>();
        } else {
            // One loop-based chain from the first level to the last, as the
            // Python extension flattens the ARMS descriptor. In a working
            // type narrower than double the factors and couplings are
            // rounded to it, as ARMSResult._native(dtype) does; solve()
            // itself applies in double precision.
            const ArmsFactor<Tf> &a = *f;
            std::vector<std::shared_ptr<const void>> keep;
            std::vector<schurilu::Stage<T>> stages;
            for (const ArmsStage<Tf> &s : a.stages) {
                auto t = triangles<T>(TriangleStore<Tf>{f, &s.L, &s.U, &s.D, s.k, s.k});
                auto E = std::make_shared<const CsrOwned<T>>(coupling<T>(s.E));
                auto F = std::make_shared<const CsrOwned<T>>(coupling<T>(s.F));
                keep.push_back(t.keep);
                keep.push_back(E);
                keep.push_back(F);
                scaled<T>(stages, s, s.size);
                stages.push_back(schurilu::schur_stage<T>(t.tri, E->kernel(), F->kernel(), true));
            }
            const ArmsStage<Tf> &l = a.last;
            scaled<T>(stages, l, l.size);
            if (!a.colperm.empty()) stages.push_back(schurilu::order_stage<T>(l.size, nullptr, a.colperm.data(), {}));
            auto last = triangles<T>(TriangleStore<Tf>{f, &l.L, &l.U, &l.D, l.size, l.size});
            keep.push_back(last.keep);
            auto op = schurilu::chain<T>(std::move(stages),
                                         [tri = last.tri](const T *x, T *y, idx_t w) { tri(x, y, w); });
            return [keep = std::move(keep), f = f, n = this->n, op = std::move(op)](const T *x, T *y, idx_t w) mutable {
                one_vector(w);
                for (idx_t i = 0; i < n; ++i)
                    if (!finite(x[i])) invalid("b contains non-finite values");
                op(x, y);
                for (idx_t i = 0; i < n; ++i)
                    if (!finite(y[i])) throw std::domain_error("ARMS preconditioner returned NaN or Inf");
            };
        }
    }
};

template <class Tf> NodePtr ArmsFactor<Tf>::node() const {
    return std::make_shared<ArmsNode<Tf>>(std::static_pointer_cast<const ArmsFactor<Tf>>(shared_from_this()));
}

struct ArmsParams {
    idx_t nlev = 10, bsize = 30;
    std::array<double, 7> droptol{};
    std::array<idx_t, 7> lfil{};  // < 0: the default
    double tol_dd = 0.7, permtol = 0.99;
    bool scale = true, last_ordering = true, last_pivot = true, scan_c = true;
};

template <class T> void take_stage(ArmsStage<T> &s, schurilu::arms::Ordering &&o, schurilu::PivotedLU<T> &&f,
                                   idx_t size, idx_t k) {
    s.size = size;
    s.k = k;
    s.d1 = std::move(o.d1);
    s.d2 = std::move(o.d2);
    s.p = std::move(o.p);
    s.q = std::move(o.q);
    s.L = owned(std::move(f.L), k, k);
    s.U = owned(std::move(f.U), k, k);
    s.D = std::move(f.D);
    // _TriFactors rejects non-finite factors.
    auto bad = [](const auto &v) {
        return std::any_of(v.begin(), v.end(), [](const auto &x) { return !finite(x); });
    };
    if (bad(f.pivots) || bad(s.D) || bad(s.L.val) || bad(s.U.val))
        throw std::domain_error("ARMS produced non-finite factors; check scaling and pivoting");
}

template <class T, class I>
std::shared_ptr<ArmsFactor<T>> run_arms(const CsrIn<T, I> &a, const ArmsParams &prm) {
    const idx_t n = a.nrows;
    // _arms_itsol: copy, drop explicit zeros, sort (rows are sorted already).
    CsrOwned<T> A;
    A.nrows = A.ncols = n;
    for (idx_t i = 0; i < n; ++i) {
        for (idx_t k = a.ptr[i]; k < idx_t(a.ptr[i + 1]); ++k)
            if (a.val[k] != T(0)) {
                A.idx.push_back(a.col[k]);
                A.val.push_back(a.val[k]);
            }
        A.ptr.push_back(A.nnz());
    }
    std::array<idx_t, 7> fill;
    const idx_t per_row = n ? A.nnz() / n : 1;
    for (int k = 0; k < 7; ++k) fill[k] = prm.lfil[k] < 0 ? 50 * std::max<idx_t>(per_row, 1) : prm.lfil[k];
    for (int k : {1, 4, 6})
        if (fill[k] < 1)
            invalid("lfil[" + std::to_string(k) + "] must be >= 1 (it counts the diagonal)");
    for (idx_t i = 0; i < n; ++i)
        if (A.ptr[i] == A.ptr[i + 1])
            invalid("A has a zero row (row " + std::to_string(i) + "); ARMS needs every row nonzero");

    auto f = std::make_shared<ArmsFactor<T>>();
    f->kind = kind_arms;
    f->dtype = dtype_of<T>();
    f->n = f->nb = n;
    f->scale = prm.scale;
    if (n == 0) return f;

    for (auto &v : fill) v = std::min(v, n);
    const idx_t bsize = prm.bsize < n ? prm.bsize : n - 1;
    schurilu::arms::Options opt{prm.droptol, fill, std::min(prm.nlev, n), bsize, prm.tol_dd, prm.permtol,
                                prm.scale, prm.last_ordering, prm.last_pivot, prm.scan_c};
    auto h = schurilu::arms::setup<T>(A.kernel(), opt);
    idx_t size = n;
    for (auto &level : h.levels) {
        const idx_t k = idx_t(level.factors.pivots.size());
        auto &s = f->stages.emplace_back();
        take_stage(s, std::move(level.order), std::move(level.factors), size, k);
        s.E = owned(std::move(level.E), size - k, k);
        s.F = owned(std::move(level.F), k, size - k);
        f->stored += s.L.nnz() + s.U.nnz() + k + s.E.nnz() + s.F.nnz();
        size -= k;
    }
    f->column_swaps = h.factors.swaps;
    if (prm.last_pivot) f->colperm = std::move(h.factors.perm);
    take_stage(f->last, std::move(h.last), std::move(h.factors), size, size);
    f->stored += f->last.L.nnz() + f->last.U.nnz() + size;
    f->levels = idx_t(f->stages.size());
    return f;
}
#endif

// Factorized sparse approximate inverse M = L^H L, the Python package's
// FSAI0Result with the ("fsai", L) operator.
template <class Tf> struct FsaiFactor : FactorBase {
    CsrOwned<Tf> L;

    idx_t nnz() const override { return L.nnz(); }

    bool part(std::int32_t which, PartView &v) const override {
        if (which != part_l) return false;
        v = view_of(L);
        return true;
    }

    NodePtr node() const override;
};

template <class Tf> struct FsaiNode : NodeImpl<FsaiNode<Tf>> {
    std::shared_ptr<const FsaiFactor<Tf>> f;

    explicit FsaiNode(std::shared_ptr<const FsaiFactor<Tf>> factor) : f(std::move(factor)) {
        this->n = f->n;
        this->natural = dtype_of<Tf>();
    }

    template <class T> Action<T> build() const {
        if constexpr (!castable_v<T, Tf>) {
            complex_to_real<T, Tf>();
        } else {
            std::shared_ptr<const CsrOwned<T>> L;
            if constexpr (std::is_same_v<T, Tf>) L = std::shared_ptr<const CsrOwned<T>>(f, &f->L);
            else L = std::make_shared<const CsrOwned<T>>(cast_csr<T>(f->L));
            // The loop of the Python extension's "fsai" operator.
            return [L, n = this->n](const T *x, T *y, idx_t w) {
                one_vector(w);
                const CsrOwned<T> &l = *L;
                std::fill_n(y, n, T(0));
                for (idx_t i = 0; i < n; ++i) {
                    T v = 0;
                    for (idx_t k = l.ptr[i]; k < l.ptr[i + 1]; ++k)
                        v += schurilu::mul(l.val[k], x[l.idx[k]]);
                    for (idx_t k = l.ptr[i]; k < l.ptr[i + 1]; ++k)
                        y[l.idx[k]] += schurilu::mul(schurilu::conjv(l.val[k]), v);
                }
            };
        }
    }
};

template <class Tf> NodePtr FsaiFactor<Tf>::node() const {
    return std::make_shared<FsaiNode<Tf>>(std::static_pointer_cast<const FsaiFactor<Tf>>(shared_from_this()));
}

template <class T> real_t<T> magnitude(T x) {
    if constexpr (is_complex_v<T>) return std::hypot(x.real(), x.imag());
    else return std::abs(x);
}

// The checks schurilu.fsai0 makes before factoring, on canonical input:
// A must be Hermitian to 64 eps relative to its diagonal, and positive
// definite. Positive definiteness is settled here when the diagonal is
// positive and A is strictly, or irreducibly, diagonally dominant. Python
// then falls back on LAPACK and ARPACK, which this library does not use:
// such matrices are rejected unless the caller vouches for them.
template <class T, class I> void fsai_checks(const CsrIn<T, I> &a, bool assume_positive_definite) {
    using R = real_t<T>;
    const idx_t n = a.nrows;
    const R eps = std::numeric_limits<R>::epsilon();
    std::vector<T> diag(n, T(0));
    for (idx_t i = 0; i < n; ++i)
        for (idx_t k = a.ptr[i]; k < idx_t(a.ptr[i + 1]); ++k)
            if (idx_t(a.col[k]) == i) diag[i] = a.val[k];
    std::vector<R> scale(n);
    for (idx_t i = 0; i < n; ++i) scale[i] = std::sqrt(magnitude(diag[i]));

    // A - A^H, entry by entry; rows of A are sorted, and so are the rows of
    // A^T built by a counting sort.
    std::vector<idx_t> tptr(n + 1, 0);
    for (idx_t k = 0; k < a.nnz(); ++k) ++tptr[idx_t(a.col[k]) + 1];
    for (idx_t i = 0; i < n; ++i) tptr[i + 1] += tptr[i];
    std::vector<idx_t> trow(a.nnz()), tpos(a.nnz()), next(tptr.begin(), tptr.end() - 1);
    for (idx_t i = 0; i < n; ++i)
        for (idx_t k = a.ptr[i]; k < idx_t(a.ptr[i + 1]); ++k) {
            const idx_t slot = next[a.col[k]]++;
            trow[slot] = i;
            tpos[slot] = k;
        }
    const R tol = R(64) * eps;
    for (idx_t i = 0; i < n; ++i) {
        idx_t p = a.ptr[i], pe = a.ptr[i + 1], q = tptr[i], qe = tptr[i + 1];
        while (p < pe || q < qe) {
            const idx_t jp = p < pe ? idx_t(a.col[p]) : n, jq = q < qe ? trow[q] : n;
            T d;
            idx_t j;
            if (jp < jq) {
                d = a.val[p++];
                j = jp;
            } else if (jq < jp) {
                d = -schurilu::conjv(a.val[tpos[q++]]);
                j = jq;
            } else {
                d = a.val[p++] - schurilu::conjv(a.val[tpos[q++]]);
                j = jp;
            }
            if (d != T(0) && magnitude(d) > tol * scale[i] * scale[j])
                throw std::domain_error("fsai0 requires a Hermitian matrix");
        }
    }
    if (assume_positive_definite) return;

    const char *not_pd = is_complex_v<T> ? "fsai0 needs a Hermitian positive definite matrix"
                                         : "fsai0 needs a symmetric positive definite matrix";
    std::vector<R> radii(n, R(0));
    for (idx_t i = 0; i < n; ++i) {
        if (!(std::real(diag[i]) > 0)) throw std::domain_error(not_pd);
        for (idx_t k = a.ptr[i]; k < idx_t(a.ptr[i + 1]); ++k)
            if (idx_t(a.col[k]) != i) radii[i] += magnitude(a.val[k]);
    }
    bool all_strict = true, all_weak = true;
    std::vector<char> strict(n);
    for (idx_t i = 0; i < n; ++i) {
        const R d = std::real(diag[i]);
        strict[i] = d > radii[i];
        all_strict = all_strict && strict[i];
        all_weak = all_weak && d >= radii[i];
    }
    if (all_strict) return;
    if (all_weak) {
        // Irreducibly diagonally dominant: every connected component of the
        // off-diagonal graph has a strictly dominant row.
        std::vector<idx_t> parent(n);
        for (idx_t i = 0; i < n; ++i) parent[i] = i;
        auto root = [&](idx_t i) {
            while (parent[i] != i) i = parent[i] = parent[parent[i]];
            return i;
        };
        for (idx_t i = 0; i < n; ++i)
            for (idx_t k = a.ptr[i]; k < idx_t(a.ptr[i + 1]); ++k) {
                const idx_t j = a.col[k];
                if (j != i && magnitude(a.val[k]) != R(0)) parent[root(i)] = root(j);
            }
        std::vector<char> anchored(n, 0);
        for (idx_t i = 0; i < n; ++i)
            if (strict[i]) anchored[root(i)] = 1;
        bool ok = true;
        for (idx_t i = 0; i < n && ok; ++i) ok = anchored[root(i)];
        if (ok) return;
    }
    throw Unsupported("fsai0 could not verify positive definiteness without LAPACK (the matrix is "
                      "not diagonally dominant); factor it with assume_positive_definite if it is "
                      "known to be positive definite");
}

template <class T, class I>
std::shared_ptr<FsaiFactor<T>> run_fsai0(const CsrIn<T, I> &a, bool assume_positive_definite) {
    fsai_checks(a, assume_positive_definite);
    const idx_t n = a.nrows;
    auto f = std::make_shared<FsaiFactor<T>>();
    f->kind = kind_fsai;
    f->dtype = dtype_of<T>();
    f->n = f->nb = n;
    if constexpr (std::is_same_v<I, idx_t>) {
        f->L = owned(schurilu::fsai0<T>(n, a.ptr, a.col, a.val), n, n);
    } else {
        // The kernel takes 64-bit indices, as the Python package passes them.
        const std::vector<idx_t> ptr(a.ptr, a.ptr + n + 1), col(a.col, a.col + a.nnz());
        f->L = owned(schurilu::fsai0<T>(n, ptr.data(), col.data(), a.val), n, n);
    }
    return f;
}

// Make a two-level operator from a partial ILU factorization.
inline NodePtr two_level_node(const std::shared_ptr<const FactorBase> &f, NodePtr solver) {
    if (f->kind != kind_ilu) invalid("a two-level operator needs an ILU(0), ILU(k), ILUT or Crout ILU factorization");
    if (f->nb == f->n) invalid("a two-level operator needs a partial factorization (nb < n)");
    if (solver->n != f->n - f->nb)
        invalid("the Schur solver must have order n - nb = " + std::to_string(f->n - f->nb));
    switch (f->dtype) {
    case f32_code: return std::make_shared<TwoLevelNode<float>>(std::static_pointer_cast<const IluFactor<float>>(f), std::move(solver));
    case f64_code: return std::make_shared<TwoLevelNode<double>>(std::static_pointer_cast<const IluFactor<double>>(f), std::move(solver));
    case c64_code: return std::make_shared<TwoLevelNode<c64>>(std::static_pointer_cast<const IluFactor<c64>>(f), std::move(solver));
    default: return std::make_shared<TwoLevelNode<c128>>(std::static_pointer_cast<const IluFactor<c128>>(f), std::move(solver));
    }
}

// The pattern of A + A^T with explicit zeros, as schurilu.iluc's
// symmetrize_pattern builds it with SciPy: entry (i, j) of A gains "+ 0" when
// (j, i) is also stored, which only turns a stored -0.0 into +0.0.
template <class W, class T, class I> CsrOwned<W> symmetrized(const CsrIn<T, I> &a) {
    const idx_t n = a.nrows;
    std::vector<idx_t> tcount(n + 1, 0);
    for (idx_t k = 0; k < a.nnz(); ++k) ++tcount[idx_t(a.col[k]) + 1];
    for (idx_t i = 0; i < n; ++i) tcount[i + 1] += tcount[i];
    std::vector<idx_t> trow(a.nnz()), next(tcount.begin(), tcount.end() - 1);
    for (idx_t i = 0; i < n; ++i)
        for (idx_t k = a.ptr[i]; k < idx_t(a.ptr[i + 1]); ++k) trow[next[a.col[k]]++] = i;
    CsrOwned<W> m;
    m.nrows = m.ncols = n;
    m.ptr.assign(1, 0);
    m.ptr.reserve(n + 1);
    for (idx_t i = 0; i < n; ++i) {
        // Row i of A and column i of A (row i of A^T) are both sorted.
        idx_t p = a.ptr[i], pe = a.ptr[i + 1], q = tcount[i], qe = tcount[i + 1];
        while (p < pe || q < qe) {
            const idx_t jp = p < pe ? idx_t(a.col[p]) : n, jq = q < qe ? trow[q] : n;
            if (jp < jq) {
                m.idx.push_back(jp);
                m.val.push_back(cast<W>(a.val[p++]));
            } else if (jq < jp) {
                m.idx.push_back(jq);
                m.val.push_back(W(0));
                ++q;
            } else {
                m.idx.push_back(jp);
                m.val.push_back(cast<W>(a.val[p++]) + W(0));
                ++q;
            }
        }
        m.ptr.push_back(idx_t(m.idx.size()));
    }
    return m;
}

template <class T, class I>
std::shared_ptr<IluFactor<T>> run_iluc(const CsrIn<T, I> &a, double droptol, idx_t lfil, int drop,
                                       bool symmetrize) {
    using W = Wide<T>;
    const idx_t n = a.nrows;
    const auto largest = std::numeric_limits<real_t<T>>::max();  // of the type the factors are stored in
    if (symmetrize) {
        const CsrOwned<W> w = symmetrized<W>(a);
        return rounded_result<T>(
            schurilu::iluc<W, idx_t>(n, w.ptr.data(), w.idx.data(), w.val.data(), droptol, lfil, drop, largest),
            n);
    }
    if constexpr (std::is_same_v<T, W>) {
        return rounded_result<T>(schurilu::iluc<W, I>(n, a.ptr, a.col, a.val, droptol, lfil, drop, largest), n);
    } else {
        std::vector<W> values(a.nnz());
        for (idx_t k = 0; k < a.nnz(); ++k) values[k] = cast<W>(a.val[k]);
        return rounded_result<T>(
            schurilu::iluc<W, I>(n, a.ptr, a.col, values.data(), droptol, lfil, drop, largest), n);
    }
}

inline void set_contraction(std::int32_t dtype, std::int32_t mode) {
    const auto m = mode == 1   ? schurilu::Contraction::first
                   : mode == 2 ? schurilu::Contraction::second
                               : schurilu::Contraction::none;
    if (dtype == c64_code) schurilu::scalar_fma<float> = m;
    else schurilu::scalar_fma<double> = m;
}

}  // namespace schurilu_capi
