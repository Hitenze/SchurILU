#pragma once

// PCG and FGMRES for several right-hand sides. Every column has its own recurrence and
// convergence test and matches the one-vector solver bit for bit, for any width. Up to 8
// columns share the matrix and preconditioner products. A finished column gives its place
// to the next one.

#include "block_vectors.hpp"
#include <functional>
#include <memory>

namespace schurilu::krylov {

// Right-hand sides and solutions of length n, one after another.
template <class T> struct Columns {
    const T *B;
    T *X;
    std::vector<Tolerance> tolerance;
    idx_t restart, limit; // restart 0 selects PCG
    idx_t width;          // columns that share products, at most 8
    bool report;
    idx_t *info;
    double *norms;
    // Optional observer for independent PCG iterates. Supplies one strided
    // column before its slot is reused, with its own depth and stopping flag.
    std::function<void(idx_t, idx_t, const T *, idx_t, bool)> observe;
};

template <class T> class Batch {
public:
    static constexpr idx_t max_width = 8;

    Batch(const System<T> &sys, const Columns<T> &job, const idx_t *ids, idx_t count)
        : sys(sys), job(job), n(sys.n), next(ids), last(ids + count) {}
    virtual ~Batch() = default;
    // Advance every running column by one iteration. Return false when none is left.
    virtual bool step() = 0;

protected:
    const System<T> &sys;
    const Columns<T> &job;
    const idx_t n;
    const idx_t *next, *last;

    const T *rhs(idx_t id) const { return job.B + id * n; }
    T *solution(idx_t id) const { return job.X + id * n; }
};

// Keep the listed columns of an n x w block, in place.
template <class T>
void keep_columns(std::vector<T> &X, idx_t n, idx_t w, const std::vector<idx_t> &keep) {
    const idx_t m = keep.size();
    for (idx_t i = 0; i < n; ++i)
        for (idx_t j = 0; j < m; ++j) X[i * m + j] = X[i * w + keep[j]];
}

// x_j += alpha_j p_j 2^exponent_j and r_j -= alpha_j q_j
template <class T>
void update_columns(T *x, T *r, const T *alpha, const T *p, const T *q, const int *exponent,
                    idx_t n, idx_t w) {
    using R = real_t<T>;
    for_groups(w, [&](idx_t offset, auto width) {
        constexpr idx_t P = width();
        T a[P];
        R factor[P];
        bool normal = true;
        for (idx_t j = 0; j < P; ++j) {
            a[j] = alpha[offset + j];
            factor[j] = std::ldexp(R(1), exponent[offset + j]);
            normal = normal && std::isnormal(factor[j]);
        }
        for (idx_t i = 0; i < n; ++i) {
            const idx_t at = i * w + offset;
            T step[P], delta[P];
            R invalid = 0; // NaN if an entry overflows
            for (idx_t j = 0; j < P; ++j) {
                step[j] = mul(a[j], p[at + j]);
                delta[j] = step[j] * factor[j];
                invalid += std::real(delta[j]) * R(0) + std::imag(delta[j]) * R(0);
            }
            if (normal && invalid == 0)
                for (idx_t j = 0; j < P; ++j) x[at + j] += delta[j];
            else
                for (idx_t j = 0; j < P; ++j)
                    x[at + j] = add_scaled(x[at + j], step[j], exponent[offset + j], factor[j]);
            for (idx_t j = 0; j < P; ++j) r[at + j] -= mul(a[j], q[at + j]);
        }
    });
}

// The vectors of all running columns are stored by rows.
template <class T> class PcgBatch : public Batch<T> {
    using Base = Batch<T>;
    using Base::n, Base::sys, Base::job, Base::max_width;

    struct Column {
        idx_t id, k;
        int e, shift;
        T previous;
        double norm;
    };
    std::vector<Column> columns;
    std::vector<T> X, R, P, Z, Q, x, r;

    void read(const std::vector<T> &V, idx_t j, T *v) const {
        for (idx_t i = 0, w = columns.size(); i < n; ++i) v[i] = V[i * w + j];
    }
    void write(const T *v, std::vector<T> &V, idx_t j) const {
        for (idx_t i = 0, w = columns.size(); i < n; ++i) V[i * w + j] = v[i];
    }

    bool converged(const Column &c) const { return c.norm <= job.tolerance[c.id](c.e); }
    void note(const Column &c) const { job.norms[c.id] = std::ldexp(c.norm, c.e); }
    void residual(Column &c, const T *x) {
        c.norm = true_residual(n, this->rhs(c.id), sys.A, sys.wide_A, x, r.data(), c.e);
    }

    // Start the next column that needs iterations in place j.
    bool load(idx_t j) {
        while (this->next < this->last) {
            Column c{*this->next++, 0, 0, 0, T(0), 0};
            residual(c, this->solution(c.id));
            note(c);
            job.info[c.id] = converged(c) ? 0 : 1;
            if (converged(c) || !job.limit) continue;
            columns[j] = c;
            write(this->solution(c.id), X, j);
            write(r.data(), R, j);
            return true;
        }
        return false;
    }

    void finish(const Column &c, idx_t j, idx_t info) {
        read(X, j, this->solution(c.id));
        job.info[c.id] = info;
    }

    void keep(const std::vector<idx_t> &places) {
        const idx_t w = columns.size(), kept = places.size();
        if (kept == w) return;
        for (auto *V : {&X, &R, &P}) keep_columns(*V, n, w, places);
        for (idx_t j = 0; j < kept; ++j) columns[j] = columns[places[j]];
        columns.resize(kept);
    }

public:
    PcgBatch(const System<T> &sys, const Columns<T> &job, const idx_t *ids, idx_t count)
        : Base(sys, job, ids, count), columns(std::min(count, job.width)), x(n), r(n) {
        for (auto *V : {&X, &R, &P, &Z, &Q}) V->resize(n * columns.size());
        std::vector<idx_t> places;
        for (idx_t j = 0; j < idx_t(columns.size()); ++j)
            if (load(j)) places.push_back(j);
        keep(places);
    }

    bool step() override {
        const idx_t w = columns.size();
        if (!w) return false;
        const Executor exec = sys.exec;
        precondition(sys.M, R.data(), Z.data(), n, w, exec);
        idx_t fresh = 0;
        for (idx_t j = 0; j < w; ++j) {
            Column &c = columns[j];
            if (c.previous == T(0)) {
                ++fresh;
                real_t<T> largest = 0;
                for (idx_t i = 0; i < n; ++i) {
                    const T v = Z[i * w + j];
                    largest = std::max({largest, std::abs(std::real(v)), std::abs(std::imag(v))});
                }
                std::frexp(largest, &c.shift);
                if (std::abs(c.shift) <= std::numeric_limits<real_t<T>>::max_exponent / 4)
                    c.shift = 0;
            }
            if (c.shift)
                for (idx_t i = 0; i < n; ++i) Z[i * w + j] = scale(Z[i * w + j], -c.shift);
        }

        T rho[max_width], beta[max_width], alpha[max_width], curvature[max_width];
        tiled_dots(R.data(), Z.data(), n, w, rho, exec);
        for (idx_t j = 0; j < w; ++j)
            if (columns[j].previous != T(0)) beta[j] = div(rho[j], columns[j].previous);
        if (!fresh)
            exec.ranges(n, std::max<idx_t>(1, Executor::vector_grain / w), [&](idx_t a, idx_t b) {
                column_axpy(Z.data() + a * w, beta, P.data() + a * w, b - a, w);
            });
        else if (fresh < w)
            for (idx_t j = 0; j < w; ++j)
                if (columns[j].previous != T(0))
                    for (idx_t i = 0; i < n; ++i) Z[i * w + j] += mul(beta[j], P[i * w + j]);
        P.swap(Z);
        sys.A(P.data(), Q.data(), w);
        tiled_dots(P.data(), Q.data(), n, w, curvature, exec);

        int exponent[max_width];
        bool broken[max_width];
        for (idx_t j = 0; j < w; ++j) {
            Column &c = columns[j];
            ++c.k;
            broken[j] = !finite(rho[j]) || !finite(curvature[j]) || std::real(rho[j]) <= 0 ||
                        std::real(curvature[j]) <= 0;
            exponent[j] = c.e - sys.matrix_shift;
            alpha[j] = broken[j] ? T(0) : cg_step(rho[j], curvature[j], Q.data() + j,
                                                  n, w, exponent[j]);
            if (broken[j]) finish(c, j, -c.k);
        }
        exec.ranges(n, std::max<idx_t>(1, Executor::vector_grain / w), [&](idx_t a, idx_t b) {
            update_columns(X.data() + a * w, R.data() + a * w, alpha, P.data() + a * w,
                           Q.data() + a * w, exponent, b - a, w);
        });
        double norms[max_width];
        tiled_lengths(R.data(), n, w, norms, exec);

        std::vector<idx_t> places;
        for (idx_t j = 0; j < w; ++j) {
            Column &c = columns[j];
            bool done = broken[j];
            if (done) {
                if (job.report) residual(c, this->solution(c.id));
            } else {
                c.previous = rho[j];
                c.norm = norms[j];
                if (converged(c) || c.k == job.limit) {
                    read(X, j, x.data());
                    residual(c, x.data());
                    write(r.data(), R, j);
                    c.previous = 0;
                }
                done = converged(c) || c.k == job.limit;
                if (job.observe) job.observe(c.id, c.k, X.data() + j, w, done);
                if (done) finish(c, j, converged(c) ? 0 : c.k);
            }
            note(c);
            if (!done || load(j)) places.push_back(j);
        }
        keep(places);
        return true;
    }
};

// Every column stores its own basis, so columns can be at different points of their cycles.
template <class T> class FgmresBatch : public Batch<T> {
    using Base = Batch<T>;
    using Base::n, Base::sys, Base::job, Base::max_width;

    struct Column {
        idx_t id;
        std::unique_ptr<Fgmres<T>> run;
    };
    std::vector<Column> columns;
    std::vector<T> X, Y;

    void note(const Column &c) const {
        job.norms[c.id] = c.run->norm;
        job.info[c.id] = c.run->info;
    }

    bool load(Column &c) {
        while (this->next < this->last) {
            c.id = *this->next++;
            c.run->start(this->rhs(c.id), this->solution(c.id), job.tolerance[c.id]);
            note(c);
            if (!c.run->done) return true;
        }
        return false;
    }

public:
    FgmresBatch(const System<T> &sys, const Columns<T> &job, const idx_t *ids, idx_t count)
        : Base(sys, job, ids, count) {
        for (idx_t j = std::min(count, job.width); j > 0; --j) {
            Column c{0, std::make_unique<Fgmres<T>>(sys, job.restart, job.limit)};
            if (load(c)) columns.push_back(std::move(c));
        }
    }

    bool step() override {
        if (columns.empty()) return false;
        const idx_t w = columns.size();
        X.resize(n * w);
        Y.resize(n * w);
        for_groups(w, [&](idx_t, auto width) {
            constexpr idx_t P = width();
            const T *v[P];
            T *z[P], *u[P];
            for (idx_t j = 0; j < P; ++j) {
                Fgmres<T> &run = *columns[j].run;
                v[j] = run.v(), z[j] = run.z(), u[j] = run.w();
            }
            for (idx_t i = 0; i < n; ++i)
                for (idx_t j = 0; j < P; ++j) X[i * P + j] = v[j][i];
            precondition(sys.M, X.data(), Y.data(), n, P);
            for (idx_t i = 0; i < n; ++i)
                for (idx_t j = 0; j < P; ++j) z[j][i] = Y[i * P + j];
            sys.A(Y.data(), X.data(), P);
            for (idx_t i = 0; i < n; ++i)
                for (idx_t j = 0; j < P; ++j) u[j][i] = X[i * P + j];
        });
        size_t kept = 0;
        for (Column &c : columns) {
            c.run->advance();
            note(c);
            if (!c.run->done || load(c)) std::swap(columns[kept++], c);
        }
        columns.resize(kept);
        return true;
    }
};

template <class T>
std::unique_ptr<Batch<T>> make_batch(const System<T> &sys, const Columns<T> &job,
                                     const idx_t *ids, idx_t count) {
    if (job.restart) return std::make_unique<FgmresBatch<T>>(sys, job, ids, count);
    return std::make_unique<PcgBatch<T>>(sys, job, ids, count);
}

// ids[s] lists the columns of systems[s]. Without a callback at most job.width columns are
// in work at a time, which bounds the memory. With one, all columns advance together, and the
// callback finds the latest norm of every column in job.norms after each iteration.
template <class T>
void solve_columns(const std::vector<System<T>> &systems,
                   const std::vector<std::vector<idx_t>> &ids, const Columns<T> &job,
                   const std::function<void()> &callback) {
    std::vector<std::unique_ptr<Batch<T>>> batches;
    for (size_t s = 0; s < systems.size(); ++s) {
        const idx_t count = ids[s].size();
        if (!job.report && !job.observe && job.width == 1) {
            System<T> sys = systems[s];
            for (idx_t j : ids[s]) {
                T *x = job.X + j * sys.n;
                sys.b = job.B + j * sys.n, sys.tolerance = job.tolerance[j];
                job.info[j] = job.restart ? fgmres(sys, x, job.restart, job.limit)
                                          : pcg(sys, x, job.limit);
            }
            continue;
        }
        if (!job.report) {
            auto batch = make_batch(systems[s], job, ids[s].data(), count);
            while (batch->step()) {}
            continue;
        }
        for (idx_t j = 0; j < count; j += job.width)
            batches.push_back(
                make_batch(systems[s], job, &ids[s][j], std::min(count - j, job.width)));
    }
    for (bool active = !batches.empty(); active;) {
        active = false;
        for (auto &batch : batches) active |= batch->step();
        if (active) callback();
    }
}

} // namespace schurilu::krylov
