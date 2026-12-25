#pragma once

#include "common.hpp"
#include <atomic>
#include <exception>
#include <mutex>
#include <stdexcept>

namespace schurilu {

// Set in a child process created by fork(). The parent's worker threads do not
// exist there, and PyTorch's pool can hang, so every Executor runs serially.
// The serial path gives the same results, because nothing depends on the
// thread count.
inline std::atomic<bool> &forked_process() {
    static std::atomic<bool> flag{false};
    return flag;
}

struct Executor {
    using Callback = void (*)(idx_t, idx_t, void *);
    using ParallelFor = std::int32_t (*)(idx_t, idx_t, idx_t, Callback, void *);
    using NumThreads = std::int32_t (*)(std::uint32_t *);

    ParallelFor parallel_for = nullptr;
    NumThreads num_threads = nullptr;

    // Dense routines of the BLAS inside PyTorch's CPU library (MKL on x86-64), when it exports
    // them. They run on PyTorch's own OpenMP threads, so they do not compete with them. Index
    // 0..3 is float, double, complex<float>, complex<double>; all null when any is missing.
    struct Blas {
        void *gemm[4] = {}, *potrf[4] = {}, *geqrf[4] = {}, *orgqr[4] = {};
        explicit operator bool() const { return gemm[0] != nullptr; }
    };
    Blas blas{};

    static constexpr idx_t vector_grain = 16384;

    static idx_t grain(idx_t width) {
        return std::max<idx_t>(1, vector_grain / std::max<idx_t>(1, width));
    }

    explicit operator bool() const { return parallel_for != nullptr; }

    idx_t threads() const {
        std::uint32_t count = 1;
        if (forked_process().load(std::memory_order_relaxed)) return 1;
        if (num_threads && (num_threads(&count) || !count))
            throw std::runtime_error("torch_get_num_threads failed");
        return count;
    }

    template <class F>
    void ranges(idx_t n, idx_t grain, const F &f) const {
        if (n <= 0) return;
        if (!parallel_for || n <= grain || forked_process().load(std::memory_order_relaxed)) {
            f(0, n);
            return;
        }
        struct Job {
            const F &fn;
            std::mutex lock;
            std::exception_ptr error;
        } job{f, {}, {}};
        auto call = [](idx_t start, idx_t stop, void *ctx) noexcept {
            auto &work = *static_cast<Job *>(ctx);
            try {
                work.fn(start, stop);
            } catch (...) {
                std::lock_guard<std::mutex> guard(work.lock);
                if (!work.error) work.error = std::current_exception();
            }
        };
        auto status = parallel_for(0, n, grain, call, &job);
        if (job.error) std::rethrow_exception(job.error);
        if (status) throw std::runtime_error("torch_parallel_for failed");
    }

    template <class F>
    void rows(idx_t n, idx_t grain, const F &f) const {
        ranges(n, grain, [&](idx_t first, idx_t last) {
            for (idx_t i = first; i < last; ++i) f(i);
        });
    }
};

} // namespace schurilu
