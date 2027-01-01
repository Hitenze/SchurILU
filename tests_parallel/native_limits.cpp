// Limits that a test through Python would need too much memory for.
#include "operators.hpp"
#include "parallel_partition.hpp"
#include <cstdio>
#include <cstdlib>
#include <new>

using namespace schurilu;

static long allocations = -1;  // fail when it reaches 0; negative: never

void *operator new(std::size_t size) {
    if (allocations >= 0 && allocations-- == 0) throw std::bad_alloc();
    if (void *p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

// Rows that are empty at offset 2^31 - 1, the largest one of 32-bit indices.
static bool empty_rows_at_the_last_offset() {
    const std::int32_t last = std::numeric_limits<std::int32_t>::max();
    const std::vector<std::int32_t> ptr(4, last), col(1);
    const part::threaded::Team team{Executor{}};
    return part::threaded::symmetric_graph<std::int64_t>(team, 3, ptr.data(), col.data()).nnz() == 0;
}

// A transpose whose allocations fail once, one after another, and is asked for again.
static bool transpose_after_a_failed_allocation() {
    const idx_t n = 50;
    std::vector<idx_t> ptr(n + 1), col;
    std::vector<double> val;
    for (idx_t i = 0; i < n; ++i) {
        for (idx_t j = i % 3; j <= i; j += 3) col.push_back(j), val.push_back(double(100 * i + j));
        ptr[i + 1] = idx_t(col.size());
    }
    const Csr<double> L{n, ptr.data(), col.data(), val.data()};
    for (long fail = 0;; ++fail) {
        Adjoint<double> adjoint;
        bool failed = false;
        allocations = fail;
        try {
            adjoint.of(L);
        } catch (const std::bad_alloc &) {
            failed = true;
        }
        allocations = -1;
        const auto &H = adjoint.of(L);
        if (H.ptr[n] != ptr[n] || H.idx.size() != col.size()) return false;
        for (idx_t j = 0; j < n; ++j)
            for (idx_t k = H.ptr[j]; k < H.ptr[j + 1]; ++k)
                if (H.val[k] != double(100 * H.idx[k] + j)) return false;
        if (!failed) return fail > 3;  // every allocation had its turn
    }
}

int main() {
    if (!empty_rows_at_the_last_offset()) return std::puts("wrong graph"), 1;
    if (!transpose_after_a_failed_allocation()) return std::puts("wrong transpose"), 1;
    return 0;
}
