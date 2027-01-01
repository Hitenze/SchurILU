#include "levels.hpp"
#include <cassert>

using namespace schurilu;

int main() {
    constexpr idx_t n = 49152;
    std::vector<idx_t> ptr(n + 1), col;
    for (idx_t i = 0; i < n; ++i) {
        if (i < n / 2)
            for (idx_t j = 1; j <= 16; ++j) col.push_back(i + j);
        ptr[i + 1] = col.size();
    }
    assert(!triangular_sweep(n, ptr.data(), col.data(), false));

    col.clear();
    for (idx_t i = 0; i < n; ++i) {
        if (i < n / 2)
            for (idx_t j = 0; j < 16; ++j) col.push_back(n / 2 + i % (n / 2 - 15) + j);
        ptr[i + 1] = col.size();
    }
    assert(triangular_sweep(n, ptr.data(), col.data(), false));
}
