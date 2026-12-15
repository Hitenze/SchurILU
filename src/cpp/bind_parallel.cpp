#include "bind_operators.hpp"
#include "fsai.hpp"
#include "parallel_factor.hpp"

#include <memory>
#include <set>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <nanobind/stl/wstring.h>
using LibraryPath = std::wstring;
#else
#include <dlfcn.h>
#include <nanobind/stl/string.h>
using LibraryPath = std::string;
#endif

namespace {

Executor torch_executor(const LibraryPath &lib) {
    // Resolve only the stable C API of the CPU library already loaded by torch.
#ifdef _WIN32
    auto handle = GetModuleHandleW(lib.c_str());
    if (!handle) throw nb::import_error("PyTorch CPU library is not loaded");
    auto symbol = [handle](const char *name) { return GetProcAddress(handle, name); };
#else
    static auto handle = [&] {
        auto loaded = dlopen(lib.c_str(), RTLD_LAZY | RTLD_NOLOAD);
        if (!loaded) throw nb::import_error("PyTorch CPU library is not loaded");
        return loaded;
    }();
    auto symbol = [](const char *name) { return dlsym(handle, name); };
#endif
    auto run = reinterpret_cast<Executor::ParallelFor>(symbol("torch_parallel_for"));
    auto count = reinterpret_cast<Executor::NumThreads>(symbol("torch_get_num_threads"));
    if (!run || !count) throw nb::import_error("schurilu.parallel requires PyTorch >= 2.10");
    return {run, count};
}

template <class T, class Kernel, class... Args>
auto factor(Executor exec, In1<idx_t> p, In1<idx_t> j, In1<T> a, idx_t n, idx_t nB,
            bool fill, Kernel kernel, Args... args) {
    check_csr<true>(n, nB, p, j, a.shape(0));
    auto result = [&] {
        nb::gil_scoped_release release;
        auto levels = factor_levels(n, nB, p.data(), j.data(), fill);
        auto f = kernel(exec, levels, n, nB, p.data(), j.data(), a.data(), args...);
        if (levels.block > 1) {
            for (auto &offset : levels.ptr) offset *= levels.block;
        }
        return std::make_pair(std::move(f), std::move(levels.ptr));
    }();
    return nb::make_tuple(factor_to_tuple(std::move(result.first)), to_numpy(std::move(result.second)));
}

template <class T> void bind_type(nb::class_<Executor> &cls) {
    cls.def("ilu0", [](Executor exec, In1<idx_t> p, In1<idx_t> j, In1<T> a, idx_t n,
                       idx_t nB, bool modified) {
        return factor(exec, p, j, a, n, nB, false, parallel_ilu0<T>, modified);
    });
    cls.def("iluk", [](Executor exec, In1<idx_t> p, In1<idx_t> j, In1<T> a, idx_t n,
                       idx_t nB, idx_t b, idx_t ef, idx_t s, bool modified) {
        return factor(exec, p, j, a, n, nB, b || ef || s, parallel_iluk<T>, b, ef, s, modified);
    });
    cls.def("ilut", [](Executor exec, In1<idx_t> p, In1<idx_t> j, In1<T> a, idx_t n,
                       idx_t nB, double db, double def, double ds, idx_t b, idx_t ef,
                       idx_t s, bool modified, bool drop_fill, bool drop_row, bool l2,
                       bool coefficient) {
        return factor(exec, p, j, a, n, nB, true, parallel_ilut<T>, db, def, ds, b, ef, s,
                      modified, drop_fill, drop_row, l2, coefficient);
    });
    cls.def("fsai0", [](Executor exec, In1<idx_t> p, In1<idx_t> j, In1<T> a, idx_t n) {
        check_csr<true>(n, n, p, j, a.shape(0));
        auto L = [&] {
            nb::gil_scoped_release release;
            return fsai0(n, p.data(), j.data(), a.data(), exec);
        }();
        return nb::make_tuple(to_numpy(std::move(L.ptr)), to_numpy(std::move(L.idx)),
                              to_numpy(std::move(L.val)));
    });

    using Columns = nb::ndarray<const T, nb::f_contig, nb::device::cpu>;
    cls.def("prepare", [](Executor exec, nb::tuple op, In1<T> prototype, idx_t cols) {
        idx_t n = prototype.shape(0);
        auto wave = cols < 0 ? parse_action<T>(op, n, exec) : parse_product<T>(op, n, cols, exec);
        auto serial = cols < 0 ? parse_action<T>(op, n) : parse_product<T>(op, n, cols, {});
        const char *error = cols < 0 ? "preconditioner returned NaN or Inf" : "operator returned NaN or Inf";
        if (cols < 0) cols = n;
        return nb::cpp_function(
            [n, cols, exec, error, owner = std::move(op), wave = std::move(wave), serial = std::move(serial)]
            (Columns b) {
                if ((b.ndim() != 1 && b.ndim() != 2) || idx_t(b.shape(0)) != cols)
                    throw nb::value_error("expected a vector or a matrix with n rows");
                const idx_t count = b.ndim() == 1 ? 1 : b.shape(1);
                if (count && n > std::numeric_limits<idx_t>::max() / count)
                    throw nb::value_error("output is too large");
                const idx_t size = n * count;
                std::unique_ptr<T[]> x(new T[size]);
                {
                    nb::gil_scoped_release release;
                    check_finite(b.data(), b.size(), "b contains NaN or Inf", exec);
                    if (!size || !cols) {
                        std::fill_n(x.get(), size, T(0));
                    } else if (count == 1) {
                        auto apply = wave;
                        apply(b.data(), x.get());
                    } else {
                        exec.ranges(count, 1, [&](idx_t first, idx_t last) {
                            auto apply = serial;
                            for (idx_t i = first; i < last; ++i)
                                apply(b.data() + i * cols, x.get() + i * n);
                        });
                    }
                    check_finite(x.get(), size, error, exec);
                }
                nb::capsule output(x.get(), [](void *p) noexcept { delete[] static_cast<T *>(p); });
                return Out1<T>(x.release(), {size_t(size)}, output);
            }, nb::arg("b").noconvert());
    }, nb::arg("op"), nb::arg("prototype").noconvert(), nb::arg("cols") = -1);
}

} // namespace

void bind_parallel(nb::module_ &m) {
    nb::class_<Executor> cls(m, "_Executor");
    m.def("_torch_executor", &torch_executor);
    cls.def("team_size", [](Executor exec) {
        nb::gil_scoped_release release;
        std::vector<std::thread::id> ids(exec.threads());
        exec.rows(ids.size(), 1, [&](idx_t i) { ids[i] = std::this_thread::get_id(); });
        return std::set<std::thread::id>(ids.begin(), ids.end()).size();
    });
    cls.def("multicolor", [](Executor, In1<idx_t> p, In1<idx_t> j, idx_t n) {
        check_csr(n, n, p, j, j.shape(0));
        auto colors = [&] {
            nb::gil_scoped_release release;
            return multicolor(order::symmetric_pattern(n, p.data(), j.data()));
        }();
        return nb::make_tuple(to_numpy(std::move(colors.order)), to_numpy(std::move(colors.ptr)));
    });
    bind_type<double>(cls);
    bind_type<float>(cls);
    bind_type<std::complex<double>>(cls);
    bind_type<std::complex<float>>(cls);
}
