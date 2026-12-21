#include "bind_operators.hpp"
#include "fsai.hpp"
#include "parallel_factor.hpp"
#include "bind_partition.hpp"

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
#include <pthread.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#else
#include <link.h>
#endif
#include <nanobind/stl/string.h>
using LibraryPath = std::string;
#endif

namespace {

template <class Path> Path file_name(const Path &path) {
    auto slash = path.find_last_of(Path(1, '/') + Path(1, '\\'));
    return slash == Path::npos ? path : path.substr(slash + 1);
}

#ifndef _WIN32
bool ends_with_file(const char *path, const std::string &name) {
    if (!path) return false;
    std::string p(path);
    return p.size() >= name.size() && p.compare(p.size() - name.size(), name.size(), name) == 0 &&
           (p.size() == name.size() || p[p.size() - name.size() - 1] == '/');
}

// Finds the PyTorch CPU library among the loaded images when it is not at the
// expected path, for example in conda layouts that keep it in $PREFIX/lib.
void *loaded_library(const std::string &path) {
    if (auto handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD)) return handle;
    const auto name = file_name(path);
    std::string found;
#ifdef __APPLE__
    for (uint32_t i = 0, n = _dyld_image_count(); i < n && found.empty(); ++i) {
        if (ends_with_file(_dyld_get_image_name(i), name)) found = _dyld_get_image_name(i);
    }
#else
    struct Search { const std::string *name; std::string *found; } search{&name, &found};
    dl_iterate_phdr([](dl_phdr_info *info, size_t, void *data) {
        auto *s = static_cast<Search *>(data);
        if (!ends_with_file(info->dlpi_name, *s->name)) return 0;
        *s->found = info->dlpi_name;
        return 1;
    }, &search);
#endif
    if (!found.empty()) {
        if (auto handle = dlopen(found.c_str(), RTLD_LAZY | RTLD_NOLOAD)) return handle;
    }
    // Last resort: symbols that are already global in this process.
    if (!dlsym(RTLD_DEFAULT, "torch_parallel_for")) return nullptr;
#ifdef __APPLE__
    return RTLD_DEFAULT;
#else
    return dlopen(nullptr, RTLD_LAZY);  // RTLD_DEFAULT is a null pointer on glibc
#endif
}
#endif

Executor torch_executor(const LibraryPath &lib) {
    // Resolve only the stable C API of the CPU library already loaded by torch.
#ifdef _WIN32
    auto handle = GetModuleHandleW(lib.c_str());
    if (!handle) handle = GetModuleHandleW(file_name(lib).c_str());
    if (!handle) throw nb::import_error("PyTorch CPU library is not loaded");
    auto symbol = [handle](const char *name) { return GetProcAddress(handle, name); };
#else
    auto handle = loaded_library(lib);
    if (!handle) throw nb::import_error("PyTorch CPU library is not loaded");
    auto symbol = [handle](const char *name) { return dlsym(handle, name); };
    static const bool fork_handler = [] {
        if (pthread_atfork(nullptr, nullptr, [] { forked_process().store(true); }))
            throw std::runtime_error("pthread_atfork failed");
        return true;
    }();
    (void)fork_handler;
#endif
    auto run = reinterpret_cast<Executor::ParallelFor>(symbol("torch_parallel_for"));
    auto count = reinterpret_cast<Executor::NumThreads>(symbol("torch_get_num_threads"));
    if (!run || !count) throw nb::import_error("schurilu.parallel requires PyTorch >= 2.10");
    return {run, count};
}

static order::Par order_par(Executor exec) {
    order::Par par;
    par.threads = exec.threads();
    par.each = [exec](idx_t count, const std::function<void(idx_t)> &f) { exec.rows(count, 1, f); };
    return par;
}

template <class T, class Kernel, class... Args>
auto factor(Executor exec, In1<idx_t> p, In1<idx_t> j, In1<T> a, idx_t n, idx_t nB,
            bool fill, Kernel kernel, Args... args) {
    check_csr<true>(n, nB, p, j, a.shape(0));
    auto result = [&] {
        nb::gil_scoped_release release;
        // One thread runs the serial kernel, so skip the level schedule; an
        // empty schedule makes every parallel kernel take its serial branch.
        auto levels = exec.threads() == 1 ? FactorSchedule(Levels(std::vector<idx_t>{}), {})
                                          : factor_levels(n, nB, p.data(), j.data(), fill);
        auto f = kernel(exec, levels, n, nB, p.data(), j.data(), a.data(), args...);
        if (levels.block > 1) {
            for (auto &offset : levels.ptr) offset *= levels.block;
        }
        return std::make_pair(std::move(f), std::move(levels.ptr));
    }();
    return nb::make_tuple(factor_to_tuple(std::move(result.first)), to_numpy(std::move(result.second)));
}

template <class T> void bind_type(nb::class_<Executor> &cls) {
    // B = A[p][:, p] with sorted rows; rows are independent, so they are built in parallel.
    cls.def("permute", [](Executor exec, In1<idx_t> ap, In1<idx_t> aj, In1<T> a, idx_t n,
                          In1<idx_t> perm) {
        check_csr(n, 0, ap, aj, a.shape(0));
        if (idx_t(perm.shape(0)) != n) throw std::invalid_argument("permutation has the wrong length");
        std::vector<idx_t> bp(n + 1), bj, inverse(n, -1);
        std::vector<T> bv;
        {
            nb::gil_scoped_release release;
            for (idx_t i = 0; i < n; ++i) {
                const idx_t k = perm(i);
                if (k < 0 || k >= n || inverse[k] >= 0) throw std::invalid_argument("invalid permutation");
                inverse[k] = i;
                bp[i + 1] = bp[i] + ap(k + 1) - ap(k);
            }
            bj.resize(bp[n]);
            bv.resize(bp[n]);
            exec.rows(n, 256, [&](idx_t i) {
                const idx_t k = perm(i), first = bp[i], count = bp[i + 1] - first;
                std::vector<std::pair<idx_t, T>> row(count);
                for (idx_t t = 0; t < count; ++t)
                    row[t] = {inverse[aj(ap(k) + t)], a(ap(k) + t)};
                std::sort(row.begin(), row.end(),
                          [](const auto &x, const auto &y) { return x.first < y.first; });
                for (idx_t t = 0; t < count; ++t) {
                    bj[first + t] = row[t].first;
                    bv[first + t] = row[t].second;
                }
            });
        }
        return nb::make_tuple(to_numpy(std::move(bp)), to_numpy(std::move(bj)), to_numpy(std::move(bv)));
    });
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
        const bool action = cols < 0;
        const char *error = action ? "preconditioner returned NaN or Inf" : "operator returned NaN or Inf";
        if (cols < 0) cols = n;
        // The serial copy is only for several right-hand sides, so parse it on
        // first use; the GIL is held here, which serializes the check.
        auto serial = std::make_shared<Action<T>>();
        return nb::cpp_function(
            [n, cols, exec, error, action, owner = std::move(op), wave = std::move(wave), serial]
            (Columns b) {
                if ((b.ndim() != 1 && b.ndim() != 2) || idx_t(b.shape(0)) != cols)
                    throw nb::value_error("expected a vector or a matrix with n rows");
                const idx_t count = b.ndim() == 1 ? 1 : b.shape(1);
                if (count > 1 && !*serial)
                    *serial = action ? parse_action<T>(owner, n) : parse_product<T>(owner, n, cols, {});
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
                            auto apply = *serial;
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
    cls.def("forked", [](Executor) { return forked_process().load(); });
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
    // For tests: the subdomain schedule the fill factorizations use, as
    // (groups, separator chains, chain heights, separator rows); zeros without one.
    cls.def("_subdomains", [](Executor, In1<idx_t> p, In1<idx_t> j, idx_t n, idx_t nB) {
        check_csr<true>(n, nB, p, j, j.shape(0));
        auto s = factor_levels(n, nB, p.data(), j.data(), true);
        if (!s.domains) return nb::make_tuple(0, 0, 0, 0);
        const auto &d = *s.domains;
        return nb::make_tuple(idx_t(d.ptr.size()) - 2, idx_t(d.separator.chain_ptr.size()) - 1,
                              idx_t(d.separator.height_ptr.size()) - 1, idx_t(d.separator.rows.size()));
    });
    // Same partition as the serial multilevel_kway; only its deterministic steps
    // (building the graph, contraction, induced subgraphs) use the threads.
    cls.def("multilevel_kway", [](Executor exec, In1<idx_t> Ap, In1<idx_t> Aj, idx_t n, idx_t nlev,
                                  idx_t k, idx_t minsep, int method, double ufactor, idx_t niter,
                                  idx_t ncuts, std::uint64_t seed, bool contig) {
        namespace bp = schurilu_bind_partition;
        check_csr(n, 0, Ap, Aj, Aj.shape(0));
        if (nlev < 1) throw nb::value_error("nlev must be >= 1");
        if (k < 2) throw nb::value_error("k must be >= 2");
        if (minsep < 0) throw nb::value_error("minsep must be >= 0");
        auto opt = bp::make_options(ufactor, niter, ncuts, seed, contig);
        auto meth = bp::make_method(method);
        schurilu::part::MultilevelOrder r;
        {
            nb::gil_scoped_release release;
            const order::Par par = order_par(exec);
            schurilu::part::UsePar use(&par);
            auto g = order::symmetric_pattern(n, Ap.data(), Aj.data(), &par);
            r = schurilu::part::multilevel_order(g, nlev, k, minsep, meth, opt);
        }
        return std::make_tuple(to_numpy(std::move(r.perm)), to_numpy(std::move(r.lev_ptr)),
                               to_numpy(std::move(r.dom_ptr)));
    });
    cls.def("nested_dissection", [](Executor exec, In1<idx_t> p, In1<idx_t> j, idx_t n, idx_t leaf) {
        check_csr(n, 0, p, j, j.shape(0));
        auto perm = [&] {
            nb::gil_scoped_release release;
            const order::Par par = order_par(exec);
            auto g = order::symmetric_pattern(n, p.data(), j.data(), &par);
            return order::NestedDissection::run(g, leaf, exec.threads(), [&](idx_t count, auto &&f) {
                exec.rows(count, 1, f);
            });
        }();
        return to_numpy(std::move(perm));
    });
    bind_type<double>(cls);
    bind_type<float>(cls);
    bind_type<std::complex<double>>(cls);
    bind_type<std::complex<float>>(cls);
}
