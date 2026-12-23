//! Compile SchurILU's C interface and kernels with the same floating-point
//! semantics as the Python extension: no multiply-add contraction and no
//! fast-math reassociation.

use std::env;
use std::path::{Path, PathBuf};

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let capi = capi_dir(&manifest);
    let kernels = kernel_dir(&manifest);
    let target = env::var("TARGET").unwrap_or_default();

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .file(capi.join("src/capi.cpp"))
        .include(capi.join("include"))
        .include(&kernels)
        // Numerical kernels run optimized even in debug builds of dependents.
        .opt_level(3)
        .define("SCHURILU_KERNEL_VERSION", Some(format!("\"{}\"", env!("CARGO_PKG_VERSION")).as_str()));
    if std::env::var_os("CARGO_FEATURE_ITSOL").is_some() {
        build.define("SCHURILU_WITH_ITSOL", None);
    }
    if target.contains("msvc") {
        build.flag("/fp:precise").flag("/EHsc");
    } else {
        build.flag("-ffp-contract=off").flag("-fno-fast-math");
    }
    build.compile("schurilu");

    for path in [capi.join("src"), capi.join("include"), kernels] {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:include={}", capi.join("include").display());
}

/// The C interface: bindings/c in the repository, vendor/c in a packaged
/// crate.
fn capi_dir(manifest: &Path) -> PathBuf {
    let repository = manifest.join("../../c");
    if repository.join("src/capi.cpp").exists() {
        return repository;
    }
    let vendored = manifest.join("vendor/c");
    if vendored.join("src/capi.cpp").exists() {
        return vendored;
    }
    panic!("SchurILU's C interface sources not found");
}

/// The kernel headers: src/cpp in the repository, vendor/cpp in a packaged
/// crate, or SCHURILU_KERNEL_DIR when set.
fn kernel_dir(manifest: &Path) -> PathBuf {
    println!("cargo:rerun-if-env-changed=SCHURILU_KERNEL_DIR");
    if let Ok(dir) = env::var("SCHURILU_KERNEL_DIR") {
        return PathBuf::from(dir);
    }
    let repository = manifest.join("../../../src/cpp");
    if repository.join("common.hpp").exists() {
        return repository;
    }
    let vendored = manifest.join("vendor/cpp");
    if vendored.join("common.hpp").exists() {
        return vendored;
    }
    panic!("SchurILU kernel headers not found; set SCHURILU_KERNEL_DIR");
}
