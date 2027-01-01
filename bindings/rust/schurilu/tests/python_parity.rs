//! The Rust interface reproduces SchurILU's Python package bit for bit.
//!
//! The fixtures come from `bindings/fixtures/generate.py`, which runs the Python
//! package's C++ backend. Every factor entry and every preconditioner
//! application must match exactly, Krylov solves up to rounding.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use schurilu::{
    CsrMatrix, CsrView, Fgmres, Fsai0, IluFactor, Ilu0, Iluc, IlucDrop, Iluk, Ilut, Operator, Pcg, Scalar,
};

trait Raw: Scalar + Into<f64> {
    const SUFFIX: &'static str;
    const EPS: f64;
    fn read(bytes: &[u8]) -> Vec<Self>;
}

impl Raw for f64 {
    const SUFFIX: &'static str = "f64";
    const EPS: f64 = f64::EPSILON;
    fn read(bytes: &[u8]) -> Vec<Self> {
        bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

impl Raw for f32 {
    const SUFFIX: &'static str = "f32";
    const EPS: f64 = f32::EPSILON as f64;
    fn read(bytes: &[u8]) -> Vec<Self> {
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

struct Case {
    dir: PathBuf,
    meta: HashMap<String, String>,
}

impl Case {
    fn open(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(name);
        let text = fs::read_to_string(dir.join("meta.txt")).expect("run bindings/fixtures/generate.py");
        let meta = text
            .lines()
            .filter_map(|l| l.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
            .collect();
        Self { dir, meta }
    }

    fn get(&self, key: &str) -> &str {
        &self.meta[key]
    }

    fn usize(&self, key: &str) -> usize {
        self.get(key).parse().unwrap()
    }

    fn list<T: std::str::FromStr>(&self, key: &str) -> Vec<T>
    where
        T::Err: std::fmt::Debug,
    {
        self.get(key).split(',').map(|v| v.parse().unwrap()).collect()
    }

    fn has(&self, name: &str) -> bool {
        self.dir.join(format!("{name}_indptr.i64")).exists()
    }

    fn index(&self, name: &str) -> Vec<i64> {
        let bytes = fs::read(self.dir.join(format!("{name}.i64"))).unwrap();
        bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
    }

    fn values<T: Raw>(&self, name: &str) -> Vec<T> {
        T::read(&fs::read(self.dir.join(format!("{name}.{}", T::SUFFIX))).unwrap())
    }

    fn matrix<T: Raw>(&self, name: &str, nrows: usize, ncols: usize) -> CsrMatrix<T, i64> {
        CsrMatrix::new(
            nrows,
            ncols,
            self.index(&format!("{name}_indptr")),
            self.index(&format!("{name}_indices")),
            self.values(&format!("{name}_data")),
        )
        .unwrap()
    }
}

fn bits<T: Scalar>(values: &[T]) -> Vec<u8> {
    let size = std::mem::size_of_val(values);
    // SAFETY: reading the bytes of plain floating-point values.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size) }.to_vec()
}

fn same_matrix<T: Raw>(ours: CsrView<'_, T, i64>, theirs: &CsrMatrix<T, i64>, what: &str) {
    let theirs = theirs.view();
    assert_eq!((ours.nrows(), ours.ncols()), (theirs.nrows(), theirs.ncols()), "{what} shape");
    assert_eq!(ours.indptr(), theirs.indptr(), "{what} indptr");
    assert_eq!(ours.indices(), theirs.indices(), "{what} indices");
    assert_eq!(bits(ours.data()), bits(theirs.data()), "{what} values");
}

fn check<T: Raw>(case: &Case, mut m: IluFactor<T>) {
    let (n, nb) = (case.usize("n"), case.usize("nb"));
    assert_eq!(m.n(), n);
    assert_eq!(m.leading_block(), nb);
    assert_eq!(m.nnz(), case.usize("nnz"));
    assert_eq!(m.pivots_replaced(), case.usize("pivots_replaced"));
    same_matrix(m.lower(), &case.matrix("L", n, n), "L");
    same_matrix(m.upper(), &case.matrix("U", n, n), "U");
    assert_eq!(bits(m.inverse_pivots()), bits(&case.values::<T>("D")), "D");
    if case.has("S") {
        same_matrix(m.schur().unwrap(), &case.matrix("S", n - nb, n - nb), "S");
        same_matrix(m.lower_coupling().unwrap(), &case.matrix("E", n - nb, nb), "E");
        same_matrix(m.upper_coupling().unwrap(), &case.matrix("F", nb, n - nb), "F");
    } else {
        assert!(m.schur().is_none());
    }
    if case.dir.join("perm.i64").exists() {
        assert_eq!(m.column_permutation().unwrap(), case.index("perm").as_slice(), "perm");
        assert!(m.column_swaps() > 0);
    } else {
        assert!(m.column_permutation().is_none());
    }
    let x = m.solve(&case.values::<T>("b")).unwrap();
    assert_eq!(bits(&x), bits(&case.values::<T>("x")), "solve");
}

fn run<T: Raw>(name: &str) {
    let case = Case::open(name);
    let n = case.usize("n");
    let a = case.matrix::<T>("A", n, n);
    let m = match case.get("method") {
        "ilut" | "ilut_partial" => {
            let tol: Vec<f64> = case.list("droptol");
            let fill: Vec<usize> = case.list("lfil");
            let mut builder = Ilut::new();
            builder = if tol.len() == 3 {
                builder.with_droptols(tol[0], tol[1], tol[2]).with_lfils(fill[0], fill[1], fill[2])
            } else {
                builder.with_droptol(tol[0]).with_lfil(fill[0])
            };
            if case.get("method") == "ilut_partial" {
                builder = builder.with_leading_block(case.usize("nb"));
            }
            builder.factor(&a)
        }
        "ilu0" => Ilu0::new().factor(&a),
        "iluc" => {
            let drop = match case.get("drop") {
                "-1" => IlucDrop::Matlab,
                _ => IlucDrop::Standard,
            };
            let builder = Iluc::new().with_droptol(case.get("droptol").parse().unwrap()).with_drop(drop);
            match case.get("lfil").parse::<i64>().unwrap() {
                l if l < 0 => builder.with_unlimited_fill(),
                l => builder.with_lfil(l as usize),
            }
            .factor(&a)
        }
        "iluk" => Iluk::new()
            .with_level(case.usize("level"))
            .with_modified(case.get("modified") == "1")
            .factor(&a),
        #[cfg(feature = "itsol")]
        "ilutp" => schurilu::Ilutp::new()
            .with_droptol(case.get("droptol").parse().unwrap())
            .with_lfil(case.usize("lfil"))
            .with_permtol(case.get("permtol").parse().unwrap())
            .factor(&a),
        other => panic!("unknown method {other}"),
    }
    .unwrap();
    check(&case, m);
}

macro_rules! parity_two_level {
    ($($test:ident: $t:ty => $case:literal,)*) => {
        $(#[test] fn $test() { two_level::<$t>($case); })*
    };
}

macro_rules! parity {
    ($($test:ident: $t:ty => $case:literal,)*) => {
        $(#[test] fn $test() { run::<$t>($case); })*
    };
}

parity! {
    ilut_grid_f64: f64 => "ilut_grid_f64",
    ilut_grid_f32: f32 => "ilut_grid_f32",
    ilut_random_f64: f64 => "ilut_random_f64",
    ilut_random_f32: f32 => "ilut_random_f32",
    ilut_partial_f64: f64 => "ilut_partial_f64",
    ilut_partial_f32: f32 => "ilut_partial_f32",
    ilu0_grid_f64: f64 => "ilu0_grid_f64",
    ilu0_grid_f32: f32 => "ilu0_grid_f32",
    iluc_grid_f64: f64 => "iluc_grid_f64",
    iluc_grid_f32: f32 => "iluc_grid_f32",
    iluc_random_f64: f64 => "iluc_random_f64",
    iluc_random_f32: f32 => "iluc_random_f32",
    iluk_random_f64: f64 => "iluk_random_f64",
    iluk_random_f32: f32 => "iluk_random_f32",
}

#[cfg(feature = "itsol")]
parity! {
    ilutp_random_f64: f64 => "ilutp_random_f64",
    ilutp_random_f32: f32 => "ilutp_random_f32",
}

fn two_level<T: Raw + std::ops::Mul<Output = T>>(name: &str) {
    let case = Case::open(name);
    let (n, nb) = (case.usize("n"), case.usize("nb"));
    let a = case.matrix::<T>("A", n, n);
    let partial = Ilut::new().with_droptols(1e-3, 1e-3, 1e-4).with_leading_block(nb).factor(&a).unwrap();
    // The Schur complement's rows come unsorted from the kernel; the
    // interface sorts them as SciPy does in Python.
    let inner = Ilut::new().factor(&partial.schur().unwrap()).unwrap().operator().unwrap();
    let b = case.values::<T>("b");

    let mut m: Operator<T> = partial.with_schur_solver(&inner).unwrap();
    assert_eq!(bits(&m.apply_vec(&b).unwrap()), bits(&case.values::<T>("x")), "two-level");

    let p = case.index("p");
    let mut mp: Operator<T> = Operator::permuted(Some(&p), Some(&p), &m).unwrap();
    assert_eq!(bits(&mp.apply_vec(&b).unwrap()), bits(&case.values::<T>("xp")), "permuted");

    let weights = case.values::<T>("w");
    let scale = Operator::<T>::from_fn(n - nb, move |x, y| {
        for ((y, x), w) in y.iter_mut().zip(x).zip(&weights) {
            *y = *w * *x;
        }
    })
    .unwrap();
    let mut mf: Operator<T> = partial.with_schur_solver(&scale).unwrap();
    assert_eq!(bits(&mf.apply_vec(&b).unwrap()), bits(&case.values::<T>("xf")), "callback");
}

fn fsai<T: Raw>(name: &str) {
    let case = Case::open(name);
    let n = case.usize("n");
    let a = case.matrix::<T>("A", n, n);
    if case.get("assume") == "1" {
        // Not diagonally dominant: Python verifies it with LAPACK.
        let err = Fsai0::new().factor(&a).unwrap_err();
        assert_eq!(err.kind(), schurilu::ErrorKind::Unsupported);
    }
    let mut m = Fsai0::new().with_assume_positive_definite(case.get("assume") == "1").factor(&a).unwrap();
    same_matrix(m.lower(), &case.matrix("L", n, n), "L");
    let x = m.solve(&case.values::<T>("b")).unwrap();
    assert_eq!(bits(&x), bits(&case.values::<T>("x")), "solve");
}

#[cfg(feature = "itsol")]
fn arms<T: Raw>(name: &str)
where
    T::Wide: Raw,
{
    let case = Case::open(name);
    let n = case.usize("n");
    let a = case.matrix::<T>("A", n, n);
    let flag = |key: &str| case.meta.get(key).is_none_or(|v| v == "1");
    let mut m = schurilu::Arms::new()
        .with_scaling(flag("scale"))
        .with_last_pivoting(flag("last_pivot"))
        .factor(&a)
        .unwrap();
    assert_eq!(m.nnz(), case.usize("nnz"));
    assert_eq!(m.levels(), case.usize("levels"));
    let x = m.solve(&case.values::<T::Wide>("b")).unwrap();
    assert_eq!(bits(&x), bits(&case.values::<T::Wide>("x")), "solve");
}

#[cfg(feature = "itsol")]
#[test]
fn arms_fixtures() {
    arms::<f64>("arms_grid_f64");
    arms::<f32>("arms_grid_f32");
    arms::<f64>("arms_noscale_f64");
    arms::<f32>("arms_noscale_f32");
}

#[test]
fn fsai0_fixtures() {
    fsai::<f64>("fsai0_grid_f64");
    fsai::<f32>("fsai0_grid_f32");
    fsai::<f64>("fsai0_gram_f64");
    fsai::<f32>("fsai0_gram_f32");
}

/// Equal up to rounding, relative to the largest entry. The iterations use the C
/// library's hypot, whose last bit differs between platforms.
fn close<T: Raw>(ours: &[T], theirs: &[T], eps: f64, what: &str) {
    assert_eq!(ours.len(), theirs.len(), "{what} length");
    let size = theirs.iter().fold(0.0, |m: f64, &v| m.max(v.into().abs()));
    for (&a, &b) in ours.iter().zip(theirs) {
        let (a, b): (f64, f64) = (a.into(), b.into());
        assert!((a - b).abs() <= 1e3 * eps * size, "{what}: {a} against {b}");
    }
}

fn krylov<T: Raw>(name: &str) {
    let case = Case::open(name);
    let n = case.usize("n");
    let a = case.matrix::<T>("A", n, n);
    let b = case.values::<T>("b");
    let m = (case.get("precondition") == "1")
        .then(|| Ilut::new().with_droptol(1e-2).factor(&a).unwrap().operator().unwrap());
    let op = Operator::matrix(&a).unwrap();
    let tol: f64 = case.get("tol").parse().unwrap();
    let mut x = if case.dir.join(format!("x0.{}", T::SUFFIX)).exists() {
        case.values::<T>("x0")
    } else {
        vec![T::default(); n]
    };
    let mut history = Vec::new();
    let progress = |r: f64| history.push(r);
    let atol: f64 = case.meta.get("atol").map_or(0.0, |v| v.parse().unwrap());
    let outcome = if case.get("method") == "fgmres" {
        Fgmres::new()
            .with_tol(tol)
            .with_atol(atol)
            .with_restart(case.usize("restart"))
            .solve_with_progress(&op, m.as_ref(), &b, &mut x, progress)
    } else {
        let mut solver = Pcg::new().with_tol(tol).with_atol(atol);
        if case.meta.contains_key("maxiter") {
            solver = solver.with_max_iter(case.usize("maxiter"));
        }
        solver.solve_with_progress(&op, m.as_ref(), &b, &mut x, progress)
    }
    .unwrap();
    assert_eq!(outcome.info(), case.get("info").parse::<i64>().unwrap(), "{name} info");
    close(&x, &case.values::<T>("x"), T::EPS, &format!("{name} x"));
    close(&history, &case.values::<f64>("history"), T::EPS, &format!("{name} history"));
}

fn orderings(name: &str) {
    use schurilu::ordering::{self, Ddpq, PartitionMethod, Partitioner};
    let case = Case::open(name);
    let n = case.usize("n");
    let a = case.matrix::<f64>("A", n, n);
    assert_eq!(ordering::rcm(&a).unwrap(), case.index("rcm"), "{name} rcm");
    assert_eq!(ordering::amd(&a, 10.0).unwrap(), case.index("amd"), "{name} amd");
    assert_eq!(ordering::amd(&a, 1.0).unwrap(), case.index("amd_dense1"), "{name} amd dense");
    assert_eq!(ordering::nested_dissection(&a, 256).unwrap(), case.index("nd"), "{name} nd");
    assert_eq!(ordering::nested_dissection(&a, 8).unwrap(), case.index("nd_leaf8"), "{name} nd leaf");
    let d = Ddpq::new().compute(&a).unwrap();
    assert_eq!((d.rows, d.cols, d.leading_block), (case.index("ddpq_p"), case.index("ddpq_q"), case.usize("ddpq_nb")));
    let d = Ddpq::new().with_tol(0.5).with_c_scan(true).compute(&a).unwrap();
    assert_eq!(
        (d.rows, d.cols, d.leading_block),
        (case.index("ddpq_c_p"), case.index("ddpq_c_q"), case.usize("ddpq_c_nb"))
    );
    assert_eq!(Partitioner::new().kway(&a, 4).unwrap(), case.index("kway4"), "{name} kway");
    let custom = Partitioner::new().with_method(PartitionMethod::KWay).with_seed(9).with_contiguous(true);
    assert_eq!(custom.kway(&a, 12).unwrap(), case.index("kway12_seed"), "{name} kway custom");
    let ml = Partitioner::new().multilevel(&a, 3, 4, 8).unwrap();
    assert_eq!(ml.perm, case.index("ml_perm"));
    assert_eq!(ml.level_ptr, case.index("ml_lev"));
    assert_eq!(ml.domain_ptr, case.index("ml_dom"));
}

#[test]
fn ordering_fixtures() {
    orderings("ordering_grid");
    orderings("ordering_random");
}

#[test]
fn krylov_fixtures() {
    for tag in ["fgmres", "fgmres_plain", "pcg", "pcg_limit", "fgmres_x0", "pcg_zero_rhs"] {
        krylov::<f64>(&format!("{tag}_f64"));
        krylov::<f32>(&format!("{tag}_f32"));
    }
}

#[test]
fn krylov_progress_panic_propagates() {
    let a = CsrMatrix::from_triplets(2, 2, vec![(0, 0, 2.0), (1, 1, 3.0), (0, 1, 1.0)]).unwrap();
    let op = Operator::matrix(&a).unwrap();
    let result = std::panic::catch_unwind(|| {
        let mut x = [0.0; 2];
        let _ = Fgmres::new().solve_with_progress(&op, None, &[1.0, 1.0], &mut x, |_| panic!("stop"));
    });
    assert!(result.is_err());
    let mut x = [0.0; 3];
    assert!(Fgmres::new().solve(&op, None, &[1.0, 1.0], &mut x).is_err());
    assert!(Fgmres::new().with_restart(0).solve(&op, None, &[1.0, 1.0], &mut x[..2]).is_err());
}

parity_two_level! {
    two_level_f64: f64 => "two_level_f64",
    two_level_f32: f32 => "two_level_f32",
}

#[test]
fn sorts_noncanonical_rows() {
    let a = CsrMatrix::<f64, i64>::new(2, 2, vec![0, 2, 4], vec![1, 0, 0, 1], vec![2.0, 4.0, 1.0, 3.0])
        .unwrap();
    let sorted = CsrMatrix::<f64, i64>::new(2, 2, vec![0, 2, 4], vec![0, 1, 0, 1], vec![4.0, 2.0, 1.0, 3.0])
        .unwrap();
    let x = Ilut::new().factor(&a).unwrap().solve(&[1.0, 2.0]).unwrap();
    let y = Ilut::new().factor(&sorted).unwrap().solve(&[1.0, 2.0]).unwrap();
    assert_eq!(x, y);
}

#[test]
fn closure_operators() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut op = Operator::<f64>::from_fn(3, move |x, y| {
        counter.fetch_add(1, Ordering::Relaxed);
        for (y, x) in y.iter_mut().zip(x) {
            *y = 2.0 * x;
        }
    })
    .unwrap();
    assert_eq!(op.apply_vec(&[1.0, 2.0, 3.0]).unwrap(), [2.0, 4.0, 6.0]);
    // Used in single precision, vectors are converted.
    let mut single: Operator<f32> = op.to_type().unwrap();
    assert_eq!(single.apply_vec(&[1.0, 2.0, 3.0]).unwrap(), [2.0, 4.0, 6.0]);
    // The closure lives until the last operator using it is dropped.
    drop(op);
    assert_eq!(Arc::strong_count(&calls), 2);
    drop(single);
    assert_eq!(Arc::strong_count(&calls), 1);
    assert_eq!(calls.load(Ordering::Relaxed), 2);

    let mut panics = Operator::<f64>::from_fn(2, |_, _| panic!("inside a callback")).unwrap();
    let err = panics.apply_vec(&[1.0, 2.0]).unwrap_err();
    assert_eq!(err.kind(), schurilu::ErrorKind::Callback);
    let mut nan = Operator::<f64>::from_fn(2, |_, y| y.fill(f64::NAN)).unwrap();
    assert_eq!(nan.apply_vec(&[1.0, 2.0]).unwrap_err().kind(), schurilu::ErrorKind::Callback);
}

#[test]
fn matrix_and_dense_operators() {
    let a = CsrMatrix::<f64>::from_triplets(2, 2, [(0, 0, 2.0), (0, 1, 1.0), (1, 1, 3.0)]).unwrap();
    let mut m = Operator::<f64>::matrix(&a).unwrap();
    assert_eq!(m.apply_vec(&[1.0, 1.0]).unwrap(), [3.0, 3.0]);
    let mut d = Operator::<f64>::dense(2, &[2.0, 1.0, 0.0, 3.0]).unwrap();
    assert_eq!(d.apply_vec(&[1.0, 1.0]).unwrap(), [3.0, 3.0]);
    let mut c = Operator::<schurilu::Complex64>::dense(2, &[2.0f32, 1.0, 0.0, 3.0]).unwrap();
    let one = schurilu::Complex64::new(1.0, 1.0);
    assert_eq!(c.apply_vec(&[one, one]).unwrap()[0], schurilu::Complex64::new(3.0, 3.0));
    // A complex operator cannot act in real arithmetic.
    let err = Operator::<f64>::dense(1, &[schurilu::Complex64::new(1.0, 0.0)]).unwrap_err();
    assert_eq!(err.kind(), schurilu::ErrorKind::Unsupported);
}

#[test]
fn rejects_non_finite_values() {
    let a = CsrMatrix::<f64>::from_triplets(2, 2, [(0, 0, f64::NAN), (1, 1, 1.0)]).unwrap();
    assert_eq!(Ilu0::new().factor(&a).unwrap_err().kind(), schurilu::ErrorKind::InvalidArgument);
}

#[test]
fn handles_are_thread_safe() {
    fn send_sync<T: Send + Sync>() {}
    fn send<T: Send>() {}
    send_sync::<IluFactor<f64>>();
    send_sync::<schurilu::FsaiFactor<schurilu::Complex32>>();
    send::<Operator<f32>>();
    #[cfg(feature = "itsol")]
    send_sync::<schurilu::ArmsFactor<f32>>();

    // One factorization, one operator per thread.
    let a = CsrMatrix::<f64>::from_triplets(3, 3, [(0, 0, 2.0), (1, 1, 3.0), (2, 2, 4.0)]).unwrap();
    let m = Ilut::new().factor(&a).unwrap();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let mut op = m.operator().unwrap();
                assert_eq!(op.apply_vec(&[2.0, 3.0, 4.0]).unwrap(), [1.0, 1.0, 1.0]);
            });
        }
    });
}

#[cfg(feature = "itsol")]
#[test]
fn arms_deep_hierarchy_small_stack() {
    let n = 2200;
    let mut t = Vec::new();
    for i in 0..n {
        t.push((i, i, 3.0));
        if i > 0 {
            t.push((i, i - 1, -1.0));
        }
        if i + 1 < n {
            t.push((i, i + 1, -1.0));
        }
    }
    let a = CsrMatrix::from_triplets(n, n, t).unwrap();
    let mut m = schurilu::Arms::new()
        .with_levels(1_000_000)
        .with_block_size(1)
        .with_tol_dd(1.0)
        .with_scaling(false)
        .factor(&a)
        .unwrap();
    assert!(m.levels() > 1000);
    let mut op = m.operator().unwrap();
    let b: Vec<f64> = (1..=n).map(|i| i as f64).collect();
    let x = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || op.apply_vec(&b).unwrap())
        .unwrap()
        .join()
        .unwrap();
    // The solve is exact up to rounding for this matrix.
    let r: f64 = (0..n)
        .map(|i| {
            let ax = 3.0 * x[i] - if i > 0 { x[i - 1] } else { 0.0 } - if i + 1 < n { x[i + 1] } else { 0.0 };
            (ax - (i + 1) as f64).powi(2)
        })
        .sum::<f64>()
        .sqrt();
    let bn = (1..=n).map(|i| (i * i) as f64).sum::<f64>().sqrt();
    assert!(r <= 1e-12 * bn, "residual {r}");
    let _ = m.solve(&[0.0; 2200]).unwrap();
}
