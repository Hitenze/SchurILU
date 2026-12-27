"""Sample-major adapters for the optional PTSS GP training and prediction API."""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib import import_module
from typing import Any, NamedTuple, Optional

import numpy as np

from schurilu._params import check_real

from ._common import Layout, checked, integer, kernel, native, parameters, points, threads
from ._preconditioner import _sizes


_MATVEC = {"auto": 0, "aot": 1, "otf": 2, "h2": 3}


def _vector(value, name, n, dtype):
    x = np.asarray(value)
    if x.shape != (n,) or x.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real vector of length {n}")
    with np.errstate(over="ignore"):
        x = np.asarray(x, dtype=dtype)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite in {dtype}")
    return np.frombuffer(x.tobytes(), dtype=dtype)


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean")
    return bool(value)


@dataclass(frozen=True)
class Sampling:
    """Enable native PTSS truncation corrections for GP training.

    Entry j of pdf is the weight at depth j+1. For a fixed truncation use
    positive minits and nsamples=0.
    """

    minits: int
    maxits: int
    nsamples: int = 5
    seed: int = 42
    reorth: int = 0
    pdf: Any = None

    def _options(self, dtype):
        low = integer(self.minits, "minits")
        high = integer(self.maxits, "maxits", 1)
        count = integer(self.nsamples, "nsamples")
        if low >= high:
            raise ValueError("maxits must exceed minits")
        if low == 0 and count == 0:
            raise ValueError("nsamples must be positive at minits=0")
        pdf = weights = None
        if self.pdf is not None:
            pdf = _vector(self.pdf, "pdf", high, np.float64)
            tail = pdf[low:]
            if (pdf < 0).any() or (tail <= 0).any():
                raise ValueError("pdf requires nonnegative weights and a positive tail")
            # Only tail ratios matter. Exclude ignored depths before scaling,
            # then convert to the solver dtype so an overall factor is harmless.
            weights = np.zeros(high, dtype=dtype)
            with np.errstate(under="ignore"):
                np.ldexp(tail, -np.frexp(tail.max())[1], out=weights[low:])
            if (weights[low:] == 0).any():
                raise ValueError(f"relative pdf weights underflow in {dtype}")
        options = dict(ptss_minits=low, ptss_maxits=high, ptss_nsamples=count,
                       ptss_seed=integer(self.seed, "sampling seed"),
                       ptss_reorth=integer(self.reorth, "reorth"), ptss_pdf=weights)
        return replace(self, pdf=pdf), options


class RegressionPrediction(NamedTuple):
    """Posterior mean and standard deviation of a new noisy observation."""

    mean: np.ndarray
    stddev: np.ndarray

    @property
    def variance(self):
        return self.stddev ** 2


class ClassificationPrediction(NamedTuple):
    """Predicted labels and sample-by-class arrays in sorted class order."""

    labels: np.ndarray
    mean: np.ndarray
    probabilities: np.ndarray
    classes: np.ndarray


class TorchHistory(NamedTuple):
    """PTSS's scaled loss and raw parameter rows, including the initial iterate."""

    losses: np.ndarray
    raw_params: np.ndarray

    @property
    def x(self):
        return self.raw_params[-1]


class GPProblem:
    """PTSS GPR or GPC on a snapshot of (n, d) points and length-n targets.

    Parameters passed to loss_grad and predict are *raw*, before PTSS's
    softplus transform. Classification has one triple per sorted class.
    """

    def __init__(self, X, y, *, task, kind="gaussian", nu=None, dtype=None,
                 exact=False, matvec="otf", rank=0, lfil=0, niter=10, nvec=10,
                 seed=42, sampling=None, resample=False, nthreads=None):
        if task not in ("gpr", "gpc"):
            raise ValueError("task must be 'gpr' or 'gpc'")
        self.task = task
        self.X = points(X, dtype)
        self.dtype = self.X.dtype
        n, d = self.X.shape
        self.kind, self.nu = kind, nu
        kt = kernel(kind, nu, self.dtype)
        self.classes: Any = None
        if task == "gpr":
            self._labels = _vector(y, "y", n, self.dtype)
            self.nparams = 3
        else:
            labels = np.asarray(y)
            if labels.shape != (n,) or labels.dtype.kind not in "iuSU":
                raise ValueError(f"y must contain {n} integer or string class labels")
            classes, ids = np.unique(labels, return_inverse=True)
            if len(classes) < 2:
                raise ValueError("GPC requires at least two classes")
            self.classes = np.frombuffer(classes.tobytes(), dtype=classes.dtype)
            self._labels = _vector(ids, "label indices", n, np.int64)
            self.nparams = integer(3 * len(classes), "GPC parameter count")
            integer(n * len(classes), "GPC target size")

        self.exact = _flag(exact, "exact")
        self.resample = _flag(resample, "resample")
        if not isinstance(matvec, str) or matvec not in _MATVEC:
            raise ValueError(f"matvec must be one of {tuple(_MATVEC)}")
        self.matvec = matvec
        if matvec == "h2" and d > 3:
            raise ValueError("PTSS H² supports 1 to 3 coordinates")
        rank, lfil = integer(rank, "rank"), integer(lfil, "lfil")
        if rank:
            _sizes(n, rank, lfil)
        elif lfil:
            raise ValueError("lfil requires a positive rank")
        self.rank, self.lfil = rank, lfil
        self.niter = integer(niter, "niter", 1)
        self.nvec = integer(nvec, "nvec", 1)
        self.seed = integer(seed, "seed")
        if self.exact:
            if rank or sampling is not None or self.resample or matvec != "otf":
                raise ValueError("exact GP cannot use preconditioning, sampling or matvec options")
            integer(n * n, "exact GP matrix size")
        else:
            integer(n * (1 + self.nvec), "GP probe block size")
            integer(self.niter * self.niter, "quadrature size")
        if sampling is not None and not isinstance(sampling, Sampling):
            raise TypeError("sampling must be a Sampling object")
        self.method = "exact" if self.exact else ("slq" if sampling is None else "ptss")
        self.sampling: Optional[Sampling]
        self.sampling, truncation = (None, {}) if sampling is None else sampling._options(self.dtype)
        self._config = dict(**kt, nthreads=threads(nthreads), exact_gp=int(self.exact),
                            mvtype=_MATVEC[matvec], afn_rank=rank, afn_lfil=lfil)
        self._layout = Layout(self.X, kind, afn=bool(lfil))
        self._problem = self._layout.build(
            native(task + "problem").setup, data=self._layout.data, label=self._labels,
            seed=self.seed, resample_per_eval=int(self.resample), niter=self.niter,
            nvec=self.nvec, **self._config, **truncation)

    def __setattr__(self, name, value):
        if hasattr(self, "_problem"):
            raise AttributeError("GP problem parameters are read-only")
        super().__setattr__(name, value)

    def setup_stats(self):
        """Report native setup time, training snapshot and layout storage only."""
        info = self._layout.stats()
        return dict(native_setup_seconds=info["native_setup_seconds"],
                    snapshot_bytes=self.X.nbytes + self._labels.nbytes,
                    point_layout_copy_bytes=info["point_layout_copy_bytes"])

    def _checked_params(self, value, *, initial=False, for_loss=True):
        size = 3 if initial else self.nparams
        raw = _vector(value, "raw_params", size, self.dtype)
        # The native PTSS solver evaluates log(1 + exp(r)).
        # Its Python log1p helper can report a positive value even when
        # the C++ addition has rounded to one. Match the native rounding,
        # including promotion to double after the working-precision exp.
        physical = raw.copy()
        nonlinear = raw < 20.
        with np.errstate(under="ignore"):
            e = np.exp(raw[nonlinear]).astype(np.float64, copy=False)
            physical[nonlinear] = np.log(1. + e)
        if np.any(physical == 0.):
            raise ValueError("raw_params underflow in the native PTSS softplus transform")
        for ell, f, noise in physical.reshape(-1, 3):
            parameters(self.dtype, ell, f, noise)
            if for_loss:
                self._layout.check_length(ell)
                self._layout.check_matern_partial(self.nu, ell)
                # The native GP owns the training coordinates and varies the
                # length during optimization. Its partials form 1/l³ or 1/l⁴.
                order = 4 if self.kind == "matern52" else 3
                limit = (float(np.finfo(self.dtype).max) / 3.) ** (1. / order)
                if not 1. / limit <= float(ell) <= limit:
                    raise ValueError("rescale coordinates and length_scale for PTSS GP gradients")
        return raw, physical

    def physical_params(self, raw_params):
        """Map raw triples to positive length scales, amplitudes and noise variances."""
        return self._checked_params(raw_params, for_loss=False)[1]

    def loss_grad(self, raw_params):
        """Evaluate the native loss and gradient together on the same random draw."""
        raw, _ = self._checked_params(raw_params)
        loss, grad = self._problem.grad(raw)
        if not np.isfinite(loss):
            raise FloatingPointError("non-finite PTSS loss")
        return float(loss), checked(grad, raw.shape, self.dtype, "gradient")

    def predict(self, X, raw_params, *, niter=50, tol=1e-6, seed=None, nsample=None):
        """Predict at new sample rows. nsample controls the GPC probability estimate."""
        target = points(X, self.dtype, name="prediction points")
        if target.shape[1] != self.X.shape[1]:
            raise ValueError("prediction points must match the training dimension")
        m = len(target)
        integer(len(self.X) * m, "cross-covariance size")
        # Regression works in blocks and evaluates only the diagonal. GPC
        # samples correlated logits from a full prediction covariance.
        if self.task == "gpc":
            integer(m * m, "prediction covariance size")
        tol = check_real(tol, "tol")
        if not 0. < tol < 1. or self.dtype.type(tol) == 0.:
            raise ValueError("tol must lie in (0, 1) in the working precision")
        raw, physical = self._checked_params(raw_params, for_loss=False)
        shortest = physical[::3].min()
        self._layout.check_length(shortest)
        prediction = Layout(target, self.kind, centered_like=self._layout)
        prediction.check_length(shortest)
        options = dict(data_train=self._layout.data, label_train=self._labels,
                       data_prediction=prediction.data, gp_params=raw,
                       niter=integer(niter, "niter", 1),
                       tol=tol, seed=self.seed if seed is None else integer(seed, "seed"),
                       **self._config)
        if self.task == "gpr":
            if nsample is not None:
                raise ValueError("nsample is only valid for GPC")
            result = native("gpr_prediction")(**options)
            mu = checked(result.prediction_mean, (m,), self.dtype, "mean")
            sd = checked(result.prediction_stddev, (m,), self.dtype, "standard deviation")
            if (sd < 0.).any():
                raise FloatingPointError("negative PTSS standard deviation")
            return RegressionPrediction(mu, sd)

        count = 256 if nsample is None else integer(nsample, "nsample", 1)
        c = len(self.classes)
        integer(c * m * count, "classification sample size")
        result = native("gpc_prediction")(nsample=count, **options)
        ids = checked(result.prediction_label, (m,), np.dtype(np.int32), "class labels")
        if (ids < 0).any() or (ids >= c).any():
            raise RuntimeError("PTSS returned a class outside the training labels")
        mean = checked(result.prediction_mean, (c, m), self.dtype, "class means")
        prob = checked(result.prediction_probability, (c, m), self.dtype, "probabilities")
        return ClassificationPrediction(self.classes[ids], mean.T, prob.T, self.classes)

    def _initial(self, initial):
        (ell, f, noise), _ = self._checked_params(initial, initial=True)
        options = dict(l=float(ell), f=float(f), s=float(noise))
        if self.classes is not None:
            options["num_classes"] = len(self.classes)
        return options

    def minimize(self, initial=(0., 0., 0.), *, maxiter=20, maxls=20, tol=1e-5,
                 gtol=1e-6, bounds=None):
        """Fit using PTSS's SciPy L-BFGS-B driver. GPC repeats the initial triple."""
        if bounds is not None:
            bounds = list(bounds)
            if len(bounds) != 3:
                raise ValueError("bounds requires three raw parameter intervals")
        result = native(self.task + "_scipy_minimize")(
            self._problem, **self._initial(initial), disp=False, bounds=bounds,
            maxiter=integer(maxiter, "maxiter", 1), maxls=integer(maxls, "maxls", 1),
            tol=check_real(tol, "tol"), gtol=check_real(gtol, "gtol"))
        self._checked_params(result.x)
        if not np.isfinite(result.fun):
            raise FloatingPointError("non-finite PTSS fit loss")
        return result

    def torch_model(self, initial=(0., 0., 0.)):
        """Return the native CPU Torch model for a custom optimizer or training loop."""
        return native(self.task.upper() + "Model")(self._problem, **self._initial(initial))

    def minimize_torch(self, initial=(0., 0., 0.), *, maxiter=100, lr=.01, optimizer=None):
        """Fit with PTSS's Torch driver, using Adam or an optimizer factory."""
        steps = integer(maxiter, "maxiter", 1)
        lr = check_real(lr, "lr")
        if lr == 0.:
            raise ValueError("lr must be positive")
        integer((steps + 1) * self.nparams, "optimization history size")
        model = self.torch_model(initial)
        if optimizer is None:
            optimizer = import_module("torch").optim.Adam
        optim = optimizer(model.parameters(), lr=lr)
        losses, raw = native(self.task + "_torch_minimize")(model, optim, maxits=steps)
        fp64 = np.dtype(np.float64)
        history = TorchHistory(checked(losses, (steps + 1,), fp64, "Torch losses"),
                               checked(raw, (steps + 1, self.nparams), fp64, "Torch parameters"))
        self._checked_params(history.x)
        return history


def gpr(X, y, **options) -> GPProblem:
    """Build a native PTSS Gaussian process regression problem."""
    return GPProblem(X, y, task="gpr", **options)


def gpc(X, y, **options) -> GPProblem:
    """Build a native PTSS Gaussian process classification problem."""
    return GPProblem(X, y, task="gpc", **options)
