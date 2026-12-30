"""Scaled Matérn functions and radial derivatives for positive smoothness."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial import Polynomial
from scipy.special import gammaln, k0e, kve


@lru_cache(maxsize=1)
def _debye_terms():
    # DLMF 10.41.9. Generate the coefficients once from the recurrence.
    p = Polynomial([1.])
    t = Polynomial([0., 1.])
    terms = []
    for _ in range(8):
        p = .5*t*t*(1.-t*t)*p.deriv() + ((1.-5.*t*t)*p).integ()/8.
        terms.append(p)
    return terms


def _large_order(v, t, shift):
    # DLMF 10.41.4, divided by the limit at zero. For large orders kve
    # itself overflows even at ordinary scaled distances. Use s-1 rather
    # than subtracting two O(v log v) logarithms.
    z = t / v
    s = np.hypot(1., z)
    delta = z * (z / (1. + s))
    u = 1. / s
    series, at_zero = np.ones_like(t), 1.
    scale = 1.
    for poly in _debye_terms():
        scale *= -1. / v
        series += scale * poly(u)
        at_zero += scale * poly(1.)
    log_shape = v * (np.log1p(.5*delta) - delta)
    return np.exp(log_shape + shift) * np.sqrt(u) * (series / at_zero)


def _normalized(v, t, shift=0.):
    """2**(1-v) / Gamma(v) * t**v * K_v(t), including its limit at zero, times exp(shift)."""
    shift = np.broadcast_to(shift, t.shape)
    if v >= 50.:
        return _large_order(v, t, shift)
    out = np.zeros_like(t)
    out[t == 0.] = np.exp(shift[t == 0.])
    nz = (t > 0.) & (t < 1.e4)
    z, shift = t[nz], shift[nz]
    limit = np.exp(shift)
    bessel = kve(v, z)
    log_scale = (1. - v) * math.log(2.) - gammaln(v)
    with np.errstate(invalid="ignore"):
        f = np.exp(log_scale + v*np.log(z) - z + np.log(bessel) + shift)
    # A high power of a very small z can cancel overflow of K_v(z).
    # For the orders handled here that occurs deep in the small-z regime.
    small = ~np.isfinite(f)
    if small.any():
        a = z[small]
        if v < 1.:
            exponent = 2.*v*(np.log(a) - math.log(2.)) + gammaln(1.-v) - gammaln(1.+v)
            f[small] = -np.expm1(exponent) * limit[small]
        elif v == 1.:
            f[small] = limit[small]
        else:
            f[small] = (1. - a*a / (4.*(v-1.))) * limit[small]
    # Rounding can exceed the limit at zero.
    out[nz] = np.minimum(f, limit)
    return out


def _lower_order(v, t, down, shift, *, times_t=False):
    """Scaled t**v K_{v-down}(t) for v <= down with zero limit, times exp(shift).

    For v < 1/2 the raw slope can overflow at short distances. Keep
    the extra factor of t in the exponent for scale derivatives.
    """
    out = np.zeros_like(t)
    nz = (t > 0.) & (t < 1.e4)
    z = t[nz]
    if v == down:
        log_scale = (1. - v) * math.log(2.) - gammaln(v)
        bessel = k0e(z)
        tiny = ~np.isfinite(bessel)
        bessel[tiny] = math.log(2.) - np.log(z[tiny]) - np.euler_gamma
        out[nz] = np.exp(log_scale + (v + times_t)*np.log(z) - z + shift) * bessel
    else:
        log_scale = (down - 2.*v) * math.log(2.) + gammaln(down-v) - gammaln(v)
        far = z > 1.
        weight = np.exp(log_scale + (2.*v - down + times_t)*np.log(z) + np.where(far, 0., shift))
        out[nz] = weight * _normalized(down-v, z, np.where(far, shift, 0.))
    return out


def _quadratic(v, r, t, shift):
    """r**2 times the normalized function of order v, times exp(shift)."""
    if not shift:
        return r * r * _normalized(v, t)
    far = r > 1.
    with np.errstate(divide="ignore"):
        square = np.exp(2.*np.log(r) + np.where(far, 0., shift))
    return square * _normalized(v, t, np.where(far, shift, 0.))


def matern(r, nu, mode, shift=0.):
    """Value, minus the first radial derivative, or the two Hessian factors.

    All are multiplied by exp(shift) before they can underflow.
    """
    scale = math.sqrt(nu) * math.sqrt(2.)
    t = scale * r
    if nu == .5:
        k = np.exp(shift - t)
        return k if mode == "value" else t * k if mode == "length" else k
    if mode == "value":
        return _normalized(nu, t, shift)
    if nu <= 1.:
        if mode == "length":
            return _lower_order(nu, t, 1, shift, times_t=True)
        return scale * _lower_order(nu, t, 1, shift)
    if mode == "length":
        return (nu / (nu-1.)) * _quadratic(nu-1., r, t, shift)
    h = (nu / (nu-1.)) * _normalized(nu-1., t, shift)
    if mode == "slope":
        return r * h
    # h = -k'(r)/r, q = -r h'(r). Avoid constructing the singular
    # second factor q/r**2 when evaluating a mixed derivative near zero.
    if nu <= 2.:
        q = (2.*nu) * _lower_order(nu, t, 2, shift)
    else:
        q = (nu/(nu-1.)) * (nu/(nu-2.)) * _quadratic(nu-2., r, t, shift)
    return h, q
