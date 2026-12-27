# SPDX-License-Identifier: LGPL-2.1-only
"""Independent formula check for both end filters over multiple interval widths."""
import numpy as np
from scipy.special import eval_chebyt
from schurilu.eigen.evsl_tools import find_pol


def test_end_filters_match_defining_polynomial():
    total = 0
    largest = 0.
    grid = np.linspace(-1., 1., 257)
    for side in (-1., 1.):
        for width in np.geomspace(1.e-5, .85, 32):
            x = side * (1. - 2. * width)
            edge = x - side * .1 * np.sqrt(abs(side - x) * .5)
            c, e = (edge - side) * .5, abs(edge + side) * .5
            upper = (side - c) / e
            a, b = sorted([side, x])
            for requested in (0, 13):
                f = find_pol(a, b, -1., 1., max_deg=96, deg=requested)
                # Independently evaluate the defining quotient of Chebyshev
                # polynomials. These intervals keep both factors in range.
                def exact(k, t):
                    return eval_chebyt(k, (t - c) / e) / eval_chebyt(k, upper)
                expected = requested or next((k for k in range(1, 96) if exact(k, x) < .2), 96)
                assert f.deg == expected, (side, width, f.deg, expected)
                error = float(np.max(np.abs(f(grid) - exact(expected, grid))))
                largest = max(largest, error, abs(f.bar - exact(expected, x)))
                assert largest < 1.e-10, (side, width, f.deg, largest)
                total += 1
    assert total == 128
