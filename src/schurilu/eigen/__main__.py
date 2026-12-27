# SPDX-License-Identifier: LGPL-2.1-only
"""``python -m schurilu.eigen {schurcheb|evsl|landos} ...``: see :mod:`schurilu.eigen.cli`."""

import sys

from schurilu.eigen.cli import main

sys.exit(main())
