# SPDX-License-Identifier: LGPL-2.1-only
"""Low-level EVSL-style building blocks used by :func:`schurilu.eigen.evsl`.

=====================  ==========================================  =====================
SchurILU            what it does                                EVSL routine (role)
=====================  ==========================================  =====================
``Pencil``             ``B^{-1}A`` with the B inner product        SetAMatrix/SetBMatrix
``OperatorPencil``     same, with operators / custom B solves      SetAMatvec/SetBMatvec/SetBSol/SetLTSol
``PolyFunction``       ``B^{-1}`` or ``B^{-1/2}`` by a polynomial    SetupPolRec / SetupPolSqrt / BSolPol
``lanczos_bounds``     interval enclosing the spectrum             LanTrbounds
``kpm_dos``            KPM density of states                       kpmdos
``lanczos_dos``        Lanczos density of states                   LanDos / LanDosG
``slice_interval``     equal-count slice break points              spslicer / spslicer2
``find_pol``           Chebyshev polynomial filter                 find_pol
``ChebFilter``         the polynomial filter and its application   polparams / ChebAv
``RatFilter``          rational filter (power form)                find_ratf (role only)
``LSRatFilter``        least-squares rational filter               find_ratf (EVSL default)
``lanczos_nr``         filtered Lanczos, no restart                ChebLanNr / RatLanNr
``lanczos_tr``         filtered thick-restart Lanczos              ChebLanTr / RatLanTr
``subspace_iteration`` filtered subspace iteration                 ChebSI
=====================  ==========================================  =====================
"""

from schurilu.eigen._evsl._dos import DOS, kpm_dos, lanczos_bounds, lanczos_dos, slice_interval
from schurilu.eigen._evsl._filter import ChebFilter, RatFilter, damping_factors, find_pol
from schurilu.eigen._evsl._lsrat import LSRatFilter
from schurilu.eigen._evsl._operators import OperatorPencil, PolyFunction
from schurilu.eigen._evsl._ops import Pencil
from schurilu.eigen._evsl._solvers import SliceSolve, lanczos_nr, lanczos_tr, subspace_iteration
from schurilu.eigen._evsl.solver import METHODS

__all__ = ["Pencil", "OperatorPencil", "PolyFunction", "lanczos_bounds", "kpm_dos", "lanczos_dos", "DOS", "slice_interval",
           "find_pol", "ChebFilter", "RatFilter", "LSRatFilter", "damping_factors", "lanczos_nr",
           "lanczos_tr", "subspace_iteration", "SliceSolve", "METHODS"]
