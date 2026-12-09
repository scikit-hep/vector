# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

"""
.. code-block:: python

    @property
    Spatial.mag(self)
"""

from __future__ import annotations

__lazy_modules__ = {"numpy", "typing", "vector._compute.spatial"}

import typing
from math import inf, nan

import numpy

from vector._compute.spatial import mag2
from vector._methods import (
    AzimuthalRhoPhi,
    AzimuthalXY,
    LongitudinalEta,
    LongitudinalTheta,
    LongitudinalZ,
    _aztype,
    _flavor_of,
    _from_signature,
    _ltype,
)


def xy_z(lib, x, y, z):
    return lib.sqrt(mag2.xy_z(lib, x, y, z))


def xy_theta(lib, x, y, theta):
    return lib.nan_to_num(
        lib.sqrt(x**2 + y**2) / lib.absolute(lib.sin(theta)),
        nan=lib.nan_to_num(
            ((x != 0) | (y != 0) | (lib.sin(theta) != 0)) * inf, posinf=nan
        ),
        posinf=inf,
        neginf=-inf,
    )


def xy_eta(lib, x, y, eta):
    expmeta = lib.exp(-eta)
    invsintheta = 0.5 * (1 + expmeta**2) / expmeta
    return lib.sqrt(x**2 + y**2) * invsintheta


def rhophi_z(lib, rho, phi, z):
    return lib.sqrt(mag2.rhophi_z(lib, rho, phi, z))


def rhophi_theta(lib, rho, phi, theta):
    return lib.nan_to_num(
        rho / lib.absolute(lib.sin(theta)),
        nan=lib.nan_to_num(((rho != 0) | (lib.sin(theta) != 0)) * inf, posinf=nan),
        posinf=inf,
        neginf=-inf,
    )


def rhophi_eta(lib, rho, phi, eta):
    expmeta = lib.exp(-eta)
    invsintheta = 0.5 * (1 + expmeta**2) / expmeta
    return rho * invsintheta


dispatch_map = {
    (AzimuthalXY, LongitudinalZ): (xy_z, float),
    (AzimuthalXY, LongitudinalTheta): (xy_theta, float),
    (AzimuthalXY, LongitudinalEta): (xy_eta, float),
    (AzimuthalRhoPhi, LongitudinalZ): (rhophi_z, float),
    (AzimuthalRhoPhi, LongitudinalTheta): (rhophi_theta, float),
    (AzimuthalRhoPhi, LongitudinalEta): (rhophi_eta, float),
}


def dispatch(v: typing.Any) -> typing.Any:
    function, *returns = _from_signature(
        __name__,
        dispatch_map,
        (
            _aztype(v),
            _ltype(v),
        ),
    )
    with numpy.errstate(all="ignore"):
        return v._wrap_result(
            _flavor_of(v),
            v._wrap_dispatched_function(function)(
                v.lib, *v.azimuthal.elements, *v.longitudinal.elements
            ),
            returns,
            1,
        )
