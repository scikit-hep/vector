# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

"""
.. code-block:: python

    Spatial.deltaRapidityPhi2(self, other)
"""

from __future__ import annotations

__lazy_modules__ = {
    "numpy",
    "types",
    "typing",
    "vector._compute.lorentz",
    "vector._compute.planar",
    "vector._typeutils",
}

import types
import typing

import numpy

from vector._compute.lorentz import rapidity
from vector._compute.planar import deltaphi
from vector._methods import (
    Azimuthal,
    AzimuthalRhoPhi,
    AzimuthalXY,
    Longitudinal,
    LongitudinalEta,
    LongitudinalTheta,
    LongitudinalZ,
    Temporal,
    TemporalT,
    TemporalTau,
    _aztype,
    _flavor_of,
    _from_signature,
    _handler_of,
    _lib_of,
    _ltype,
    _ttype,
)
from vector._typeutils import ScalarCollection

dispatch_map: dict[
    tuple[
        type[Azimuthal],
        type[Longitudinal],
        type[Temporal],
        type[Azimuthal],
        type[Longitudinal],
        type[Temporal],
    ],
    tuple[
        typing.Callable[
            [
                types.ModuleType,
                ScalarCollection,
                ScalarCollection,
                ScalarCollection,
                ScalarCollection,
                ScalarCollection,
                ScalarCollection,
                ScalarCollection,
                ScalarCollection,
            ],
            ScalarCollection,
        ],
        type[float],
    ],
] = {}


def make_conversion(
    azimuthal1, longitudinal1, temporal1, azimuthal2, longitudinal2, temporal2
):
    planar_deltaphi, _ = deltaphi.dispatch_map[azimuthal1, azimuthal2]
    lorentz_rapidity1, _ = rapidity.dispatch_map[azimuthal1, longitudinal1, temporal1]
    lorentz_rapidity2, _ = rapidity.dispatch_map[azimuthal2, longitudinal2, temporal2]

    def f(
        lib,
        coord11,
        coord12,
        coord13,
        coord14,
        coord21,
        coord22,
        coord23,
        coord24,
    ):
        return (
            planar_deltaphi(lib, coord11, coord12, coord21, coord22) ** 2
            + (
                lorentz_rapidity1(lib, coord11, coord12, coord13, coord14)
                - lorentz_rapidity2(lib, coord21, coord22, coord23, coord24)
            )
            ** 2
        )

    dispatch_map[
        azimuthal1, longitudinal1, temporal1, azimuthal2, longitudinal2, temporal2
    ] = (f, float)


for azimuthal1 in (AzimuthalXY, AzimuthalRhoPhi):
    for longitudinal1 in (LongitudinalZ, LongitudinalTheta, LongitudinalEta):
        for temporal1 in (TemporalT, TemporalTau):
            for azimuthal2 in (AzimuthalXY, AzimuthalRhoPhi):
                for longitudinal2 in (
                    LongitudinalZ,
                    LongitudinalTheta,
                    LongitudinalEta,
                ):
                    for temporal2 in (TemporalT, TemporalTau):
                        make_conversion(
                            azimuthal1,
                            longitudinal1,
                            temporal1,
                            azimuthal2,
                            longitudinal2,
                            temporal2,
                        )


def dispatch(
    v1: typing.Any,
    v2: typing.Any,
) -> typing.Any:
    function, *returns = _from_signature(
        __name__,
        dispatch_map,
        (
            _aztype(v1),
            _ltype(v1),
            _ttype(v1),
            _aztype(v2),
            _ltype(v2),
            _ttype(v2),
        ),
    )
    with numpy.errstate(all="ignore"):
        handler = _handler_of(v1, v2)
        return handler._wrap_result(
            _flavor_of(v1, v2),
            handler._wrap_dispatched_function(function)(
                _lib_of(v1, v2),
                *v1.azimuthal.elements,
                *v1.longitudinal.elements,
                *v1.temporal.elements,
                *v2.azimuthal.elements,
                *v2.longitudinal.elements,
                *v2.temporal.elements,
            ),
            returns,
            2,
        )
