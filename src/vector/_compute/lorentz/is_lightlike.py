# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

"""
.. code-block:: python

    Lorentz.is_lightlike(self, tolerance=...)
"""

from __future__ import annotations

__lazy_modules__ = {
    "numpy",
    "types",
    "typing",
    "vector._compute.lorentz",
    "vector._typeutils",
}

import types
import typing

import numpy

from vector._compute.lorentz import dot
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
    _ltype,
    _ttype,
)
from vector._typeutils import BoolCollection, ScalarCollection

dispatch_map: dict[
    tuple[type[Azimuthal], type[Longitudinal], type[Temporal]],
    tuple[
        typing.Callable[
            [
                types.ModuleType,
                ScalarCollection,
                ScalarCollection,
                ScalarCollection,
                ScalarCollection,
                ScalarCollection,
            ],
            BoolCollection,
        ],
        type[bool],
    ],
] = {}


def make_function(azimuthal, longitudinal, temporal):
    dot_function, _ = dot.dispatch_map[
        azimuthal, longitudinal, temporal, azimuthal, longitudinal, temporal
    ]

    def f(lib, tolerance, coord1, coord2, coord3, coord4):
        return lib.absolute(
            dot_function(
                lib, coord1, coord2, coord3, coord4, coord1, coord2, coord3, coord4
            )
        ) < lib.absolute(tolerance)

    dispatch_map[azimuthal, longitudinal, temporal] = (f, bool)


for azimuthal in (AzimuthalXY, AzimuthalRhoPhi):
    for longitudinal in (LongitudinalZ, LongitudinalTheta, LongitudinalEta):
        for temporal in (TemporalT, TemporalTau):
            make_function(azimuthal, longitudinal, temporal)


def dispatch(tolerance: typing.Any, v: typing.Any) -> typing.Any:
    function, *returns = _from_signature(
        __name__,
        dispatch_map,
        (
            _aztype(v),
            _ltype(v),
            _ttype(v),
        ),
    )
    with numpy.errstate(all="ignore"):
        return v._wrap_result(
            _flavor_of(v),
            v._wrap_dispatched_function(function)(
                v.lib,
                tolerance,
                *v.azimuthal.elements,
                *v.longitudinal.elements,
                *v.temporal.elements,
            ),
            returns,
            1,
        )
