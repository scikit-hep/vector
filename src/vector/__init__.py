# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

from __future__ import annotations

__lazy_modules__ = {
    "importlib.metadata",
    "packaging.version",
    "vector._methods",
    "vector._pytree",
    "vector._version",
    "vector.backends.awkward_constructors",
    "vector.backends.numpy",
    "vector.backends.object",
}

import importlib.metadata
import typing

import packaging.version

from vector._methods import (
    Azimuthal,
    AzimuthalRhoPhi,
    AzimuthalXY,
    Coordinates,
    Longitudinal,
    LongitudinalEta,
    LongitudinalTheta,
    LongitudinalZ,
    Lorentz,
    Momentum,
    Planar,
    Spatial,
    Temporal,
    TemporalT,
    TemporalTau,
    Vector,
    Vector2D,
    Vector3D,
    Vector4D,
    dim,
)
from vector._pytree import register_pytree
from vector._version import version as __version__
from vector.backends.awkward_constructors import Array, zip
from vector.backends.awkward_constructors import Array as awk
from vector.backends.numpy import (
    MomentumNumpy2D,
    MomentumNumpy3D,
    MomentumNumpy4D,
    VectorNumpy,
    VectorNumpy2D,
    VectorNumpy3D,
    VectorNumpy4D,
    array,
)
from vector.backends.numpy import array as arr
from vector.backends.object import (
    MomentumObject2D,
    MomentumObject3D,
    MomentumObject4D,
    VectorObject,
    VectorObject2D,
    VectorObject3D,
    VectorObject4D,
    obj,
)


def _import_awkward() -> None:
    awk_version = packaging.version.Version(importlib.metadata.version("awkward"))
    if awk_version < packaging.version.Version("2.0.0"):
        # the only context users will see this message is if they're trying to use vector.awk
        # VectorAwkward is still set to None
        msg = f"awkward {awk_version} is too old; please upgrade to 2.0.0 or later"
        raise ImportError(msg)


try:
    import awkward

    _import_awkward()
except ImportError:  # pragma: no cover - exercised only without awkward installed
    awkward = None
    if not typing.TYPE_CHECKING:
        VectorAwkward = None
        awkward_transform = None
else:
    from vector.backends.awkward import VectorAwkward, awkward_transform

try:
    import sympy  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - exercised only without sympy installed
    sympy = None
    if not typing.TYPE_CHECKING:
        VectorSympy = None
        MomentumSympy2D = None
        MomentumSympy3D = None
        MomentumSympy4D = None
        VectorSympy2D = None
        VectorSympy3D = None
        VectorSympy4D = None
else:
    from vector.backends.sympy import (
        MomentumSympy2D,
        MomentumSympy3D,
        MomentumSympy4D,
        VectorSympy,
        VectorSympy2D,
        VectorSympy3D,
        VectorSympy4D,
    )

__all__: tuple[str, ...] = (
    "Array",
    "Azimuthal",
    "AzimuthalRhoPhi",
    "AzimuthalXY",
    "Coordinates",
    "Longitudinal",
    "LongitudinalEta",
    "LongitudinalTheta",
    "LongitudinalZ",
    "Lorentz",
    "Momentum",
    "MomentumNumpy2D",
    "MomentumNumpy3D",
    "MomentumNumpy4D",
    "MomentumObject2D",
    "MomentumObject3D",
    "MomentumObject4D",
    "MomentumSympy2D",
    "MomentumSympy3D",
    "MomentumSympy4D",
    "Planar",
    "Spatial",
    "Temporal",
    "TemporalT",
    "TemporalTau",
    "Vector",
    "Vector2D",
    "Vector3D",
    "Vector4D",
    "VectorAwkward",
    "VectorNumpy",
    "VectorNumpy2D",
    "VectorNumpy3D",
    "VectorNumpy4D",
    "VectorObject",
    "VectorObject2D",
    "VectorObject3D",
    "VectorObject4D",
    "VectorSympy",
    "VectorSympy2D",
    "VectorSympy3D",
    "VectorSympy4D",
    "__version__",
    "arr",
    "array",
    "awk",
    "awkward_transform",
    "dim",
    "obj",
    "register_awkward",
    "register_numba",
    "register_pytree",
    "zip",
)


_AWKWARD_NAMES = frozenset({"VectorAwkward", "awkward_transform"})
_SYMPY_NAMES = frozenset(
    {
        "VectorSympy",
        "VectorSympy2D",
        "VectorSympy3D",
        "VectorSympy4D",
        "MomentumSympy2D",
        "MomentumSympy3D",
        "MomentumSympy4D",
    }
)


def __dir__() -> tuple[str, ...]:
    excluded: set[str] = set()
    if awkward is None:
        excluded |= _AWKWARD_NAMES
    if sympy is None:
        excluded |= _SYMPY_NAMES
    return tuple(s for s in __all__ if s not in excluded)


def register_numba() -> None:
    """
    Make Vector types known to Numba's compiler, so that JIT-compilations with
    vector arguments do not fail.

    This usually isn't necessary, as it is passed to Numba's ``entry_point`` and
    is therefore executed as soon as Numba is imported.
    """
    import vector.backends._numba_object
    import vector.backends.numba_numpy  # noqa: F401


_awkward_registered = False


def register_awkward() -> None:
    """
    Make Vector behaviors known to Awkward Array's ``ak.behavior`` mechanism.

    If you call this function, any records named ``Vector2D``, ``Vector3D``,
    ``Vector4D``, ``Momentum2D``, ``Momentum3D``, and ``Momentum4D`` will have
    vector properties and methods.

    If you do not call this function, only arrays created with
    :func:`vector.Array` (or derived from such an array) have vector properties
    and methods.
    """
    import awkward

    import vector.backends.awkward

    global _awkward_registered  # noqa: PLW0603
    awkward.behavior.update(vector.backends.awkward.behavior)
    _awkward_registered = True
