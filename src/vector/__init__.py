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

import vector.backends  # noqa: F401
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


def _module_available(name: str) -> bool:
    import importlib.util

    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):  # pragma: no cover - defensive
        return False
    return spec is not None and spec.loader is not None


_HAS_AWKWARD = _module_available("awkward")
_HAS_SYMPY = _module_available("sympy")

if not _HAS_AWKWARD and not typing.TYPE_CHECKING:
    VectorAwkward = None
    awkward_transform = None

if not _HAS_SYMPY and not typing.TYPE_CHECKING:
    VectorSympy = None
    MomentumSympy2D = None
    MomentumSympy3D = None
    MomentumSympy4D = None
    VectorSympy2D = None
    VectorSympy3D = None
    VectorSympy4D = None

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
    awkward_available = globals().get("awkward", _HAS_AWKWARD)
    sympy_available = globals().get("sympy", _HAS_SYMPY)
    if awkward_available is None or awkward_available is False:
        excluded |= _AWKWARD_NAMES
    if sympy_available is None or sympy_available is False:
        excluded |= _SYMPY_NAMES
    return tuple(s for s in __all__ if s not in excluded)


def __getattr__(name: str) -> typing.Any:
    if name in _AWKWARD_NAMES:
        if not _HAS_AWKWARD:
            value = None
        else:
            from vector.backends import awkward as _awkward_backend

            value = getattr(_awkward_backend, name)
    elif name in _SYMPY_NAMES:
        if not _HAS_SYMPY:
            value = None
        else:
            from vector.backends import sympy as _sympy_backend

            value = getattr(_sympy_backend, name)
    elif name == "awkward":
        if not _HAS_AWKWARD:
            value = None
        else:
            import awkward as _awkward_module

            value = _awkward_module
    elif name == "sympy":
        if not _HAS_SYMPY:
            value = None
        else:
            import sympy as _sympy_module  # type: ignore[import-untyped]

            value = _sympy_module
    else:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    globals()[name] = value
    return value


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
