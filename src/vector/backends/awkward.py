# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

"""
Defines behaviors for Awkward Array. New arrays created with the

.. code-block:: python

    vector.Array(...)
    vector.awk(...)
    vector.zip(...)

function will have these behaviors built in (and will pass them to any derived
arrays).

Alternatively, you can

.. code-block:: python

   vector.register_awkward()

to install the behaviors globally, so that any record named ``Vector2D``,
``Vector3D``, ``Vector4D``, ``Momentum2D``, ``Momentum3D``, or ``Momentum4D``
will have these properties and methods.

The Awkward-Vectors-in-Numba extension is also implemented here, since it requires
two non-strict dependencies of Vector: Awkward and Numba. Awkward's ``ak.behavior``
manages this non-strictness well.
"""

from __future__ import annotations

__lazy_modules__ = {"operator", "types"}

import functools
import numbers
import operator
import types
import typing

import awkward as ak
import numpy

import vector
from vector._methods import (
    Azimuthal,
    AzimuthalRhoPhi,
    AzimuthalXY,
    Longitudinal,
    LongitudinalEta,
    LongitudinalTheta,
    LongitudinalZ,
    Lorentz,
    LorentzMomentum,
    Momentum,
    Planar,
    PlanarMomentum,
    Spatial,
    SpatialMomentum,
    Temporal,
    TemporalT,
    TemporalTau,
    Vector2D,
    Vector3D,
    Vector4D,
    VectorProtocol,
    _azimuthal_fields,
    _check_field_names,
    _longitudinal_fields,
    _temporal_fields,
)
from vector._typeutils import BoolCollection, Protocol, ScalarCollection
from vector.backends.numpy import VectorNumpy2D, VectorNumpy3D, VectorNumpy4D
from vector.backends.object import (
    AzimuthalObjectRhoPhi,
    AzimuthalObjectXY,
    LongitudinalObjectEta,
    LongitudinalObjectTheta,
    LongitudinalObjectZ,
    TemporalObjectT,
    TemporalObjectTau,
    VectorObject2D,
    VectorObject3D,
    VectorObject4D,
)

# Throws an error if awkward is too old
vector._import_awkward()

ArrayOrRecord = typing.TypeVar("ArrayOrRecord", bound=ak.Array | ak.Record)
Array = typing.TypeVar("Array")

behavior: typing.Any = {}


def _touch(array: Array) -> Array:
    # make sure that touching is only done on Awkward arrays
    if isinstance(array, (ak.Array, ak.Record)) and ak.backend(array) == "typetracer":
        return ak.typetracer.touch_data(array)
    return array


# coordinates classes are a formality for Awkward #############################


class CoordinatesAwkward:
    lib: types.ModuleType = numpy


class AzimuthalAwkward(CoordinatesAwkward, Azimuthal):
    """
    Azimuthal class for the Awkward backend.
    See -

    - :meth:`AzimuthalAwkward.from_fields`
    - :meth:`AzimuthalAwkward.from_momentum_fields`

    to construct azimuthal type objects.
    """

    def __repr__(self) -> str:
        return f"{type(self).__name__}{self.elements}"

    @classmethod
    def from_fields(cls, array: ak.Array) -> AzimuthalAwkward:
        """
        Create a :class:`vector.backends.awkward.AzimuthalAwkwardXY` or a
        :class:`vector.backends.awkward.AzimuthalAwkwardRhoPhi`, depending on
        the fields in ``array``.

        Examples:
            >>> import vector
            >>> import awkward as ak
            >>> a = ak.Array([{"x": [1, 2]}, {"y": [1]}])
            >>> az = vector.backends.awkward.AzimuthalAwkward.from_fields(a)
            >>> az
            AzimuthalAwkwardXY(<Array [[1, 2], None] type='2 * option[var * int64]'>, <Array [None, [1]] type='2 * option[var * int64]'>)
            >>> az.elements
            (<Array [[1, 2], None] type='2 * option[var * int64]'>, <Array [None, [1]] type='2 * option[var * int64]'>)
        """
        fields = ak.fields(array)
        if "x" in fields and "y" in fields:
            return AzimuthalAwkwardXY(_touch(array["x"]), _touch(array["y"]))
        elif "rho" in fields and "phi" in fields:
            return AzimuthalAwkwardRhoPhi(_touch(array["rho"]), _touch(array["phi"]))
        else:
            raise ValueError(
                "array does not have azimuthal coordinates (x, y or rho, phi): "
                f"{', '.join(fields)}"
            )

    @classmethod
    def from_momentum_fields(cls, array: ak.Array) -> AzimuthalAwkward:
        """
        Create a :class:`vector.backends.awkward.AzimuthalAwkwardXY` or a
        :class:`vector.backends.awkward.AzimuthalAwkwardRhoPhi`, depending on
        the fields in ``array``, allowing momentum synonyms.

        Examples:
            >>> import vector
            >>> import awkward as ak
            >>> a = ak.Array([{"px": [1, 2]}, {"py": [1]}])
            >>> az = vector.backends.awkward.AzimuthalAwkward.from_momentum_fields(a)
            >>> az
            AzimuthalAwkwardXY(<Array [[1, 2], None] type='2 * option[var * int64]'>, <Array [None, [1]] type='2 * option[var * int64]'>)
            >>> az.elements
            (<Array [[1, 2], None] type='2 * option[var * int64]'>, <Array [None, [1]] type='2 * option[var * int64]'>)
        """
        fields = ak.fields(array)
        if "x" in fields and "y" in fields:
            return AzimuthalAwkwardXY(_touch(array["x"]), _touch(array["y"]))
        elif "x" in fields and "py" in fields:
            return AzimuthalAwkwardXY(_touch(array["x"]), _touch(array["py"]))
        elif "px" in fields and "y" in fields:
            return AzimuthalAwkwardXY(_touch(array["px"]), _touch(array["y"]))
        elif "px" in fields and "py" in fields:
            return AzimuthalAwkwardXY(_touch(array["px"]), _touch(array["py"]))
        elif "rho" in fields and "phi" in fields:
            return AzimuthalAwkwardRhoPhi(_touch(array["rho"]), _touch(array["phi"]))
        elif "pt" in fields and "phi" in fields:
            return AzimuthalAwkwardRhoPhi(_touch(array["pt"]), _touch(array["phi"]))
        else:
            raise ValueError(
                "array does not have azimuthal coordinates (x/px, y/py or rho/pt, phi): "
                f"{', '.join(fields)}"
            )


class LongitudinalAwkward(CoordinatesAwkward, Longitudinal):
    """
    Longitudinal class for the Awkward backend.
    See -

    - :meth:`LongitudinalAwkward.from_fields`
    - :meth:`LongitudinalAwkward.from_momentum_fields`

    to construct longitudinal type objects.
    """

    def __repr__(self) -> str:
        return f"{type(self).__name__}{self.elements}"

    @classmethod
    def from_fields(cls, array: ak.Array) -> LongitudinalAwkward:
        """
        Create a :class:`vector.backends.awkward.LongitudinalAwkwardZ`, a
        :class:`vector.backends.awkward.LongitudinalAwkwardTheta`, or a
        :class:`vector.backends.awkward.LongitudinalAwkwardEta`, depending on
        the fields in ``array``.

        Examples:
            >>> import vector
            >>> import awkward as ak
            >>> a = ak.Array([{"theta": [1, 0]}])
            >>> l = vector.backends.awkward.LongitudinalAwkward.from_fields(a)
            >>> l
            LongitudinalAwkwardTheta(<Array [[1, 0]] type='1 * var * int64'>,)
            >>> l.elements
            (<Array [[1, 0]] type='1 * var * int64'>,)
        """
        fields = ak.fields(array)
        if "z" in fields:
            return LongitudinalAwkwardZ(_touch(array["z"]))
        elif "theta" in fields:
            return LongitudinalAwkwardTheta(_touch(array["theta"]))
        elif "eta" in fields:
            return LongitudinalAwkwardEta(_touch(array["eta"]))
        else:
            raise ValueError(
                "array does not have longitudinal coordinates (z or theta or eta): "
                f"{', '.join(fields)}"
            )

    @classmethod
    def from_momentum_fields(cls, array: ak.Array) -> LongitudinalAwkward:
        """
        Create a :class:`vector.backends.awkward.LongitudinalAwkwardZ`, a
        :class:`vector.backends.awkward.LongitudinalAwkwardTheta`, or a
        :class:`vector.backends.awkward.LongitudinalAwkwardEta`, depending on
        the fields in ``array``, allowing momentum synonyms.

        Examples:
            >>> import vector
            >>> import awkward as ak
            >>> a = ak.Array([{"theta": [1, 0]}])
            >>> l = vector.backends.awkward.LongitudinalAwkward.from_momentum_fields(a)
            >>> l
            LongitudinalAwkwardTheta(<Array [[1, 0]] type='1 * var * int64'>,)
            >>> l.elements
            (<Array [[1, 0]] type='1 * var * int64'>,)
        """
        fields = ak.fields(array)
        if "z" in fields:
            return LongitudinalAwkwardZ(_touch(array["z"]))
        elif "pz" in fields:
            return LongitudinalAwkwardZ(_touch(array["pz"]))
        elif "theta" in fields:
            return LongitudinalAwkwardTheta(_touch(array["theta"]))
        elif "eta" in fields:
            return LongitudinalAwkwardEta(_touch(array["eta"]))
        else:
            raise ValueError(
                "array does not have longitudinal coordinates (z/pz or theta or eta): "
                f"{', '.join(fields)}"
            )


class TemporalAwkward(CoordinatesAwkward, Temporal):
    """
    Temporal class for the Awkward backend.
    See -

    - :meth:`TemporalAwkward.from_fields`
    - :meth:`TemporalAwkward.from_momentum_fields`

    to construct temporal type objects.
    """

    def __repr__(self) -> str:
        return f"{type(self).__name__}{self.elements}"

    @classmethod
    def from_fields(cls, array: ak.Array) -> TemporalAwkward:
        """
        Create a :class:`vector.backends.awkward.TemporalT` or a
        :class:`vector.backends.awkward.TemporalTau`, depending on
        the fields (or scalar record parameters) in ``array``.

        Examples:
            >>> import vector
            >>> import awkward as ak
            >>> a = ak.Array([{"tau": [1, 0]}])
            >>> t = vector.backends.awkward.TemporalAwkward.from_fields(a)
            >>> t
            TemporalAwkwardTau(<Array [[1, 0]] type='1 * var * int64'>,)
            >>> t.elements
            (<Array [[1, 0]] type='1 * var * int64'>,)
        """
        fields = ak.fields(array)
        if "t" in fields:
            return TemporalAwkwardT(_touch(array["t"]))
        elif "tau" in fields:
            return TemporalAwkwardTau(_touch(array["tau"]))
        elif (param := _temporal_parameter(array, momentum=False)) is not None:
            _, generic, val = param
            if generic == "t":
                return TemporalAwkwardT(val)
            return TemporalAwkwardTau(val)
        else:
            raise ValueError(
                "array does not have temporal coordinates (t or tau fields or scalar "
                f"record parameters): {', '.join(fields)} "
                "(note: Awkward drops differing parameters when combining arrays)"
            )

    @classmethod
    def from_momentum_fields(cls, array: ak.Array) -> TemporalAwkward:
        """
        Create a :class:`vector.backends.awkward.TemporalT` or a
        :class:`vector.backends.awkward.TemporalTau`, depending on
        the fields (or scalar record parameters) in ``array``, allowing
        momentum synonyms.

        Examples:
            >>> import vector
            >>> import awkward as ak
            >>> a = ak.Array([{"mass": [1, 0]}])
            >>> t = vector.backends.awkward.TemporalAwkward.from_momentum_fields(a)
            >>> t
            TemporalAwkwardTau(<Array [[1, 0]] type='1 * var * int64'>,)
            >>> t.elements
            (<Array [[1, 0]] type='1 * var * int64'>,)
        """
        fields = ak.fields(array)
        if "t" in fields:
            return TemporalAwkwardT(_touch(array["t"]))
        elif "E" in fields:
            return TemporalAwkwardT(_touch(array["E"]))
        elif "e" in fields:
            return TemporalAwkwardT(_touch(array["e"]))
        elif "energy" in fields:
            return TemporalAwkwardT(_touch(array["energy"]))
        elif "tau" in fields:
            return TemporalAwkwardTau(_touch(array["tau"]))
        elif "M" in fields:
            return TemporalAwkwardTau(_touch(array["M"]))
        elif "m" in fields:
            return TemporalAwkwardTau(_touch(array["m"]))
        elif "mass" in fields:
            return TemporalAwkwardTau(_touch(array["mass"]))
        elif (param := _temporal_parameter(array, momentum=True)) is not None:
            _, generic, val = param
            if generic == "t":
                return TemporalAwkwardT(val)
            return TemporalAwkwardTau(val)
        else:
            raise ValueError(
                "array does not have temporal coordinates (t/E/e/energy or "
                f"tau/M/m/mass fields or scalar record parameters): {', '.join(fields)} "
                "(note: Awkward drops differing parameters when combining arrays)"
            )


class AzimuthalAwkwardXY(AzimuthalAwkward, AzimuthalXY):
    """
    Class for the ``x`` and ``y`` (azimuthal) coordinates of Awkward backend.

    Examples:
        >>> import vector
        >>> import awkward as ak
        >>> a = ak.Array([{"x": [1, 2]}, {"y": [1]}])
        >>> az = vector.backends.awkward.AzimuthalAwkwardXY(a["x"], a["y"])
        >>> az
        AzimuthalAwkwardXY(<Array [[1, 2], None] type='2 * option[var * int64]'>, <Array [None, [1]] type='2 * option[var * int64]'>)
        >>> az.elements
        (<Array [[1, 2], None] type='2 * option[var * int64]'>, <Array [None, [1]] type='2 * option[var * int64]'>)
    """

    __slots__ = ("x", "y")

    def __init__(self, x: typing.Any, y: typing.Any) -> None:
        self.x = x
        self.y = y

    @property
    def elements(self) -> tuple[ArrayOrRecord, ArrayOrRecord]:
        """
        Azimuthal coordinates (``x`` and ``y``) as a tuple.

        Examples:
            >>> import vector
            >>> az = vector.backends.awkward.AzimuthalAwkwardXY([1, 2, 3], [1, 2])
            >>> az.elements
            ([1, 2, 3], [1, 2])
        """
        return (self.x, self.y)


class AzimuthalAwkwardRhoPhi(AzimuthalAwkward, AzimuthalRhoPhi):
    """
    Class for the ``rho`` and ``phi`` (azimuthal) coordinates of Awkward backend.

    Examples:
        >>> import vector
        >>> import awkward as ak
        >>> a = ak.Array([{"rho": [1, 2]}, {"phi": [1]}])
        >>> az = vector.backends.awkward.AzimuthalAwkwardRhoPhi(a["rho"], a["phi"])
        >>> az
        AzimuthalAwkwardRhoPhi(<Array [[1, 2], None] type='2 * option[var * int64]'>, <Array [None, [1]] type='2 * option[var * int64]'>)
        >>> az.elements
        (<Array [[1, 2], None] type='2 * option[var * int64]'>, <Array [None, [1]] type='2 * option[var * int64]'>)
    """

    __slots__ = ("phi", "rho")

    def __init__(self, rho: typing.Any, phi: typing.Any) -> None:
        self.rho = rho
        self.phi = phi

    @property
    def elements(self) -> tuple[ArrayOrRecord, ArrayOrRecord]:
        """
        Azimuthal coordinates (``rho`` and ``phi``) as a tuple.

        Examples:
            >>> import vector
            >>> az = vector.backends.awkward.AzimuthalAwkwardRhoPhi([1, 2, 3], [1, 2])
            >>> az.elements
            ([1, 2, 3], [1, 2])
        """
        return (self.rho, self.phi)


class LongitudinalAwkwardZ(LongitudinalAwkward, LongitudinalZ):
    """
    Class for the ``z`` (longitudinal) coordinate of Awkward backend.

    Examples:
        >>> import vector
        >>> import awkward as ak
        >>> a = ak.Array([{"z": [1, 2]}])
        >>> l = vector.backends.awkward.LongitudinalAwkwardZ(a["z"])
        >>> l
        LongitudinalAwkwardZ(<Array [[1, 2]] type='1 * var * int64'>,)
        >>> l.elements
        (<Array [[1, 2]] type='1 * var * int64'>,)
    """

    __slots__ = ("z",)

    def __init__(self, z: typing.Any) -> None:
        self.z = z

    @property
    def elements(self) -> tuple[ArrayOrRecord]:
        """
        Longitudinal coordinates (``z``) as a tuple.

        Examples:
            >>> import vector
            >>> l = vector.backends.awkward.LongitudinalAwkwardZ(5)
            >>> l.elements
            (5,)
        """
        return (self.z,)


class LongitudinalAwkwardTheta(LongitudinalAwkward, LongitudinalTheta):
    """
    Class for the ``theta`` (longitudinal) coordinate of Awkward backend.

    Examples:
        >>> import vector
        >>> import awkward as ak
        >>> a = ak.Array([{"theta": [1, 2]}])
        >>> l = vector.backends.awkward.LongitudinalAwkwardTheta(a["theta"])
        >>> l
        LongitudinalAwkwardTheta(<Array [[1, 2]] type='1 * var * int64'>,)
        >>> l.elements
        (<Array [[1, 2]] type='1 * var * int64'>,)
    """

    __slots__ = ("theta",)

    def __init__(self, theta: typing.Any) -> None:
        self.theta = theta

    @property
    def elements(self) -> tuple[ArrayOrRecord]:
        """
        Longitudinal coordinates (``theta``) as a tuple.

        Examples:
            >>> import vector
            >>> l = vector.backends.awkward.LongitudinalAwkwardTheta(5)
            >>> l.elements
            (5,)
        """
        return (self.theta,)


class LongitudinalAwkwardEta(LongitudinalAwkward, LongitudinalEta):
    """
    Class for the ``eta`` (longitudinal) coordinate of Awkward backend.

    Examples:
        >>> import vector
        >>> import awkward as ak
        >>> a = ak.Array([{"eta": [1, 2]}])
        >>> l = vector.backends.awkward.LongitudinalAwkwardEta(a["eta"])
        >>> l
        LongitudinalAwkwardEta(<Array [[1, 2]] type='1 * var * int64'>,)
        >>> l.elements
        (<Array [[1, 2]] type='1 * var * int64'>,)
    """

    __slots__ = ("eta",)

    def __init__(self, eta: typing.Any) -> None:
        self.eta = eta

    @property
    def elements(self) -> tuple[ArrayOrRecord]:
        """
        Longitudinal coordinates (``eta``) as a tuple.

        Examples:
            >>> import vector
            >>> l = vector.backends.awkward.LongitudinalAwkwardEta(5)
            >>> l.elements
            (5,)
        """
        return (self.eta,)


class TemporalAwkwardT(TemporalAwkward, TemporalT):
    """
    Class for the ``t`` (temporal) coordinate of Awkward backend.

    Examples:
        >>> import vector
        >>> import awkward as ak
        >>> a = ak.Array([{"t": [1, 2]}])
        >>> t = vector.backends.awkward.TemporalAwkwardT(a["t"])
        >>> t
        TemporalAwkwardT(<Array [[1, 2]] type='1 * var * int64'>,)
        >>> t.elements
        (<Array [[1, 2]] type='1 * var * int64'>,)
    """

    __slots__ = ("t",)

    def __init__(self, t: typing.Any) -> None:
        self.t = t

    @property
    def elements(self) -> tuple[ArrayOrRecord]:
        """
        Temporal coordinates (``t``) as a tuple.

        Examples:
            >>> import vector
            >>> t = vector.backends.awkward.TemporalAwkwardT(5)
            >>> t.elements
            (5,)
        """
        return (self.t,)


class TemporalAwkwardTau(TemporalAwkward, TemporalTau):
    """
    Class for the ``tau`` (temporal) coordinate of Awkward backend.

    Examples:
        >>> import vector
        >>> import awkward as ak
        >>> a = ak.Array([{"tau": [1, 2]}])
        >>> t = vector.backends.awkward.TemporalAwkwardTau(a["tau"])
        >>> t
        TemporalAwkwardTau(<Array [[1, 2]] type='1 * var * int64'>,)
        >>> t.elements
        (<Array [[1, 2]] type='1 * var * int64'>,)
    """

    __slots__ = ("tau",)

    def __init__(self, tau: typing.Any) -> None:
        self.tau = tau

    @property
    def elements(self) -> tuple[ArrayOrRecord]:
        """
        Temporal coordinates (``tau``) as a tuple.

        Examples:
            >>> import vector
            >>> t = vector.backends.awkward.TemporalAwkwardTau(5)
            >>> t.elements
            (5,)
        """
        return (self.tau,)


def _projection_class(
    cls: type[VectorProtocol], dimension: int
) -> type[VectorProtocol]:
    name = f"ProjectionClass{dimension}D"
    projection: type[VectorProtocol] | None = getattr(cls, name, None)
    if not projection:
        msg = (
            f"{cls.__name__} does not define {name}, which this operation "
            f"needs to build its {dimension}D result"
        )
        raise TypeError(msg)
    return projection


def _class_to_name(cls: type[VectorProtocol]) -> str:
    # respect the type of classes inheriting VectorAwkward classes
    is_vector = "vector.backends" in cls.__module__
    if issubclass(cls, Momentum):
        if issubclass(cls, Vector2D):
            return "Momentum2D" if is_vector else cls.__name__[:-5]
        if issubclass(cls, Vector3D):
            return "Momentum3D" if is_vector else cls.__name__[:-5]
        if issubclass(cls, Vector4D):
            return "Momentum4D" if is_vector else cls.__name__[:-5]
    if issubclass(cls, Vector2D):
        return "Vector2D" if is_vector else cls.__name__[:-5]
    if issubclass(cls, Vector3D):
        return "Vector3D" if is_vector else cls.__name__[:-5]
    if issubclass(cls, Vector4D):
        return "Vector4D" if is_vector else cls.__name__[:-5]

    raise AssertionError(repr(cls))


# the vector class ############################################################


# Used by ``_wrap_result`` to exclude (already-recomputed) coordinate fields when
# carrying along "extra" record fields, so that stale, pre-computation coordinates
# are not leaked into the output.
#
# Exclude only azimuthal coordinates (carry longitudinal/temporal as extras).
_coordinate_fields_azimuthal = _azimuthal_fields
# Exclude azimuthal + longitudinal coordinates (carry temporal as extras).
_coordinate_fields_spatial = _azimuthal_fields | _longitudinal_fields
# Exclude all coordinate names.
_coordinate_fields_all = _azimuthal_fields | _longitudinal_fields | _temporal_fields


_TEMPORAL_FIELDS = (("t", "t"), ("tau", "tau"))
_TEMPORAL_MOMENTUM_FIELDS = (
    ("t", "t"),
    ("E", "t"),
    ("e", "t"),
    ("energy", "t"),
    ("tau", "tau"),
    ("M", "tau"),
    ("m", "tau"),
    ("mass", "tau"),
)


def _coerce_temporal_scalar(key: str, value: typing.Any) -> float:
    """Validate a fixed temporal parameter as a real scalar and coerce to float."""
    if isinstance(value, (bool, numpy.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"temporal parameter {key!r} must be a real scalar number, "
            f"got {type(value).__name__}: {value!r}"
        )
    return float(value)


def _temporal_parameters_in_mapping(
    parameters: typing.Mapping[str, typing.Any] | None, *, allow_momentum: bool = True
) -> list[tuple[str, str, float]]:
    """Return validated ``(key, generic, value)`` entries from a parameter mapping."""
    if not parameters:
        return []
    table = _TEMPORAL_MOMENTUM_FIELDS if allow_momentum else _TEMPORAL_FIELDS
    found: list[tuple[str, str, float]] = []
    for key, generic in table:
        value = parameters.get(key)
        if value is not None:
            found.append((key, generic, _coerce_temporal_scalar(key, value)))
    return found


def _temporal_parameter_from_mapping(
    parameters: typing.Mapping[str, typing.Any] | None, momentum: bool
) -> tuple[str, str, float] | None:
    """Return the first matching ``(key, generic, value)`` parameter from a mapping."""
    entries = _temporal_parameters_in_mapping(parameters, allow_momentum=momentum)
    return entries[0] if entries else None


def _temporal_parameter(
    array: ak.Array | ak.Record, momentum: bool
) -> tuple[str, str, float] | None:
    """Read a scalar temporal parameter from an Awkward Array or Record."""
    table = _TEMPORAL_MOMENTUM_FIELDS if momentum else _TEMPORAL_FIELDS
    is_record = isinstance(array, ak.Record)
    for key, generic in table:
        value = (
            array.layout.parameter(key)
            if is_record
            else array.layout.purelist_parameter(key)
        )
        if value is not None:
            return (key, generic, _coerce_temporal_scalar(key, value))
    return None


def _preserved_temporal_parameter(
    array: typing.Any, fields: list[str], num_vecargs: typing.Any
) -> tuple[str, float] | None:
    """Return ``(key, value)`` when a 4D unary op keeps a fixed temporal parameter."""
    if num_vecargs != 1 or any(f in _temporal_fields for f in fields):
        return None
    param = _temporal_parameter(array, isinstance(array, Momentum))
    return None if param is None else (param[0], param[2])


def _record_nodes(layout: typing.Any) -> list[typing.Any]:
    """
    Record layout nodes of each branch in ``layout``. A union has more than one,
    and its own ``fields`` are only the names that all of them have in common.

    This is the descent of ``purelist_parameter("__record__")``, by which Awkward
    Array picked the behavior class, so these are the records it was picked for.
    """
    while layout.is_list or layout.is_option or layout.is_indexed:
        layout = layout.content
    if layout.is_union:
        return [x for content in layout.contents for x in _record_nodes(content)]
    return [layout]


def _record_fields(layout: typing.Any) -> list[tuple[str, ...]]:
    """
    Field names of each kind of record in ``layout``. A union has more than one,
    and its own ``fields`` are only the names that all of them have in common.
    """
    return [tuple(node.fields) for node in _record_nodes(layout)]


def _yes_record(
    x: ak.Array,
) -> float | ak.Record | None:
    return x[0]


def _no_record(x: ak.Array) -> ak.Array | None:
    return x


# Type for mixing in Awkward later
class AwkwardProtocol(Protocol):
    def __getitem__(self, where: typing.Any) -> float | ak.Array | ak.Record | None: ...


class _lib(typing.NamedTuple):  # noqa: PLW1641
    """a wrapper that respects the numpy-like interface of awkward-array and the module interface of numpy"""

    module: types.ModuleType
    nplike: ak._nplikes.numpy_like.NumpyLike

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _lib):
            return self.module is other.module and self.nplike is other.nplike
        else:
            return self.module is other

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __getattr__(self, name: str) -> typing.Any:
        if fun := getattr(self.nplike, name, False):
            return fun
        else:
            return getattr(self.module, name)


class VectorAwkward:
    """Mixin class for Awkward vectors."""

    @property
    def lib(self):  # type:ignore[no-untyped-def]
        nplike = self.layout.backend.nplike  # type:ignore[attr-defined]
        if nplike is ak._nplikes.typetracer.TypeTracer.instance():
            return _lib(module=numpy, nplike=nplike)
        return _lib(module=nplike._module, nplike=nplike)

    def __awkward_validation__(self: typing.Any) -> None:
        """
        Raises a ``TypeError`` if the fields do not describe this kind of vector.
        Awkward Array calls this on every array and record that it attaches the
        behavior to, whichever way the record name got there.
        """
        layout = self.layout.array if isinstance(self, ak.Record) else self.layout
        for node in _record_nodes(layout):
            param_entries = _temporal_parameters_in_mapping(
                getattr(node, "parameters", None), allow_momentum=True
            )
            _check_field_names(
                self, tuple(node.fields) + tuple(key for key, _, _ in param_entries)
            )

    def _wrap_result(
        self: AwkwardProtocol,
        cls: typing.Any,
        result: typing.Any,
        returns: typing.Any,
        num_vecargs: typing.Any,
    ) -> typing.Any:
        """
        Wraps the raw result of a compute function as an array of scalars or an
        array of vectors.

        Args:
            result: Value or tuple of values from a compute function.
            returns: Signature from a ``dispatch_map``.
            num_vecargs (int): Number of vector arguments in the function
                that would be treated on an equal footing (i.e. ``add``
                has two, but ``rotate_axis`` has only one: the ``axis``
                is secondary).
        """
        if returns in ([float], [bool]):
            return result

        if all(not isinstance(x, ak.Array) for x in result):
            maybe_record = _yes_record
            # Preserve the behavior of the input vector record; rebuilding the
            # results via ``ak.Array`` would otherwise drop it (the raw compute
            # outputs are plain scalars with no behavior), which breaks method
            # chaining when vector is not globally registered.
            record_behavior = getattr(self, "behavior", None)
            result = [
                ak.Array(
                    x.layout.array[x.layout.at : x.layout.at + 1],
                    behavior=record_behavior,
                )
                if isinstance(x, ak.Record)
                else ak.Array([x], behavior=record_behavior)
                for x in result
            ]
        else:
            maybe_record = _no_record

        if (
            len(returns) == 1
            and isinstance(returns[0], type)
            and issubclass(returns[0], Azimuthal)
        ):
            first = next(x for x in result if isinstance(x, ak.Array))
            result = [
                x if isinstance(x, ak.Array) else ak.broadcast_arrays(first, x)[1]
                for x in result
            ]

            names = []
            arrays = []
            if returns[0] is AzimuthalXY:
                names.extend(["x", "y"])
                arrays.extend([result[0], result[1]])
            elif returns[0] is AzimuthalRhoPhi:
                names.extend(["rho", "phi"])
                arrays.extend([result[0], result[1]])

            fields = ak.fields(self)
            if num_vecargs == 1:
                for name in fields:
                    if name not in _coordinate_fields_azimuthal:
                        names.append(name)
                        arrays.append(self[name])

            temporal_param = _preserved_temporal_parameter(self, fields, num_vecargs)
            if temporal_param is not None or any(f in _temporal_fields for f in fields):
                cls = _projection_class(cls, 4)
            elif any(f in _longitudinal_fields for f in fields):
                cls = _projection_class(cls, 3)
            else:
                cls = _projection_class(cls, 2)

            return maybe_record(
                ak.zip(
                    dict(zip(names, arrays, strict=True)),
                    depth_limit=first.layout.purelist_depth,
                    with_name=_class_to_name(cls),
                    parameters=(
                        None
                        if temporal_param is None
                        else {temporal_param[0]: temporal_param[1]}
                    ),
                    behavior=None if vector._awkward_registered else first.behavior,
                )
            )

        elif (
            len(returns) == 2
            and isinstance(returns[0], type)
            and issubclass(returns[0], Azimuthal)
            and returns[1] is None
        ):
            first = next(x for x in result if isinstance(x, ak.Array))
            result = [
                x if isinstance(x, ak.Array) else ak.broadcast_arrays(first, x)[1]
                for x in result
            ]

            names = []
            arrays = []
            if returns[0] is AzimuthalXY:
                names.extend(["x", "y"])
                arrays.extend([result[0], result[1]])
            elif returns[0] is AzimuthalRhoPhi:
                names.extend(["rho", "phi"])
                arrays.extend([result[0], result[1]])

            if num_vecargs == 1:
                for name in ak.fields(self):
                    if name not in _coordinate_fields_all:
                        names.append(name)
                        arrays.append(self[name])

            return maybe_record(
                ak.zip(
                    dict(zip(names, arrays, strict=True)),
                    depth_limit=first.layout.purelist_depth,
                    with_name=_class_to_name(_projection_class(cls, 2)),
                    behavior=None if vector._awkward_registered else first.behavior,
                )
            )

        elif (
            len(returns) == 2
            and isinstance(returns[0], type)
            and issubclass(returns[0], Azimuthal)
            and isinstance(returns[1], type)
            and issubclass(returns[1], Longitudinal)
        ):
            first = next(x for x in result if isinstance(x, ak.Array))
            result = [
                x if isinstance(x, ak.Array) else ak.broadcast_arrays(first, x)[1]
                for x in result
            ]

            names = []
            arrays = []
            if returns[0] is AzimuthalXY:
                names.extend(["x", "y"])
                arrays.extend([result[0], result[1]])
            elif returns[0] is AzimuthalRhoPhi:
                names.extend(["rho", "phi"])
                arrays.extend([result[0], result[1]])

            if returns[1] is LongitudinalZ:
                names.append("z")
                arrays.append(result[2])
            elif returns[1] is LongitudinalTheta:
                names.append("theta")
                arrays.append(result[2])
            elif returns[1] is LongitudinalEta:
                names.append("eta")
                arrays.append(result[2])

            fields = ak.fields(self)
            if num_vecargs == 1:
                for name in fields:
                    if name not in _coordinate_fields_spatial:
                        names.append(name)
                        arrays.append(self[name])

            temporal_param = _preserved_temporal_parameter(self, fields, num_vecargs)
            if temporal_param is not None or any(f in _temporal_fields for f in fields):
                cls = _projection_class(cls, 4)
            else:
                cls = _projection_class(cls, 3)

            return maybe_record(
                ak.zip(
                    dict(zip(names, arrays, strict=True)),
                    depth_limit=first.layout.purelist_depth,
                    with_name=_class_to_name(cls),
                    parameters=(
                        None
                        if temporal_param is None
                        else {temporal_param[0]: temporal_param[1]}
                    ),
                    behavior=None if vector._awkward_registered else first.behavior,
                )
            )

        elif (
            len(returns) == 3
            and isinstance(returns[0], type)
            and issubclass(returns[0], Azimuthal)
            and isinstance(returns[1], type)
            and issubclass(returns[1], Longitudinal)
            and returns[2] is None
        ):
            first = next(x for x in result if isinstance(x, ak.Array))
            result = [
                x if isinstance(x, ak.Array) else ak.broadcast_arrays(first, x)[1]
                for x in result
            ]

            names = []
            arrays = []
            if returns[0] is AzimuthalXY:
                names.extend(["x", "y"])
                arrays.extend([result[0], result[1]])
            elif returns[0] is AzimuthalRhoPhi:
                names.extend(["rho", "phi"])
                arrays.extend([result[0], result[1]])

            if returns[1] is LongitudinalZ:
                names.append("z")
                arrays.append(result[2])
            elif returns[1] is LongitudinalTheta:
                names.append("theta")
                arrays.append(result[2])
            elif returns[1] is LongitudinalEta:
                names.append("eta")
                arrays.append(result[2])

            if num_vecargs == 1:
                for name in ak.fields(self):
                    if name not in _coordinate_fields_all:
                        names.append(name)
                        arrays.append(self[name])

            return maybe_record(
                ak.zip(
                    dict(zip(names, arrays, strict=True)),
                    depth_limit=first.layout.purelist_depth,
                    with_name=_class_to_name(_projection_class(cls, 3)),
                    behavior=None if vector._awkward_registered else first.behavior,
                )
            )

        elif (
            len(returns) == 3
            and isinstance(returns[0], type)
            and issubclass(returns[0], Azimuthal)
            and isinstance(returns[1], type)
            and issubclass(returns[1], Longitudinal)
            and isinstance(returns[2], type)
            and issubclass(returns[2], Temporal)
        ):
            first = next(x for x in result if isinstance(x, ak.Array))
            result = [
                x if isinstance(x, ak.Array) else ak.broadcast_arrays(first, x)[1]
                for x in result
            ]

            names = []
            arrays = []
            if returns[0] is AzimuthalXY:
                names.extend(["x", "y"])
                arrays.extend([result[0], result[1]])
            elif returns[0] is AzimuthalRhoPhi:
                names.extend(["rho", "phi"])
                arrays.extend([result[0], result[1]])

            if returns[1] is LongitudinalZ:
                names.append("z")
                arrays.append(result[2])
            elif returns[1] is LongitudinalTheta:
                names.append("theta")
                arrays.append(result[2])
            elif returns[1] is LongitudinalEta:
                names.append("eta")
                arrays.append(result[2])

            if returns[2] is TemporalT:
                names.append("t")
                arrays.append(result[3])
            elif returns[2] is TemporalTau:
                names.append("tau")
                arrays.append(result[3])

            if num_vecargs == 1:
                for name in ak.fields(self):
                    if name not in _coordinate_fields_all:
                        names.append(name)
                        arrays.append(self[name])

            return maybe_record(
                ak.zip(
                    dict(zip(names, arrays, strict=True)),
                    depth_limit=first.layout.purelist_depth,
                    with_name=_class_to_name(_projection_class(cls, 4)),
                    behavior=None if vector._awkward_registered else first.behavior,
                )
            )

        else:
            raise AssertionError(repr(returns))

    def _wrap_dispatched_function(
        self: AwkwardProtocol,
        func: typing.Callable,  # type: ignore[type-arg]
    ) -> typing.Callable:  # type: ignore[type-arg]
        return awkward_transform(func)


def _indexed_node(layout: typing.Any) -> typing.Any:
    """
    The plain ``IndexedArray`` over numbers that ``layout`` reaches through list
    nodes only, or None.
    """
    while layout.is_list:
        layout = layout.content
    if (
        type(layout) is ak.contents.IndexedArray
        and layout.content.is_numpy
        and not layout.parameters
    ):
        return layout
    return None


def _replace_indexed_node(layout: typing.Any, content: typing.Any) -> typing.Any:
    if type(layout) is ak.contents.IndexedArray:
        return content
    return layout.copy(content=_replace_indexed_node(layout.content, content))


def _gather_shared_indexes(arrays: list[ak.Array]) -> list[ak.Array]:
    """
    Materialize every group of ``arrays`` that sits behind the same ``Index``
    with one index kernel.

    Fields taken from one record behind an ``IndexedArray`` (what
    ``ak.combinations``/``ak.cartesian`` produce, before or after broadcasting
    pushes the index inside the record) all share the ``Index`` object. Left to
    ``ak.transform``, each field runs the ``getitem_nextcarry`` kernel over the
    whole index again; that kernel is most of the cost of arithmetic on such
    arrays. Gathered as one tuple record, the group pays one kernel and the same
    per-field carries.
    """
    groups: dict[int, list[int]] = {}
    nodes: list[typing.Any] = []
    for i, array in enumerate(arrays):
        layout = array.layout
        # a typetracer has no data to gather, and gathering would touch buffers the
        # calculation may not need (dask-awkward reads those touches to project columns)
        node = _indexed_node(layout) if layout.backend.nplike.known_data else None
        nodes.append(node)
        if node is not None:
            groups.setdefault(id(node.index), []).append(i)
    arrays = list(arrays)
    for members in groups.values():
        if len(members) < 2:
            continue
        projected = ak.contents.IndexedArray(
            nodes[members[0]].index,
            ak.contents.RecordArray([nodes[i].content for i in members], None),
        ).project()
        for k, i in enumerate(members):
            # a copy keeps behavior and attrs; only the layout changes
            gathered = ak.Array(arrays[i])
            gathered.layout = _replace_indexed_node(
                arrays[i].layout, projected.content(k)
            )
            arrays[i] = gathered
    return arrays


_placeholder = object()


class bind(functools.partial):  # type: ignore[type-arg]
    def __call__(self, *args: typing.Any, **keywords: typing.Any) -> typing.Any:
        keywords = {**self.keywords, **keywords}
        iargs = iter(args)
        args = tuple(next(iargs) if arg is _placeholder else arg for arg in self.args)
        return self.func(*args, *iargs, **keywords)


class awkward_transform:
    """Apply a batch of transformations in a single layout traversal"""

    def __init__(self, func: typing.Callable) -> None:  # type: ignore[type-arg]
        self.func = func

    def __call__(self, *args: typing.Any, **kwargs: typing.Any) -> typing.Callable:  # type: ignore[type-arg]
        # '__awkward_transform_allowed__' is a flag that can be set to False to disable this wrapping, e.g. for no-ops
        if not getattr(self.func, "__awkward_transform_allowed__", True):
            return self.func(*args, **kwargs)

        # only pos args
        assert not kwargs

        # prepare the function and its args; we're currently assuming non-nested input args
        args2bind, awkward_arrays = [], []
        n_orig_akarrays = 0
        for arg in args:
            if isinstance(arg, (ak.highlevel.Array, ak.highlevel.Record)):
                n_orig_akarrays += 1
                awkward_arrays.append(arg)
                args2bind.append(_placeholder)
            elif ak._regularize.is_array_like(arg):
                awkward_arrays.append(ak.Array(ak.to_layout(arg)))
                args2bind.append(_placeholder)
            else:
                args2bind.append(arg)

        # this means we're working with awkward-arrays and we should group operations with ak.transform
        if n_orig_akarrays > 0:
            awkward_arrays = _gather_shared_indexes(awkward_arrays)

            def transformer(
                layouts: ak.contents.Content | tuple[ak.contents.Content, ...],
                **kwargs: typing.Any,
            ) -> ak.contents.Content:
                if not isinstance(layouts, tuple):
                    layouts = (layouts,)
                if all(layout.is_numpy for layout in layouts):
                    # setup parameter propagation, taken from awkward's broadcasting machinery
                    options = kwargs["options"]
                    rule = options.pop("broadcast_parameters_rule", None)
                    try:
                        parameters_factory = (
                            ak._broadcasting.BROADCAST_RULE_TO_FACTORY_IMPL[rule]
                        )
                    except KeyError:
                        raise ValueError(
                            f"`broadcast_parameters_rule` should be one of {[str(x) for x in ak._broadcasting.BroadcastParameterRule]}, "
                            f"but this routine received `{rule}`"
                        ) from None

                    # apply the function to the numpy arrays, first we need to 'partial out' all non-awkward array arguments
                    out_numpys = bind(self.func, *args2bind)(
                        *(map(operator.attrgetter("data"), layouts))
                    )
                    # if the function returns a single array, wrap it in a tuple
                    if not isinstance(out_numpys, tuple):
                        out_numpys = (out_numpys,)
                    # propagate parameters
                    out_params = parameters_factory(
                        tuple(map(operator.attrgetter("parameters"), layouts)),
                        len(out_numpys),
                    )
                    nplike = layouts[0].backend.nplike
                    shape = layouts[0].shape

                    def _to_layout_data(data: typing.Any) -> typing.Any:
                        arr = nplike.asarray(data)
                        if arr.ndim == 0:
                            return nplike.broadcast_to(arr, shape)
                        return data

                    # wrap the numpy arrays in awkward arrays
                    out_arrays = tuple(
                        ak.contents.NumpyArray(
                            data=_to_layout_data(data), parameters=parameters
                        )
                        for data, parameters in zip(out_numpys, out_params, strict=True)
                    )
                    # if the function returns a single array, return it directly
                    if len(out_arrays) == 1:
                        return out_arrays[0]
                    # return the awkward array(s)
                    return out_arrays

            # apply to all arrays
            return ak.transform(transformer, *awkward_arrays)
        # if we arrived here this is because we're not working with awkward arrays (or have awkward-array installed).
        # that also means that if we call nested functions that are all decorated with this decorator, we'll end up here,
        # which is great, because that still means only one awkward broadcasting traversal!
        return self.func(*args, **kwargs)


class VectorAwkward2D(VectorAwkward, Planar, Vector2D):
    """
    Two dimensional vector class for the Awkward backend.
    Two dimensional awkward vectors for the users are defined using the
    :class:`VectorArray2D` class.

    See :class:`MomentumAwkward2D` for momentum vectors.
    """

    @property
    def azimuthal(self) -> AzimuthalAwkward:
        """
        Returns an Azimuthal type object.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...      [{"x": 1, "y": 1.1}, {"x": 2, "y": 2.2}],
            ... )
            >>> a.azimuthal
            AzimuthalAwkwardXY(<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
            >>> a.azimuthal.elements
            (<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
        """
        return AzimuthalAwkward.from_fields(self)


class MomentumAwkward2D(PlanarMomentum, VectorAwkward2D):
    """
    Two dimensional momentum vector class for the Awkward backend.
    Two dimensional momentum vectors for the users are defined using the
    :class:`MomentumArray2D` class.

    See :class:`VectorAwkward2D` for vectors.
    """

    @property
    def azimuthal(self) -> AzimuthalAwkward:
        """
        Returns an Azimuthal type object containing the azimuthal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...      [{"px": 1, "py": 1.1}, {"px": 2, "py": 2.2}],
            ... )
            >>> a.azimuthal
            AzimuthalAwkwardXY(<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
            >>> a.azimuthal.elements
            (<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
        """
        return AzimuthalAwkward.from_momentum_fields(self)


class VectorAwkward3D(VectorAwkward, Spatial, Vector3D):
    """
    Three dimensional vector class for the Awkward backend.
    Three dimensional awkward vectors for the users are defined using the
    :class:`VectorArray3D` class.

    See :class:`MomentumAwkward3D` for momentum vectors.
    """

    @property
    def azimuthal(self) -> AzimuthalAwkward:
        """
        Returns an Azimuthal type object containing the azimuthal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...       [{"x": 1, "y": 1.1, "z": 0.1}, {"x": 2, "y": 2.2, "z": 0.2}],
            ... )
            >>> a.azimuthal
            AzimuthalAwkwardXY(<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
            >>> a.azimuthal.elements
            (<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
        """
        return AzimuthalAwkward.from_fields(self)

    @property
    def longitudinal(self) -> LongitudinalAwkward:
        """
        Returns a Longitudinal type object containing the longitudinal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...       [{"x": 1, "y": 1.1, "z": 0.1}, {"x": 2, "y": 2.2, "z": 0.2}],
            ... )
            >>> a.longitudinal
            LongitudinalAwkwardZ(<Array [0.1, 0.2] type='2 * float64'>,)
            >>> a.longitudinal.elements
            (<Array [0.1, 0.2] type='2 * float64'>,)
        """
        return LongitudinalAwkward.from_fields(self)


class MomentumAwkward3D(SpatialMomentum, VectorAwkward3D):
    """
    Three dimensional momentum vector class for the Awkward backend.
    Three dimensional momentum vectors for the users are defined using the
    :class:`MomentumArray3D` class.

    See :class:`VectorAwkward3D` for vectors.
    """

    @property
    def azimuthal(self) -> AzimuthalAwkward:
        """
        Returns an Azimuthal type object containing the azimuthal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...       [{"px": 1, "py": 1.1, "z": 0.1}, {"px": 2, "py": 2.2, "z": 0.2}],
            ... )
            >>> a.azimuthal
            AzimuthalAwkwardXY(<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
            >>> a.azimuthal.elements
            (<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
        """
        return AzimuthalAwkward.from_momentum_fields(self)

    @property
    def longitudinal(self) -> LongitudinalAwkward:
        """
        Returns a Longitudinal type object containing the longitudinal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...       [{"px": 1, "py": 1.1, "z": 0.1}, {"px": 2, "py": 2.2, "z": 0.2}],
            ... )
            >>> a.longitudinal
            LongitudinalAwkwardZ(<Array [0.1, 0.2] type='2 * float64'>,)
            >>> a.longitudinal.elements
            (<Array [0.1, 0.2] type='2 * float64'>,)
        """
        return LongitudinalAwkward.from_momentum_fields(self)


class VectorAwkward4D(VectorAwkward, Lorentz, Vector4D):
    """
    Four dimensional vector class for the Awkward backend.
    Four dimensional awkward vectors for the users are defined using the
    :class:`VectorArray4D` class.

    See :class:`MomentumAwkward4D` for momentum vectors.
    """

    @property
    def azimuthal(self) -> AzimuthalAwkward:
        """
        Returns an Azimuthal type object containing the azimuthal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...       [{"x": 1, "y": 1.1, "z": 0.1, "tau": 1}, {"x": 2, "y": 2.2, "z": 0.2, "tau": 3}],
            ... )
            >>> a.azimuthal
            AzimuthalAwkwardXY(<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
            >>> a.azimuthal.elements
            (<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
        """
        return AzimuthalAwkward.from_fields(self)

    @property
    def longitudinal(self) -> LongitudinalAwkward:
        """
        Returns a Longitudinal type object containing the longitudinal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...       [{"x": 1, "y": 1.1, "z": 0.1, "tau": 1}, {"x": 2, "y": 2.2, "z": 0.2, "tau": 3}],
            ... )
            >>> a.longitudinal
            LongitudinalAwkwardZ(<Array [0.1, 0.2] type='2 * float64'>,)
            >>> a.longitudinal.elements
            (<Array [0.1, 0.2] type='2 * float64'>,)
        """
        return LongitudinalAwkward.from_fields(self)

    @property
    def temporal(self) -> TemporalAwkward:
        """
        Returns a Temporal type object containing the temporal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...       [{"x": 1, "y": 1.1, "z": 0.1, "tau": 1}, {"x": 2, "y": 2.2, "z": 0.2, "tau": 3}],
            ... )
            >>> a.temporal
            TemporalAwkwardTau(<Array [1, 3] type='2 * int64'>,)
            >>> a.temporal.elements
            (<Array [1, 3] type='2 * int64'>,)
        """
        return TemporalAwkward.from_fields(self)


class MomentumAwkward4D(LorentzMomentum, VectorAwkward4D):
    """
    Four dimensional momentum vector class for the Awkward backend.
    Four dimensional momentum vectors for the users are defined using the
    :class:`MomentumArray4D` class.

    See :class:`VectorAwkward4D` for vectors.
    """

    @property
    def azimuthal(self) -> AzimuthalAwkward:
        """
        Returns an Azimuthal type object containing the azimuthal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...       [{"px": 1, "py": 1.1, "z": 0.1, "m": 1}, {"px": 2, "py": 2.2, "z": 0.2, "m": 3}],
            ... )
            >>> a.azimuthal
            AzimuthalAwkwardXY(<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
            >>> a.azimuthal.elements
            (<Array [1, 2] type='2 * int64'>, <Array [1.1, 2.2] type='2 * float64'>)
        """
        return AzimuthalAwkward.from_momentum_fields(self)

    @property
    def longitudinal(self) -> LongitudinalAwkward:
        """
        Returns a Longitudinal type object containing the longitudinal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.

        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...       [{"px": 1, "py": 1.1, "z": 0.1, "m": 1}, {"px": 2, "py": 2.2, "z": 0.2, "m": 3}],
            ... )
            >>> a.longitudinal
            LongitudinalAwkwardZ(<Array [0.1, 0.2] type='2 * float64'>,)
            >>> a.longitudinal.elements
            (<Array [0.1, 0.2] type='2 * float64'>,)
        """
        return LongitudinalAwkward.from_momentum_fields(self)

    @property
    def temporal(self) -> TemporalAwkward:
        """
        Returns a Temporal type object containing the temporal coordinates.

        Use the ``elements`` property of the created object
        to access the coordinates.
        Examples:
            >>> import vector
            >>> a = vector.Array(
            ...       [{"px": 1, "py": 1.1, "z": 0.1, "m": 1}, {"px": 2, "py": 2.2, "z": 0.2, "m": 3}],
            ... )
            >>> a.temporal
            TemporalAwkwardTau(<Array [1, 3] type='2 * int64'>,)
            >>> a.temporal.elements
            (<Array [1, 3] type='2 * int64'>,)
        """
        return TemporalAwkward.from_momentum_fields(self)


# coordinates stored as fields ################################################
#
# A coordinate property of a vector that stores that coordinate (and through it a momentum alias such
# as ``pt`` or ``mass``) returns the field instead of dispatching a compute function that returns it
# unchanged. Fields are matched as in ``from_fields`` and ``from_momentum_fields`` above.

_AZIMUTHAL_FIELDS = ((("x", "y"), ("x", "y")), (("rho", "phi"), ("rho", "phi")))
_AZIMUTHAL_MOMENTUM_FIELDS = (
    (("x", "y"), ("x", "y")),
    (("x", "py"), ("x", "y")),
    (("px", "y"), ("x", "y")),
    (("px", "py"), ("x", "y")),
    (("rho", "phi"), ("rho", "phi")),
    (("pt", "phi"), ("rho", "phi")),
)
_LONGITUDINAL_FIELDS = (("z", "z"), ("theta", "theta"), ("eta", "eta"))
_LONGITUDINAL_MOMENTUM_FIELDS = (
    ("z", "z"),
    ("pz", "z"),
    ("theta", "theta"),
    ("eta", "eta"),
)


@functools.lru_cache(maxsize=256)
def _stored_coordinates(fields: tuple[str, ...], momentum: bool) -> dict[str, str]:
    """The name of the field that stores each coordinate stored in ``fields``."""
    names = set(fields)
    stored: dict[str, str] = {}
    for (first, second), (coordinate1, coordinate2) in (
        _AZIMUTHAL_MOMENTUM_FIELDS if momentum else _AZIMUTHAL_FIELDS
    ):
        if first in names and second in names:
            stored[coordinate1] = first
            stored[coordinate2] = second
            break
    for group in (
        (_LONGITUDINAL_MOMENTUM_FIELDS, _TEMPORAL_MOMENTUM_FIELDS)
        if momentum
        else (_LONGITUDINAL_FIELDS, _TEMPORAL_FIELDS)
    ):
        for field, coordinate in group:
            if field in names:
                stored[coordinate] = field
                break
    return stored


def _stored_or_computed(coordinate: str, computed: property) -> property:
    """``computed``, or the field/parameter when ``coordinate`` is stored in one."""
    compute = computed.fget

    def fget(self: typing.Any) -> typing.Any:
        momentum = isinstance(self, Momentum)
        fields = tuple(self.fields)
        field = _stored_coordinates(fields, momentum).get(coordinate)
        if field is not None:
            return _touch(self[field])
        if coordinate in ("t", "tau"):
            param = _temporal_parameter(self, momentum)
            if param is not None and param[1] == coordinate:
                val = param[2]
                if isinstance(self, ak.Record):
                    return val
                ref = next(
                    (f for f in fields if f in _coordinate_fields_all), fields[0]
                )
                return ak.full_like(self[ref], val, dtype=numpy.float64)
        return compute(self)  # type: ignore[misc]

    return property(fget, doc=computed.__doc__)


for _cls, _coordinates in (
    (VectorAwkward2D, ("x", "y", "rho", "phi")),
    (VectorAwkward3D, ("x", "y", "rho", "phi", "z", "theta", "eta")),
    (VectorAwkward4D, ("x", "y", "rho", "phi", "z", "theta", "eta", "t", "tau")),
):
    for _coordinate in _coordinates:
        setattr(
            _cls,
            _coordinate,
            _stored_or_computed(_coordinate, getattr(_cls, _coordinate)),
        )
del _cls, _coordinates, _coordinate


# ak.Array and ak.Record subclasses ###########################################


class VectorArray2D(VectorAwkward2D, ak.Array):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 2 dimensional vector.

    See :class:`VectorRecord2D` and :class:`MomentumArray2D`
    for the corresponding ``Record`` and ``Momentum`` classes.
    """

    def allclose(
        self,
        other: VectorProtocol,
        rtol: ScalarCollection = 1e-05,
        atol: ScalarCollection = 1e-08,
        equal_nan: BoolCollection = False,
    ) -> BoolCollection:
        """Like ``np.ndarray.allclose``, but for VectorArray2D."""
        return ak.all(self.isclose(other, rtol=rtol, atol=atol, equal_nan=equal_nan))


behavior["*", "Vector2D"] = VectorArray2D


class VectorRecord2D(VectorAwkward2D, ak.Record):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 2 dimensional vector record.

    See :class:`VectorArray2D` and :class:`MomentumArray2D`
    for the corresponding ``Vector`` and ``Momentum`` classes.
    """


behavior["Vector2D"] = VectorRecord2D


class VectorArray3D(VectorAwkward3D, ak.Array):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 3 dimensional vector.

    See :class:`VectorRecord3D` and :class:`MomentumArray3D`
    for the corresponding ``Record`` and ``Momentum`` classes.
    """

    def allclose(
        self,
        other: VectorProtocol,
        rtol: ScalarCollection = 1e-05,
        atol: ScalarCollection = 1e-08,
        equal_nan: BoolCollection = False,
    ) -> BoolCollection:
        """Like ``np.ndarray.allclose``, but for VectorArray3D."""
        return ak.all(self.isclose(other, rtol=rtol, atol=atol, equal_nan=equal_nan))


behavior["*", "Vector3D"] = VectorArray3D


class VectorRecord3D(VectorAwkward3D, ak.Record):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 3 dimensional vector record.

    See :class:`VectorArray3D` and :class:`MomentumArray3D`
    for the corresponding ``Vector`` and ``Momentum`` classes.
    """


behavior["Vector3D"] = VectorRecord3D


class VectorArray4D(VectorAwkward4D, ak.Array):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 4 dimensional vector.

    See :class:`VectorRecord4D` and :class:`MomentumArray4D`
    for the corresponding ``Record`` and ``Momentum`` classes.
    """

    def allclose(
        self,
        other: VectorProtocol,
        rtol: ScalarCollection = 1e-05,
        atol: ScalarCollection = 1e-08,
        equal_nan: BoolCollection = False,
    ) -> BoolCollection:
        """Like ``np.ndarray.allclose``, but for VectorArray4D."""
        return ak.all(self.isclose(other, rtol=rtol, atol=atol, equal_nan=equal_nan))


behavior["*", "Vector4D"] = VectorArray4D


class VectorRecord4D(VectorAwkward4D, ak.Record):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 4 dimensional vector record.

    See :class:`VectorArray4D` and :class:`MomentumArray4D`
    for the corresponding ``Vector`` and ``Momentum`` classes.
    """


behavior["Vector4D"] = VectorRecord4D


class MomentumArray2D(MomentumAwkward2D, ak.Array):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 2 dimensional momentum vector.

    See :class:`MomentumRecord2D` and :class:`VectorArray2D`
    for the corresponding ``Record`` and ``Vector`` classes.
    """

    def allclose(
        self,
        other: VectorProtocol,
        rtol: ScalarCollection = 1e-05,
        atol: ScalarCollection = 1e-08,
        equal_nan: BoolCollection = False,
    ) -> BoolCollection:
        """Like ``np.ndarray.allclose``, but for MomentumArray2D."""
        return ak.all(self.isclose(other, rtol=rtol, atol=atol, equal_nan=equal_nan))


behavior["*", "Momentum2D"] = MomentumArray2D


class MomentumRecord2D(MomentumAwkward2D, ak.Record):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 2 dimensional momentum record.

    See :class:`MomentumArray2D` and :class:`VectorArray2D`
    for the corresponding ``Momentum`` and ``Vector`` classes.
    """


behavior["Momentum2D"] = MomentumRecord2D


class MomentumArray3D(MomentumAwkward3D, ak.Array):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 3 dimensional momentum vector.

    See :class:`MomentumRecord3D` and :class:`VectorArray3D`
    for the corresponding ``Record`` and ``Vector`` classes.
    """

    def allclose(
        self,
        other: VectorProtocol,
        rtol: ScalarCollection = 1e-05,
        atol: ScalarCollection = 1e-08,
        equal_nan: BoolCollection = False,
    ) -> BoolCollection:
        return ak.all(self.isclose(other, rtol=rtol, atol=atol, equal_nan=equal_nan))


behavior["*", "Momentum3D"] = MomentumArray3D


class MomentumRecord3D(MomentumAwkward3D, ak.Record):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 3 dimensional momentum record.

    See :class:`MomentumArray3D` and :class:`VectorArray3D`
    for the corresponding ``Momentum`` and ``Vector`` classes.
    """


behavior["Momentum3D"] = MomentumRecord3D


class MomentumArray4D(MomentumAwkward4D, ak.Array):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 4 dimensional momentum vector.

    See :class:`MomentumRecord4D` and :class:`VectorArray4D`
    for the corresponding ``Record`` and ``Vector`` classes.
    """

    def allclose(
        self,
        other: VectorProtocol,
        rtol: ScalarCollection = 1e-05,
        atol: ScalarCollection = 1e-08,
        equal_nan: BoolCollection = False,
    ) -> BoolCollection:
        return ak.all(self.isclose(other, rtol=rtol, atol=atol, equal_nan=equal_nan))


behavior["*", "Momentum4D"] = MomentumArray4D


class MomentumRecord4D(MomentumAwkward4D, ak.Record):  # type: ignore[misc]
    """
    Defines ``awkward`` behavior for a 4 dimensional momentum record.

    See :class:`MomentumArray4D` and :class:`VectorArray4D`
    for the corresponding ``Momentum`` and ``Vector`` classes.
    """


behavior["Momentum4D"] = MomentumRecord4D

# NumPy functions, which also affect operator overloading #####################

behavior[numpy.absolute, "Vector2D"] = lambda v: v.rho
behavior[numpy.absolute, "Vector3D"] = lambda v: v.mag
behavior[numpy.absolute, "Vector4D"] = lambda v: v.tau
behavior[numpy.absolute, "Momentum2D"] = lambda v: v.rho
behavior[numpy.absolute, "Momentum3D"] = lambda v: v.mag
behavior[numpy.absolute, "Momentum4D"] = lambda v: v.tau

behavior[numpy.square, "Vector2D"] = lambda v: v.rho2
behavior[numpy.square, "Vector3D"] = lambda v: v.mag2
behavior[numpy.square, "Vector4D"] = lambda v: v.tau2
behavior[numpy.square, "Momentum2D"] = lambda v: v.rho2
behavior[numpy.square, "Momentum3D"] = lambda v: v.mag2
behavior[numpy.square, "Momentum4D"] = lambda v: v.tau2

behavior[numpy.sqrt, "Vector2D"] = lambda v: v.rho2**0.25
behavior[numpy.sqrt, "Vector3D"] = lambda v: v.mag2**0.25
behavior[numpy.sqrt, "Vector4D"] = lambda v: v.tau2**0.25
behavior[numpy.sqrt, "Momentum2D"] = lambda v: v.rho2**0.25
behavior[numpy.sqrt, "Momentum3D"] = lambda v: v.mag2**0.25
behavior[numpy.sqrt, "Momentum4D"] = lambda v: v.tau2**0.25

behavior[numpy.cbrt, "Vector2D"] = lambda v: v.rho2**0.16666666666666666
behavior[numpy.cbrt, "Vector3D"] = lambda v: v.mag2**0.16666666666666666
behavior[numpy.cbrt, "Vector4D"] = lambda v: v.tau2**0.16666666666666666
behavior[numpy.cbrt, "Momentum2D"] = lambda v: v.rho2**0.16666666666666666
behavior[numpy.cbrt, "Momentum3D"] = lambda v: v.mag2**0.16666666666666666
behavior[numpy.cbrt, "Momentum4D"] = lambda v: v.tau2**0.16666666666666666

behavior[numpy.power, "Vector2D", numbers.Real] = lambda v, expo: (
    v.rho2 if expo == 2 else v.rho**expo
)
behavior[numpy.power, "Vector3D", numbers.Real] = lambda v, expo: (
    v.mag2 if expo == 2 else v.mag**expo
)
behavior[numpy.power, "Vector4D", numbers.Real] = lambda v, expo: (
    v.tau2 if expo == 2 else v.tau**expo
)
behavior[numpy.power, "Momentum2D", numbers.Real] = lambda v, expo: (
    v.rho2 if expo == 2 else v.rho**expo
)
behavior[numpy.power, "Momentum3D", numbers.Real] = lambda v, expo: (
    v.mag2 if expo == 2 else v.mag**expo
)
behavior[numpy.power, "Momentum4D", numbers.Real] = lambda v, expo: (
    v.tau2 if expo == 2 else v.tau**expo
)

behavior["__cast__", VectorNumpy2D] = lambda v: vector.Array(v)  # noqa: PLW0108
behavior["__cast__", VectorNumpy3D] = lambda v: vector.Array(v)  # noqa: PLW0108
behavior["__cast__", VectorNumpy4D] = lambda v: vector.Array(v)  # noqa: PLW0108

for left in (
    "Vector2D",
    "Vector3D",
    "Vector4D",
    "Momentum2D",
    "Momentum3D",
    "Momentum4D",
    VectorObject2D,
    VectorObject3D,
    VectorObject4D,
):
    for right in (
        "Vector2D",
        "Vector3D",
        "Vector4D",
        "Momentum2D",
        "Momentum3D",
        "Momentum4D",
        VectorObject2D,
        VectorObject3D,
        VectorObject4D,
    ):
        if not (isinstance(left, type) and isinstance(right, type)):
            behavior[numpy.add, left, right] = lambda v1, v2: v1.add(v2)
            behavior[numpy.subtract, left, right] = lambda v1, v2: v1.subtract(v2)
            behavior[numpy.matmul, left, right] = lambda v1, v2: v1.dot(v2)
            behavior[numpy.equal, left, right] = lambda v1, v2: v1.equal(v2)
            behavior[numpy.not_equal, left, right] = lambda v1, v2: v1.not_equal(v2)

for name in (
    "Vector2D",
    "Vector3D",
    "Vector4D",
    "Momentum2D",
    "Momentum3D",
    "Momentum4D",
):
    behavior[numpy.multiply, name, numbers.Real] = lambda v, factor: v.scale(factor)
    behavior[numpy.multiply, numbers.Real, name] = lambda factor, v: v.scale(factor)
    behavior[numpy.negative, name] = lambda v: v.scale(-1)
    behavior[numpy.positive, name] = lambda v: v
    behavior[numpy.true_divide, name, numbers.Real] = lambda v, denom: v.scale(
        1 / denom
    )

# class object cross-references ###############################################

VectorArray2D.ProjectionClass2D = VectorArray2D
VectorArray2D.ProjectionClass3D = VectorArray3D
VectorArray2D.ProjectionClass4D = VectorArray4D
VectorArray2D.GenericClass = VectorArray2D
VectorArray2D.MomentumClass = MomentumArray2D

VectorRecord2D.ProjectionClass2D = VectorRecord2D
VectorRecord2D.ProjectionClass3D = VectorRecord3D
VectorRecord2D.ProjectionClass4D = VectorRecord4D
VectorRecord2D.GenericClass = VectorRecord2D
VectorRecord2D.MomentumClass = MomentumRecord2D

MomentumArray2D.ProjectionClass2D = MomentumArray2D
MomentumArray2D.ProjectionClass3D = MomentumArray3D
MomentumArray2D.ProjectionClass4D = MomentumArray4D
MomentumArray2D.GenericClass = VectorArray2D
MomentumArray2D.MomentumClass = MomentumArray2D

MomentumRecord2D.ProjectionClass2D = MomentumRecord2D
MomentumRecord2D.ProjectionClass3D = MomentumRecord3D
MomentumRecord2D.ProjectionClass4D = MomentumRecord4D
MomentumRecord2D.GenericClass = VectorRecord2D
MomentumRecord2D.MomentumClass = MomentumRecord2D

VectorArray3D.ProjectionClass2D = VectorArray2D
VectorArray3D.ProjectionClass3D = VectorArray3D
VectorArray3D.ProjectionClass4D = VectorArray4D
VectorArray3D.GenericClass = VectorArray3D
VectorArray3D.MomentumClass = MomentumArray3D

VectorRecord3D.ProjectionClass2D = VectorRecord2D
VectorRecord3D.ProjectionClass3D = VectorRecord3D
VectorRecord3D.ProjectionClass4D = VectorRecord4D
VectorRecord3D.GenericClass = VectorRecord3D
VectorRecord3D.MomentumClass = MomentumRecord3D

MomentumArray3D.ProjectionClass2D = MomentumArray2D
MomentumArray3D.ProjectionClass3D = MomentumArray3D
MomentumArray3D.ProjectionClass4D = MomentumArray4D
MomentumArray3D.GenericClass = VectorArray3D
MomentumArray3D.MomentumClass = MomentumArray3D

MomentumRecord3D.ProjectionClass2D = MomentumRecord2D
MomentumRecord3D.ProjectionClass3D = MomentumRecord3D
MomentumRecord3D.ProjectionClass4D = MomentumRecord4D
MomentumRecord3D.GenericClass = VectorRecord3D
MomentumRecord3D.MomentumClass = MomentumRecord3D

VectorArray4D.ProjectionClass2D = VectorArray2D
VectorArray4D.ProjectionClass3D = VectorArray3D
VectorArray4D.ProjectionClass4D = VectorArray4D
VectorArray4D.GenericClass = VectorArray4D
VectorArray4D.MomentumClass = MomentumArray4D

VectorRecord4D.ProjectionClass2D = VectorRecord2D
VectorRecord4D.ProjectionClass3D = VectorRecord3D
VectorRecord4D.ProjectionClass4D = VectorRecord4D
VectorRecord4D.GenericClass = VectorRecord4D
VectorRecord4D.MomentumClass = MomentumRecord4D

MomentumArray4D.ProjectionClass2D = MomentumArray2D
MomentumArray4D.ProjectionClass3D = MomentumArray3D
MomentumArray4D.ProjectionClass4D = MomentumArray4D
MomentumArray4D.GenericClass = VectorArray4D
MomentumArray4D.MomentumClass = MomentumArray4D

MomentumRecord4D.ProjectionClass2D = MomentumRecord2D
MomentumRecord4D.ProjectionClass3D = MomentumRecord3D
MomentumRecord4D.ProjectionClass4D = MomentumRecord4D
MomentumRecord4D.GenericClass = VectorRecord4D
MomentumRecord4D.MomentumClass = MomentumRecord4D


# implementation of behaviors in Numba ########################################


def _lookup_field(record_type: typing.Any, name: str) -> int:
    return record_type.fields.index(name)


def _arraytype_of(awkwardtype: typing.Any, component: str) -> typing.Any:
    import numba

    if isinstance(awkwardtype, ak._connect.numba.layout.NumpyArrayType):
        return awkwardtype.arraytype
    elif isinstance(awkwardtype, ak._connect.numba.layout.IndexedArrayType):
        return _arraytype_of(awkwardtype.contenttype, component)
    raise numba.TypingError(
        f"vector components like {component!r} must be NumpyArrayType, not {awkwardtype}"
    )


def _aztype_of(recordarraytype: typing.Any, is_momentum: bool) -> typing.Any:
    import numba

    cls: type[AzimuthalObjectXY | AzimuthalObjectRhoPhi]

    x_index = None
    y_index = None
    rho_index = None
    phi_index = None

    if is_momentum:
        try:
            x_index = _lookup_field(recordarraytype, "px")
        except ValueError:
            x_index = None
    if x_index is None:
        try:
            x_index = _lookup_field(recordarraytype, "x")
        except ValueError:
            x_index = None
    if is_momentum:
        try:
            y_index = _lookup_field(recordarraytype, "py")
        except ValueError:
            y_index = None
    if y_index is None:
        try:
            y_index = _lookup_field(recordarraytype, "y")
        except ValueError:
            y_index = None
    if is_momentum:
        try:
            rho_index = _lookup_field(recordarraytype, "pt")
        except ValueError:
            rho_index = None
    if rho_index is None:
        try:
            rho_index = _lookup_field(recordarraytype, "rho")
        except ValueError:
            rho_index = None
    try:
        phi_index = _lookup_field(recordarraytype, "phi")
    except ValueError:
        phi_index = None

    if x_index is not None and y_index is not None:
        coord1 = _arraytype_of(recordarraytype.contenttypes[x_index], "x").dtype
        coord2 = _arraytype_of(recordarraytype.contenttypes[y_index], "y").dtype
        cls = AzimuthalObjectXY

    elif rho_index is not None and phi_index is not None:
        coord1 = _arraytype_of(recordarraytype.contenttypes[rho_index], "rho").dtype
        coord2 = _arraytype_of(recordarraytype.contenttypes[phi_index], "phi").dtype
        cls = AzimuthalObjectRhoPhi

    elif is_momentum:
        raise numba.TypingError(
            f"{recordarraytype} is missing azimuthal fields: px/py (x/y) or pt/phi (rho/phi)"
        )

    else:
        raise numba.TypingError(
            f"{recordarraytype} is missing azimuthal fields: x/y or rho/phi"
        )

    return numba.typeof(cls(coord1.cast_python_value(0), coord2.cast_python_value(0)))


def _ltype_of(recordarraytype: typing.Any, is_momentum: bool) -> typing.Any:
    import numba

    cls: type[LongitudinalObjectZ | LongitudinalObjectTheta | LongitudinalObjectEta]

    z_index = None
    theta_index = None
    eta_index = None

    if is_momentum:
        try:
            z_index = _lookup_field(recordarraytype, "pz")
        except ValueError:
            z_index = None
    if z_index is None:
        try:
            z_index = _lookup_field(recordarraytype, "z")
        except ValueError:
            z_index = None
    try:
        theta_index = _lookup_field(recordarraytype, "theta")
    except ValueError:
        theta_index = None
    try:
        eta_index = _lookup_field(recordarraytype, "eta")
    except ValueError:
        eta_index = None

    if z_index is not None:
        coord1 = _arraytype_of(recordarraytype.contenttypes[z_index], "z").dtype
        cls = LongitudinalObjectZ

    elif theta_index is not None:
        coord1 = _arraytype_of(recordarraytype.contenttypes[theta_index], "theta").dtype
        cls = LongitudinalObjectTheta

    elif eta_index is not None:
        coord1 = _arraytype_of(recordarraytype.contenttypes[eta_index], "eta").dtype
        cls = LongitudinalObjectEta

    elif is_momentum:
        raise numba.TypingError(
            f"{recordarraytype} is missing longitudinal fields: pz (z) or theta or eta"
        )

    else:
        raise numba.TypingError(
            f"{recordarraytype} is missing longitudinal fields: z or theta or eta"
        )

    return numba.typeof(cls(coord1.cast_python_value(0)))


def _ttype_of(recordarraytype: typing.Any, is_momentum: bool) -> typing.Any:
    import numba

    cls: type[TemporalObjectT | TemporalObjectTau]

    t_index = None
    tau_index = None

    if is_momentum:
        try:
            t_index = _lookup_field(recordarraytype, "E")
        except ValueError:
            t_index = None
    if is_momentum and t_index is None:
        try:
            t_index = _lookup_field(recordarraytype, "e")
        except ValueError:
            t_index = None
    if is_momentum and t_index is None:
        try:
            t_index = _lookup_field(recordarraytype, "energy")
        except ValueError:
            t_index = None
    if t_index is None:
        try:
            t_index = _lookup_field(recordarraytype, "t")
        except ValueError:
            t_index = None
    if is_momentum:
        try:
            tau_index = _lookup_field(recordarraytype, "M")
        except ValueError:
            tau_index = None
    if is_momentum and tau_index is None:
        try:
            tau_index = _lookup_field(recordarraytype, "m")
        except ValueError:
            tau_index = None
    if is_momentum and tau_index is None:
        try:
            tau_index = _lookup_field(recordarraytype, "mass")
        except ValueError:
            tau_index = None
    if tau_index is None:
        try:
            tau_index = _lookup_field(recordarraytype, "tau")
        except ValueError:
            tau_index = None

    if t_index is not None:
        coord1 = _arraytype_of(recordarraytype.contenttypes[t_index], "t").dtype
        cls = TemporalObjectT

    elif tau_index is not None:
        coord1 = _arraytype_of(recordarraytype.contenttypes[tau_index], "tau").dtype
        cls = TemporalObjectTau

    elif (
        temporal_param := _temporal_parameter_from_mapping(
            getattr(recordarraytype, "parameters", None), is_momentum
        )
    ) is not None:
        _, generic, _ = temporal_param
        coord1 = numba.types.float64
        cls = TemporalObjectT if generic == "t" else TemporalObjectTau

    elif is_momentum:
        raise numba.TypingError(
            f"{recordarraytype} is missing temporal fields or scalar record parameters: E/e/energy (t) or M/m/mass (tau)"
        )

    else:
        raise numba.TypingError(
            f"{recordarraytype} is missing temporal fields or scalar record parameters: t or tau"
        )

    return numba.typeof(cls(coord1.cast_python_value(0)))


def _numba_typer_Vector2D(viewtype: typing.Any) -> typing.Any:
    import vector.backends._numba_object

    # These exist, but the file is type ignored, so can't be found
    return vector.backends._numba_object.VectorObject2DType(  # type: ignore[attr-defined]
        _aztype_of(viewtype.arrayviewtype.type, False)
    )


def _numba_typer_Vector3D(viewtype: typing.Any) -> typing.Any:
    import vector.backends._numba_object

    return vector.backends._numba_object.VectorObject3DType(  # type: ignore[attr-defined]
        _aztype_of(viewtype.arrayviewtype.type, False),
        _ltype_of(viewtype.arrayviewtype.type, False),
    )


def _numba_typer_Vector4D(viewtype: typing.Any) -> typing.Any:
    import vector.backends._numba_object

    return vector.backends._numba_object.VectorObject4DType(  # type: ignore[attr-defined]
        _aztype_of(viewtype.arrayviewtype.type, False),
        _ltype_of(viewtype.arrayviewtype.type, False),
        _ttype_of(viewtype.arrayviewtype.type, False),
    )


def _numba_typer_Momentum2D(viewtype: typing.Any) -> typing.Any:
    import vector.backends._numba_object

    return vector.backends._numba_object.MomentumObject2DType(  # type: ignore[attr-defined]
        _aztype_of(viewtype.arrayviewtype.type, True)
    )


def _numba_typer_Momentum3D(viewtype: typing.Any) -> typing.Any:
    import vector.backends._numba_object

    return vector.backends._numba_object.MomentumObject3DType(  # type: ignore[attr-defined]
        _aztype_of(viewtype.arrayviewtype.type, True),
        _ltype_of(viewtype.arrayviewtype.type, True),
    )


def _numba_typer_Momentum4D(viewtype: typing.Any) -> typing.Any:
    import vector.backends._numba_object

    return vector.backends._numba_object.MomentumObject4DType(  # type: ignore[attr-defined]
        _aztype_of(viewtype.arrayviewtype.type, True),
        _ltype_of(viewtype.arrayviewtype.type, True),
        _ttype_of(viewtype.arrayviewtype.type, True),
    )


def _numba_lower(
    context: typing.Any, builder: typing.Any, sig: typing.Any, args: typing.Any
) -> typing.Any:
    from vector.backends._numba_object import (  # type: ignore[attr-defined]
        _awkward_numba_E,
        _awkward_numba_e,
        _awkward_numba_energy,
        _awkward_numba_eta,
        _awkward_numba_M,
        _awkward_numba_m,
        _awkward_numba_mass,
        _awkward_numba_ptphi,
        _awkward_numba_pxpy,
        _awkward_numba_pxy,
        _awkward_numba_pz,
        _awkward_numba_rhophi,
        _awkward_numba_t,
        _awkward_numba_tau,
        _awkward_numba_theta,
        _awkward_numba_xpy,
        _awkward_numba_xy,
        _awkward_numba_z,
        make_TemporalObjectT_constant,
        make_TemporalObjectTau_constant,
    )

    vectorcls = sig.return_type.instance_class

    recordarraytype = sig.args[0].arrayviewtype.type
    fields = recordarraytype.fields
    record_params = getattr(recordarraytype, "parameters", None)
    is_momentum = issubclass(vectorcls, Momentum)

    if issubclass(vectorcls, (VectorObject2D, VectorObject3D, VectorObject4D)):
        if issubclass(sig.return_type.azimuthaltype.instance_class, AzimuthalXY):
            if "x" in fields and "y" in fields:
                azimuthal = _awkward_numba_xy
            elif "x" in fields and "py" in fields:
                azimuthal = _awkward_numba_xpy
            elif "px" in fields and "y" in fields:
                azimuthal = _awkward_numba_pxy
            elif "px" in fields and "py" in fields:
                azimuthal = _awkward_numba_pxpy
            else:
                raise AssertionError
        elif issubclass(sig.return_type.azimuthaltype.instance_class, AzimuthalRhoPhi):
            if "rho" in fields and "phi" in fields:
                azimuthal = _awkward_numba_rhophi
            elif "pt" in fields and "phi" in fields:
                azimuthal = _awkward_numba_ptphi
            else:
                raise AssertionError

    if issubclass(vectorcls, (VectorObject3D, VectorObject4D)):
        if issubclass(sig.return_type.longitudinaltype.instance_class, LongitudinalZ):
            if "z" in fields:
                longitudinal = _awkward_numba_z
            elif "pz" in fields:
                longitudinal = _awkward_numba_pz
            else:
                raise AssertionError
        elif issubclass(
            sig.return_type.longitudinaltype.instance_class, LongitudinalTheta
        ):
            longitudinal = _awkward_numba_theta
        elif issubclass(
            sig.return_type.longitudinaltype.instance_class, LongitudinalEta
        ):
            longitudinal = _awkward_numba_eta

    if issubclass(vectorcls, VectorObject4D):
        if issubclass(sig.return_type.temporaltype.instance_class, TemporalT):
            if "t" in fields:
                temporal = _awkward_numba_t
            elif "E" in fields:
                temporal = _awkward_numba_E
            elif "e" in fields:
                temporal = _awkward_numba_e
            elif "energy" in fields:
                temporal = _awkward_numba_energy
            elif (
                t_param := _temporal_parameter_from_mapping(record_params, is_momentum)
            ) is not None and t_param[1] == "t":
                temporal = make_TemporalObjectT_constant(t_param[2])
            else:
                raise AssertionError
        elif issubclass(sig.return_type.temporaltype.instance_class, TemporalTau):
            if "tau" in fields:
                temporal = _awkward_numba_tau
            elif "M" in fields:
                temporal = _awkward_numba_M
            elif "m" in fields:
                temporal = _awkward_numba_m
            elif "mass" in fields:
                temporal = _awkward_numba_mass
            elif (
                tau_param := _temporal_parameter_from_mapping(
                    record_params, is_momentum
                )
            ) is not None and tau_param[1] == "tau":
                temporal = make_TemporalObjectTau_constant(tau_param[2])
            else:
                raise AssertionError

    if issubclass(vectorcls, VectorObject2D):

        def impl(record: typing.Any) -> typing.Any:
            return vectorcls(azimuthal(record))

    elif issubclass(vectorcls, VectorObject3D):

        def impl(record: typing.Any) -> typing.Any:
            return vectorcls(azimuthal(record), longitudinal(record))

    elif issubclass(vectorcls, VectorObject4D):

        def impl(record: typing.Any) -> typing.Any:
            return vectorcls(azimuthal(record), longitudinal(record), temporal(record))

    return context.compile_internal(builder, impl, sig, args)


behavior["__numba_typer__", "Vector2D"] = _numba_typer_Vector2D
behavior["__numba_typer__", "Vector3D"] = _numba_typer_Vector3D
behavior["__numba_typer__", "Vector4D"] = _numba_typer_Vector4D
behavior["__numba_typer__", "Momentum2D"] = _numba_typer_Momentum2D
behavior["__numba_typer__", "Momentum3D"] = _numba_typer_Momentum3D
behavior["__numba_typer__", "Momentum4D"] = _numba_typer_Momentum4D

behavior["__numba_lower__", "Vector2D"] = _numba_lower
behavior["__numba_lower__", "Vector3D"] = _numba_lower
behavior["__numba_lower__", "Vector4D"] = _numba_lower
behavior["__numba_lower__", "Momentum2D"] = _numba_lower
behavior["__numba_lower__", "Momentum3D"] = _numba_lower
behavior["__numba_lower__", "Momentum4D"] = _numba_lower


def _reduce_sum(
    array: VectorArray2D
    | VectorArray3D
    | VectorArray4D
    | MomentumArray2D
    | MomentumArray3D
    | MomentumArray4D,
    mask_identity: bool,
) -> VectorProtocol:
    fields = {}
    if isinstance(array, Lorentz):
        fields["t"] = numpy.sum(array.t, axis=1)
    if isinstance(array, Spatial):
        fields["z"] = numpy.sum(array.z, axis=1)

    assert isinstance(array, Planar)
    fields["x"] = numpy.sum(array.x, axis=1)
    fields["y"] = numpy.sum(array.y, axis=1)

    layout = ak.to_layout(array)

    return ak.zip(
        fields,
        behavior=array.behavior,
        with_name=layout.purelist_parameter("__record__"),
    )


def _reduce_count(
    array: VectorArray2D
    | VectorArray3D
    | VectorArray4D
    | MomentumArray2D
    | MomentumArray3D
    | MomentumArray4D,
    mask_identity: bool,
) -> VectorProtocol:
    first_field = array[array.fields[0]]
    return ak.count(first_field, axis=1)


def _reduce_count_nonzero(
    array: VectorArray2D
    | VectorArray3D
    | VectorArray4D
    | MomentumArray2D
    | MomentumArray3D
    | MomentumArray4D,
    mask_identity: bool,
) -> ScalarCollection:
    is_nonzero = array.rho2 != 0
    if isinstance(array, Spatial):
        is_nonzero = numpy.logical_or(is_nonzero, array.z != 0)
    if isinstance(array, Lorentz):
        is_nonzero = numpy.logical_or(is_nonzero, array.t2 != 0)

    return ak.count_nonzero(is_nonzero, axis=1)


for reducer, impl in (
    (ak.sum, _reduce_sum),
    (ak.count, _reduce_count),
    (ak.count_nonzero, _reduce_count_nonzero),
):
    for dim in range(2, 5):
        behavior[reducer, f"Vector{dim}D"] = impl
        behavior[reducer, f"Momentum{dim}D"] = impl
