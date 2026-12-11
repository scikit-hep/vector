# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

from __future__ import annotations

import typing

import vector
from vector import (
    MomentumNumpy2D,
    MomentumNumpy3D,
    MomentumNumpy4D,
    MomentumObject2D,
    MomentumObject3D,
    MomentumObject4D,
    VectorNumpy2D,
    VectorNumpy3D,
    VectorNumpy4D,
    VectorObject2D,
    VectorObject3D,
    VectorObject4D,
)
from vector._methods import VectorProtocol


def test_issue_654_momentum_object_4d_operators() -> None:
    a: MomentumObject4D = vector.obj(pt=1.0, eta=0.1, phi=0.2, mass=0.5)
    b: MomentumObject4D = vector.obj(pt=2.0, eta=0.2, phi=0.3, mass=0.6)

    for flag in (True, False):
        d = a if flag else a - b
        c = a + b
        d = c + d
        typing.assert_type(c, MomentumObject4D)
        typing.assert_type(d, MomentumObject4D)
        assert type(c) is MomentumObject4D
        assert type(d) is MomentumObject4D


def test_object_arithmetic_return_types() -> None:
    v2 = vector.obj(x=1.0, y=2.0)
    m2 = vector.obj(px=1.0, py=2.0)
    typing.assert_type(v2 + v2, VectorObject2D)
    typing.assert_type(v2 - v2, VectorObject2D)
    typing.assert_type(v2.add(v2), VectorObject2D)
    typing.assert_type(v2.subtract(v2), VectorObject2D)
    typing.assert_type(v2 + m2, MomentumObject2D)
    typing.assert_type(v2 - m2, MomentumObject2D)
    typing.assert_type(m2 + v2, MomentumObject2D)
    typing.assert_type(m2 - v2, MomentumObject2D)
    typing.assert_type(m2 + m2, MomentumObject2D)
    typing.assert_type(m2 - m2, MomentumObject2D)
    typing.assert_type(m2.add(v2), MomentumObject2D)
    typing.assert_type(m2.subtract(m2), MomentumObject2D)
    typing.assert_type(v2 * 2.0, VectorObject2D)
    typing.assert_type(2.0 * v2, VectorObject2D)
    typing.assert_type(v2 / 2.0, VectorObject2D)
    typing.assert_type(m2 * 2.0, MomentumObject2D)
    typing.assert_type(2.0 * m2, MomentumObject2D)
    typing.assert_type(m2 / 2.0, MomentumObject2D)

    assert type(v2 + v2) is VectorObject2D
    assert type(v2 + m2) is MomentumObject2D
    assert type(m2 + v2) is MomentumObject2D
    assert type(m2 - m2) is MomentumObject2D
    assert type(v2 * 2.0) is VectorObject2D
    assert type(m2 / 2.0) is MomentumObject2D

    v3 = vector.obj(x=1.0, y=2.0, z=3.0)
    m3 = vector.obj(px=1.0, py=2.0, pz=3.0)
    typing.assert_type(v3 + v3, VectorObject3D)
    typing.assert_type(v3 - v3, VectorObject3D)
    typing.assert_type(v3 + m3, MomentumObject3D)
    typing.assert_type(v3 - m3, MomentumObject3D)
    typing.assert_type(m3 + v3, MomentumObject3D)
    typing.assert_type(m3 - v3, MomentumObject3D)
    typing.assert_type(m3 + m3, MomentumObject3D)
    typing.assert_type(m3 - m3, MomentumObject3D)
    typing.assert_type(v3 * 2.0, VectorObject3D)
    typing.assert_type(2.0 * v3, VectorObject3D)
    typing.assert_type(v3 / 2.0, VectorObject3D)
    typing.assert_type(m3 * 2.0, MomentumObject3D)
    typing.assert_type(2.0 * m3, MomentumObject3D)
    typing.assert_type(m3 / 2.0, MomentumObject3D)

    assert type(v3 + v3) is VectorObject3D
    assert type(v3 + m3) is MomentumObject3D
    assert type(m3 - v3) is MomentumObject3D
    assert type(m3 / 2.0) is MomentumObject3D

    v4 = vector.obj(x=1.0, y=2.0, z=3.0, t=4.0)
    m4 = vector.obj(px=1.0, py=2.0, pz=3.0, E=4.0)
    typing.assert_type(v4 + v4, VectorObject4D)
    typing.assert_type(v4 - v4, VectorObject4D)
    typing.assert_type(v4 + m4, MomentumObject4D)
    typing.assert_type(v4 - m4, MomentumObject4D)
    typing.assert_type(m4 + v4, MomentumObject4D)
    typing.assert_type(m4 - v4, MomentumObject4D)
    typing.assert_type(m4 + m4, MomentumObject4D)
    typing.assert_type(m4 - m4, MomentumObject4D)
    typing.assert_type(v4 * 2.0, VectorObject4D)
    typing.assert_type(2.0 * v4, VectorObject4D)
    typing.assert_type(v4 / 2.0, VectorObject4D)
    typing.assert_type(m4 * 2.0, MomentumObject4D)
    typing.assert_type(2.0 * m4, MomentumObject4D)
    typing.assert_type(m4 / 2.0, MomentumObject4D)

    assert type(v4 + v4) is VectorObject4D
    assert type(v4 + m4) is MomentumObject4D
    assert type(m4 - v4) is MomentumObject4D
    assert type(m4 / 2.0) is MomentumObject4D


def test_object_subclass_and_inplace_types() -> None:
    class Tagged(MomentumObject4D):
        pass

    def check_subclass(p: Tagged) -> None:
        diff = p - p
        total = p + p
        scaled = p * 2.0
        divided = p / 2.0
        typing.assert_type(diff, MomentumObject4D)
        typing.assert_type(total, MomentumObject4D)
        typing.assert_type(scaled, MomentumObject4D)
        typing.assert_type(divided, MomentumObject4D)
        assert type(diff) is MomentumObject4D
        assert type(total) is MomentumObject4D
        assert type(scaled) is MomentumObject4D
        assert type(divided) is MomentumObject4D

        p += p
        p -= p
        p *= 2.0
        p /= 2.0
        typing.assert_type(p, Tagged)
        assert type(p) is Tagged

    tagged = Tagged(px=1.0, py=2.0, pz=3.0, E=4.0)
    assert isinstance(tagged, Tagged)
    assert type(tagged) is Tagged
    check_subclass(tagged)


def test_object_mixed_with_numpy_and_protocol() -> None:
    v2 = vector.obj(x=1.0, y=2.0)
    m2 = vector.obj(px=1.0, py=2.0)
    nv2 = VectorNumpy2D([(1.0, 2.0)], dtype=[("x", float), ("y", float)])
    nm2 = MomentumNumpy2D([(1.0, 2.0)], dtype=[("px", float), ("py", float)])
    typing.assert_type(v2 + nv2, VectorNumpy2D)
    typing.assert_type(v2 - nv2, VectorNumpy2D)
    typing.assert_type(v2 + nm2, MomentumNumpy2D)
    typing.assert_type(m2 + nv2, MomentumNumpy2D)
    typing.assert_type(m2 - nm2, MomentumNumpy2D)
    assert type(v2 + nv2) is VectorNumpy2D
    assert type(v2 + nm2) is MomentumNumpy2D
    assert type(m2 + nv2) is MomentumNumpy2D
    assert type(m2 - nm2) is MomentumNumpy2D

    v3 = vector.obj(x=1.0, y=2.0, z=3.0)
    m3 = vector.obj(px=1.0, py=2.0, pz=3.0)
    nv3 = VectorNumpy3D(
        [(1.0, 2.0, 3.0)], dtype=[("x", float), ("y", float), ("z", float)]
    )
    nm3 = MomentumNumpy3D(
        [(1.0, 2.0, 3.0)], dtype=[("px", float), ("py", float), ("pz", float)]
    )
    typing.assert_type(v3 + nv3, VectorNumpy3D)
    typing.assert_type(v3 + nm3, MomentumNumpy3D)
    typing.assert_type(m3 - nv3, MomentumNumpy3D)
    assert type(v3 + nv3) is VectorNumpy3D
    assert type(v3 + nm3) is MomentumNumpy3D
    assert type(m3 - nv3) is MomentumNumpy3D

    v4 = vector.obj(x=1.0, y=2.0, z=3.0, t=4.0)
    m4 = vector.obj(px=1.0, py=2.0, pz=3.0, E=4.0)
    nv4 = VectorNumpy4D(
        [(1.0, 2.0, 3.0, 4.0)],
        dtype=[("x", float), ("y", float), ("z", float), ("t", float)],
    )
    nm4 = MomentumNumpy4D(
        [(1.0, 2.0, 3.0, 4.0)],
        dtype=[("px", float), ("py", float), ("pz", float), ("E", float)],
    )
    typing.assert_type(v4 + nv4, VectorNumpy4D)
    typing.assert_type(v4 + nm4, MomentumNumpy4D)
    typing.assert_type(m4 - nv4, MomentumNumpy4D)
    typing.assert_type(m4.add(nv4), MomentumNumpy4D)
    typing.assert_type(m4.subtract(nm4), MomentumNumpy4D)
    assert type(v4 + nv4) is VectorNumpy4D
    assert type(v4 + nm4) is MomentumNumpy4D
    assert type(m4 - nv4) is MomentumNumpy4D

    def check_protocol(
        vec: VectorObject4D, mom: MomentumObject4D, proto: VectorProtocol
    ) -> None:
        typing.assert_type(mom + proto, VectorProtocol)
        typing.assert_type(vec - proto, VectorProtocol)
        assert isinstance(mom + proto, MomentumNumpy4D)

    check_protocol(v4, m4, nm4)
