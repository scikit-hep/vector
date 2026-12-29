# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

from __future__ import annotations

import numpy
import pytest

import vector.backends.numpy
import vector.backends.object


def test():
    vec = vector.backends.object.VectorObject4D(
        azimuthal=vector.backends.object.AzimuthalObjectXY(1, 2),
        longitudinal=vector.backends.object.LongitudinalObjectZ(3),
        temporal=vector.backends.object.TemporalObjectT(4),
    )
    p4 = vector.backends.object.MomentumObject4D(
        azimuthal=vector.backends.object.AzimuthalObjectXY(5, 6),
        longitudinal=vector.backends.object.LongitudinalObjectZ(7),
        temporal=vector.backends.object.TemporalObjectT(15),
    )
    out = vec.boost_p4(p4)
    assert out.x == pytest.approx(3.5537720741941676)
    assert out.y == pytest.approx(5.0645264890330015)
    assert out.z == pytest.approx(6.575280903871835)
    assert out.t == pytest.approx(9.138547120755076)

    for t1 in (
        "xyzt",
        "xythetat",
        "xyetat",
        "rhophizt",
        "rhophithetat",
        "rhophietat",
        "xyztau",
        "xythetatau",
        "xyetatau",
        "rhophiztau",
        "rhophithetatau",
        "rhophietatau",
    ):
        for t2 in (
            "xyzt",
            "xythetat",
            "xyetat",
            "rhophizt",
            "rhophithetat",
            "rhophietat",
            "xyztau",
            "xythetatau",
            "xyetatau",
            "rhophiztau",
            "rhophithetatau",
            "rhophietatau",
        ):
            tvec, tp4 = getattr(vec, "to_" + t1)(), getattr(p4, "to_" + t2)()
            out = tvec.boost_p4(tp4)
            assert out.x == pytest.approx(3.5537720741941676)
            assert out.y == pytest.approx(5.0645264890330015)
            assert out.z == pytest.approx(6.575280903871835)
            assert out.t == pytest.approx(9.138547120755076)


@pytest.mark.parametrize("energy", [25.0, -25.0])
@pytest.mark.parametrize("target", ["xyzt", "xyztau"])
@pytest.mark.parametrize(
    "coords", ["xyzt", "xythetat", "xyetat", "rhophizt", "rhophithetat", "rhophietat"]
)
def test_boost_p4_signed_energy(energy, target, coords):
    vec = vector.obj(x=1.0, y=2.0, z=3.0, t=4.0)
    p4 = vector.obj(px=2.0, py=3.0, pz=6.0, E=energy)
    expected = vec.boost_beta3(p4.to_beta3())
    booster = getattr(p4, "to_" + coords)()
    out = getattr(vec, "to_" + target)().boost_p4(booster)
    assert (out.x, out.y, out.z, out.t) == pytest.approx(
        (expected.x, expected.y, expected.z, expected.t)
    )


def test_boost_p4_signed_energy_array():
    # A simultaneous sign flip preserves velocity. A booster at rest is identity.
    vec = vector.obj(x=0.0, y=0.0, z=0.0, t=4.0)
    p4 = vector.array(
        {
            "px": [3.0, -3.0, 0.0],
            "py": [0.0] * 3,
            "pz": [0.0] * 3,
            "E": [5.0, -5.0, -5.0],
        }
    )
    out = vec.boost(p4)
    numpy.testing.assert_allclose(out.x, [3.0, 3.0, 0.0])
    numpy.testing.assert_allclose(out.t, [5.0, 5.0, 4.0])
    numpy.testing.assert_allclose(vec.boostCM_of_p4(p4).x, [-3.0, -3.0, 0.0])
