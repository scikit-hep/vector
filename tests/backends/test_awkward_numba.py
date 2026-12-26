# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

from __future__ import annotations

import pytest

import vector

ak = pytest.importorskip("awkward")
numba = pytest.importorskip("numba")
pytest.importorskip("vector.backends._numba_object")


pytestmark = [pytest.mark.numba, pytest.mark.awkward]


def test():
    @numba.njit
    def extract(x):
        return x[2][0]

    array = vector.Array([[{"x": 1, "y": 2}], [], [{"x": 3, "y": 4}, {"x": 5, "y": 6}]])
    out = extract(array)
    assert isinstance(out, vector.backends.object.VectorObject2D)
    assert out.x == pytest.approx(3)
    assert out.y == pytest.approx(4)

    array = vector.Array(
        [[{"x": 1, "y": 2, "z": 3, "E": 4}], [], [{"x": 5, "y": 6, "z": 7, "E": 15}]]
    )
    out = extract(array)
    assert isinstance(out, vector.backends.object.MomentumObject4D)
    assert out.x == pytest.approx(5)
    assert out.y == pytest.approx(6)
    assert out.z == pytest.approx(7)
    assert out.t == pytest.approx(15)


def test_fixed_temporal_parameters():
    @numba.njit
    def extract(x):
        return x[0][0]

    @numba.njit
    def dimuon_masses(mu):
        out = []
        for event in mu:
            if len(event) >= 2:
                out.append((event[0] + event[1]).mass)
            else:
                out.append(-1.0)
        return out

    @numba.njit
    def two_masses(mu, pi):
        return mu[0][0].mass, pi[0][0].mass, mu[0][0].E, pi[0][0].E

    mu = vector.zip(
        {"pt": [[10.0, 20.0], []], "eta": [[0.5, -0.5], []], "phi": [[0.1, 0.2], []]},
        mass=0.105,
    )
    pi = vector.zip(
        {"pt": [[10.0, 20.0], []], "eta": [[0.5, -0.5], []], "phi": [[0.1, 0.2], []]},
        mass=0.13957,
    )
    out = extract(mu)
    assert isinstance(out, vector.backends.object.MomentumObject4D)
    assert out.mass == pytest.approx(0.105)
    assert out.energy == pytest.approx(mu[0, 0].energy)
    assert dimuon_masses(mu) == pytest.approx([(mu[0, 0] + mu[0, 1]).mass, -1.0])
    assert two_masses(mu, pi) == pytest.approx((0.105, 0.13957, mu[0, 0].E, pi[0, 0].E))

    fixed_e = vector.zip(
        {"pt": [[10.0]], "eta": [[0.5]], "phi": [[0.1]]},
        E=20.0,
    )
    out_e = extract(fixed_e)
    assert isinstance(out_e, vector.backends.object.MomentumObject4D)
    assert out_e.energy == pytest.approx(20.0)
    assert out_e.mass == pytest.approx(fixed_e[0, 0].mass)

    v_t = vector.zip({"x": [[1.0]], "y": [[2.0]], "z": [[3.0]]}, t=5.0)
    out_t = extract(v_t)
    assert isinstance(out_t, vector.backends.object.VectorObject4D)
    assert out_t.t == pytest.approx(5.0)
    assert out_t.tau == pytest.approx(v_t[0, 0].tau)

    v_tau = vector.zip({"x": [[1.0]], "y": [[2.0]], "z": [[3.0]]}, tau=2.5)
    out_tau = extract(v_tau)
    assert isinstance(out_tau, vector.backends.object.VectorObject4D)
    assert out_tau.tau == pytest.approx(2.5)
    assert out_tau.t == pytest.approx(v_tau[0, 0].t)
