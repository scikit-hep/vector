# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

from __future__ import annotations

import numpy as np
import pytest

import vector

ak = pytest.importorskip("awkward")

pytestmark = pytest.mark.awkward


def _assert_close(actual, expected):
    expected_ak = ak.Array(expected) if not isinstance(expected, ak.Array) else expected
    assert ak.num(actual).tolist() == ak.num(expected_ak).tolist()
    assert ak.is_none(actual).tolist() == ak.is_none(expected_ak).tolist()
    assert ak.all(ak.isclose(actual, expected_ak))


@pytest.mark.parametrize("kw", ["tau", "M", "m", "mass"])
def test_zip_and_array_fixed_tau_aliases(kw):
    pt = [[10.0, 20.0], []]
    eta = [[0.5, -0.5], []]
    phi = [[0.1, 0.2], []]
    val = 0.105

    fixed = vector.zip({"pt": pt, "phi": phi, "eta": eta}, **{kw: val})
    materialized = vector.zip(
        {"pt": pt, "phi": phi, "eta": eta, kw: ak.full_like(ak.Array(pt), val)}
    )

    assert isinstance(fixed, vector.backends.awkward.MomentumArray4D)
    assert fixed.fields == ["rho", "phi", "eta"]
    assert fixed.layout.purelist_parameter("tau") == val
    assert fixed.mass.tolist() == [[val, val], []]
    assert fixed.tau.tolist() == [[val, val], []]
    _assert_close(fixed.tau2, materialized.tau2)
    _assert_close(fixed.E, materialized.E)
    _assert_close(fixed.E2, materialized.E2)
    _assert_close(fixed.Et, materialized.Et)
    _assert_close(fixed.Mt, materialized.Mt)
    _assert_close(fixed.beta, materialized.beta)
    _assert_close(fixed.gamma, materialized.gamma)
    _assert_close(fixed.rapidity, materialized.rapidity)
    assert fixed.is_timelike().tolist() == materialized.is_timelike().tolist()
    assert fixed.is_spacelike().tolist() == materialized.is_spacelike().tolist()
    assert fixed.is_lightlike().tolist() == materialized.is_lightlike().tolist()
    assert abs(fixed).tolist() == [[val, val], []]
    _assert_close(fixed**2, materialized**2)

    from_arr = vector.Array(
        [
            [
                {"pt": 10.0, "phi": 0.1, "eta": 0.5},
                {"pt": 20.0, "phi": 0.2, "eta": -0.5},
            ],
            [],
        ],
        **{kw: val},
    )
    assert isinstance(from_arr, vector.backends.awkward.MomentumArray4D)
    assert from_arr.fields == ["rho", "phi", "eta"]
    _assert_close(from_arr.E, materialized.E)
    assert from_arr.mass.tolist() == [[val, val], []]


@pytest.mark.parametrize("kw", ["t", "E", "e", "energy"])
def test_fixed_energy_aliases(kw):
    px = [[3.0, 0.0], [1.0]]
    py = [[4.0, 0.0], [2.0]]
    pz = [[0.0, 5.0], [2.0]]
    val = 10.0

    fixed = vector.zip({"px": px, "py": py, "pz": pz}, **{kw: val})
    materialized = vector.zip(
        {"px": px, "py": py, "pz": pz, kw: ak.full_like(ak.Array(px), val)}
    )

    assert isinstance(fixed, vector.backends.awkward.MomentumArray4D)
    assert fixed.fields == ["x", "y", "z"]
    assert fixed.E.tolist() == [[val, val], [val]]
    assert fixed.t.tolist() == [[val, val], [val]]
    _assert_close(fixed.mass, materialized.mass)
    _assert_close(fixed.t2, materialized.t2)


def test_generic_vector4d_fixed_parameters():
    v_t = vector.zip({"x": [[1.0, 2.0]], "y": [[2.0, 3.0]], "z": [[3.0, 4.0]]}, t=10.0)
    v_tau = vector.zip({"rho": [3.0], "phi": [0.2], "theta": [1.0]}, tau=2.5)

    assert type(v_t) is vector.backends.awkward.VectorArray4D
    assert type(v_tau) is vector.backends.awkward.VectorArray4D
    assert v_t.t.tolist() == [[10.0, 10.0]]
    assert v_tau.tau.tolist() == [2.5]
    _assert_close(
        v_t.tau,
        [
            [
                np.sqrt(10.0**2 - (1.0**2 + 2.0**2 + 3.0**2)),
                np.sqrt(10.0**2 - (2.0**2 + 3.0**2 + 4.0**2)),
            ]
        ],
    )


def test_raw_awkward_zip_and_vector_array_roundtrip():
    raw = ak.zip(
        {"pt": [[10.0, 20.0], []], "eta": [[0.5, -0.5], []], "phi": [[0.1, 0.2], []]},
        with_name="Momentum4D",
        parameters={"mass": 0.105},
        behavior=vector.backends.awkward.behavior,
    )
    assert isinstance(raw, vector.backends.awkward.MomentumArray4D)
    assert raw.fields == ["pt", "eta", "phi"]
    assert raw.mass.tolist() == [[0.105, 0.105], []]

    wrapped = vector.Array(raw)
    assert isinstance(wrapped, vector.backends.awkward.MomentumArray4D)
    assert wrapped.fields == ["rho", "phi", "eta"]
    assert wrapped.mass.tolist() == [[0.105, 0.105], []]
    _assert_close(wrapped.E, raw.E)


def test_record_access_and_rotations():
    mu = vector.zip(
        {
            "extra": [[42, 43], []],
            "pt": [[10.0, 20.0], []],
            "phi": [[0.1, 0.2], []],
            "eta": [[0.5, -0.5], []],
        },
        mass=0.105,
    )

    rec = mu[0, 0]
    assert isinstance(rec, vector.backends.awkward.MomentumRecord4D)
    assert isinstance(rec.mass, float)
    assert rec.mass == 0.105
    assert rec.energy == pytest.approx(mu.E[0, 0])
    assert isinstance(rec.temporal, vector.backends.awkward.TemporalAwkwardTau)

    rot_z = mu.rotateZ(0.25)
    assert isinstance(rot_z, vector.backends.awkward.MomentumArray4D)
    assert rot_z.fields == ["rho", "phi", "eta", "extra"]
    assert rot_z.layout.purelist_parameter("tau") == 0.105
    assert rot_z.mass.tolist() == [[0.105, 0.105], []]
    _assert_close(rot_z.E, mu.E)

    rot_x = mu.rotateX(0.3)
    assert isinstance(rot_x, vector.backends.awkward.MomentumArray4D)
    assert rot_x.fields == ["x", "y", "z", "extra"]
    assert rot_x.layout.purelist_parameter("tau") == 0.105
    _assert_close(rot_x.E, mu.E)

    rot_y = mu.rotateY(-0.2)
    assert isinstance(rot_y, vector.backends.awkward.MomentumArray4D)
    assert rot_y.layout.purelist_parameter("tau") == 0.105

    rot_euler = mu.rotate_euler(0.1, 0.2, 0.3)
    assert isinstance(rot_euler, vector.backends.awkward.MomentumArray4D)
    assert rot_euler.layout.purelist_parameter("tau") == 0.105

    rec_rot = rec.rotateZ(0.25)
    assert isinstance(rec_rot, vector.backends.awkward.MomentumRecord4D)
    assert rec_rot.mass == 0.105
    assert rec_rot.energy == pytest.approx(rec.energy)


def test_projections_drop_temporal_parameter():
    mu = vector.zip(
        {"pt": [[10.0, 20.0], []], "phi": [[0.1, 0.2], []], "eta": [[0.5, -0.5], []]},
        mass=0.105,
    )
    for projected, cls in (
        (mu.to_3D(), vector.backends.awkward.MomentumArray3D),
        (mu.to_Vector3D(), vector.backends.awkward.MomentumArray3D),
        (mu.to_xyz(), vector.backends.awkward.MomentumArray3D),
        (mu.to_rhophieta(), vector.backends.awkward.MomentumArray3D),
        (mu.to_beta3(), vector.backends.awkward.MomentumArray3D),
        (mu.to_2D(), vector.backends.awkward.MomentumArray2D),
        (mu.to_Vector2D(), vector.backends.awkward.MomentumArray2D),
        (mu.to_xy(), vector.backends.awkward.MomentumArray2D),
        (mu.to_rhophi(), vector.backends.awkward.MomentumArray2D),
    ):
        assert isinstance(projected, cls)
        assert projected.layout.purelist_parameter("tau") is None


def test_materializing_operations_and_arithmetic():
    mu = vector.zip(
        {"pt": [[10.0, 20.0], []], "phi": [[0.1, 0.2], []], "eta": [[0.5, -0.5], []]},
        mass=0.105,
    )
    mat = vector.zip(
        {
            "pt": [[10.0, 20.0], []],
            "phi": [[0.1, 0.2], []],
            "eta": [[0.5, -0.5], []],
            "mass": [[0.105, 0.105], []],
        }
    )

    scaled = mu.scale(2)
    assert "tau" in scaled.fields
    assert scaled.layout.purelist_parameter("tau") is None
    _assert_close(scaled.mass, mat.scale(2).mass)
    _assert_close(scaled.E, mat.scale(2).E)

    xyzt = mu.to_xyzt()
    assert xyzt.fields == ["x", "y", "z", "t"]
    assert xyzt.layout.purelist_parameter("tau") is None
    _assert_close(xyzt.E, mat.E)

    boosted = mu.boostZ(0.2)
    assert "tau" in boosted.fields
    _assert_close(boosted.mass, mat.boostZ(0.2).mass)

    added = mu + mu
    _assert_close(added.mass, (mat + mat).mass)
    assert ak.sum(mu, axis=1).mass.tolist() == pytest.approx(
        ak.sum(mat, axis=1).mass.tolist()
    )
    _assert_close(mu.dot(mu), mat.dot(mat))


def test_structural_layouts_and_serialization():
    mu = vector.zip(
        {"pt": [[10.0, 20.0], []], "phi": [[0.1, 0.2], []], "eta": [[0.5, -0.5], []]},
        mass=0.105,
    )

    selected = mu[mu.mass > 0]
    _assert_close(selected.E, mu.E)

    masked = mu.mask[[True, False]]
    assert masked.mass.tolist() == [[0.105, 0.105], None]
    _assert_close(masked.E, ak.mask(mu.E, [True, False]))

    pairs = ak.combinations(mu, 2, fields=["u", "v"])
    assert pairs.u.mass.tolist() == [[0.105], []]
    dimuon = pairs.u + pairs.v
    mat_pairs = ak.combinations(
        vector.zip(
            {
                "pt": [[10.0, 20.0], []],
                "phi": [[0.1, 0.2], []],
                "eta": [[0.5, -0.5], []],
                "mass": [[0.105, 0.105], []],
            }
        ),
        2,
        fields=["u", "v"],
    )
    _assert_close(dimuon.mass, (mat_pairs.u + mat_pairs.v).mass)

    empty = vector.zip(
        {
            "pt": np.array([], dtype=float),
            "phi": np.array([], dtype=float),
            "eta": np.array([], dtype=float),
        },
        mass=0.105,
    )
    assert str(empty.mass.type) == "0 * float64"
    assert str(empty.tau2.type) == "0 * float64"
    assert str(empty.E.type) == "0 * float64"
    assert isinstance(empty.rotateZ(0.1), vector.backends.awkward.MomentumArray4D)

    form, length, container = ak.to_buffers(mu)
    rebuilt = ak.from_buffers(
        form, length, container, behavior=vector.backends.awkward.behavior
    )
    assert isinstance(rebuilt, vector.backends.awkward.MomentumArray4D)
    assert rebuilt.mass.tolist() == [[0.105, 0.105], []]


@pytest.mark.parametrize("backend", ["cpu", "typetracer"])
def test_typetracer_fixed_mass(backend):
    base = ak.to_backend(
        ak.Array(
            {
                "pt": [[10.0, 20.0], []],
                "phi": [[0.1, 0.2], []],
                "eta": [[0.5, -0.5], []],
            }
        ),
        backend,
    )
    mu = vector.zip(
        {"pt": base["pt"], "phi": base["phi"], "eta": base["eta"]},
        mass=0.105,
    )
    assert isinstance(mu.mass, ak.Array)
    assert isinstance(mu.tau2, ak.Array)
    assert isinstance(mu.E, ak.Array)
    assert isinstance(mu.is_timelike(), ak.Array)
    assert isinstance(mu.rotateZ(0.1), vector.backends.awkward.MomentumArray4D)
    assert isinstance(mu.scale(2.0), vector.backends.awkward.MomentumArray4D)
    assert isinstance(mu.to_xyzt(), vector.backends.awkward.MomentumArray4D)
    assert isinstance(mu.to_3D(), vector.backends.awkward.MomentumArray3D)
    if backend != "typetracer":
        assert mu.mass.tolist() == [[0.105, 0.105], []]
        _assert_close(mu.tau2, [[0.105**2, 0.105**2], []])


def test_concat_and_where_same_vs_differing_parameters():
    mu1 = vector.zip({"pt": [[10.0]], "phi": [[0.1]], "eta": [[0.5]]}, mass=0.105)
    mu2 = vector.zip({"pt": [[20.0]], "phi": [[0.2]], "eta": [[-0.5]]}, m=0.105)
    pi = vector.zip({"pt": [[15.0]], "phi": [[0.0]], "eta": [[0.0]]}, mass=0.13957)

    combined = ak.concatenate([mu1, mu2])
    assert isinstance(combined, vector.backends.awkward.MomentumArray4D)
    assert combined.mass.tolist() == [[0.105], [0.105]]

    selected = ak.where(ak.Array([[True]]), mu1, mu2)
    assert isinstance(selected, vector.backends.awkward.MomentumArray4D)
    assert selected.mass.tolist() == [[0.105]]

    with pytest.raises(TypeError, match="coordinates of a 3D vector"):
        ak.concatenate([mu1, pi])

    with pytest.raises(TypeError, match="coordinates of a 3D vector"):
        ak.where(ak.Array([[True]]), mu1, pi)


def test_fixed_mass_validation_errors():
    with pytest.raises(TypeError, match="real scalar number"):
        vector.zip({"pt": [1.0], "phi": [0.0], "eta": [0.0]}, mass=[0.1])

    with pytest.raises(TypeError, match="real scalar number"):
        vector.zip({"pt": [1.0], "phi": [0.0], "eta": [0.0]}, mass=True)

    with pytest.raises(TypeError, match="real scalar number"):
        vector.Array([{"pt": 1.0, "phi": 0.0, "eta": 0.0}], mass=np.array([0.1]))

    with pytest.raises(TypeError, match="unrecognized combination of coordinates"):
        vector.zip({"pt": [1.0], "phi": [0.0]}, mass=0.1)

    with pytest.raises(TypeError, match="duplicate coordinates"):
        vector.zip({"pt": [1.0], "phi": [0.0], "eta": [0.0], "mass": [0.1]}, mass=0.1)

    with pytest.raises(TypeError, match="specify t= or tau="):
        vector.zip({"pt": [1.0], "phi": [0.0], "eta": [0.0], "E": [10.0]}, mass=0.1)

    with pytest.raises(TypeError, match="specify t= or tau="):
        vector.zip({"pt": [1.0], "phi": [0.0], "eta": [0.0]}, E=10.0, mass=0.1)

    with pytest.raises(TypeError, match="real scalar number"):
        ak.zip(
            {"pt": [1.0], "phi": [0.0], "eta": [0.0]},
            with_name="Momentum4D",
            parameters={"mass": [0.1]},
            behavior=vector.backends.awkward.behavior,
        )

    with pytest.raises(TypeError, match="momentum-aliases are not allowed"):
        ak.zip(
            {"x": [1.0], "y": [0.0], "z": [0.0]},
            with_name="Vector4D",
            parameters={"mass": 0.1},
            behavior=vector.backends.awkward.behavior,
        )

    mu = vector.zip({"pt": [1.0], "phi": [0.0], "eta": [0.0]}, mass=0.105)
    with pytest.raises(TypeError, match="specify t= or tau="):
        mu["E"] = [2.0]

    stripped = ak.without_parameters(mu)
    with pytest.raises(ValueError, match="scalar record parameters"):
        vector.backends.awkward.TemporalAwkward.from_momentum_fields(stripped)
