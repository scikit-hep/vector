# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.

from __future__ import annotations

import pytest

import vector

dak = pytest.importorskip("dask_awkward")
ak = pytest.importorskip("awkward")


def test_constructor():
    x = dak.from_awkward(
        ak.Array([{"x": 1, "y": 2}, {"x": 1.1, "y": 2.2}]), npartitions=1
    )
    vec = vector.Array(x)

    assert isinstance(vec, dak.Array)
    assert isinstance(vec.compute(), vector.backends.awkward.VectorAwkward2D)
    assert ak.all(vec.x.compute() == ak.Array([1, 1.1]))
    assert ak.all(vec.y.compute() == ak.Array([2, 2.2]))


def test_necessary_columns():
    vec = vector.Array([[{"pt": 1, "phi": 2}], [], [{"pt": 3, "phi": 4}]])
    dak_vec = dak.from_awkward(vec, npartitions=1)

    cols = next(iter(dak.report_necessary_columns(dak_vec).values()))

    # this may seem weird at first: why would one need "phi" and "rho", if one asked for "pt"?
    # the reason is that vector will build internally a class with "phi" and "rho",
    # see: https://github.com/scikit-hep/vector/blob/608da2d55a74eed25635fd408d1075b568773c99/src/vector/backends/awkward.py#L166-L167
    # So, even if one asks for "pt", "phi" and "rho" are as well in order to build the vector class in the first place.
    # (the same argument holds true for all other vector classes)
    assert cols == frozenset({"phi", "rho"})


def test_fixed_mass():
    raw = ak.zip(
        {
            "extra": [[1, 2], []],
            "pt": [[10.0, 20.0], []],
            "phi": [[0.1, 0.2], []],
            "eta": [[0.5, -0.5], []],
        },
        with_name="Momentum4D",
        parameters={"mass": 0.105},
    )
    dak_vec = vector.Array(dak.from_awkward(raw, npartitions=1))
    assert isinstance(dak_vec, dak.Array)
    assert isinstance(dak_vec._meta, vector.backends.awkward.MomentumArray4D)
    assert dak_vec.mass.compute().tolist() == [[0.105, 0.105], []]
    assert ak.all(ak.isclose(dak_vec.E.compute(), vector.Array(raw).E))

    cols = next(iter(dak.report_necessary_columns(dak_vec.E).values()))
    assert cols == frozenset({"eta", "phi", "pt"})

    plain = dak.from_awkward(
        ak.zip({"pt": [[10.0]], "phi": [[0.1]], "eta": [[0.5]]}), npartitions=1
    )
    zipped = vector.zip(
        {"pt": plain["pt"], "phi": plain["phi"], "eta": plain["eta"]}, mass=0.105
    )
    assert isinstance(zipped._meta, vector.backends.awkward.MomentumArray4D)
    assert zipped.mass.compute().tolist() == [[0.105]]
    assert zipped.rotateZ(0.1).compute().layout.purelist_parameter("tau") == 0.105
