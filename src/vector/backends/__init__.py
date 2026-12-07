# Copyright (c) 2019, Saransh Chopra, Henry Schreiner, Eduardo Rodrigues, Jonas Eschle, and Jim Pivarski.
#
# Distributed under the 3-clause BSD license, see accompanying file LICENSE
# or https://github.com/scikit-hep/vector for details.
"""
Vector comes loaded with 3 + 2 backends; a pure Python object backend, a NumPy backend, an Awkward
Array backend, an Object-Numba, and an Awkward-Numba backend to leverage JIT (Just In Time) compiled
calculations on vectors. Other potential future vanilla backends include Tensorflow and JAX, and
other possible future Numba-backends include Numba-NumPy.
"""

from __future__ import annotations

__lazy_modules__ = {"importlib", "typing"}

import importlib
import typing

_SUBMODULES = frozenset(
    {
        "_numba",
        "_numba_object",
        "awkward",
        "awkward_constructors",
        "numba_numpy",
        "numpy",
        "object",
        "sympy",
    }
)


def __getattr__(name: str) -> typing.Any:
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
