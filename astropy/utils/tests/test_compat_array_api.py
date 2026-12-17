# Licensed under a 3-clause BSD style license - see LICENSE.rst

import array_api_compat
import numpy as np
import pytest
from array_api_compat import numpy as numpy_namespace

from astropy.utils.compat.array_api import (
    array_namespace,
    copy_array,
    default_floating_dtype,
)
from astropy.utils.compat.optional_deps import HAS_ARRAY_API_STRICT


@pytest.mark.parametrize(
    "values",
    [
        pytest.param((np.ones(2),), id="array"),
        pytest.param((np.float64(1.0),), id="numpy-scalar"),
        pytest.param((1.0,), id="python-scalar"),
        pytest.param(([1.0, 2.0],), id="list"),
        pytest.param((None,), id="none"),
        pytest.param((), id="no-values"),
        pytest.param((1.0, np.ones(2), None), id="mixed"),
    ],
)
def test_numpy(values):
    assert array_namespace(*values) is numpy_namespace


@pytest.mark.parametrize(
    "value",
    [
        np.ones(2),
        np.ones(2, dtype=int),
        np.ones(2, dtype=bool),
        np.ones(2, dtype=complex),
        np.array(1.0),
        np.zeros(2, dtype=[("a", "f8"), ("b", "i4")]),
        np.ma.masked_array([1.0, 2.0], mask=[True, False]),
    ],
)
def test_single_numpy_arrays(value):
    # The same namespace as array_api_compat gives.
    assert array_namespace(value) is array_api_compat.array_namespace(value)


def test_jax_float0_arrays():
    # numpy arrays with the float0 dtype of JAX have the JAX namespace.
    jax = pytest.importorskip("jax")
    value = np.zeros(2, dtype=jax.dtypes.float0)

    assert array_namespace(value) is jax.numpy


@pytest.mark.skipif(not HAS_ARRAY_API_STRICT, reason="tests array_api_strict")
def test_array_api_strict():
    import array_api_strict as xp

    x = xp.asarray([1.0, 2.0])
    assert array_namespace(x) is xp
    assert array_namespace(x, 2.0, None) is xp

    with pytest.raises(TypeError):
        array_namespace(x, np.ones(2))


def test_copy_array_numpy_subclass():
    a = np.ma.masked_array([1.0, 2.0], mask=[True, False])
    a_copy = copy_array(a)

    assert type(a_copy) is np.ma.MaskedArray
    assert a_copy.mask.tolist() == [True, False]
    assert not np.may_share_memory(a_copy, a)


@pytest.mark.skipif(not HAS_ARRAY_API_STRICT, reason="tests array_api_strict")
def test_copy_array_array_api_strict():
    import array_api_strict as xp

    x = xp.asarray([1.0, 2.0])
    x_copy = copy_array(x)

    assert type(x_copy) is type(x)
    assert xp.all(x_copy == x)
    assert x_copy is not x


def test_default_floating_dtype():
    assert default_floating_dtype(numpy_namespace) == np.float64


@pytest.mark.skipif(not HAS_ARRAY_API_STRICT, reason="tests array_api_strict")
def test_default_floating_dtype_array_api_strict():
    import array_api_strict as xp

    assert default_floating_dtype(xp) == xp.float64
    assert default_floating_dtype(xp, device=xp.asarray(1.0).device) == xp.float64


def test_default_floating_dtype_without_info():
    class Namespace:
        float64 = np.float64

    assert default_floating_dtype(Namespace()) is np.float64
