# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Tests of the Array API quantity and its namespace, for all back-ends."""

import collections.abc
import copy
import pickle
import types
from typing import Annotated

import array_api_compat
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astropy import constants as const
from astropy import units as u
from astropy.table import Column
from astropy.units import Quantity
from astropy.units.quantity_helper import array_methods, rules
from astropy.units.quantity_helper.array_methods import ArrayMethodsMixin
from astropy.units.quantity_helper.namespace import (
    QuantityNamespace,
    _numpy_scalar_as_python,
    namespace_for,
    units_namespace,
)
from astropy.units.quantity_helper.numpy_compat import NumpyCompatMixin
from astropy.units.quantity_helper.rules import PASSTHROUGH
from astropy.utils.compat.array_api import array_namespace
from astropy.utils.compat.optional_deps import HAS_ARRAY_API_STRICT
from astropy.utils.masked import Masked


@pytest.fixture
def ns(xp):
    return units_namespace(xp)


def to_numpy(x):
    """A plain array as a numpy array."""
    # Quantities would be unwrapped, hiding results that should be plain.
    assert not isinstance(x, Quantity), "expected a plain array"

    return np.from_dlpack(x) if hasattr(x, "__dlpack__") else np.asarray(x)


def q(xp, value, unit):
    return Quantity(xp.asarray(value, dtype=xp.float64), unit)


def assert_quantity(result, value, unit, xp):
    assert isinstance(result, Quantity)
    assert result.unit == unit
    assert array_api_compat.array_namespace(result.value) is (
        array_api_compat.array_namespace(xp.asarray(0.0))
    )

    assert_allclose(to_numpy(result.value), value)


class MyQuantity(Quantity):
    __slots__ = ()


class Length(Quantity):
    """A quantity that only holds lengths."""

    def __quantity_subclass__(self, unit):
        if unit.physical_type == "length":
            return type(self), True

        return Quantity, False

    def _set_unit(self, unit):
        if unit.physical_type != "length":
            raise u.UnitTypeError("Length instances require units of length")

        super()._set_unit(unit)


class Height(Length):
    """A length with its values in other units as attributes."""

    _include_easy_conversion_members = True


class Position(Quantity):
    """A quantity whose arithmetic gives plain quantities."""

    def _arithmetic_result(self, function, result):
        return Quantity._new(result.value, result.unit)


class Tagged(Quantity):
    """A quantity with an attribute."""

    def __init__(self, value, unit=None, *, tag=None):
        super().__init__(value, unit)
        self.tag = tag

    def _copy_metadata(self, source):
        self.tag = getattr(source, "tag", None)


class TestConstruction:
    def test_python_values_are_numpy(self):
        result = Quantity([1, 2], u.m)

        assert isinstance(result.value, np.ndarray)
        assert result.dtype == np.float64  # integers become floating point
        assert result.unit is u.m

    def test_explicit_dtype_is_kept(self):
        assert Quantity([1, 2], u.m, dtype=np.int32).dtype == np.int32

    def test_dtype_none_keeps_integers(self):
        assert Quantity([1, 2], u.m, dtype=None).dtype == np.int64

    def test_booleans_are_kept(self):
        assert Quantity([True, False]).dtype == bool

    def test_integer_conversion_configuration(self):
        with u.preserve_dtype_by_default():
            assert Quantity([1, 2], u.m).dtype == np.int64
            assert Quantity([1, 2], u.m, dtype=np.inexact).dtype == np.float64

    def test_scalar_is_0d_array(self):
        result = Quantity(1.5, u.s)

        assert isinstance(result.value, np.ndarray)
        assert result.shape == ()

    def test_default_unit(self):
        assert Quantity(1.0).unit is u.dimensionless_unscaled

    def test_unit_string(self):
        assert Quantity(1.0, "km/s").unit == u.km / u.s

    def test_from_quantity(self):
        km = Quantity([1.0], u.km)

        assert Quantity(km).unit is u.km
        assert_array_equal(Quantity(km, u.m).value, [1000.0])

    def test_from_strings(self):
        result = Quantity("1.5 m")

        assert result.unit is u.m
        assert result.value == 1.5

        result = Quantity("[1, 2] cm", u.m)

        assert result.unit is u.m
        assert_allclose(result.value, [0.01, 0.02])

        assert Quantity("3").unit is u.dimensionless_unscaled

    def test_unparsable_string(self):
        with pytest.raises(TypeError, match="It does not start with a number"):
            Quantity("m")

        # Errors in the unit are passed on.
        with pytest.raises(ValueError, match="did not parse as unit"):
            Quantity("1 nonsense")

    def test_objects_with_a_unit(self):
        result = Quantity(Column([1.0, 2.0], unit=u.km), u.m)

        assert type(result.value) is np.ndarray
        assert result.unit is u.m
        assert_array_equal(result.value, [1000.0, 2000.0])

        # Columns without a unit are dimensionless.
        assert Quantity(Column([1.0, 2.0])).unit is u.dimensionless_unscaled

        # Scalars keep an array value.
        assert type(Quantity(1.0 * u.km, u.m).value) is np.ndarray

    def test_unparsable_unit_attribute(self):
        with pytest.raises(TypeError, match="could not be parsed as an astropy Unit"):
            Quantity(types.SimpleNamespace(unit=object()))

    def test_list_of_numpy_quantities(self):
        # The elements are converted to the unit of the first one.
        result = Quantity([1.0 * u.m, 2.0 * u.cm])

        assert result.unit is u.m
        assert_array_equal(result.value, [1.0, 0.02])

        result = Quantity((1.0 * u.m, 2.0 * u.cm), u.km)

        assert result.unit is u.km
        assert_allclose(result.value, [0.001, 0.00002])

        result = Quantity([[1.0, 2.0] * u.m, [3.0, 4.0] * u.cm])

        assert result.unit is u.m
        assert_allclose(result.value, [[1.0, 2.0], [0.03, 0.04]])

        with pytest.raises(u.UnitConversionError):
            Quantity([1.0 * u.m, 2.0 * u.s])

    def test_copy(self):
        value = np.array([1.0, 2.0])

        assert Quantity(value, u.m).value is not value

        result = Quantity(value, u.m, copy=None)

        assert np.shares_memory(result.value, value)

    def test_copy_false_copies_where_needed(self):
        value = np.array([1.0, 2.0])

        assert np.shares_memory(Quantity(value, u.m, copy=False).value, value)

        # Integers become floating point, which needs a copy.
        assert Quantity(np.array([1, 2]), u.m, copy=False).dtype == np.float64

    def test_subok_has_no_effect(self):
        result = Quantity([1.0, 2.0], u.m, subok=True)

        assert type(result) is Quantity
        assert result.unit is u.m

    def test_function_units(self, xp):
        # Function units with a dimensionless physical unit become the
        # function unit.
        result = Quantity(xp.asarray([1.0, 2.0]), u.MagUnit())

        assert type(result) is Quantity
        assert result.unit is u.mag
        assert_quantity(result, [1.0, 2.0], u.mag, xp)

        result = Quantity(u.Magnitude(1.0))

        assert type(result) is Quantity
        assert result.unit is u.mag

        result = Quantity(xp.asarray(1.0), u.dex)

        assert result.unit is u.dex

    def test_function_units_with_physical_unit(self, xp):
        with pytest.raises(u.UnitTypeError, match="require normal units"):
            Quantity(xp.asarray(1.0), u.dex(u.cm / u.s**2))

        with pytest.raises(u.UnitTypeError, match="require normal units"):
            Quantity(xp.asarray(1.0), "mag(ct)")

        with pytest.raises(u.UnitTypeError, match="require normal units"):
            Quantity(u.Dex(1.0, u.dex(u.cm / u.s**2)))

    def test_structured_units_need_structured_arrays(self, xp):
        # Only numpy has structured dtypes.
        with pytest.raises(ValueError):
            Quantity(xp.asarray([1.0, 2.0]), u.Unit("(m, s)"))

    def test_list_of_quantities(self, xp):
        result = Quantity([q(xp, 1.0, u.m), q(xp, 2.0, u.cm)])

        assert_quantity(result, [1.0, 0.02], u.m, xp)

        result = Quantity([q(xp, [1.0, 2.0], u.m), q(xp, [3.0, 4.0], u.cm)], u.cm)

        assert_quantity(result, [[100.0, 200.0], [3.0, 4.0]], u.cm, xp)

    def test_array_backends(self, xp):
        value = xp.asarray([1, 2])
        result = Quantity(value, u.m)

        assert_quantity(result, [1.0, 2.0], u.m, xp)
        assert xp.isdtype(result.dtype, "real floating")

    def test_subclass(self, xp):
        a = MyQuantity(xp.asarray([[1.0, 2.0]]), u.m)

        for result in (a[0, 1], a.T, a.to_device(a.device), a.to(u.cm), a.decompose()):
            assert type(result) is MyQuantity

        ns = a.__array_namespace__()
        assert type(ns.negative(a)) is MyQuantity
        assert type(ns.multiply(2.0, a)) is MyQuantity
        assert type(2.0 * a) is MyQuantity
        assert type(a + a) is MyQuantity
        assert type(u.s / a) is MyQuantity


class TestAttributes:
    def test_array_attributes(self, xp):
        a = q(xp, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], u.m)
        assert a.shape == (2, 3)
        assert a.ndim == 2
        assert a.size == 6
        assert a.dtype == xp.float64
        assert a.device == array_api_compat.device(a.value)
        value = to_numpy(a.value)
        assert_quantity(a.T, value.T, u.m, xp)
        assert_quantity(a.to_device(a.device), value, u.m, xp)
        assert_quantity(a.mT, value.T, u.m, xp)

    def test_isscalar(self, xp):
        assert q(xp, 1.0, u.m).isscalar
        assert not q(xp, [1.0], u.m).isscalar

    def test_value_and_unit_are_read_only(self):
        a = Quantity(1.0, u.m)
        with pytest.raises(AttributeError):
            a.unit = u.s
        with pytest.raises(AttributeError):
            a.value = np.array(2.0)

    def test_indexing_and_iteration(self, xp):
        a = q(xp, [1.0, 2.0, 3.0], u.m)
        assert_quantity(a[1], 2.0, u.m, xp)
        assert_quantity(a[1:], [2.0, 3.0], u.m, xp)
        assert len(a) == 3
        assert [float(to_numpy(x.value)) for x in a] == [1.0, 2.0, 3.0]
        with pytest.raises(TypeError, match="no len"):
            len(a[0])
        with pytest.raises(TypeError, match="not iterable"):
            iter(a[0])

    def test_contains(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)
        assert isinstance(a, collections.abc.Collection)
        assert 2.0 * u.m in a
        assert 300.0 * u.cm in a
        assert 5.0 * u.m not in a
        assert 2.0 * u.s not in a
        assert 2.0 not in a

    def test_numpy_scalars_become_0d_arrays(self):
        a = Quantity([1.0, 2.0], u.m)
        assert type(a[0].value) is np.ndarray
        b = Quantity(1.0, u.m)
        assert type(b.__array_namespace__().add(b, b).value) is np.ndarray

    @pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
    def test_pickle(self, protocol):
        a = Quantity([1.0, 2.0], u.m)
        a.info.name = "a"
        result = pickle.loads(pickle.dumps(a, protocol=protocol))
        assert type(result) is Quantity
        assert result.unit == u.m
        assert result.info.name == "a"
        assert_array_equal(result.value, a.value)


class TestDisplay:
    def test_repr(self):
        assert repr(Quantity([1.0, 2.3], u.m)) == "<Quantity [1. , 2.3] m>"
        assert repr(Quantity(1.0)) == "<Quantity 1.>"

    def test_str(self):
        assert str(Quantity(1.5, u.m)) == "1.5 m"
        assert str(Quantity(1.5)) == "1.5"

    def test_to_string(self):
        a = Quantity([1.0, 2.5], u.m)

        assert a.to_string() == "[1.  2.5] m"
        assert a.to_string(unit=u.cm) == "[100. 250.] cm"
        assert a.to_string(precision=2) == "[1.00 2.50] m"
        assert a.to_string(format="latex") == r"$[1,~2.5] \; \mathrm{m}$"
        assert Quantity(1.5, u.deg).to_string(format="latex") == (
            r"$1.5\mathrm{{}^{\circ}}$"
        )
        assert Quantity(1 + 2j, u.m).to_string(format="latex") == (
            r"$(1+2i) \; \mathrm{m}$"
        )

        with pytest.raises(ValueError, match="Unknown format"):
            a.to_string(format="nonsense")

    def test_formatting_any_array_library(self, xp):
        assert q(xp, [1.0, 2.5], u.m).to_string(precision=2) == "[1.00 2.50] m"

    def test_repr_latex(self):
        assert Quantity(1.5, u.m)._repr_latex_() == r"$1.5 \; \mathrm{m}$"

    def test_format(self):
        assert format(Quantity(1.3, u.m), ".1f") == "1.3 m"
        assert format(Quantity(3.14), ".2f") == "3.14"
        assert f"{Quantity(1.3, u.m):cds}" == "1.3 m"
        assert f"{Quantity(1.3, u.m):latex}" == r"$1.3 \; \mathrm{m}$"

    def test_round(self):
        result = round(Quantity(1.26, u.m), 1)

        assert result.unit is u.m
        assert result.value == 1.3
        assert round(Quantity(1.6, u.m)).value == 2.0


def test_class_defines_only_the_standard_and_units():
    # The class itself defines the names of the Array API standard and of the
    # units API. The mixins define the rest.
    array_api_strict = pytest.importorskip("array_api_strict")
    standard = set(dir(type(array_api_strict.asarray(0.0))))
    defined = {
        name
        for name in vars(Quantity)
        if not name.startswith("_") or name.endswith("__")
    }
    # Python sets these, for __slots__ and for pickling.
    defined -= {"__dict__", "__slotnames__"}

    assert defined - standard == {
        "__class_getitem__",
        "__getattr__",
        "__jax_array__",
        "__quantity_subclass__",
        "cgs",
        "decompose",
        "info",
        "isscalar",
        "si",
        "to",
        "to_string",
        "to_value",
        "unit",
        "value",
    }
    # array-api-strict arrays have these two. The standard does not define them.
    assert "__array__" not in defined
    assert "__iter__" not in defined


def test_numpy_compat_only_adds_numpy_arguments():
    # The methods of ArrayMethodsMixin work for every array library.
    # NumpyCompatMixin adds the arguments of numpy to some of these methods.
    assert np not in vars(array_methods).values()

    numpy_methods = {
        name for name in vars(NumpyCompatMixin) if not name.startswith("__")
    }

    assert numpy_methods <= set(vars(ArrayMethodsMixin))


class TestSetitem:
    def test_numpy(self):
        a = Quantity([1.0, 2.0], u.km)
        a[0] = Quantity(500.0, u.m)

        assert_array_equal(a.value, [0.5, 2.0])

        a[1] = 0

        assert_array_equal(a.value, [0.5, 0.0])

        with pytest.raises(u.UnitConversionError):
            a[0] = 1.0

        with pytest.raises(u.UnitConversionError):
            a[0] = Quantity(1.0, u.s)

        with pytest.raises(TypeError, match="Unsupported type"):
            a[0] = object()

    def test_integer_precision(self):
        a = Quantity([1, 2], u.m, dtype=np.int64)
        a[0] = Quantity(300.0, u.cm)
        a[1] = Quantity(4, u.m, dtype=np.int64)

        assert_array_equal(a.value, [3, 4])

        with pytest.raises(TypeError, match="precision loss"):
            a[0] = Quantity(50.0, u.cm)

        assert_array_equal(a.value, [3, 4])

    def test_integer_precision_of_wider_integers(self):
        a = Quantity([1, 2], u.m, dtype=np.int8)
        a[0] = Quantity(3, u.m, dtype=np.int64)

        assert_array_equal(a.value, [3, 2])

        with pytest.raises(TypeError, match="precision loss"):
            a[0] = Quantity(300, u.m, dtype=np.int64)

        assert_array_equal(a.value, [3, 2])

    def test_numbers_that_can_have_any_unit(self):
        # As for numpy functions, numpy arrays of 0, inf or nan can be stored
        # in quantities with any unit.
        a = Quantity([1.0, 2.0, 3.0], u.m)
        a[:] = np.array([0.0, np.inf, np.nan])

        assert_array_equal(a.value, [0.0, np.inf, np.nan])

        with pytest.raises(u.UnitConversionError):
            a[:] = np.array([0.0, 1.0, 2.0])

    @pytest.mark.skipif(
        not HAS_ARRAY_API_STRICT, reason="array-api-strict not installed"
    )
    def test_other_arrays_have_no_arbitrary_unit(self):
        # Values of other array types are not inspected.
        import array_api_strict as xp

        a = q(xp, [1.0, 2.0], u.m)

        with pytest.raises(u.UnitConversionError):
            a[:] = xp.zeros(2)

    def test_mutability_follows_backend(self, xp):
        a = q(xp, [1.0, 2.0], u.km)

        if xp.__name__ == "jax.numpy":
            # JAX arrays are immutable.
            with pytest.raises(TypeError):
                a[0] = q(xp, 500.0, u.m)

            assert_quantity(a, [1.0, 2.0], u.km, xp)
        else:
            a[0] = q(xp, 500.0, u.m)

            assert_quantity(a, [0.5, 2.0], u.km, xp)

    def test_list_of_quantities(self, xp):
        if xp.__name__ == "jax.numpy":
            pytest.skip("JAX arrays are immutable.")

        a = q(xp, [5.0, 6.0, 7.0], u.m)

        a[0:2] = [q(xp, 1.0, u.m), q(xp, 2.0, u.cm)]

        assert_quantity(a, [1.0, 0.02, 7.0], u.m, xp)

    def test_augmented_assignment_rebinds(self):
        a = Quantity([1.0, 2.0], u.km)
        b = a
        a *= u.s

        assert a.unit == u.km * u.s
        assert b.unit is u.km

    def test_augmented_assignment_in_place(self, xp):
        if xp.__name__ == "jax.numpy":
            pytest.skip("JAX arrays are immutable.")

        a = q(xp, [1.0, 2.0], u.m)
        a.info.name = "x"
        b = a
        a += q(xp, [100.0, 200.0], u.cm)
        a *= 2

        assert a is b
        assert_quantity(a, [4.0, 8.0], u.m, xp)
        assert a.info.name == "x"

        c = Quantity(xp.asarray([1, 2]), u.m, dtype=None)

        # The values cannot be stored as integers.
        with pytest.raises(TypeError):
            c += q(xp, 5.0, u.mm)

    def test_augmented_assignment_of_immutable_arrays(self):
        jnp = pytest.importorskip("jax.numpy")
        a = Quantity(jnp.asarray([1.0, 2.0]), u.m)
        b = a
        a += Quantity(jnp.asarray([100.0, 200.0]), u.cm)

        assert a is not b
        assert_quantity(a, [2.0, 4.0], u.m, jnp)
        assert_quantity(b, [1.0, 2.0], u.m, jnp)

    def test_not_hashable(self):
        with pytest.raises(TypeError):
            hash(Quantity(1.0, u.m))


class TestOperators:
    def test_arithmetic(self, xp):
        a = q(xp, [1.0, 2.0], u.km)
        b = q(xp, [500.0, 1000.0], u.m)

        assert_quantity(a + b, [1.5, 3.0], u.km, xp)
        assert_quantity(b - a, [-500.0, -1000.0], u.m, xp)
        assert_quantity(a * b, [500.0, 2000.0], u.km * u.m, xp)
        assert_quantity(a / b, [0.002, 0.002], u.km / u.m, xp)
        assert_quantity(a // b, [2.0, 2.0], u.dimensionless_unscaled, xp)
        assert_quantity(a % b, [0.0, 0.0], u.km, xp)
        quotient, remainder = divmod(a, b)
        assert_quantity(quotient, [2.0, 2.0], u.dimensionless_unscaled, xp)
        assert_quantity(remainder, [0.0, 0.0], u.km, xp)
        assert_quantity(-a, [-1.0, -2.0], u.km, xp)
        assert_quantity(+a, [1.0, 2.0], u.km, xp)
        assert_quantity(abs(-a), [1.0, 2.0], u.km, xp)
        assert_quantity(a**2, [1.0, 4.0], u.km**2, xp)

        with pytest.raises(u.UnitConversionError):
            a + q(xp, 1.0, u.s)

    def test_matmul(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)
        b = q(xp, [1.0, 1.0], u.s)

        assert_quantity(a @ b, [3.0, 7.0], u.m * u.s, xp)

    @pytest.mark.parametrize(
        "name", ["__add__", "__rsub__", "__le__", "__neg__", "__abs__"]
    )
    def test_names(self, name):
        assert getattr(Quantity, name).__name__ == name

    def test_python_numbers(self, xp):
        a = q(xp, [1.0, 2.0], u.km)

        assert_quantity(2 * a, [2.0, 4.0], u.km, xp)
        assert_quantity(a / 2, [0.5, 1.0], u.km, xp)
        assert_quantity(1 / a, [1.0, 0.5], 1 / u.km, xp)
        # 0, inf and nan can have any unit; other numbers are dimensionless.
        assert_quantity(a + 0, [1.0, 2.0], u.km, xp)

        with pytest.raises(u.UnitConversionError):
            a + 1

        dimensionless = q(xp, [1.0, 2.0], u.m / u.cm)

        assert_quantity(dimensionless + 1, [101.0, 201.0], u.dimensionless_unscaled, xp)

    def test_plain_arrays(self, xp):
        a = q(xp, [1.0, 2.0], u.km)
        plain = xp.asarray([2.0, 3.0])

        assert_quantity(a * plain, [2.0, 6.0], u.km, xp)

        if xp.__name__ != "array_api_strict":
            # array-api-strict arrays raise.
            assert_quantity(plain * a, [2.0, 6.0], u.km, xp)

    def test_units(self, xp):
        a = q(xp, [1.0, 2.0], u.km)

        assert_quantity(a * u.s, [1.0, 2.0], u.km * u.s, xp)
        assert_quantity(a / u.s, [1.0, 2.0], u.km / u.s, xp)
        assert_quantity(u.s * a, [1.0, 2.0], u.s * u.km, xp)
        assert_quantity(u.s / a, [1.0, 0.5], u.s / u.km, xp)

    def test_numpy_scalars(self, xp):
        # Numpy scalar quantities (e.g. physical constants) combined with
        # quantities of any back-end give quantities of that back-end. Other
        # back-ends combine them as Python numbers, keeping their data type.
        c = Quantity(2.0, u.km)
        a = Quantity(xp.asarray([2000.0, 4000.0], dtype=xp.float32), u.m)
        dtype = xp.float64 if array_api_compat.is_numpy_namespace(xp) else xp.float32

        for result in [c * a, a * c, c / a, a / c, c + a, a - c]:
            assert result.dtype == dtype

        assert_quantity(c * a, [4000.0, 8000.0], u.km * u.m, xp)
        assert_quantity(a / c, [1000.0, 2000.0], u.m / u.km, xp)
        assert_quantity(c + a, [4.0, 6.0], u.km, xp)
        assert_array_equal(to_numpy(c < a), [False, True])
        assert_array_equal(to_numpy(c == a), [True, False])
        assert_array_equal(to_numpy(a != c), [False, True])

    def test_numpy_integer_scalars(self, xp):
        # Numpy integer scalar quantities stay numpy arrays, which numpy and
        # JAX promote with the other array, and array-api-strict rejects.
        c = Quantity(np.asarray(1000), u.km, dtype=None)
        a = Quantity(xp.asarray([1, 2], dtype=xp.int8), u.m, dtype=None)

        if array_api_compat.is_array_api_strict_namespace(xp):
            with pytest.raises(TypeError, match="Python scalars"):
                c * a
        else:
            assert_quantity(c * a, [1000, 2000], u.km * u.m, xp)

    def test_numpy_scalars_as_python(self):
        # Only numpy floating point scalars become Python numbers.
        assert type(_numpy_scalar_as_python(np.float32(2.0))) is float
        assert type(_numpy_scalar_as_python(np.asarray(1.0 + 2.0j))) is complex

        for value in [
            np.asarray(3),
            np.int8(3),
            np.asarray(True),
            np.ma.masked_array(2.0, mask=True),
            np.zeros((), dtype=[("a", "f8")]),
            np.asarray([2.0]),
        ]:
            assert _numpy_scalar_as_python(value) is value

    def test_numpy_scalar_bounds_and_choices(self, xp, ns):
        # Numpy scalar quantities as bounds of clip and choices of where.
        lo = Quantity(2.0, u.km)
        hi = Quantity(3.0, u.km)
        a = Quantity(xp.asarray([1000.0, 2500.0, 4000.0], dtype=xp.float32), u.m)
        mask = xp.asarray([True, False, True])
        dtype = xp.float64 if array_api_compat.is_numpy_namespace(xp) else xp.float32

        clipped = ns.clip(a, min=lo, max=hi)

        assert clipped.dtype == xp.float32
        assert_quantity(clipped, [2000.0, 2500.0, 3000.0], u.m, xp)

        for result in [ns.where(mask, a, lo), ns.where(mask, lo, a)]:
            assert result.dtype == dtype

        assert_quantity(ns.where(mask, a, lo), [1000.0, 2000.0, 4000.0], u.m, xp)
        assert_quantity(ns.where(mask, lo, a), [2.0, 2.5, 2.0], u.km, xp)

        if array_api_compat.is_array_api_strict_namespace(xp):
            # The standard needs at least one array.
            with pytest.raises(TypeError, match="Two scalars"):
                ns.where(mask, lo, hi)
        else:
            assert_quantity(ns.where(mask, lo, hi), [2.0, 3.0, 2.0], u.km, xp)

    def test_constants_with_a_system(self, xp, ns):
        # Constants with incompatible units across systems need a system,
        # in either order and in the functions of the namespace.
        a = q(xp, [1.0, 2.0], u.m)

        with pytest.raises(TypeError, match="physically compatible"):
            a * const.e

        with pytest.raises(TypeError, match="physically compatible"):
            const.e * a

        with pytest.raises(TypeError, match="physically compatible"):
            ns.multiply(a, const.e)

        assert_quantity(
            a * const.e.si, [1.602176634e-19, 3.204353268e-19], u.m * u.C, xp
        )

    def test_comparisons(self, xp):
        a = q(xp, [1.0, 2.0], u.km)
        b = q(xp, [1000.0, 1000.0], u.m)

        assert_array_equal(to_numpy(a == b), [True, False])
        assert_array_equal(to_numpy(a != b), [False, True])
        assert_array_equal(to_numpy(a < b), [False, False])
        assert_array_equal(to_numpy(a <= b), [True, False])
        assert_array_equal(to_numpy(a > b), [False, True])
        assert_array_equal(to_numpy(a >= b), [True, True])
        assert (a == q(xp, 1.0, u.s)) is False
        assert (a != q(xp, 1.0, u.s)) is True

        with pytest.raises(u.UnitConversionError):
            a < q(xp, 1.0, u.s)  # noqa: B015

    def test_comparisons_in_the_same_unit(self, xp):
        a = q(xp, [1.0, 2.0, np.nan], u.m)
        b = q(xp, [1.0, 3.0, np.nan], u.m)

        assert_array_equal(to_numpy(a == b), [True, False, False])
        assert_array_equal(to_numpy(a != b), [False, True, True])
        assert to_numpy(q(xp, 1.0, u.m) == q(xp, 1.0, u.m))

        # Also for equal units that are different objects.
        c = q(xp, [1.0, 2.0], u.m / u.s)
        d = q(xp, [1.0, 3.0], u.m / u.s)

        assert c.unit is not d.unit
        assert_array_equal(to_numpy(c == d), [True, False])
        assert_array_equal(to_numpy(c != d), [False, True])

    def test_unsupported_operands(self):
        a = Quantity(1.0, u.m)

        with pytest.raises(TypeError):
            a + "1 m"

        with pytest.raises(TypeError):
            a + u.m

    def test_enabled_equivalencies(self, xp):
        with u.set_enabled_equivalencies(u.temperature()):
            result = q(xp, 0.0, u.deg_C) + q(xp, 10.0, u.K)

        assert_quantity(result, -263.15, u.deg_C, xp)


class TestConversion:
    def test_to(self, xp):
        a = q(xp, [1.0, 2.0], u.km)

        assert_quantity(a.to(u.m), [1000.0, 2000.0], u.m, xp)
        assert_quantity(a << u.m, [1000.0, 2000.0], u.m, xp)
        assert_allclose(to_numpy(a.to_value(u.m)), [1000.0, 2000.0])
        assert a.to_value() is a.value
        assert (a << u.km).value is a.value
        assert a.to(u.km, copy=False).value is a.value

        with pytest.raises(u.UnitConversionError):
            a.to(u.s)

    def test_to_value_of_scalars(self, xp):
        # Scalars are 0-d arrays, also when converted (numpy gives scalars
        # for arithmetic on 0-d arrays)
        a = q(xp, 3.0, u.m)
        dex = u.Dex(xp.asarray(3.0, dtype=xp.float64))

        assert type(a.to_value(u.cm)) is type(a.value)
        assert type(a.to_value(u.Hz, u.spectral())) is type(a.value)
        assert type(dex.to_value(u.mag)) is type(dex.value)

    def test_to_copies(self):
        a = Quantity([1.0, 2.0], u.km)
        b = a.to(u.km)
        b[0] = Quantity(5.0, u.km)

        assert_array_equal(a.value, [1.0, 2.0])

    def test_to_keeps_dtype(self, xp):
        a = Quantity(xp.asarray([1.0, 2.0], dtype=xp.float32), u.km)

        assert a.to(u.m).dtype == xp.float32

    def test_integer_values_are_scaled_as_float(self, xp):
        a = Quantity(xp.asarray([1, 2]), u.km, dtype=xp.int64)
        result = a.to(u.m)

        assert xp.isdtype(result.dtype, "real floating")
        assert_quantity(result, [1000.0, 2000.0], u.m, xp)

    def test_to_with_equivalencies(self, xp):
        a = q(xp, [1.0, 2.0], u.m)
        result = a.to(u.Hz, equivalencies=u.spectral())

        assert_quantity(result, 299792458.0 / to_numpy(a.value), u.Hz, xp)

        with u.set_enabled_equivalencies(u.spectral()):
            assert_quantity(a.to(u.Hz), 299792458.0 / to_numpy(a.value), u.Hz, xp)

            with pytest.raises(u.UnitConversionError):
                a.to(u.Hz, equivalencies=None)

    def test_equivalencies_giving_quantities(self, xp):
        # The functions of some equivalencies (e.g. of cosmology) give
        # quantities, in the unit of the equivalency.
        equivalency = [
            (u.m, u.s, lambda x: Quantity(x * 2, u.s), lambda x: Quantity(x / 2, u.m))
        ]
        a = q(xp, [1.0, 2.0], u.m)

        assert_quantity(a.to(u.s, equivalency), [2.0, 4.0], u.s, xp)
        assert_quantity(a.to(u.ms, equivalency), [2000.0, 4000.0], u.ms, xp)
        assert_quantity(q(xp, [2.0], u.s).to(u.m, equivalency), [1.0], u.m, xp)
        assert not isinstance(a.to_value(u.s, equivalency), Quantity)

    def test_decompose(self, xp):
        a = q(xp, [1.0, 2.0], u.km / u.ms)
        result = a.decompose()

        assert_quantity(result, [1e6, 2e6], u.m / u.s, xp)

    def test_si_cgs(self, xp):
        a = q(xp, [3.0, 6.0], u.km / u.h)
        a.info.name = "x"

        result = a.si

        assert_quantity(result, [3.0 / 3.6, 6.0 / 3.6], u.m / u.s, xp)
        assert result.info.name == "x"
        assert_quantity(a.cgs, [300.0 / 3.6, 600.0 / 3.6], u.cm / u.s, xp)
        assert_quantity(q(xp, 5.0, u.km).cgs, 500000.0, u.cm, xp)
        assert_quantity(q(xp, 2.0, u.J).cgs, 2e7, u.erg, xp)

    def test_python_scalars(self):
        assert float(Quantity(3.0, u.m / u.cm)) == 300.0
        assert int(Quantity(3.0)) == 3
        assert complex(Quantity(3.0)) == 3 + 0j
        assert [10, 20, 30][Quantity(1, dtype=np.int64)] == 20

        with pytest.raises(TypeError, match="dimensionless"):
            float(Quantity(3.0, u.m))

        with pytest.raises(TypeError, match="index"):
            [1, 2][Quantity(1.0, u.m)]

        with pytest.raises(ValueError, match="truthiness"):
            bool(Quantity(1.0))

    def test_numpy_conversion(self):
        assert_array_equal(np.asarray(Quantity([1.0, 2.0], u.m / u.cm)), [100, 200])

        with pytest.raises(TypeError, match="drop the unit"):
            np.asarray(Quantity([1.0, 2.0], u.m))

        # Only units that are dimensionless without equivalencies.
        with u.set_enabled_equivalencies(u.dimensionless_angles()):
            with pytest.raises(TypeError, match="drop the unit"):
                np.asarray(Quantity(1.0, u.rad))


class TestNamespace:
    def test_namespace(self, xp, ns):
        assert isinstance(ns, QuantityNamespace)
        assert q(xp, 1.0, u.m).__array_namespace__() is ns
        assert q(xp, 2.0, u.s).__array_namespace__() is ns

    def test_function_names(self, ns):
        assert ns.add.__name__ == "add"
        assert ns.sum.__name__ == "sum"

    def test_unknown_names(self, xp, ns):
        with pytest.raises(AttributeError, match="not supported"):
            ns.from_dlpack

        with pytest.raises(AttributeError):
            ns.no_such_function

    def test_namespace_depends_on_value(self):
        # The namespace can depend on the array, not only on its type.
        class Namespace:
            def __init__(self, name):
                self.__name__ = name

        class Array:
            def __init__(self, xp):
                self._xp = xp

            def __array_namespace__(self, *, api_version=None):
                return self._xp

        xp1, xp2 = Namespace("xp1"), Namespace("xp2")

        assert namespace_for(Array(xp1))._xp is xp1
        assert namespace_for(Array(xp2))._xp is xp2

    def test_mixed_lookup_with_array_api_compat(self, xp):
        # Mixing quantities and plain arrays is supported only by astropy's
        # own lookup, not by array_api_compat.
        a = q(xp, 1.0, u.m)

        with pytest.raises(TypeError, match="Multiple namespaces"):
            array_api_compat.array_namespace(a, a.value)

    def test_passthrough(self, xp, ns):
        for name in PASSTHROUGH:
            if hasattr(xp, name):
                assert getattr(ns, name) is getattr(xp, name)

    def test_plain_arguments(self, xp, ns):
        result = ns.add(xp.asarray([1.0]), xp.asarray([2.0]))

        assert not isinstance(result, Quantity)
        assert_allclose(to_numpy(result), [3.0])


class TestMixedLookup:
    """Looking up the namespace of quantities together with plain arrays."""

    def test_namespace(self, xp, ns):
        a = q(xp, [1.0, 2.0], u.m)
        b = MyQuantity(xp.asarray([3.0, 4.0]), u.s)
        mask = xp.asarray([True, False])
        weights = xp.asarray([2.0, 3.0])

        assert array_namespace(a, mask) is ns
        assert array_namespace(mask, a) is ns
        assert array_namespace(mask, a, weights) is ns
        assert array_namespace(a, b) is ns
        assert array_namespace(b, mask, a) is ns
        assert array_namespace(None, [mask], a, 2.0) is ns
        assert array_namespace(mask, weights) is xp

    def test_numpy_scalars(self):
        a = Quantity([1.0, 2.0], u.m)
        ns = a.__array_namespace__()

        assert array_namespace(a, np.float64(2.0)) is ns
        assert array_namespace(np.asarray(2.0), a) is ns

    def test_numpy_scalar_quantities(self, xp, ns):
        # Quantities with numpy scalars as values (e.g. constants) can be
        # used with any back-end, as in their operators.
        c = Quantity(2.0, u.km)
        a = Quantity(xp.asarray([1.0, 2.0], dtype=xp.float32), u.m)

        assert array_namespace(c, a) is ns
        assert array_namespace(a, c) is ns
        assert array_namespace(c, xp.asarray([1.0, 2.0])) is ns
        assert array_namespace(const.c, a) is ns
        assert array_namespace(c, const.c) is c.__array_namespace__()

        result = array_namespace(c, a).multiply(c, a)
        dtype = xp.float64 if array_api_compat.is_numpy_namespace(xp) else xp.float32

        assert result.dtype == dtype
        assert_quantity(result, [2.0, 4.0], u.km * u.m, xp)

    @pytest.mark.skipif(not HAS_ARRAY_API_STRICT, reason="tests array_api_strict")
    @pytest.mark.parametrize("order", [1, -1])
    def test_different_backends(self, order):
        import array_api_strict as xps

        numpy_q = Quantity([1.0, 2.0], u.m)
        strict_q = Quantity(xps.asarray([1.0, 2.0]), u.m)

        for arrays in [
            (numpy_q, xps.asarray([1.0, 2.0])),
            (strict_q, np.ones(2)),
            (numpy_q, strict_q),
            (numpy_q, np.ones(2), strict_q),
        ]:
            with pytest.raises(TypeError, match="Multiple namespaces") as excinfo:
                array_namespace(*arrays[::order])

            assert "array_api_compat.numpy" in str(excinfo.value)
            assert "array_api_strict" in str(excinfo.value)

    def test_namespaces_with_the_same_name(self):
        # Namespaces are compared by identity, not by name.
        class Namespace:
            __name__ = "array_api_compat.numpy"

        class Array:
            def __array_namespace__(self, *, api_version=None):
                return Namespace()

        with pytest.raises(TypeError, match="Multiple namespaces"):
            array_namespace(Quantity([1.0, 2.0], u.m), Array())

    def test_expressions(self, xp, ns):
        def weighted(x, mask, weights):
            xp = array_namespace(mask, x, weights)

            return xp.where(mask, x, 0), xp.sum(x * weights), xp.multiply(weights, x)

        a = q(xp, [1.0, 2.0], u.m)
        masked, total, product = weighted(
            a, xp.asarray([True, False]), xp.asarray([2.0, 3.0])
        )

        assert_quantity(masked, [1.0, 0.0], u.m, xp)
        assert_quantity(total, 8.0, u.m, xp)
        assert_quantity(product, [2.0, 6.0], u.m, xp)

    def test_plain_zeros_are_dimensionless(self, xp, ns):
        # Unlike the literal 0, an array of zeros has no unit.
        a = q(xp, [1.0, 2.0], u.m)

        with pytest.raises(u.UnitConversionError):
            ns.where(xp.asarray([True, False]), a, xp.zeros(2))

    def test_subclasses(self, xp, ns):
        a = q(xp, [1.0, 2.0], u.m)
        b = MyQuantity(xp.asarray([100.0, 200.0]), u.cm)

        # As for numpy overrides, a subclass takes precedence.
        assert_quantity(ns.add(a, b), [2.0, 4.0], u.m, xp)
        assert type(ns.add(a, b)) is MyQuantity
        assert_quantity(ns.add(b, a), [200.0, 400.0], u.cm, xp)
        assert type(ns.add(b, a)) is MyQuantity


class TestElementwise:
    def test_unary(self, xp, ns):
        a = q(xp, [1.0, 4.0], u.m)

        assert_quantity(ns.sqrt(a), [1.0, 2.0], u.m**0.5, xp)
        assert_quantity(ns.square(a), [1.0, 16.0], u.m**2, xp)
        assert_quantity(ns.abs(ns.negative(a)), [1.0, 4.0], u.m, xp)
        assert_quantity(ns.sin(q(xp, 90.0, u.deg)), 1.0, u.dimensionless_unscaled, xp)
        assert_quantity(ns.acos(q(xp, 1.0, u.one)), 0.0, u.rad, xp)
        assert_allclose(to_numpy(ns.isnan(a)), [False, False])

        with pytest.raises(u.UnitTypeError):
            ns.exp(a)

    def test_binary(self, xp, ns):
        a = q(xp, [1.0, 2.0], u.km)
        b = q(xp, [3000.0, 1000.0], u.m)

        assert_quantity(ns.add(a, b), [4.0, 3.0], u.km, xp)
        assert_quantity(ns.multiply(a, b), [3000.0, 2000.0], u.km * u.m, xp)
        assert_quantity(ns.maximum(a, b), [3.0, 2.0], u.km, xp)
        assert_quantity(ns.hypot(a, b), [10**0.5, 5**0.5], u.km, xp)
        assert_quantity(ns.atan2(a, b), np.arctan2([1, 2], [3, 1]), u.rad, xp)
        assert_quantity(ns.copysign(a, ns.negative(b)), [-1.0, -2.0], u.km, xp)
        assert_allclose(to_numpy(ns.less(a, b)), [True, False])

        with pytest.raises(u.UnitConversionError):
            ns.add(a, q(xp, 1.0, u.s))

    def test_python_numbers(self, xp, ns):
        a = q(xp, [1.0, 2.0], u.km)

        assert_quantity(ns.multiply(2.0, a), [2.0, 4.0], u.km, xp)
        # 0, inf and nan can have any unit. Other numbers are dimensionless.
        assert_quantity(ns.add(a, 0), [1.0, 2.0], u.km, xp)

        with pytest.raises(u.UnitConversionError):
            ns.add(a, 1.0)

        dimensionless = q(xp, [1.0, 2.0], u.m / u.cm)
        result = ns.add(dimensionless, 1.0)

        assert_quantity(result, [101.0, 201.0], u.dimensionless_unscaled, xp)

    def test_float32_is_kept(self, xp, ns):
        a = Quantity(xp.asarray([1.0, 2.0], dtype=xp.float32), u.km)
        b = Quantity(xp.asarray([1.0, 2.0], dtype=xp.float32), u.m)

        assert ns.add(a, b).dtype == xp.float32

    def test_integer_values_are_scaled_as_float(self, xp, ns):
        a = Quantity(xp.asarray([1, 2]), u.km, dtype=xp.int64)
        result = ns.add(q(xp, 1.0, u.m), a)

        assert_quantity(result, [1001.0, 2001.0], u.m, xp)


class TestRejected:
    def test_reject_quantity(self, xp, ns):
        with pytest.raises(TypeError, match="does not accept quantities"):
            ns.logical_and(q(xp, 1.0, u.m), xp.asarray(True))

        result = ns.logical_and(xp.asarray(True), xp.asarray(False))

        assert not bool(to_numpy(result))

    def test_keywords(self):
        a = Quantity([1.0, 2.0], u.km)
        ns = a.__array_namespace__()
        out = np.zeros(2)

        # Results written to plain arrays would lose the unit.
        with pytest.raises(TypeError):
            ns.add(a, a, out=out)

        with pytest.raises(TypeError, match="'out'"):
            ns.sum(a, out=out[0])

        assert_array_equal(out, [0.0, 0.0])


class TestReductionsAndShapes:
    def test_reductions(self, xp, ns):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)

        assert_quantity(ns.sum(a), 10.0, u.m, xp)
        assert_quantity(ns.mean(a, axis=0), [2.0, 3.0], u.m, xp)
        assert_quantity(ns.max(a), 4.0, u.m, xp)
        assert_quantity(ns.min(a, axis=1, keepdims=True), [[1.0], [3.0]], u.m, xp)
        assert_quantity(ns.std(a), np.std([1, 2, 3, 4]), u.m, xp)
        assert_quantity(ns.cumulative_sum(a, axis=1), [[1, 3], [3, 7]], u.m, xp)
        assert int(to_numpy(ns.argmax(a))) == 3
        assert bool(to_numpy(ns.all(ns.greater(a, 0))))

    def test_shapes(self, xp, ns):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)

        assert_quantity(ns.reshape(a, (4,)), [1, 2, 3, 4], u.m, xp)
        assert_quantity(ns.flip(a, axis=0), [[3, 4], [1, 2]], u.m, xp)
        assert_quantity(ns.expand_dims(a, axis=0), [[[1, 2], [3, 4]]], u.m, xp)
        assert_quantity(ns.matrix_transpose(a), [[1, 3], [2, 4]], u.m, xp)
        assert_quantity(ns.sort(-a, axis=1), [[-2, -1], [-4, -3]], u.m, xp)
        assert_quantity(ns.take(a, xp.asarray([1]), axis=0), [[3, 4]], u.m, xp)
        assert_allclose(to_numpy(ns.argsort(-a, axis=1)), [[1, 0], [1, 0]])

        with pytest.raises(TypeError, match="does not accept quantities"):
            ns.take(a, q(xp, [0], u.m))

    def test_plain_arrays(self, xp, ns):
        result = ns.sum(xp.asarray([1.0, 2.0]))

        assert not isinstance(result, Quantity)
        assert float(to_numpy(result)) == 3.0

    def test_subclass(self, xp):
        a = MyQuantity(xp.asarray([[1.0, 2.0]]), u.m)
        ns = a.__array_namespace__()

        assert type(ns.sum(a)) is MyQuantity
        assert type(ns.reshape(a, (2,))) is MyQuantity
        assert type(a.mT) is MyQuantity


class TestMethods:
    def test_copy(self, xp):
        a = q(xp, [1.0, 2.0], u.m)
        a.info.name = "x"

        for result in [a.copy(), copy.copy(a)]:
            assert_quantity(result, [1.0, 2.0], u.m, xp)
            assert result.info.name == "x"
            assert result.value is not a.value

    def test_sum(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)
        a.info.name = "x"

        result = a.sum()

        assert_quantity(result, 10.0, u.m, xp)
        # A sum is a calculation, so info is not kept.
        assert result.info.name is None

        # As for numpy arrays, the axis can be given by position.
        assert_quantity(a.sum(0), [4.0, 6.0], u.m, xp)
        assert_quantity(a.sum(axis=1, keepdims=True), [[3.0], [7.0]], u.m, xp)

        b = MyQuantity(xp.asarray([1.0, 2.0]), u.m)

        assert type(b.sum()) is MyQuantity

    def test_max_min_mean(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 6.0]], u.m)

        assert_quantity(a.max(), 6.0, u.m, xp)
        assert_quantity(a.min(0), [1.0, 2.0], u.m, xp)
        assert_quantity(a.mean(axis=1, keepdims=True), [[1.5], [4.5]], u.m, xp)

    def test_std_var(self, xp):
        a = q(xp, [1.0, 2.0, 3.0], u.m)

        assert_quantity(a.std(), np.sqrt(2 / 3), u.m, xp)
        assert_quantity(a.std(correction=1), 1.0, u.m, xp)
        assert_quantity(a.var(), 2 / 3, u.m**2, xp)
        assert_quantity(a.var(correction=1), 1.0, u.m**2, xp)

        # ddof is numpy's name for correction.
        assert_quantity(a.std(ddof=1), 1.0, u.m, xp)
        assert_quantity(a.var(ddof=1), 1.0, u.m**2, xp)

        with pytest.raises(ValueError, match="ddof and correction"):
            a.std(ddof=1, correction=1)

    def test_round(self, xp):
        a = q(xp, [1.2, 2.5, -3.7], u.m)

        assert_quantity(a.round(), [1.0, 2.0, -4.0], u.m, xp)

    def test_astype(self, xp):
        a = q(xp, [1.0, 2.0], u.m)
        a.info.name = "x"

        result = a.astype(xp.float32)

        assert_quantity(result, [1.0, 2.0], u.m, xp)
        assert result.dtype == xp.float32
        assert result.info.name == "x"

    def test_real(self, xp):
        a = Quantity(xp.asarray([1.0 + 2.0j, 3.0 - 4.0j]), u.m)
        a.info.name = "x"

        result = a.real

        assert_quantity(result, [1.0, 3.0], u.m, xp)
        assert result.info.name == "x"
        assert_quantity(q(xp, [1.0, 2.0], u.m).real, [1.0, 2.0], u.m, xp)

    def test_insert(self, xp):
        a = q(xp, [[0.0, 1.0], [2.0, 3.0]], u.m)
        a.info.name = "x"

        # The values are converted to the unit of the quantity.
        result = a.insert(1, q(xp, [10.0, 20.0], u.cm), axis=0)

        assert_quantity(result, [[0.0, 1.0], [0.1, 0.2], [2.0, 3.0]], u.m, xp)
        assert result.info.name == "x"
        assert_quantity(
            a.insert(1, q(xp, [10.0, 20.0], u.m), axis=1),
            [[0.0, 10.0, 1.0], [2.0, 20.0, 3.0]],
            u.m,
            xp,
        )
        assert_quantity(
            a.insert(2, q(xp, [7.0, 8.0], u.m), axis=0),
            [[0.0, 1.0], [2.0, 3.0], [7.0, 8.0]],
            u.m,
            xp,
        )

        # As for numpy arrays, a single value is broadcast.
        assert_quantity(
            a.insert(1, q(xp, 5.0, u.m), axis=-1),
            [[0.0, 5.0, 1.0], [2.0, 5.0, 3.0]],
            u.m,
            xp,
        )

        # As for numpy arrays, the quantity is flattened if no axis is given.
        assert_quantity(
            a.insert(-1, q(xp, 9.0, u.m)), [0.0, 1.0, 2.0, 9.0, 3.0], u.m, xp
        )

        with pytest.raises(IndexError, match="out of bounds"):
            a.insert(3, q(xp, 1.0, u.m), axis=0)

        with pytest.raises(IndexError, match="out of bounds"):
            a.insert(-3, q(xp, 1.0, u.m), axis=0)

        with pytest.raises(u.UnitConversionError):
            a.insert(0, q(xp, 1.0, u.s))

        assert_quantity(
            a.insert(1, [q(xp, 5.0, u.m), q(xp, 6.0, u.m)], axis=1),
            [[0.0, 5.0, 1.0], [2.0, 6.0, 3.0]],
            u.m,
            xp,
        )

        # The index is a single integer. numpy.insert takes slices and lists.
        with pytest.raises(TypeError):
            a.insert([0, 1], q(xp, 1.0, u.m))

    def test_take(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)
        a.info.name = "x"

        # As for numpy arrays, the quantity is flattened if no axis is given.
        result = a.take([0, 3])

        assert_quantity(result, [1.0, 4.0], u.m, xp)
        assert result.info.name == "x"
        assert_quantity(a.take([1], axis=0), [[3.0, 4.0]], u.m, xp)
        assert_quantity(a.take([1], axis=1), [[2.0], [4.0]], u.m, xp)

        # SkyCoord and Time pass mode="raise" to the take of each component.
        assert_quantity(a.take([1], axis=0, mode="raise"), [[3.0, 4.0]], u.m, xp)

    def test_argsort(self, xp):
        a = q(xp, [[3.0, 1.0], [2.0, 4.0]], u.m)

        # Indices have no unit.
        assert_array_equal(to_numpy(a.argsort()), [[1, 0], [0, 1]])
        assert_array_equal(to_numpy(a.argsort(axis=0)), [[1, 0], [0, 1]])
        assert_array_equal(to_numpy(a.argsort(descending=True)), [[0, 1], [1, 0]])

    def test_searchsorted(self, xp):
        a = q(xp, [1.0, 2.0, 3.0], u.m)

        # The values are converted to the unit of the quantity.
        assert_array_equal(
            to_numpy(a.searchsorted(q(xp, [150.0, 200.0], u.cm))), [1, 1]
        )
        assert_array_equal(
            to_numpy(a.searchsorted(q(xp, [150.0, 200.0], u.cm), side="right")), [1, 2]
        )

        with pytest.raises(u.UnitConversionError):
            a.searchsorted(q(xp, [1.0], u.s))

    def test_diagonal(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)
        a.info.name = "x"

        result = a.diagonal()

        assert_quantity(result, [1.0, 4.0], u.m, xp)
        assert result.info.name == "x"
        assert_quantity(a.diagonal(offset=1), [2.0], u.m, xp)

        # As for numpy arrays, the diagonal is over the first two axes by default.
        b = q(xp, [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], u.m)

        assert_quantity(b.diagonal(), [[1.0, 7.0], [2.0, 8.0]], u.m, xp)
        assert_quantity(b.diagonal(axis1=1, axis2=2), [[1.0, 4.0], [5.0, 8.0]], u.m, xp)

    def test_sort(self, xp):
        a = q(xp, [[3.0, 1.0], [2.0, 4.0]], u.m)
        a.info.name = "x"

        if xp.__name__ == "jax.numpy":
            # JAX arrays are immutable.
            with pytest.raises(TypeError):
                a.sort()

            return

        # As for numpy arrays, the quantity is sorted in place.
        assert a.sort() is None
        assert_quantity(a, [[1.0, 3.0], [2.0, 4.0]], u.m, xp)
        assert a.info.name == "x"

        a.sort(axis=0, descending=True)

        assert_quantity(a, [[2.0, 4.0], [1.0, 3.0]], u.m, xp)

        # A view is sorted in its base.
        b = q(xp, [3.0, 1.0, 2.0], u.m)
        b[:2].sort()

        assert_quantity(b, [1.0, 3.0, 2.0], u.m, xp)

    def test_fill(self, xp):
        a = q(xp, [1.0, 2.0], u.m)

        if xp.__name__ == "jax.numpy":
            # JAX arrays are immutable.
            with pytest.raises(TypeError):
                a.fill(q(xp, 5.0, u.cm))

            return

        # The value is converted to the unit of the quantity.
        assert a.fill(q(xp, 5.0, u.cm)) is None
        assert_quantity(a, [0.05, 0.05], u.m, xp)

        with pytest.raises(u.UnitConversionError):
            a.fill(q(xp, 5.0, u.s))

    def test_item(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)
        a.info.name = "x"

        # A flat index, one index per axis, or a tuple of indices.
        result = a.item(2)

        assert_quantity(result, 3.0, u.m, xp)
        assert result.info.name is None
        assert_quantity(a.item(1, 0), 3.0, u.m, xp)
        assert_quantity(a.item((1, 0)), 3.0, u.m, xp)
        assert_quantity(a.item(-1), 4.0, u.m, xp)

        # Without arguments, the quantity must have one element.
        assert_quantity(q(xp, [[5.0]], u.m).item(), 5.0, u.m, xp)

        # The error depends on the array library.
        with pytest.raises((ValueError, TypeError)):
            a.item()

    def test_reshape(self, xp):
        a = q(xp, [1.0, 2.0, 3.0, 4.0], u.m)
        a.info.name = "x"

        result = a.reshape(2, 2)

        assert_quantity(result, [[1.0, 2.0], [3.0, 4.0]], u.m, xp)
        assert result.info.name == "x"
        assert a.shape == (4,)

        # As for numpy arrays, the shape can also be given as a tuple.
        result = a.reshape((4, 1))

        assert_quantity(result, [[1.0], [2.0], [3.0], [4.0]], u.m, xp)

    def test_ravel(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)
        a.info.name = "x"

        result = a.ravel()

        assert_quantity(result, [1.0, 2.0, 3.0, 4.0], u.m, xp)
        assert result.info.name == "x"
        assert a.shape == (2, 2)

    def test_flatten(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)
        a.info.name = "x"

        result = a.flatten()

        assert_quantity(result, [1.0, 2.0, 3.0, 4.0], u.m, xp)
        assert result.info.name == "x"
        assert a.shape == (2, 2)

    def test_transpose(self, xp):
        a = q(xp, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], u.m)
        a.info.name = "x"

        result = a.transpose()

        assert_quantity(result, [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], u.m, xp)
        assert result.info.name == "x"
        assert a.shape == (2, 3)

        # As for numpy arrays, the axes can be given as a tuple or as
        # separate integers.
        b = q(xp, [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], u.m)

        assert a.transpose(1, 0).shape == (3, 2)
        assert b.transpose(1, 2, 0).shape == (2, 3, 1)
        assert b.transpose((2, 0, 1)).shape == (3, 1, 2)

    def test_swapaxes(self, xp):
        a = q(xp, [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], u.m)
        a.info.name = "x"

        result = a.swapaxes(0, 2)

        assert_quantity(
            result, [[[1.0], [4.0]], [[2.0], [5.0]], [[3.0], [6.0]]], u.m, xp
        )
        assert result.info.name == "x"
        assert a.shape == (1, 2, 3)

        # As for numpy arrays, axes can be counted from the end.
        assert a.swapaxes(1, -1).shape == (1, 3, 2)

    def test_squeeze(self, xp):
        a = q(xp, [[[1.0], [2.0]]], u.m)
        a.info.name = "x"

        result = a.squeeze()

        assert_quantity(result, [1.0, 2.0], u.m, xp)
        assert result.info.name == "x"
        assert a.shape == (1, 2, 1)

        # As for numpy arrays, the axes to remove can be given.
        assert a.squeeze(axis=0).shape == (2, 1)
        assert a.squeeze(axis=(0, 2)).shape == (2,)

        b = q(xp, [1.0, 2.0], u.m)

        assert b.squeeze().shape == (2,)

    def test_prod(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)

        assert_quantity(a.prod(), 24.0, u.m**4, xp)
        assert_quantity(a.prod(axis=1), [2.0, 12.0], u.m**2, xp)

    def test_cumsum(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)

        # As for numpy arrays, the sum is over the flattened quantity by default.
        assert_quantity(a.cumsum(), [1.0, 3.0, 6.0, 10.0], u.m, xp)
        assert_quantity(a.cumsum(axis=0), [[1.0, 2.0], [4.0, 6.0]], u.m, xp)

    def test_cumprod(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.one)

        assert_quantity(a.cumprod(), [1.0, 2.0, 6.0, 24.0], u.one, xp)
        assert_quantity(a.cumprod(axis=1), [[1.0, 2.0], [3.0, 12.0]], u.one, xp)

        with pytest.raises(u.UnitTypeError):
            q(xp, [1.0, 2.0], u.m).cumprod()

    def test_argmax_argmin(self, xp):
        a = q(xp, [[6.0, 2.0], [4.0, 5.0]], u.m)

        assert int(a.argmax()) == 0
        assert int(a.argmin()) == 1
        assert to_numpy(a.argmax(axis=0)).tolist() == [0, 1]
        assert to_numpy(a.argmin(axis=0, keepdims=True)).tolist() == [[1, 0]]

    def test_clip(self, xp):
        a = q(xp, [1.0, 2.0, 4.0, 6.0], u.m)

        # The bounds are converted to the unit of the quantity.
        assert_quantity(a.clip(200 * u.cm, 5 * u.m), [2.0, 2.0, 4.0, 5.0], u.m, xp)
        assert_quantity(a.clip(max=5 * u.m), [1.0, 2.0, 4.0, 5.0], u.m, xp)

    def test_conj(self, xp):
        a = Quantity(xp.asarray([1.0 + 2.0j, 3.0 - 4.0j]), u.m)

        result = a.conj()

        assert result.unit == u.m
        assert to_numpy(result.value).tolist() == [1.0 - 2.0j, 3.0 + 4.0j]

    def test_diff_ediff1d(self, xp):
        a = q(xp, [[1.0, 2.0], [4.0, 8.0]], u.m)

        assert_quantity(a.diff(), [[1.0], [4.0]], u.m, xp)
        assert_quantity(a.diff(axis=0), [[3.0, 6.0]], u.m, xp)
        assert_quantity(a.diff(n=2, axis=0), np.zeros((0, 2)), u.m, xp)
        # ediff1d is over the flattened quantity.
        assert_quantity(a.ediff1d(), [1.0, 2.0, 4.0], u.m, xp)

    def test_trace(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)

        assert_quantity(a.trace(), 5.0, u.m, xp)
        assert_quantity(a.trace(offset=1), 2.0, u.m, xp)

    def test_dot(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)
        b = q(xp, [1.0, 10.0], u.s)

        assert_quantity(b.dot(b), 101.0, u.s**2, xp)
        assert_quantity(a.dot(b), [21.0, 43.0], u.m * u.s, xp)
        assert_quantity(a.dot(a), [[7.0, 10.0], [15.0, 22.0]], u.m**2, xp)
        assert_quantity(a.dot(2.0), [[2.0, 4.0], [6.0, 8.0]], u.m, xp)

    def test_repeat(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)

        # As for numpy arrays, the quantity is flattened by default.
        assert_quantity(a.repeat(2), [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0], u.m, xp)
        assert_quantity(
            a.repeat(2, axis=0), [[1.0, 2.0]] * 2 + [[3.0, 4.0]] * 2, u.m, xp
        )

    def test_compress(self, xp):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)

        assert_quantity(a.compress([True, False, False, True]), [1.0, 4.0], u.m, xp)
        assert_quantity(a.compress([False, True], axis=1), [[2.0], [4.0]], u.m, xp)


class TestUnitFromArguments:
    def test_pow(self, xp, ns):
        a = q(xp, [1.0, 2.0], u.m)

        assert_quantity(ns.pow(a, 3), [1.0, 8.0], u.m**3, xp)
        assert_quantity(ns.pow(a, np.float64(0.5)), [1.0, 2**0.5], u.m**0.5, xp)
        assert_quantity(a**-1, [1.0, 0.5], 1 / u.m, xp)

        dimensionless = q(xp, [1.0, 2.0], u.m / u.cm)
        result = ns.pow(dimensionless, xp.asarray([1.0, 2.0]))

        assert_quantity(result, [100.0, 40000.0], u.one, xp)
        assert_quantity(2.0**dimensionless, [2.0**100, 2.0**200], u.one, xp)

        with pytest.raises(u.UnitTypeError, match="Python number"):
            ns.pow(a, xp.asarray([1.0, 2.0]))

        with pytest.raises(u.UnitTypeError, match="raise something to a dimensionless"):
            ns.pow(dimensionless, q(xp, [1.0, 2.0], u.m))

    def test_prod(self, xp, ns):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)

        assert_quantity(ns.prod(a), 24.0, u.m**4, xp)
        assert_quantity(ns.prod(a, axis=1), [2.0, 12.0], u.m**2, xp)
        assert_quantity(ns.prod(a, axis=(0, 1)), 24.0, u.m**4, xp)

        dimensionless = q(xp, [1.0, 2.0], u.m / u.cm)

        assert_quantity(ns.cumulative_prod(dimensionless), [100, 20000], u.one, xp)

        with pytest.raises(u.UnitTypeError):
            ns.cumulative_prod(a)

    @pytest.mark.parametrize("size", [None, np.nan])
    def test_prod_unknown_size(self, size):
        class Lazy:
            # Just enough of a lazy array with an unknown size for prod.
            shape = (size,)

        ns = Quantity(1.0, u.m).__array_namespace__()

        with pytest.raises(u.UnitsError, match="not known"):
            ns.prod(Quantity._new(Lazy(), u.m))

    def test_var(self, xp, ns):
        a = q(xp, [1.0, 2.0, 3.0, 4.0], u.m)

        assert_quantity(ns.var(a), np.var([1, 2, 3, 4]), u.m**2, xp)
        assert_quantity(
            ns.var(a, correction=1), np.var([1, 2, 3, 4], ddof=1), u.m**2, xp
        )

    def test_diff(self, xp, ns):
        a = q(xp, [1.0, 2.0, 4.0], u.m)

        assert_quantity(ns.diff(a), [1.0, 2.0], u.m, xp)

        result = ns.diff(a, prepend=q(xp, [0.0], u.cm), append=q(xp, [0.005], u.km))

        assert_quantity(result, [1.0, 1.0, 2.0, 1.0], u.m, xp)

        with pytest.raises(u.UnitConversionError):
            ns.diff(a, append=q(xp, [1.0], u.s))

    def test_clip(self, xp, ns):
        a = q(xp, [1.0, 2.0, 3.0], u.m)

        assert_quantity(ns.clip(a, min=q(xp, 150.0, u.cm)), [1.5, 2.0, 3.0], u.m, xp)
        assert_quantity(ns.clip(a, max=q(xp, 2.0, u.m)), [1.0, 2.0, 2.0], u.m, xp)

        with pytest.raises(u.UnitConversionError):
            ns.clip(a, min=1.0)

    def test_tensordot_and_vecdot(self, xp, ns):
        a = q(xp, [[1.0, 2.0], [3.0, 4.0]], u.m)
        b = q(xp, [[1.0, 0.0], [0.0, 1.0]], u.s)

        assert_quantity(ns.tensordot(a, b), 5.0, u.m * u.s, xp)
        assert_quantity(ns.tensordot(a, b, axes=1), [[1, 2], [3, 4]], u.m * u.s, xp)
        assert_quantity(ns.vecdot(a, b), [1.0, 4.0], u.m * u.s, xp)
        assert_quantity(ns.vecdot(a, b, axis=-2), [1.0, 4.0], u.m * u.s, xp)
        assert_quantity(ns.vecdot(a, xp.asarray([1.0, 1.0])), [3, 7], u.m, xp)

    def test_where(self, xp, ns):
        a = q(xp, [1.0, 2.0], u.m)
        condition = xp.asarray([True, False])

        assert_quantity(ns.where(condition, a, q(xp, 0.5, u.km)), [1.0, 500.0], u.m, xp)
        assert_quantity(ns.where(condition, a, 0.0), [1.0, 0.0], u.m, xp)

        with pytest.raises(TypeError, match="does not accept quantities"):
            ns.where(q(xp, [1.0, 0.0], u.one), a, a)

        with pytest.raises(u.UnitConversionError):
            ns.where(condition, a, q(xp, 1.0, u.s))


class TestCombining:
    def test_concat_and_stack(self, xp, ns):
        a = q(xp, [1.0, 2.0], u.km)
        b = q(xp, [500.0], u.m)

        assert_quantity(ns.concat([a, b]), [1.0, 2.0, 0.5], u.km, xp)
        assert_quantity(ns.concat((b, a)), [500.0, 1000.0, 2000.0], u.m, xp)
        assert_quantity(ns.stack([a, a], axis=1), [[1, 1], [2, 2]], u.km, xp)

        with pytest.raises(u.UnitConversionError):
            ns.concat([a, q(xp, [1.0], u.s)])

    def test_unstack(self, xp, ns):
        first, second = ns.unstack(q(xp, [[1.0, 2.0], [3.0, 4.0]], u.km))

        assert_quantity(first, [1.0, 2.0], u.km, xp)
        assert_quantity(second, [3.0, 4.0], u.km, xp)

    def test_broadcast_arrays_and_meshgrid(self, xp, ns):
        a = q(xp, [1.0, 2.0], u.km)
        b = MyQuantity(xp.asarray([[3.0]]), u.s)
        plain = xp.asarray([5.0])
        x, y, z = ns.broadcast_arrays(a, b, plain)

        assert_quantity(x, [[1.0, 2.0]], u.km, xp)
        assert_quantity(y, [[3.0, 3.0]], u.s, xp)
        assert not isinstance(z, Quantity)
        # Each result has the class of its own input.
        assert type(x) is Quantity
        assert type(y) is MyQuantity

        x, y = ns.meshgrid(a, q(xp, [1.0, 2.0, 3.0], u.s))

        assert x.shape == (3, 2)
        assert (x.unit, y.unit) == (u.km, u.s)


class TestSearchingAndSets:
    def test_searchsorted(self, xp, ns):
        a = q(xp, [1.0, 2.0, 3.0], u.km)
        result = ns.searchsorted(a, q(xp, [1500.0, 2500.0], u.m))

        assert not isinstance(result, Quantity)
        assert_array_equal(to_numpy(result), [1, 2])

        with pytest.raises(u.UnitConversionError):
            ns.searchsorted(a, q(xp, [1.0], u.s))

    def test_isin(self, xp, ns):
        if not hasattr(xp, "isin"):
            pytest.skip("isin not available")

        # array-api-strict only allows integers for isin.
        a = Quantity(xp.asarray([1, 2]), u.km, dtype=None)
        result = ns.isin(a, Quantity(xp.asarray([2]), u.km, dtype=None))

        assert_array_equal(to_numpy(result), [False, True])

        with pytest.raises(u.UnitConversionError):
            ns.isin(a, Quantity(xp.asarray([2]), u.s, dtype=None))

        if xp.__name__ != "array_api_strict":
            result = ns.isin(q(xp, [1.0, 2.0], u.km), q(xp, [1000.0], u.m))

            assert_array_equal(to_numpy(result), [True, False])

    def test_unique(self, xp, ns):
        a = q(xp, [2.0, 1.0, 2.0], u.m)

        assert_quantity(ns.unique_values(a), [1.0, 2.0], u.m, xp)

        result = ns.unique_counts(a)

        assert_quantity(result.values, [1.0, 2.0], u.m, xp)
        assert_array_equal(to_numpy(result.counts), [1, 2])

        result = ns.unique_inverse(a)

        assert_quantity(result.values, [1.0, 2.0], u.m, xp)
        assert_array_equal(to_numpy(result.inverse_indices), [1, 0, 1])
        assert ns.unique_all(a).values.unit is u.m


class TestDtypeFunctions:
    def test_dtype_functions(self, xp, ns):
        a = q(xp, 1.0, u.m)

        assert ns.result_type(a, xp.float32) == xp.result_type(a.value, xp.float32)
        assert ns.can_cast(a.dtype, xp.float32) == xp.can_cast(xp.float64, xp.float32)
        assert ns.finfo(a).eps == xp.finfo(xp.float64).eps
        assert ns.iinfo(xp.int32).max == 2**31 - 1


class TestCreation:
    def test_asarray(self, xp, ns):
        assert_quantity(ns.asarray([1.0, 2.0], unit=u.m), [1.0, 2.0], u.m, xp)
        assert_quantity(ns.asarray(q(xp, 1.0, u.km), unit=u.m), 1000.0, u.m, xp)
        assert_quantity(ns.asarray(q(xp, 1.0, u.km)), 1.0, u.km, xp)
        # Without a unit, plain values give plain arrays, e.g. for masks.
        mask = ns.asarray([True, False])

        assert not isinstance(mask, Quantity)
        assert mask.dtype == xp.bool

    def test_from_shape(self, xp, ns):
        assert_quantity(ns.zeros(2, unit=u.s), [0.0, 0.0], u.s, xp)
        assert_quantity(ns.ones((1, 2), unit=u.s), [[1.0, 1.0]], u.s, xp)
        assert_quantity(ns.eye(2, unit=u.s), np.eye(2), u.s, xp)
        assert ns.empty((2, 3), unit=u.s).shape == (2, 3)
        assert not isinstance(ns.zeros(2), Quantity)

    def test_full(self, xp, ns):
        assert_quantity(ns.full(2, q(xp, 1.0, u.km)), [1.0, 1.0], u.km, xp)
        assert_quantity(ns.full(2, q(xp, 1.0, u.km), unit=u.m), [1e3, 1e3], u.m, xp)
        # A plain fill value is in the unit given.
        assert_quantity(ns.full(2, 3.0, unit=u.m), [3.0, 3.0], u.m, xp)
        assert not isinstance(ns.full(2, 3.0), Quantity)

        if xp.__name__ != "jax.numpy":
            # Results from array fill values can be written to.
            result = ns.full((2, 2), q(xp, 1.0, u.km))
            result[0, 0] = q(xp, 2.0, u.km)

            assert_quantity(result, [[2.0, 1.0], [1.0, 1.0]], u.km, xp)

    def test_full_boolean(self, xp, ns):
        fill = Quantity(xp.asarray(True), u.one, dtype=None)
        result = ns.full(2, fill)

        assert result.unit is u.one
        assert result.dtype == xp.bool
        assert_array_equal(to_numpy(result.value), [True, True])

    def test_full_with_numpy_fill_value(self, xp, ns):
        # Quantities with numpy values, as for physical constants.
        a = q(xp, [1.0, 2.0], u.m)
        fill = Quantity(3.0, u.m)

        assert_quantity(ns.full(2, fill), [3.0, 3.0], u.m, xp)
        assert_quantity(ns.full_like(a, fill), [3.0, 3.0], u.m, xp)

    def test_like(self, xp, ns):
        a = q(xp, [1.0, 2.0], u.km)

        assert_quantity(ns.zeros_like(a), [0.0, 0.0], u.km, xp)
        assert_quantity(ns.ones_like(a, unit=u.s), [1.0, 1.0], u.s, xp)
        assert ns.empty_like(a).unit is u.km
        assert not isinstance(ns.zeros_like(xp.asarray([1.0])), Quantity)
        assert type(ns.zeros_like(MyQuantity(xp.asarray([1.0]), u.m))) is MyQuantity

    def test_full_like(self, xp, ns):
        a = q(xp, [1.0, 2.0], u.km)

        assert_quantity(ns.full_like(a, q(xp, 500.0, u.m)), [0.5, 0.5], u.km, xp)
        assert_quantity(ns.full_like(a, 0), [0.0, 0.0], u.km, xp)
        assert_quantity(ns.full_like(a, 2.0, unit=u.s), [2.0, 2.0], u.s, xp)

        plain = xp.asarray([1.0, 2.0])

        assert_quantity(ns.full_like(plain, q(xp, 1.0, u.m)), [1.0, 1.0], u.m, xp)

        # As in arithmetic, other plain numbers are dimensionless.
        with pytest.raises(u.UnitConversionError):
            ns.full_like(a, 2.0)

    def test_arange(self, xp, ns):
        result = ns.arange(0.0, q(xp, 3.0, u.km), q(xp, 1000.0, u.m))

        assert_quantity(result, [0.0, 1.0, 2.0], u.km, xp)
        assert_quantity(ns.arange(3.0, unit=u.s), [0.0, 1.0, 2.0], u.s, xp)
        # Without a step, it is 1 in the unit of the result.
        assert_quantity(ns.arange(q(xp, 3.0, u.m)), [0.0, 1.0, 2.0], u.m, xp)
        assert not isinstance(ns.arange(3), Quantity)

        with pytest.raises(u.UnitConversionError):
            ns.arange(q(xp, 3.0, u.m), step=1.0)

    def test_arange_keeps_integers(self):
        ns = Quantity(1.0, u.m).__array_namespace__()
        result = ns.arange(Quantity(np.int64(3), u.m, dtype=None))

        assert result.dtype == np.int64

    def test_linspace(self, xp, ns):
        result = ns.linspace(q(xp, 1.0, u.m), q(xp, 1.0, u.km), 3)

        assert_quantity(result, [1.0, 500.5, 1000.0], u.m, xp)
        assert_quantity(ns.linspace(0.0, 1.0, 3, unit=u.s), [0, 0.5, 1], u.s, xp)

        with pytest.raises(u.UnitConversionError):
            ns.linspace(q(xp, 1.0, u.m), q(xp, 1.0, u.s), 3)


# Names the namespace handles, from the rule tables and its methods.
HANDLED = (
    set(rules.UNARY_RULES)
    | set(rules.BINARY_RULES)
    | rules.REJECT_QUANTITY
    | rules.REDUCTION_SAME
    | rules.REDUCTION_PLAIN
    | rules.SHAPE_SAME
    | rules.SHAPE_PLAIN
    | PASSTHROUGH
    | {name for name in vars(QuantityNamespace) if not name.startswith("_")}
)
# Names of the standard that are deliberately not supported.
UNSUPPORTED = {"from_dlpack", "fft", "linalg"}


def test_standard_coverage():
    # array-api-strict has the names of the standard and few others.
    xp = pytest.importorskip("array_api_strict")
    names = {name for name in dir(xp) if not name.startswith("_")}
    names -= {"ArrayAPIStrictFlags", "Device", "ModuleType"}
    names -= {name for name in names if "array_api_strict_flags" in name}
    missing = names - HANDLED - UNSUPPORTED

    assert not missing, f"not handled: {sorted(missing)}"


def test_handled_names_resolve(xp, ns):
    for name in HANDLED:
        if hasattr(xp, name):
            getattr(ns, name)


def _generic(x, mask_values):
    xp = array_namespace(x)
    mask = xp.asarray(mask_values)
    centered = x - xp.mean(x)
    spread = xp.sqrt(xp.sum(centered**2) / x.shape[0])
    grid = xp.linspace(xp.min(x), xp.max(x), 3)

    return xp.where(mask, centered, xp.zeros_like(x)), spread, grid


class TestGenericCode:
    def test_namespace_lookup(self, xp):
        a = q(xp, [1.0, 2.0], u.m)

        assert array_namespace(a) is a.__array_namespace__()
        assert array_api_compat.array_namespace(a) is a.__array_namespace__()

    def test_expression(self, xp):
        a = q(xp, [1.0, 2.0, 3.0], u.km)
        result, spread, grid = _generic(a, [True, False, True])

        assert_quantity(result, [-1.0, 0.0, 1.0], u.km, xp)
        assert_quantity(spread, (2 / 3) ** 0.5, u.km, xp)
        assert_quantity(grid, [1.0, 2.0, 3.0], u.km, xp)

    def test_same_code_on_plain_arrays(self, xp):
        result, spread, grid = _generic(
            xp.asarray([1.0, 2.0, 3.0]), [True, False, True]
        )

        assert not isinstance(result, Quantity)
        assert_allclose(to_numpy(result), [-1.0, 0.0, 1.0])


class TestSubclasses:
    def test_type_hints(self):
        assert Quantity[u.m] == Annotated[Quantity, u.m]
        assert Quantity["length"] == Annotated[Quantity, u.get_physical_type("length")]
        assert Quantity[u.m, (2,), float] == Annotated[Quantity, u.m]
        assert Length[u.m] == Annotated[Length, u.m]

        with pytest.raises(TypeError, match="not a Unit or PhysicalType"):
            Quantity["definitely not a unit"]

    def test_class_of_results(self, xp, ns):
        a = Length(xp.asarray([1.0, 2.0]), u.m)

        assert type(a * 2) is Length
        assert type(a[:1]) is Length
        assert type(a.to(u.cm)) is Length
        assert type(ns.sum(a)) is Length
        # Results with other units are plain quantities.
        assert type(a * a) is Quantity
        assert type(a / u.s) is Quantity
        assert type(ns.sqrt(a)) is Quantity

    def test_class_of_arithmetic_results(self, xp, ns):
        a = Position(xp.asarray([1.0, 2.0]), u.m)

        assert type(-a) is Quantity
        assert type(a + a) is Quantity
        assert type(a * 2) is Quantity
        assert type(ns.sum(a)) is Quantity
        assert type(ns.cumulative_sum(a)) is Quantity

        # Other results keep the class.
        assert type(a[:1]) is Position
        assert type(a * u.one) is Position
        assert type(ns.max(a)) is Position
        assert type(ns.mean(a)) is Position
        assert type(ns.concat([a, a])) is Position

    def test_unit_is_checked(self):
        with pytest.raises(u.UnitTypeError, match="units of length"):
            Length(1.0, u.s)

    def test_values_in_other_units_as_attributes(self, xp):
        a = Height(xp.asarray([1.0, 2.0]), u.m)

        assert_allclose(to_numpy(a.cm), [100.0, 200.0])
        assert "cm" in dir(a)

        with pytest.raises(AttributeError):
            a.s

        with pytest.raises(AttributeError):
            Length(xp.asarray([1.0, 2.0]), u.m).cm

    def test_metadata_is_copied(self, xp, ns):
        a = Tagged(xp.asarray([1.0, 2.0]), u.m, tag="x")

        assert a[:1].tag == "x"
        assert a.to(u.cm).tag == "x"
        assert (a * 2).tag == "x"
        assert (a * u.s).tag == "x"
        assert ns.sum(a).tag == "x"

    def test_subclass_takes_precedence(self, xp):
        # As for numpy overrides, results are created from the first quantity,
        # unless a later one is an instance of a subclass of its class.
        a = q(xp, [1.0, 2.0], u.m)
        b = Tagged(xp.asarray([1.0, 2.0]), u.m, tag="b")
        c = Length(xp.asarray([1.0, 2.0]), u.m)

        assert type(a + b) is Tagged
        assert (a + b).tag == "b"
        assert type(b + a) is Tagged
        assert type(b + c) is Tagged
        assert type(c + b) is Length

    def test_info(self, xp):
        a = q(xp, [1.0, 2.0, 3.0], u.m)
        a.info.name = "distance"

        # Kept for slices and conversions, but not for calculations.
        assert a[:2].info.name == "distance"
        assert a.to(u.cm).info.name == "distance"
        assert (a * 2).info.name is None

    def test_default_equivalencies(self, xp):
        class Spectral(Quantity):
            _equivalencies = u.spectral()

        a = Spectral(xp.asarray([1.0, 2.0]), u.m)
        result = a.to(u.Hz)

        assert type(result) is Spectral
        assert_quantity(result, [299792458.0, 149896229.0], u.Hz, xp)
        assert_allclose(to_numpy(result.to_value(u.m)), [1.0, 2.0])

        with pytest.raises(u.UnitConversionError):
            a.to(u.Hz, equivalencies=None)


class TestEquivalencies:
    def test_enabled_equivalencies(self, xp, ns):
        with u.set_enabled_equivalencies(u.temperature()):
            result = ns.add(q(xp, 0.0, u.deg_C), q(xp, 10.0, u.K))

        assert_quantity(result, -263.15, u.deg_C, xp)

    def test_results_are_not_reused_outside_context(self, xp, ns):
        with u.set_enabled_equivalencies(u.dimensionless_angles()):
            assert_quantity(ns.exp(q(xp, 0.0, u.rad)), 1.0, u.one, xp)

        with pytest.raises(u.UnitTypeError):
            ns.exp(q(xp, 0.0, u.rad))


class TestLazyArrays:
    """Quantities with dask values, including ones with unknown shapes."""

    def setup_method(self):
        da = pytest.importorskip("dask.array")
        x = da.from_array(np.array([1.0, -2.0, 3.0]), chunks=2)
        # Selecting with a mask gives an unknown shape.
        self.value = x[x > 0]

    def test_operations(self):
        a = Quantity(self.value, u.m)
        ns = array_namespace(a)

        assert a.to(u.cm).unit == u.cm
        assert_allclose(a.to(u.cm).value.compute(), [100.0, 300.0])
        assert_allclose((a + Quantity(self.value, u.cm)).value.compute(), [1.01, 3.03])
        assert ns.sum(a).unit == u.m
        assert_allclose(ns.sum(a).value.compute(), 4.0)

    def test_prod(self):
        dimensionless = Quantity(self.value, u.one)
        result = array_namespace(dimensionless).prod(dimensionless)

        assert result.unit == u.one
        assert_allclose(result.value.compute(), 3.0)

        # The unit of the product depends on the unknown number of elements.
        a = Quantity(self.value, u.m)

        with pytest.raises(u.UnitsError, match="not known"):
            array_namespace(a).prod(a)


@pytest.mark.skipif(not HAS_ARRAY_API_STRICT, reason="tests array_api_strict")
class TestDevices:
    """Quantities with array_api_strict values on devices other than the default."""

    def test_results_stay_on_device(self):
        import array_api_strict

        device = array_api_strict.Device("device1")
        a = Quantity(array_api_strict.asarray([1.0, 2.0], device=device), u.m)
        ns = array_namespace(a)

        assert a.device == device
        assert a.to(u.km).device == device
        assert (a + a).device == device
        assert (a * 2).device == device
        assert ns.sum(a).device == device
        assert ns.zeros_like(a).device == device
        assert ns.full_like(a, Quantity(3.0, u.km)).device == device

    def test_to_device(self):
        import array_api_strict

        device = array_api_strict.Device("device1")
        a = Quantity(array_api_strict.asarray([1.0, 2.0], device=device), u.m)
        default = array_api_strict.Device("CPU_DEVICE")

        assert a.to_device(default).device == default

    def test_different_devices(self):
        import array_api_strict

        device = array_api_strict.Device("device1")
        a = Quantity(array_api_strict.asarray([1.0, 2.0], device=device), u.m)
        b = Quantity(array_api_strict.asarray([1.0, 2.0]), u.m)

        with pytest.raises(ValueError, match="different devices"):
            a + b

    def test_device_without_double_precision(self):
        import array_api_strict

        device = array_api_strict.Device("no_float64")
        a = Quantity(array_api_strict.asarray([1, 2], device=device), u.m)

        # Integers become the default floating point type of the device.
        assert a.dtype == array_api_strict.float32
        assert a.to(u.km).dtype == array_api_strict.float32
        assert a.to(u.km).device == device


@pytest.mark.skipif(not HAS_ARRAY_API_STRICT, reason="tests array_api_strict")
def test_masked_quantities_need_numpy_values():
    import array_api_strict

    a = Quantity(array_api_strict.asarray([1.0, 2.0]), u.m)

    with pytest.raises(TypeError, match="numpy arrays"):
        Masked(a, mask=[True, False])
