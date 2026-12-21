# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Test the Quantity class and related."""

import copy
import decimal
import operator
import pickle
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal, assert_array_equal

from astropy import units as u
from astropy.coordinates import Angle, Distance
from astropy.units.quantity import conf
from astropy.utils.exceptions import AstropyDeprecationWarning, AstropyWarning
from astropy.utils.masked import Masked

""" The Quantity class will represent a number + unit + uncertainty """


class TestQuantityCreation:
    def test_1(self):
        # create objects through operations with Unit objects:

        quantity = 11.42 * u.meter  # returns a Quantity object
        assert isinstance(quantity, u.Quantity)
        quantity = u.meter * 11.42  # returns a Quantity object
        assert isinstance(quantity, u.Quantity)

        quantity = 11.42 / u.meter
        assert isinstance(quantity, u.Quantity)
        quantity = u.meter / 11.42
        assert isinstance(quantity, u.Quantity)

        quantity = 11.42 * u.meter / u.second
        assert isinstance(quantity, u.Quantity)

        with pytest.raises(TypeError):
            quantity = 182.234 + u.meter

        with pytest.raises(TypeError):
            quantity = 182.234 - u.meter

        with pytest.raises(TypeError):
            quantity = 182.234 % u.meter

    def test_2(self):
        # create objects using the Quantity constructor:
        _ = u.Quantity(11.412, unit=u.meter)
        _ = u.Quantity(21.52, "cm")
        q3 = u.Quantity(11.412)

        # By default quantities that don't specify a unit are unscaled
        # dimensionless
        assert q3.unit == u.Unit(1)

        with pytest.raises(TypeError):
            u.Quantity(object(), unit=u.m)

    def test_3(self):
        # with pytest.raises(u.UnitsError):
        with pytest.raises(ValueError):  # Until @mdboom fixes the errors in units
            u.Quantity(11.412, unit="testingggg")

    def test_nan_inf(self):
        # Not-a-number
        q = u.Quantity("nan", unit="cm")
        assert np.isnan(q.value)

        q = u.Quantity("NaN", unit="cm")
        assert np.isnan(q.value)

        q = u.Quantity("-nan", unit="cm")  # float() allows this
        assert np.isnan(q.value)

        q = u.Quantity("nan cm")
        assert np.isnan(q.value)
        assert q.unit == u.cm

        # Infinity
        q = u.Quantity("inf", unit="cm")
        assert np.isinf(q.value)

        q = u.Quantity("-inf", unit="cm")
        assert np.isinf(q.value)

        q = u.Quantity("inf cm")
        assert np.isinf(q.value)
        assert q.unit == u.cm

        q = u.Quantity("Infinity", unit="cm")  # float() allows this
        assert np.isinf(q.value)

        # make sure these strings don't parse...
        with pytest.raises(TypeError):
            q = u.Quantity("", unit="cm")

        with pytest.raises(TypeError):
            q = u.Quantity("spam", unit="cm")

    def test_unit_property(self):
        # test getting and setting 'unit' attribute
        q1 = u.Quantity(11.4, unit=u.meter)

        with pytest.raises(AttributeError):
            q1.unit = u.cm

    @pytest.mark.numpy_compat
    def test_preserve_dtype(self):
        """Test that if an explicit dtype is given, it is used, while if not,
        numbers are converted to float (including decimal.Decimal, which
        numpy converts to an object; closes #1419)
        """
        # If dtype is specified, use it, but if not, convert int, bool to float
        q1 = u.Quantity(12, unit=u.m / u.s, dtype=int)
        assert q1.dtype == int

        q2 = u.Quantity(q1)
        assert q2.dtype == float
        assert q2.value == float(q1.value)
        assert q2.unit == q1.unit

        # but we should preserve any float32 or even float16
        a3_32 = np.array([1.0, 2.0], dtype=np.float32)
        q3_32 = u.Quantity(a3_32, u.yr)
        assert q3_32.dtype == a3_32.dtype
        a3_16 = np.array([1.0, 2.0], dtype=np.float16)
        q3_16 = u.Quantity(a3_16, u.yr)
        assert q3_16.dtype == a3_16.dtype
        # items stored as objects by numpy should be converted to float
        # by default
        q4 = u.Quantity(decimal.Decimal("10.25"), u.m)
        assert q4.dtype == float

        # The Array API standard has no object data type.
        q5 = u.Quantity(decimal.Decimal("10.25"), u.m, dtype=object)
        assert q5.dtype == float

    @pytest.mark.numpy_compat
    def test_numpy_style_dtype_inspect(self):
        """Test that if ``dtype=None``, NumPy's dtype inspection is used."""
        q2 = u.Quantity(12, dtype=None)
        assert np.issubdtype(q2.dtype, np.integer)

    @pytest.mark.numpy_compat
    def test_float_dtype_promotion(self):
        """Test that if ``dtype=numpy.inexact``, the minimum precision is float64."""
        q1 = u.Quantity(12, dtype=np.inexact)
        assert not np.issubdtype(q1.dtype, np.integer)
        assert q1.dtype == np.float64

        q2 = u.Quantity(np.float64(12), dtype=np.inexact)
        assert q2.dtype == np.float64

        q3 = u.Quantity(np.float32(12), dtype=np.inexact)
        assert q3.dtype == np.float32

        if hasattr(np, "float16"):
            q3 = u.Quantity(np.float16(12), dtype=np.inexact)
            assert q3.dtype == np.float16

        if hasattr(np, "float128"):
            q4 = u.Quantity(np.float128(12), dtype=np.inexact)
            assert q4.dtype == np.float128

    @pytest.mark.numpy_compat
    def test_copy(self):
        # By default, the values are copied, but not if copy=False

        a = np.arange(10.0)

        q0 = u.Quantity(a, unit=u.m / u.s)
        assert not np.shares_memory(q0.value, a)

        q1 = u.Quantity(a, unit=u.m / u.s, copy=False)
        assert np.shares_memory(q1.value, a)

        q2 = u.Quantity(q0)
        assert not np.shares_memory(q2.value, q0.value)

        q2 = u.Quantity(q0, copy=False)
        assert np.shares_memory(q2.value, q0.value)

        q3 = u.Quantity(q0, q0.unit, copy=False)
        assert np.shares_memory(q3.value, q0.value)

        q4 = u.Quantity(q0, u.cm / u.s, copy=False)
        assert not np.shares_memory(q4.value, q0.value)

    def test_from_subclass(self, xp):
        """Test that quantities created from instances of subclasses are Quantity"""

        class MyQuantitySubclass(u.Quantity):
            pass

        myq = MyQuantitySubclass(xp.arange(10.0), u.m)
        # try both with and without changing the unit
        assert type(u.Quantity(myq)) is u.Quantity
        assert type(u.Quantity(myq, u.km)) is u.Quantity

    @pytest.mark.numpy_compat
    def test_non_quantity_with_unit(self):
        """Test that unit attributes in objects get recognized."""

        class MyQuantityLookalike(np.ndarray):
            pass

        a = np.arange(3.0)
        mylookalike = a.copy().view(MyQuantityLookalike)
        mylookalike.unit = "m"
        q1 = u.Quantity(mylookalike)
        assert isinstance(q1, u.Quantity)
        assert q1.unit is u.m
        assert np.all(q1.value == a)

        q2 = u.Quantity(mylookalike, u.mm)
        assert q2.unit is u.mm
        assert np.all(q2.value == 1000.0 * a)

        q3 = u.Quantity(mylookalike, copy=False)
        assert np.all(q3.value == mylookalike)
        q3[2] = 0
        assert q3[2] == 0.0
        assert mylookalike[2] == 0.0

        mylookalike = a.copy().view(MyQuantityLookalike)
        mylookalike.unit = u.m
        q4 = u.Quantity(mylookalike, u.mm, copy=False)
        q4[2] = 0
        assert q4[2] == 0.0
        assert mylookalike[2] == 2.0

        mylookalike.unit = "nonsense"
        with pytest.raises(TypeError):
            u.Quantity(mylookalike)

    @pytest.mark.numpy_compat
    def test_creation_via_view(self):
        # This works but is no better than 1. * u.m
        q1 = 1.0 << u.m
        assert isinstance(q1, u.Quantity)
        assert q1.unit == u.m
        assert q1.value == 1.0
        # With an array, we get an actual view.
        a2 = np.arange(10.0)
        q2 = a2 << u.m / u.s
        assert isinstance(q2, u.Quantity)
        assert q2.unit == u.m / u.s
        assert np.all(q2.value == a2)
        a2[9] = 0.0
        assert np.all(q2.value == a2)
        # But with a unit change we get a copy.
        q3 = q2 << u.mm / u.s
        assert isinstance(q3, u.Quantity)
        assert q3.unit == u.mm / u.s
        assert np.all(q3.value == a2 * 1000.0)
        a2[8] = 0.0
        assert q3[8].value == 8000.0
        # Without a unit change, we do get a view.
        q4 = q2 << q2.unit
        a2[7] = 0.0
        assert np.all(q4.value == a2)
        with pytest.raises(u.UnitsError):
            q2 << u.s
        # A unit change in an augmented assignment gives a new quantity.
        a2_copy = a2.copy()
        q2 <<= u.mm / u.s
        assert q2.unit == u.mm / u.s
        assert np.all(a2 == a2_copy)
        # Sanity check on the values.
        assert np.all(q2.value == a2_copy * 1000.0)
        a2[8] = -1.0
        # Using quantities, one can also work with strings.
        q5 = q2 << "km/hr"
        assert q5.unit == u.km / u.hr
        assert np.all(q5 == q2)
        # Finally, we can use scalar quantities as units.
        not_quite_a_foot = 30.0 * u.cm
        a6 = np.arange(5.0)
        q6 = a6 << u.Unit(not_quite_a_foot)
        assert q6.unit == u.Unit(not_quite_a_foot)
        assert np.all(q6.to_value(u.cm) == 30.0 * a6)

    def test_rshift_warns(self):
        with (
            pytest.raises(TypeError),
            pytest.warns(AstropyWarning, match="is not implemented") as warning_lines,
        ):
            1 >> u.m
        assert len(warning_lines) == 1
        q = 1.0 * u.km
        with (
            pytest.raises(TypeError),
            pytest.warns(AstropyWarning, match="is not implemented") as warning_lines,
        ):
            q >> u.m
        assert len(warning_lines) == 1
        with (
            pytest.raises(TypeError),
            pytest.warns(AstropyWarning, match="is not implemented") as warning_lines,
        ):
            q >>= u.m
        assert len(warning_lines) == 1
        with pytest.raises(TypeError):
            1.0 >> q


class TestQuantityOperations:
    @pytest.fixture
    def q1(self, xp):
        return u.Quantity(xp.asarray(11.42), u.meter)

    @pytest.fixture
    def q2(self, xp):
        return u.Quantity(xp.asarray(8.0), u.centimeter)

    def test_addition(self, q1, q2, xp):
        # Take units from left object, q1
        new_quantity = q1 + q2
        assert new_quantity.value == 11.5
        assert new_quantity.unit == u.meter

        # Take units from left object, q2
        new_quantity = q2 + q1
        assert new_quantity.value == 1150.0
        assert new_quantity.unit == u.centimeter

        new_q = u.Quantity(xp.asarray(1500.1), u.m) + u.Quantity(xp.asarray(13.5), u.km)
        assert new_q.unit == u.m
        assert new_q.value == 15000.1

    def test_subtraction(self, q1, q2):
        # Take units from left object, q1
        new_quantity = q1 - q2
        assert new_quantity.value == 11.34
        assert new_quantity.unit == u.meter

        # Take units from left object, q2
        new_quantity = q2 - q1
        assert new_quantity.value == -1134.0
        assert new_quantity.unit == u.centimeter

    def test_multiplication(self, q1, q2):
        # Take units from left object, q1
        new_quantity = q1 * q2
        assert new_quantity.value == 91.36
        assert new_quantity.unit == (u.meter * u.centimeter)

        # Take units from left object, q2
        new_quantity = q2 * q1
        assert new_quantity.value == 91.36
        assert new_quantity.unit == (u.centimeter * u.meter)

        # Multiply with a number
        new_quantity = 15.0 * q1
        assert new_quantity.value == 171.3
        assert new_quantity.unit == u.meter

        # Multiply with a number
        new_quantity = q1 * 15.0
        assert new_quantity.value == 171.3
        assert new_quantity.unit == u.meter

        # Multiple with a unit.
        new_quantity = q1 * u.s
        assert new_quantity.value == 11.42
        assert new_quantity.unit == u.Unit("m s")

        # Reverse multiple with a unit.
        new_quantity = u.s * q1
        assert new_quantity.value == 11.42
        assert new_quantity.unit == u.Unit("m s")

    def test_division(self, q1, q2, xp):
        # Take units from left object, q1
        new_quantity = q1 / q2
        assert_array_almost_equal(new_quantity.value, 1.4275, decimal=5)
        assert new_quantity.unit == (u.meter / u.centimeter)

        # Take units from left object, q2
        new_quantity = q2 / q1
        assert_array_almost_equal(new_quantity.value, 0.70052539404553416, decimal=16)
        assert new_quantity.unit == (u.centimeter / u.meter)

        q3 = u.Quantity(xp.asarray(11.4), unit=u.meter)
        q4 = u.Quantity(xp.asarray(10.0), unit=u.second)
        new_quantity = q3 / q4
        assert_array_almost_equal(new_quantity.value, 1.14, decimal=10)
        assert new_quantity.unit == (u.meter / u.second)

        # divide with a number
        new_quantity = q1 / 10.0
        assert new_quantity.value == 1.142
        assert new_quantity.unit == u.meter

        # divide with a number
        new_quantity = 11.42 / q1
        assert new_quantity.value == 1.0
        assert new_quantity.unit == u.Unit("1/m")

        # Divide by a unit.
        new_quantity = q1 / u.s
        assert new_quantity.value == 11.42
        assert new_quantity.unit == u.Unit("m/s")

        # Divide into a unit.
        new_quantity = u.s / q1
        assert new_quantity.value == 1 / 11.42
        assert new_quantity.unit == u.Unit("s/m")

    def test_commutativity(self, q1, xp):
        """Regression test for issue #587."""

        new_q = u.Quantity(xp.asarray(11.42), "m*s")

        assert q1 * u.s == u.s * q1 == new_q
        assert q1 / u.s == u.Quantity(11.42, "m/s")
        assert u.s / q1 == u.Quantity(1 / 11.42, "s/m")

    def test_power(self, q1):
        # raise quantity to a power
        new_quantity = q1**2
        assert_array_almost_equal(new_quantity.value, 130.4164, decimal=5)
        assert new_quantity.unit == u.Unit("m^2")

        new_quantity = q1**3
        assert_array_almost_equal(new_quantity.value, 1489.355288, decimal=7)
        assert new_quantity.unit == u.Unit("m^3")

    @pytest.mark.parametrize(
        "exponent_type",
        [int, float, np.uint64, np.int32, np.float32, u.Quantity, Masked],
    )
    def test_quantity_as_power(self, exponent_type):
        # raise unit to a dimensionless Quantity power
        # regression test for https://github.com/astropy/astropy/issues/16260
        q = u.m ** exponent_type(2)
        assert q == u.m**2

    @pytest.mark.numpy_compat
    def test_matrix_multiplication(self):
        a = np.eye(3)
        q = a * u.m
        result1 = q @ a
        assert np.all(result1 == q)
        result2 = a @ q
        assert np.all(result2 == q)
        result3 = q @ q
        assert np.all(result3 == a * u.m**2)
        q2 = np.array(
            [[[1., 0., 0.],
              [0., 1., 0.],
              [0., 0., 1.]],
             [[0., 1., 0.],
              [0., 0., 1.],
              [1., 0., 0.]],
             [[0., 0., 1.],
              [1., 0., 0.],
              [0., 1., 0.]]]
        ) / u.s  # fmt: skip
        result4 = q @ q2
        assert np.all(result4 == np.matmul(a, q2.value) * q.unit * q2.unit)

    def test_unary(self, q1):
        # Test the minus unary operator

        new_quantity = -q1
        assert new_quantity.value == -q1.value
        assert new_quantity.unit == q1.unit

        new_quantity = -(-q1)  # noqa: B002
        assert new_quantity.value == q1.value
        assert new_quantity.unit == q1.unit

        # Test the plus unary operator

        new_quantity = +q1
        assert new_quantity.value == q1.value
        assert new_quantity.unit == q1.unit

    def test_abs(self, xp):
        q = u.Quantity(xp.asarray(1.0), u.m / u.s)
        new_quantity = abs(q)
        assert new_quantity.value == q.value
        assert new_quantity.unit == q.unit

        q = u.Quantity(xp.asarray(-1.0), u.m / u.s)
        new_quantity = abs(q)
        assert new_quantity.value == -q.value
        assert new_quantity.unit == q.unit

    def test_incompatible_units(self, xp):
        """When trying to add or subtract units that aren't compatible, throw an error"""

        q1 = u.Quantity(xp.asarray(11.412), unit=u.meter)
        q2 = u.Quantity(xp.asarray(21.52), unit=u.second)

        with pytest.raises(u.UnitsError):
            q1 + q2

    def test_non_number_type(self, xp):
        q1 = u.Quantity(xp.asarray(11.412), unit=u.meter)
        with pytest.raises(TypeError, match=r"unsupported operand type\(s\) for \+"):
            q1 + {"a": 1}

        with pytest.raises(TypeError):
            q1 + u.meter

    def test_dimensionless_operations(self, q1, xp):
        # test conversion to dimensionless
        dq = u.Quantity(xp.asarray(3.0), u.m / u.km)
        dq1 = dq + 1.0 * u.mm / u.km
        assert dq1.value == 3.001
        assert dq1.unit == dq.unit

        dq2 = dq + 1.0
        assert dq2.value == 1.003
        assert dq2.unit == u.dimensionless_unscaled

        # this test will check that operations with dimensionless Quantities
        # don't work
        with pytest.raises(u.UnitsError):
            q1 + u.Quantity(0.1, unit=u.Unit(""))

        with pytest.raises(u.UnitsError):
            q1 - u.Quantity(0.1, unit=u.Unit(""))

    @pytest.mark.numpy_compat
    def test_dimensionless_integer_operations(self):
        # Scaling of integers works.
        q = u.Quantity(np.array([1, 2, 3]), u.m / u.km, dtype=int)
        q2 = q + np.array([4, 5, 6])
        assert q2.unit == u.dimensionless_unscaled
        assert_allclose(q2.value, np.array([4.001, 5.002, 6.003]))
        # Augmented assignments that change the unit give a new quantity.
        q += np.array([1, 2, 3])
        assert q.unit == u.dimensionless_unscaled
        assert_allclose(q.value, np.array([1.001, 2.002, 3.003]))
        q = np.array([1, 2, 3]) * u.km / u.m
        q += np.array([4, 5, 6])
        assert q.unit == u.dimensionless_unscaled
        assert np.all(q.value == np.array([1004, 2005, 3006]))

    def test_complicated_operation(self, xp):
        """Perform a more complicated test"""
        from astropy.units import imperial

        # Multiple units
        distance = u.Quantity(xp.asarray(15.0), u.meter)
        time = u.Quantity(xp.asarray(11.0), u.second)

        velocity = (distance / time).to(imperial.mile / u.hour)
        assert_array_almost_equal(velocity.value, 3.05037, decimal=5)

        G = u.Quantity(xp.asarray(6.673e-11), u.m**3 / u.kg / u.s**2)
        _ = (1.0 / (4.0 * np.pi * G)).to(u.pc**-3 / u.s**-2 * u.kg)

        # Area
        side1 = u.Quantity(xp.asarray(11.0), u.centimeter)
        side2 = u.Quantity(xp.asarray(7.0), u.centimeter)
        area = side1 * side2
        assert_array_almost_equal(area.value, 77.0, decimal=15)
        assert area.unit == u.cm * u.cm

    def test_comparison(self):
        # equality/ non-equality is straightforward for quantity objects
        assert (1 / (u.cm * u.cm)) == 1 * u.cm**-2
        assert 1 * u.m == 100 * u.cm
        assert 1 * u.m != 1 * u.cm

        # when one is a unit, Quantity does not know what to do,
        # but unit is fine with it, so it still works
        unit = u.cm**3
        q = 1.0 * unit
        assert q.__eq__(unit) is NotImplemented
        assert unit.__eq__(q) is True
        assert q == unit
        q = 1000.0 * u.mm**3
        assert q == unit

        # mismatched types should never work
        assert not 1.0 * u.cm == 1.0
        assert 1.0 * u.cm != 1.0

        for quantity in (1.0 * u.cm, 1.0 * u.dimensionless_unscaled):
            with pytest.raises(ValueError, match="ambiguous"):
                bool(quantity)

    def test_numeric_converters(self, xp):
        # float, int, long, and __index__ should only work for single
        # quantities, of appropriate type, and only if they are dimensionless.
        # for index, this should be unscaled as well
        # (Check on __index__ is also a regression test for #1557)

        # quantities with units should never convert, or be usable as an index
        q1 = u.Quantity(xp.asarray(1.0), u.m)

        converter_err_msg = (
            "only dimensionless scalar quantities can be converted to Python scalars"
        )
        index_err_msg = (
            "only integer dimensionless scalar quantities "
            "can be converted to a Python index"
        )
        with pytest.raises(TypeError) as exc:
            float(q1)
        assert exc.value.args[0] == converter_err_msg

        with pytest.raises(TypeError) as exc:
            int(q1)
        assert exc.value.args[0] == converter_err_msg

        # We used to test `q1 * ['a', 'b', 'c'] here, but that that worked
        # at all was a really odd confluence of bugs.  Since it doesn't work
        # in numpy >=1.10 any more, just go directly for `__index__` (which
        # makes the test more similar to the `int`, `long`, etc., tests).
        with pytest.raises(TypeError) as exc:
            q1.__index__()
        assert exc.value.args[0] == index_err_msg

        # dimensionless but scaled is OK, however
        q2 = u.Quantity(xp.asarray(1.23), u.m / u.km)

        assert float(q2) == float(q2.to_value(u.dimensionless_unscaled))
        assert int(q2) == int(q2.to_value(u.dimensionless_unscaled))

        with pytest.raises(TypeError) as exc:
            q2.__index__()
        assert exc.value.args[0] == index_err_msg

        # dimensionless unscaled is OK, though for index needs to be int
        q3 = u.Quantity(xp.asarray(1.23), u.dimensionless_unscaled)

        assert float(q3) == 1.23
        assert int(q3) == 1

        with pytest.raises(TypeError) as exc:
            q3.__index__()
        assert exc.value.args[0] == index_err_msg

        # integer dimensionless unscaled is good for all
        q4 = u.Quantity(xp.asarray(2), u.dimensionless_unscaled, dtype=None)

        assert float(q4) == 2.0
        assert int(q4) == 2

        assert q4.__index__() == 2

        # but arrays are not OK
        q5 = u.Quantity(xp.asarray([1.0, 2.0]), u.m)
        with pytest.raises(TypeError) as exc:
            float(q5)
        assert exc.value.args[0] == converter_err_msg

        with pytest.raises(TypeError) as exc:
            int(q5)
        assert exc.value.args[0] == converter_err_msg

        with pytest.raises(TypeError) as exc:
            q5.__index__()
        assert exc.value.args[0] == index_err_msg

    @pytest.mark.numpy_compat
    def test_array_converters(self):
        # Dimensionless quantities give their values without scale
        q = u.Quantity([1.0, 2.0, 3.0], u.m / u.km)
        assert np.all(np.array(q) == np.array([0.001, 0.002, 0.003]))

        # Other quantities have no array without a unit
        with pytest.raises(TypeError, match="would drop the unit"):
            np.array(u.Quantity(1.23, u.m))

        with pytest.raises(TypeError, match="would drop the unit"):
            np.array(u.Quantity([1.0, 2.0, 3.0], u.m))

    def test_index(self, xp):
        val = 123
        out = operator.index(u.Quantity(xp.asarray(val), u.one, dtype=None))
        assert out == val

        with pytest.raises(TypeError):
            operator.index(u.Quantity(xp.asarray(val), u.m, dtype=None))

    def test__index_fails_for_list_multiplication(self):
        # This used to work for numpy <= 1.10, but that's not coming back.
        # See https://github.com/numpy/numpy/issues/5074
        q4 = u.Quantity(2, u.dimensionless_unscaled, dtype=int)
        with pytest.raises(TypeError):
            q4 * ["a", "b", "c"]

    @pytest.mark.numpy_compat
    def test_operators_with_lists(self):
        q = u.Quantity([1.0, 2.0], u.m)
        assert np.all(q * [3, 4] == [3.0, 8.0] * u.m)
        assert np.all((3, 4) * q == [3.0, 8.0] * u.m)
        assert np.all(u.Quantity([1.0, 2.0]) + [3, 4] == [4.0, 6.0] * u.one)
        with pytest.raises(u.UnitConversionError):
            q + [3, 4]


def test_quantity_conversion(xp):
    q1 = u.Quantity(xp.asarray(0.1), unit=u.meter)
    value = q1.value
    assert value == 0.1
    value_in_km = q1.to_value(u.kilometer)
    assert value_in_km == 0.0001
    new_quantity = q1.to(u.kilometer)
    assert new_quantity.value == 0.0001

    with pytest.raises(u.UnitsError):
        q1.to(u.zettastokes)
    with pytest.raises(u.UnitsError):
        q1.to_value(u.zettastokes)


def test_quantity_ilshift(xp):  # in-place conversion
    q = u.Quantity(xp.asarray(10.0), unit=u.one)

    # Incompatible units. This goes through ilshift and hits a
    # UnitConversionError first in ilshift, then in the unit's rlshift.
    with pytest.raises(u.UnitConversionError):
        q <<= u.rad

    # unless the equivalency is enabled
    with u.add_enabled_equivalencies(u.dimensionless_angles()):
        q <<= u.rad

    assert u.isclose(q, 10 * u.rad)


def test_quantity_round(xp):
    q = u.Quantity(xp.asarray(10.1289), unit=u.s)
    assert u.isclose(round(q), 10 * u.s)


@pytest.mark.numpy_compat
def test_quantity_round_decimals():
    q = u.Quantity(10.1289, unit=u.s)
    assert np.isclose(round(q, 2), 10.13 * u.s)


def test_regression_12964(xp):
    # This will fail if the fix to
    # https://github.com/astropy/astropy/issues/12964 doesn't work.
    x = u.Quantity(xp.asarray(10), u.km, dtype=None)
    x <<= u.pc

    # We add a test that this worked.
    assert x.unit is u.pc
    assert x.dtype == xp.float64


@pytest.mark.numpy_compat
def test_quantity_value_views():
    q1 = u.Quantity([1.0, 2.0], unit=u.meter)
    # views if the unit is the same.
    v1 = q1.value
    v1[0] = 0.0
    assert np.all(q1 == [0.0, 2.0] * u.meter)
    v2 = q1.to_value()
    v2[1] = 3.0
    assert np.all(q1 == [0.0, 3.0] * u.meter)
    v3 = q1.to_value("m")
    v3[0] = 1.0
    assert np.all(q1 == [1.0, 3.0] * u.meter)
    q2 = q1.to("m", copy=False)
    q2[0] = 2 * u.meter
    assert np.all(q1 == [2.0, 3.0] * u.meter)
    v4 = q1.to_value("cm")
    v4[0] = 0.0
    # copy if different unit.
    assert np.all(q1 == [2.0, 3.0] * u.meter)


def test_quantity_conversion_with_equiv(xp):
    q1 = u.Quantity(xp.asarray(0.1), unit=u.meter)
    v2 = q1.to_value(u.Hz, equivalencies=u.spectral())
    assert_allclose(v2, 2997924580.0)
    q2 = q1.to(u.Hz, equivalencies=u.spectral())
    assert_allclose(q2.value, v2)

    q1 = u.Quantity(xp.asarray(0.4), unit=u.arcsecond)
    v2 = q1.to_value(u.au, equivalencies=u.parallax())
    q2 = q1.to(u.au, equivalencies=u.parallax())
    v3 = q2.to_value(u.arcminute, equivalencies=u.parallax())
    q3 = q2.to(u.arcminute, equivalencies=u.parallax())

    assert_allclose(v2, 515662.015)
    assert_allclose(q2.value, v2)
    assert q2.unit == u.au
    assert_allclose(v3, 0.0066666667)
    assert_allclose(q3.value, v3)
    assert q3.unit == u.arcminute


def test_quantity_conversion_equivalency_passed_on(xp):
    class MySpectral(u.Quantity):
        _equivalencies = u.spectral()

        def __quantity_view__(self, obj, unit):
            return obj.view(MySpectral)

        def __quantity_instance__(self, *args, **kwargs):
            return MySpectral(*args, **kwargs)

    q1 = MySpectral(xp.asarray([1000.0, 2000.0]), unit=u.Hz)
    q2 = q1.to(u.nm)
    assert q2.unit == u.nm
    q3 = q2.to(u.Hz)
    assert q3.unit == u.Hz
    assert_allclose(q3.value, q1.value)
    q4 = MySpectral(xp.asarray([1000.0, 2000.0]), unit=u.nm)
    q5 = q4.to(u.Hz).to(u.nm)
    assert q5.unit == u.nm
    assert_allclose(q4.value, q5.value)


def test_self_equivalency():
    assert u.deg.is_equivalent(1 * u.radian)


def test_si(xp):
    q1 = (
        u.Quantity(xp.asarray(10.0), u.m * u.s**2)
        / u.Quantity(xp.asarray(200.0), u.ms) ** 2
    )  # 250 meters
    assert q1.si.value == 250
    assert q1.si.unit == u.m

    q = u.Quantity(xp.asarray(10.0), u.m)  # 10 meters
    assert q.si.value == 10
    assert q.si.unit == u.m

    q = u.Quantity(xp.asarray(10.0), 1 / u.m)  # 10 1 / meters
    assert q.si.value == 10
    assert q.si.unit == (1 / u.m)


def test_cgs(xp):
    q1 = (
        u.Quantity(xp.asarray(10.0), u.cm * u.s**2)
        / u.Quantity(xp.asarray(200.0), u.ms) ** 2
    )  # 250 centimeters
    assert q1.cgs.value == 250
    assert q1.cgs.unit == u.cm

    q = u.Quantity(xp.asarray(10.0), u.m)  # 10 centimeters
    assert q.cgs.value == 1000
    assert q.cgs.unit == u.cm

    q = u.Quantity(xp.asarray(10.0), 1 / u.cm)  # 10 1 / centimeters
    assert q.cgs.value == 10
    assert q.cgs.unit == (1 / u.cm)

    q = u.Quantity(xp.asarray(10.0), u.Pa)  # 10 pascals
    assert q.cgs.value == 100
    assert q.cgs.unit == u.barye


class TestQuantityComparison:
    def test_quantity_equality(self, xp):
        assert u.Quantity(xp.asarray(1000.0), unit="m") == u.Quantity(
            xp.asarray(1.0), unit="km"
        )
        assert not (
            u.Quantity(xp.asarray(1.0), unit="m")
            == u.Quantity(xp.asarray(1.0), unit="km")
        )
        # for ==, !=, return False, True if units do not match
        assert (
            u.Quantity(xp.asarray(1100.0), unit=u.m)
            != u.Quantity(xp.asarray(1.0), unit=u.s)
        ) is True
        assert (
            u.Quantity(xp.asarray(1100.0), unit=u.m)
            == u.Quantity(xp.asarray(1.0), unit=u.s)
        ) is False
        assert (
            u.Quantity(xp.asarray(0.0), unit=u.m)
            == u.Quantity(xp.asarray(0.0), unit=u.s)
        ) is False
        # But allow comparison with 0, +/-inf if latter unitless
        assert u.Quantity(xp.asarray(0.0), u.m) == 0.0
        assert u.Quantity(xp.asarray(1.0), u.m) != 0.0
        assert u.Quantity(xp.asarray(1.0), u.m) != np.inf
        assert u.Quantity(xp.asarray(xp.inf), u.m) == np.inf

    def test_quantity_equality_array(self, xp):
        a = u.Quantity(xp.asarray([0.0, 1.0, 1000.0]), u.m)
        b = u.Quantity(xp.asarray(1.0), u.km)
        eq = a == b
        ne = a != b
        assert_array_equal(eq, [False, False, True])
        assert np.all(eq != ne)
        # For mismatched units, we should just get True, False
        c = u.Quantity(xp.asarray(1.0), u.s)
        eq = a == c
        ne = a != c
        assert eq is False
        assert ne is True
        # Constants are treated as dimensionless, so False too.
        eq = a == 1.0
        ne = a != 1.0
        assert eq is False
        assert ne is True
        # But 0 can have any units, so we can compare.
        eq = a == 0
        ne = a != 0
        assert_array_equal(eq, [True, False, False])
        assert np.all(eq != ne)
        # But we do not extend that to arrays; they should have the same unit.
        d = xp.asarray([0, 1.0, 1000.0])
        eq = a == d
        ne = a != d
        assert eq is False
        assert ne is True

    def test_quantity_comparison(self, xp):
        assert u.Quantity(xp.asarray(1100.0), unit=u.meter) > u.Quantity(
            xp.asarray(1.0), unit=u.kilometer
        )
        assert u.Quantity(xp.asarray(900.0), unit=u.meter) < u.Quantity(
            xp.asarray(1.0), unit=u.kilometer
        )

        with pytest.raises(u.UnitsError):
            assert u.Quantity(xp.asarray(1100.0), unit=u.meter) > u.Quantity(
                xp.asarray(1.0), unit=u.second
            )

        with pytest.raises(u.UnitsError):
            assert u.Quantity(xp.asarray(1100.0), unit=u.meter) < u.Quantity(
                xp.asarray(1.0), unit=u.second
            )

        assert u.Quantity(xp.asarray(1100.0), unit=u.meter) >= u.Quantity(
            xp.asarray(1.0), unit=u.kilometer
        )
        assert u.Quantity(xp.asarray(1000.0), unit=u.meter) >= u.Quantity(
            xp.asarray(1.0), unit=u.kilometer
        )

        assert u.Quantity(xp.asarray(900.0), unit=u.meter) <= u.Quantity(
            xp.asarray(1.0), unit=u.kilometer
        )
        assert u.Quantity(xp.asarray(1000.0), unit=u.meter) <= u.Quantity(
            xp.asarray(1.0), unit=u.kilometer
        )

        with pytest.raises(u.UnitsError):
            assert u.Quantity(xp.asarray(1100.0), unit=u.meter) >= u.Quantity(
                xp.asarray(1.0), unit=u.second
            )

        with pytest.raises(u.UnitsError):
            assert u.Quantity(xp.asarray(1100.0), unit=u.meter) <= u.Quantity(
                xp.asarray(1.0), unit=u.second
            )

        assert u.Quantity(xp.asarray(1200.0), unit=u.meter) != u.Quantity(
            xp.asarray(1.0), unit=u.kilometer
        )


@pytest.mark.numpy_compat
class TestQuantityDisplay:
    scalarintq = u.Quantity(1, unit="m", dtype=int)
    scalarfloatq = u.Quantity(1.3, unit="m")
    arrq = u.Quantity([1, 2.3, 8.9], unit="m")

    scalar_complex_q = u.Quantity(complex(1.0, 2.0))
    scalar_big_complex_q = u.Quantity(complex(1.0, 2.0e27) * 1e25)
    scalar_big_neg_complex_q = u.Quantity(complex(-1.0, -2.0e27) * 1e36)
    arr_complex_q = u.Quantity(np.arange(3) * (complex(-1.0, -2.0e27) * 1e36))
    big_arr_complex_q = u.Quantity(np.arange(125) * (complex(-1.0, -2.0e27) * 1e36))

    def test_dimensionless_quantity_repr(self):
        q2 = u.Quantity(1.0, unit="m-1")
        q3 = u.Quantity(1, unit="m-1", dtype=int)
        assert repr(self.scalarintq * q2) == "<Quantity 1.>"
        assert repr(self.arrq * q2) == "<Quantity [1. , 2.3, 8.9]>"
        assert repr(self.scalarintq * q3) == "<Quantity 1>"

    def test_dimensionless_quantity_str(self):
        q2 = u.Quantity(1.0, unit="m-1")
        q3 = u.Quantity(1, unit="m-1", dtype=int)
        assert str(self.scalarintq * q2) == "1.0"
        assert str(self.scalarintq * q3) == "1"
        assert str(self.arrq * q2) == "[1.  2.3 8.9]"

    def test_dimensionless_quantity_format(self):
        q1 = u.Quantity(3.14)
        assert format(q1, ".2f") == "3.14"
        assert f"{q1:cds}" == "3.14"

    def test_scalar_quantity_str(self):
        assert str(self.scalarintq) == "1 m"
        assert str(self.scalarfloatq) == "1.3 m"

    def test_scalar_quantity_repr(self):
        assert repr(self.scalarintq) == "<Quantity 1 m>"
        assert repr(self.scalarfloatq) == "<Quantity 1.3 m>"

    def test_array_quantity_str(self):
        assert str(self.arrq) == "[1.  2.3 8.9] m"

    def test_array_quantity_repr(self):
        assert repr(self.arrq) == "<Quantity [1. , 2.3, 8.9] m>"

    def test_scalar_quantity_format(self):
        assert format(self.scalarintq, "02d") == "01 m"
        assert format(self.scalarfloatq, ".1f") == "1.3 m"
        assert format(self.scalarfloatq, ".0f") == "1 m"
        assert f"{self.scalarintq:cds}" == "1 m"
        assert f"{self.scalarfloatq:cds}" == "1.3 m"

    def test_to_string(self):
        qscalar = u.Quantity(1.5e14, "m/s")

        # __str__ is the default `format`
        assert str(qscalar) == qscalar.to_string()

        res = "Quantity as KMS: 150000000000.0 km / s"
        assert f"Quantity as KMS: {qscalar.to_string(unit=u.km / u.s)}" == res

        # With precision set
        res = "Quantity as KMS: 1.500e+11 km / s"
        assert (
            f"Quantity as KMS: {qscalar.to_string(precision=3, unit=u.km / u.s)}" == res
        )

        # Precision set + formatter (precision should be overwritten)
        res = "2e+11 km / s"
        assert (
            f"{qscalar.to_string(precision=3, formatter='.0e', unit=u.km / u.s)}" == res
        )

        # Invalid format
        with pytest.raises(ValueError):
            qscalar.to_string(format="test")

        res = r"$1.5 \times 10^{14} \; \mathrm{\frac{m}{s}}$"
        assert qscalar.to_string(format="latex") == res
        assert qscalar.to_string(format="latex", subfmt="inline") == res
        res = r"$\displaystyle 1.5 \times 10^{14} \; \mathrm{\frac{m}{s}}$"
        assert qscalar.to_string(format="latex", subfmt="display") == res

        res = r"$1.5 \times 10^{14} \; \mathrm{m\,s^{-1}}$"
        assert qscalar.to_string(format="latex_inline") == res
        assert qscalar.to_string(format="latex_inline", subfmt="inline") == res
        res = r"$\displaystyle 1.5 \times 10^{14} \; \mathrm{m\,s^{-1}}$"
        assert qscalar.to_string(format="latex_inline", subfmt="display") == res

    @pytest.mark.parametrize(
        "quant, input_unit, format_spec, expected_result",
        [
            pytest.param(
                u.Quantity(1.5e14, "m/s"),
                None,
                ".2e",
                "1.50e+14 m / s",
                id="scientific_notation",
            ),
            pytest.param(
                u.Quantity(0.123, "m/s"),
                None,
                "0.3f",
                "0.123 m / s",
                id="float_format",
            ),
            pytest.param(
                u.Quantity(0.000123, "km/s"),
                "m/s",
                ".2e",
                "1.23e-01 m / s",
                id="scientific_notation_with_zero",
            ),
            pytest.param(
                u.Quantity(1.23456789e15, "m/s"),
                None,
                ".2e",
                "1.23e+15 m / s",
                id="scientific_notation_large_number",
            ),
            pytest.param(
                u.Quantity(123, "m"),
                None,
                ">10",
                "     123.0 m",
                id="right_aligned",
            ),
            pytest.param(
                u.Quantity(123, "m"),
                "km",
                "=+10",
                "+    0.123 km",
                id="sign_alignment_positive",
            ),
            pytest.param(
                u.Quantity(-123, "m"),
                "cm",
                "=+10",
                "-  12300.0 cm",
                id="sign_alignment_negative",
            ),
            pytest.param(
                u.Quantity(123, "m"),
                None,
                "^10",
                "  123.0    m",
                id="center_alignment",
            ),
            pytest.param(
                u.Quantity(123, "m"),
                None,
                "<10",
                "123.0      m",
                id="left_aligned",
            ),
            pytest.param(
                u.Quantity(123, "m"),
                None,
                "010",
                "00000123.0 m",
                id="zero_padding",
            ),
            pytest.param(
                u.Quantity(1234567, "m"),
                None,
                ",",
                "1,234,567.0 m",
                id="thousands_separator",
            ),
            pytest.param(
                u.Quantity(137000000, "lyr"),
                None,
                ">+30,.2e",
                "                     +1.37e+08 lyr",
                id="large_number_complex_format",
            ),
            pytest.param(
                u.Quantity(1234567, "m"),
                None,
                "_",
                "1_234_567.0 m",
                id="custom_separator",
            ),
            pytest.param(
                u.Quantity(2.5 - 1.2j),
                None,
                ".2f",
                "2.50-1.20j",
                id="complex_number_float_format",
            ),
            pytest.param(
                u.Quantity(2.5 - 1.2j),
                None,
                ".2e",
                "2.50e+00-1.20e+00j",
                id="complex_number_scientific_notation",
            ),
            pytest.param(
                u.Quantity(2012, "m/s"),
                None,
                None,
                "2012.0 m / s",
                id="default_format",
            ),
        ],
    )
    def test_format_spec(self, quant, input_unit, format_spec, expected_result):
        assert (
            quant.to_string(formatter=format_spec, unit=input_unit) == expected_result
        )

    @pytest.mark.parametrize(
        "quant, input_unit, format_spec, format, expected_result",
        [
            pytest.param(
                u.Quantity(2.5 - 1.2j),
                None,
                None,
                "latex",
                r"$(2.5-1.2i) \; \mathrm{}$",
                id="complex_number_latex_default",
            ),
            pytest.param(
                u.Quantity(1.2e3, "m"),
                None,
                None,
                "latex",
                r"$1200 \; \mathrm{m}$",
                id="complex_number_latex_default",
            ),
            pytest.param(
                u.Quantity(2.5 - 1.2j),
                None,
                "+.2f",
                "latex",
                r"$(+2.50-1.20i) \; \mathrm{}$",
                id="complex_number_latex_positive_format",
            ),
            pytest.param(
                u.Quantity(2.5 - 1.2j),
                None,
                "-.2f",
                "latex",
                r"$(2.50-1.20i) \; \mathrm{}$",
                id="complex_number_latex_negative_format",
            ),
            pytest.param(
                u.Quantity(2.5 - 1.2j),
                None,
                ">+20.5f",
                "latex",
                r"$(+2.50000-1.20000i) \; \mathrm{}$",
                id="complex_number_latex_positive_alignment",
            ),
            pytest.param(
                u.Quantity(137000000, "lyr"),
                None,
                ">+30,.2e",
                "latex",
                r"$+1.37 \times 10^{8} \; \mathrm{lyr}$",
                id="large_number_latex_complex_format",
            ),
            pytest.param(
                u.Quantity(2.5 - 1.2j),
                None,
                " .2f",
                "latex",
                r"$( 2.50-1.20i) \; \mathrm{}$",
                id="complex_number_latex_space_format",
            ),
            pytest.param(
                u.Quantity(1.23456789e15, "m/s"),
                None,
                ".3e",
                "latex",
                r"$1.235 \times 10^{15} \; \mathrm{\frac{m}{s}}$",
                id="scientific_notation_latex_format",
            ),
            pytest.param(
                u.Quantity(123.456, "km/s"),
                None,
                ".2f",
                "latex",
                r"$123.46 \; \mathrm{\frac{km}{s}}$",
                id="float_latex_format",
            ),
            pytest.param(
                u.Quantity(123.456, "m/s"),
                None,
                ".2f",
                "latex_inline",
                r"$123.46 \; \mathrm{m\,s^{-1}}$",
                id="inline_latex_format",
            ),
            pytest.param(
                u.Quantity(123.456, "m/s"),
                None,
                ".3e",
                "latex_inline",
                r"$1.235 \times 10^{2} \; \mathrm{m\,s^{-1}}$",
                id="scientific_notation_inline_latex_format",
            ),
            pytest.param(
                u.Quantity(1239999123, "m/s"),
                None,
                None,
                "latex",
                r"$1.2399991 \times 10^{9} \; \mathrm{\frac{m}{s}}$",
                id="default_exponential_latex_format",
            ),
            pytest.param(
                u.Quantity(2.5 - 1.2j),
                None,
                None,
                "latex",
                r"$(2.5-1.2i) \; \mathrm{}$",
                id="default_complex_latex_format",
            ),
        ],
    )
    def test_format_spec_latex(
        self, quant, input_unit, format_spec, format, expected_result
    ):
        assert (
            quant.to_string(formatter=format_spec, format=format, unit=input_unit)
            == expected_result
        )

    @pytest.mark.parametrize(
        "quant, formatter, expected_result",
        [
            pytest.param(
                1.2345 * u.kg,
                lambda x: f"{float(x):.2f}",
                r"1.23 kg",
                id="explicit_formatting",
            ),
            pytest.param(
                35.0 * u.lyr,
                {
                    "float": lambda x: f"{float(x):.1f}",
                    "int": lambda x: f"{float(x):.3f}",
                },
                r"35.0 lyr",
                id="dictionary_formatters",
            ),
        ],
    )
    def test_formatter(self, quant, formatter, expected_result):
        result = quant.to_string(formatter=formatter)
        assert result == expected_result

    @pytest.mark.parametrize(
        "quant, formatter, format, expected_result",
        [
            pytest.param(
                35.0 * u.lyr,
                {"all": lambda x: f"{float(x):.3f}"},
                "latex",
                r"$35.000 \; \mathrm{lyr}$",
                id="dictionary_formatters_latex",
            ),
            pytest.param(
                1.2345 * u.kg,
                lambda x: f"{float(x):.2f}",
                "latex",
                r"$1.23 \; \mathrm{kg}$",
                id="numerical_formatting_latex",
            ),
            pytest.param(
                35 * u.km / u.s,
                lambda x: f"\\approx {float(x):.1f}",
                "latex",
                r"$\approx 35.0 \; \mathrm{\frac{km}{s}}$",
                id="complex_formatting_latex",
            ),
            pytest.param(
                u.Quantity(2.5 - 1.2j),
                lambda x: f"({x.real:.2f}{x.imag:+.1f}j)",
                "latex",
                r"$(2.50-1.2j) \; \mathrm{}$",
                id="complex_custom_formatting_latex",
            ),
        ],
    )
    def test_formatter_latex(self, quant, formatter, format, expected_result):
        result = quant.to_string(formatter=formatter, format=format)
        assert result == expected_result

    @pytest.mark.parametrize("format_spec", ["b", "o", "x", "c", "s"])
    def test_format_spec_prohibition(self, format_spec):
        qscalar = u.Quantity(123, "m")
        with pytest.raises(ValueError):
            qscalar.to_string(formatter=format_spec)

    def test_repr_latex(self):
        from astropy.units.quantity import conf

        q2scalar = u.Quantity(1.5e14, "m/s")
        assert self.scalarintq._repr_latex_() == r"$1 \; \mathrm{m}$"
        assert self.scalarfloatq._repr_latex_() == r"$1.3 \; \mathrm{m}$"
        assert (
            q2scalar._repr_latex_() == r"$1.5 \times 10^{14} \; \mathrm{\frac{m}{s}}$"
        )
        assert self.arrq._repr_latex_() == r"$[1,~2.3,~8.9] \; \mathrm{m}$"

        # Complex quantities
        assert self.scalar_complex_q._repr_latex_() == r"$(1+2i) \; \mathrm{}$"
        assert (
            self.scalar_big_complex_q._repr_latex_()
            == r"$(1 \times 10^{25}+2 \times 10^{52}i) \; \mathrm{}$"
        )
        assert (
            self.scalar_big_neg_complex_q._repr_latex_()
            == r"$(-1 \times 10^{36}-2 \times 10^{63}i) \; \mathrm{}$"
        )
        assert self.arr_complex_q._repr_latex_() == (
            r"$[(0-0i),~(-1 \times 10^{36}-2 \times 10^{63}i),"
            r"~(-2 \times 10^{36}-4 \times 10^{63}i)] \; \mathrm{}$"
        )
        assert r"\dots" in self.big_arr_complex_q._repr_latex_()

        qmed = np.arange(100) * u.m
        qbig = np.arange(1000) * u.m
        qvbig = np.arange(10000) * 1e9 * u.m

        pops = np.get_printoptions()
        oldlat = conf.latex_array_threshold
        try:
            # check precision behavior
            q = u.Quantity(987654321.123456789, "m/s")
            qa = np.array([7.89123, 123456789.987654321, 0]) * u.cm
            np.set_printoptions(precision=8)
            assert (
                q._repr_latex_() == r"$9.8765432 \times 10^{8} \; \mathrm{\frac{m}{s}}$"
            )
            assert (
                qa._repr_latex_()
                == r"$[7.89123,~1.2345679 \times 10^{8},~0] \; \mathrm{cm}$"
            )
            np.set_printoptions(precision=2)
            assert q._repr_latex_() == r"$9.9 \times 10^{8} \; \mathrm{\frac{m}{s}}$"
            assert qa._repr_latex_() == r"$[7.9,~1.2 \times 10^{8},~0] \; \mathrm{cm}$"

            # check thresholding behavior
            conf.latex_array_threshold = 100  # should be default
            lsmed = qmed._repr_latex_()
            assert r"\dots" not in lsmed
            lsbig = qbig._repr_latex_()
            assert r"\dots" in lsbig
            lsvbig = qvbig._repr_latex_()
            assert r"\dots" in lsvbig

            conf.latex_array_threshold = 1001
            lsmed = qmed._repr_latex_()
            assert r"\dots" not in lsmed
            lsbig = qbig._repr_latex_()
            assert r"\dots" not in lsbig
            lsvbig = qvbig._repr_latex_()
            assert r"\dots" in lsvbig

            conf.latex_array_threshold = -1  # means use the numpy threshold
            np.set_printoptions(threshold=99)
            lsmed = qmed._repr_latex_()
            assert r"\dots" in lsmed
            lsbig = qbig._repr_latex_()
            assert r"\dots" in lsbig
            lsvbig = qvbig._repr_latex_()
            assert r"\dots" in lsvbig
            assert lsvbig.endswith(",~1 \\times 10^{13}] \\; \\mathrm{m}$")
        finally:
            # prevent side-effects from influencing other tests
            np.set_printoptions(**pops)
            conf.latex_array_threshold = oldlat

        qinfnan = [np.inf, -np.inf, np.nan] * u.m
        assert qinfnan._repr_latex_() == r"$[\infty,~-\infty,~{\rm NaN}] \; \mathrm{m}$"

    @pytest.mark.parametrize(
        "q, expected",
        [
            pytest.param(0 * u.imperial.deg_R, r"$0\mathrm{{}^{\circ}R}$", id="deg_R"),
            pytest.param(5 * u.imperial.deg_F, r"$5\mathrm{{}^{\circ}F}$", id="deg_F"),
            pytest.param(10 * u.deg_C, r"$10\mathrm{{}^{\circ}C}$", id="deg_C"),
            pytest.param(20 * u.deg, r"$20\mathrm{{}^{\circ}}$", id="deg"),
            pytest.param(30 * u.arcmin, r"$30\mathrm{{}^{\prime}}$", id="arcmin"),
            pytest.param(40 * u.arcsec, r"$40\mathrm{{}^{\prime\prime}}$", id="arcsec"),
            pytest.param(50 * u.hourangle, r"$50\mathrm{{}^{h}}$", id="hourangle"),
        ],
    )
    def test_repr_latex_superscript_units(self, q, expected):
        # see https://github.com/astropy/astropy/issues/14385
        assert q._repr_latex_() == expected
        assert q.to_string(format="latex") == expected


def test_decompose(xp):
    q1 = u.Quantity(xp.asarray(5.0), u.N)
    assert q1.decompose() == (5 * u.kg * u.m * u.s**-2)


def test_decompose_regression(xp):
    """
    Regression test for bug #1163

    If decompose was called multiple times on a Quantity with an array and a
    scale != 1, the result changed every time. This is because the value was
    being referenced not copied, then modified, which changed the original
    value.
    """
    q = u.Quantity(xp.asarray([1.0, 2.0, 3.0]), u.m / (2.0 * u.km))
    assert_array_equal(q.decompose().value, [0.0005, 0.001, 0.0015])
    assert_array_equal(q.value, [1.0, 2.0, 3.0])
    assert_array_equal(q.decompose().value, [0.0005, 0.001, 0.0015])


@pytest.mark.numpy_compat
def test_arrays():
    """
    Test using quantities with array values
    """

    qsec = u.Quantity(np.arange(10), u.second)
    assert isinstance(qsec.value, np.ndarray)
    assert not qsec.isscalar

    # len and indexing should work for arrays
    assert len(qsec) == len(qsec.value)
    qsecsub25 = qsec[2:5]
    assert qsecsub25.unit == qsec.unit
    assert isinstance(qsecsub25, u.Quantity)
    assert len(qsecsub25) == 3

    # make sure isscalar, len, and indexing behave correctly for non-arrays.
    qsecnotarray = u.Quantity(10.0, u.second)
    assert qsecnotarray.isscalar
    with pytest.raises(TypeError):
        len(qsecnotarray)
    # Scalars are arrays with zero dimensions.
    with pytest.raises(IndexError):
        qsecnotarray[0]

    qseclen0array = u.Quantity(np.array(10), u.second, dtype=int)
    # 0d numpy array should act basically like a scalar
    assert qseclen0array.isscalar
    with pytest.raises(TypeError):
        len(qseclen0array)
    with pytest.raises(IndexError):
        qseclen0array[0]
    assert qseclen0array.value.shape == ()
    assert qseclen0array.value.dtype.kind == "i"

    a = np.array(
        [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 9.0)],
        dtype=[("x", float), ("y", float), ("z", float)],
    )
    qkpc = u.Quantity(a, u.kpc)
    assert not qkpc.isscalar
    qkpc0 = qkpc[0]
    assert qkpc0.value == a[0]
    assert qkpc0.unit == qkpc.unit
    assert isinstance(qkpc0, u.Quantity)
    assert qkpc0.isscalar
    qkpcx = qkpc["x"]
    assert np.all(qkpcx.value == a["x"])
    assert qkpcx.unit == qkpc.unit
    assert isinstance(qkpcx, u.Quantity)
    assert not qkpcx.isscalar
    qkpcx1 = qkpc["x"][1]
    assert qkpcx1.unit == qkpc.unit
    assert isinstance(qkpcx1, u.Quantity)
    assert qkpcx1.isscalar
    qkpc1x = qkpc[1]["x"]
    assert qkpc1x.isscalar
    assert qkpc1x == qkpcx1

    # can also create from lists, will auto-convert to arrays
    qsec = u.Quantity(list(range(10)), u.second)
    assert isinstance(qsec.value, np.ndarray)

    # quantity math should work with arrays
    assert_array_equal((qsec * 2).value, (np.arange(10) * 2))
    assert_array_equal((qsec / 2).value, (np.arange(10) / 2))
    # quantity addition/subtraction should *not* work with arrays b/c unit
    # ambiguous
    with pytest.raises(u.UnitsError):
        assert_array_equal((qsec + 2).value, (np.arange(10) + 2))
    with pytest.raises(u.UnitsError):
        assert_array_equal((qsec - 2).value, (np.arange(10) + 2))

    # should create by unit multiplication, too
    qsec2 = np.arange(10) * u.second
    qsec3 = u.second * np.arange(10)

    assert np.all(qsec == qsec2)
    assert np.all(qsec2 == qsec3)

    # make sure numerical-converters fail when arrays are present
    with pytest.raises(TypeError):
        float(qsec)
    with pytest.raises(TypeError):
        int(qsec)


def test_array_indexing_slicing(xp):
    q = u.Quantity(xp.asarray([1.0, 2.0, 3.0]), u.m)
    assert q[0] == 1.0 * u.m
    assert_array_equal(q[0:2].value, [1.0, 2.0])
    assert q[0:2].unit == u.m


@pytest.mark.numpy_compat
def test_array_setslice():
    q = np.array([1.0, 2.0, 3.0]) * u.m
    q[1:2] = np.array([400.0]) * u.cm
    assert np.all(q == np.array([1.0, 4.0, 3.0]) * u.m)


def test_inverse_quantity(xp):
    """
    Regression test from issue #679
    """
    q = u.Quantity(xp.asarray(4.0), u.meter / u.second)
    qot = q / 2
    toq = 2 / q
    npqot = q / xp.asarray(2.0)

    assert npqot.value == 2.0
    assert npqot.unit == (u.meter / u.second)

    assert qot.value == 2.0
    assert qot.unit == (u.meter / u.second)

    assert toq.value == 0.5
    assert toq.unit == (u.second / u.meter)


def test_quantity_mutability(xp):
    q = u.Quantity(xp.asarray(9.8), u.meter / u.second / u.second)

    with pytest.raises(AttributeError):
        q.value = 3

    with pytest.raises(AttributeError):
        q.unit = u.kg


def test_quantity_initialized_with_quantity(xp):
    q1 = u.Quantity(xp.asarray(60.0), u.second)

    q2 = u.Quantity(q1, u.minute)
    assert q2.value == 1

    q3 = u.Quantity([q1, q2], u.second)
    assert q3[0].value == 60
    assert q3[1].value == 60

    q4 = u.Quantity([q2, q1])
    assert q4.unit == q2.unit
    assert q4[0].value == 1
    assert q4[1].value == 1


def test_quantity_string_unit():
    # Products and divisions with strings were deprecated in v7.1.
    with pytest.raises(TypeError):
        1.0 * u.m / "s"

    with pytest.raises(TypeError):
        (1.0 * u.m) * "m"


def test_quantity_invalid_unit_string():
    with (
        pytest.raises(ValueError),
        pytest.warns(AstropyDeprecationWarning, match="^products involving .* a 'str'"),
    ):
        "foo" * u.m


def test_implicit_conversion(xp):
    q = u.Quantity(xp.asarray(1.0), u.meter)
    # Manually turn this on to simulate what might happen in a subclass
    q._include_easy_conversion_members = True
    assert_allclose(q.centimeter, 100)
    assert_allclose(q.cm, 100)
    assert_allclose(q.parsec, 3.240779289469756e-17)


def test_implicit_conversion_autocomplete():
    q = u.Quantity(1.0, u.meter)
    # Manually turn this on to simulate what might happen in a subclass
    q._include_easy_conversion_members = True
    q.foo = 42

    attrs = dir(q)
    assert "centimeter" in attrs
    assert "cm" in attrs
    assert "parsec" in attrs
    assert "foo" in attrs
    assert "to" in attrs
    assert "value" in attrs
    # Something from the base class, object
    assert "__setattr__" in attrs

    with pytest.raises(AttributeError):
        q.l


def test_quantity_iterability(xp):
    """Regressiont est for issue #878.

    Scalar quantities should not be iterable and should raise a type error on
    iteration.
    """

    q1 = u.Quantity(xp.asarray([15.0, 17.0]), u.m)
    assert np.iterable(q1)

    q2 = next(iter(q1))
    assert q2 == 15.0 * u.m
    assert not np.iterable(q2)
    with pytest.raises(TypeError):
        iter(q2)


def test_copy(xp):
    q1 = u.Quantity(xp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), unit=u.m)
    q2 = q1.copy()

    assert_array_equal(q1.value, q2.value)
    assert q1.unit == q2.unit
    assert q1.dtype == q2.dtype
    assert q1.value is not q2.value


def test_deepcopy(xp):
    q1 = u.Quantity(xp.asarray([1.0, 2.0, 3.0]), unit=u.m)
    q2 = copy.deepcopy(q1)

    assert isinstance(q2, u.Quantity)
    assert_array_equal(q1.value, q2.value)
    assert q1.unit == q2.unit
    assert q1.dtype == q2.dtype

    assert q1.value is not q2.value


@pytest.mark.numpy_compat
def test_equality_numpy_scalar():
    """
    A regression test to ensure that numpy scalars are correctly compared
    (which originally failed due to the lack of ``__array_priority__``).
    """
    assert 10 != 10.0 * u.m
    assert np.int64(10) != 10 * u.m
    assert 10 * u.m != np.int64(10)


def test_quantity_pickelability(xp):
    """
    Testing pickleability of quantity
    """

    q1 = u.Quantity(xp.arange(10.0), u.m)

    q2 = pickle.loads(pickle.dumps(q1))

    assert_array_equal(q1.value, q2.value)
    assert q1.unit.is_equivalent(q2.unit)
    assert q1.unit == q2.unit


def test_quantity_initialisation_from_string():
    q = u.Quantity("1")
    assert q.unit == u.dimensionless_unscaled
    assert q.value == 1.0
    q = u.Quantity("1.5 m/s")
    assert q.unit == u.m / u.s
    assert q.value == 1.5
    assert u.Unit(q) == u.Unit("1.5 m/s")
    q = u.Quantity(".5 m")
    assert q == u.Quantity(0.5, u.m)
    q = u.Quantity("-1e1km")
    assert q == u.Quantity(-10, u.km)
    q = u.Quantity("-1e+1km")
    assert q == u.Quantity(-10, u.km)
    q = u.Quantity("+.5km")
    assert q == u.Quantity(0.5, u.km)
    q = u.Quantity("+5e-1km")
    assert q == u.Quantity(0.5, u.km)
    q = u.Quantity("5", u.m)
    assert q == u.Quantity(5.0, u.m)
    q = u.Quantity("5 km", u.m)
    assert q.value == 5000.0
    assert q.unit == u.m
    q = u.Quantity("5Em")
    assert q == u.Quantity(5.0, u.Em)

    with pytest.raises(TypeError):
        u.Quantity("")
    with pytest.raises(TypeError):
        u.Quantity("m")
    with pytest.raises(TypeError):
        u.Quantity("1.2.3 deg")
    with pytest.raises(TypeError):
        u.Quantity("1+deg")
    with pytest.raises(TypeError):
        u.Quantity("1-2deg")
    with pytest.raises(TypeError):
        u.Quantity("1.2e-13.3m")
    with pytest.raises(TypeError):
        u.Quantity(["5"])
    with pytest.raises(TypeError):
        u.Quantity(np.array(["5"]))
    with pytest.raises(TypeError):
        u.Quantity("['1' '5' '8']")
    with pytest.raises(TypeError):
        u.Quantity("[1, 'two', 9]")
    with pytest.raises(TypeError):
        u.Quantity("[1, 4 9]")
    with pytest.raises(ValueError):
        u.Quantity("5E")
    with pytest.raises(ValueError):
        u.Quantity("5 foo")


@pytest.mark.parametrize("unit_str", ["", "eV", "  cm"])
@pytest.mark.parametrize(
    "array_str",
    (
        "[7,  8,  9]",
        "[7,8,9]",
        "[7,8,9,]",
        "[7,  8,  9,]",
        "[7. 8. 9.]",
        "[7.  8.   9.]",
        "[7 8 9]",
        "[7  8  9]",
        "[7   8     9]",
    ),
)
def test_quantity_initialisation_string_array(array_str, unit_str):
    q = u.Quantity(array_str + unit_str)
    assert q.unit == unit_str
    assert_array_equal(q.value, np.array([7.0, 8.0, 9.0]))


@pytest.mark.numpy_compat
def test_unsupported():
    q1 = np.arange(10) * u.m

    with pytest.raises(TypeError):
        np.bitwise_and(q1, q1)


def test_unit_identity():
    q = 1.0 * u.hour
    assert q.unit is u.hour


def test_quantity_to_view(xp):
    q1 = u.Quantity(xp.asarray([1000.0, 2000.0]), u.m)
    q2 = q1.to(u.km)
    assert q1.value[0] == 1000
    assert q2.value[0] == 1


def test_quantity_tuple_power():
    with pytest.raises(TypeError):
        (5.0 * u.m) ** (1, 2)


def test_quantity_fraction_power(xp):
    q = u.Quantity(xp.asarray(25.0), u.m**2) ** Fraction(1, 2)
    assert q.value == 5.0
    assert q.unit == u.m
    # Regression check to ensure we didn't create an object type by raising
    # the value of the quantity to a Fraction. [#3922]
    assert q.dtype == xp.float64


def test_quantity_from_table():
    """
    Checks that units from tables are respected when converted to a Quantity.
    This also generically checks the use of *anything* with a `unit` attribute
    passed into Quantity
    """
    from astropy.table import Table

    t = Table(data=[np.arange(5), np.arange(5)], names=["a", "b"])
    t["a"].unit = u.kpc

    qa = u.Quantity(t["a"])
    assert qa.unit == u.kpc
    assert_array_equal(qa.value, t["a"])

    qb = u.Quantity(t["b"])
    assert qb.unit == u.dimensionless_unscaled
    assert_array_equal(qb.value, t["b"])

    # This does *not* auto-convert, because it's not necessarily obvious that's
    # desired.  Instead we revert to standard `Quantity` behavior
    qap = u.Quantity(t["a"], u.pc)
    assert qap.unit == u.pc
    assert_array_equal(qap.value, t["a"] * 1000)

    qbp = u.Quantity(t["b"], u.pc)
    assert qbp.unit == u.pc
    assert_array_equal(qbp.value, t["b"])

    # Also check with a function unit (regression test for gh-8430)
    t["a"].unit = u.dex(u.cm / u.s**2)
    fq = u.Dex(t["a"])
    assert fq.unit == u.dex(u.cm / u.s**2)
    assert_array_equal(fq.value, t["a"])

    with pytest.raises(u.UnitTypeError):
        u.Quantity(t["a"])


@pytest.mark.numpy_compat
def test_assign_slice_with_quantity_like():
    # Regression tests for gh-5961
    from astropy.table import Column, Table

    # first check directly that we can use a Column to assign to a slice.
    c = Column(np.arange(10.0), unit=u.mm)
    q = u.Quantity(c)
    q[:2] = c[:2]
    # next check that we do not fail the original problem.
    t = Table()
    t["x"] = np.arange(10) * u.mm
    t["y"] = np.ones(10) * u.mm
    assert type(t["x"]) is Column

    xy = np.vstack([t["x"], t["y"]]).T * u.mm
    ii = [0, 2, 4]

    assert xy[ii, 0].unit == t["x"][ii].unit
    # should not raise anything
    xy[ii, 0] = t["x"][ii]


def test_insert(xp):
    """
    Test Quantity.insert method.  This does not test the full capabilities
    of the underlying np.insert, but hits the key functionality for
    Quantity.
    """
    q = u.Quantity(xp.asarray([1.0, 2.0]), u.m)

    # Insert a compatible float with different units
    q2 = q.insert(0, 1 * u.km)
    assert_array_equal(q2.value, [1000, 1, 2])
    assert q2.unit is u.m
    assert q2.dtype == xp.float64

    q2 = q.insert(1, [1, 2] * u.km)
    assert_array_equal(q2.value, [1, 1000, 2000, 2])
    assert q2.unit is u.m

    # Cannot convert 1.5 * u.s to m
    with pytest.raises(u.UnitsError):
        q.insert(1, 1.5 * u.s)

    # Tests with multi-dim quantity
    q = u.Quantity(xp.asarray([[1.0, 2.0], [3.0, 4.0]]), u.m)
    q2 = q.insert(1, [10, 20] * u.m, axis=0)
    assert_array_equal(q2.value, [[1, 2], [10, 20], [3, 4]])

    q2 = q.insert(1, [10, 20] * u.m, axis=1)
    assert_array_equal(q2.value, [[1, 10, 2], [3, 20, 4]])

    q2 = q.insert(1, 10 * u.m, axis=1)
    assert_array_equal(q2.value, [[1, 10, 2], [3, 10, 4]])


@pytest.mark.numpy_compat
def test_repr_array_of_quantity():
    """
    Test print/repr of object arrays of Quantity objects with different
    units.

    Regression test for the issue first reported in
    https://github.com/astropy/astropy/issues/3777
    """

    a = np.empty(2, dtype=object)
    a[0] = 1 * u.m
    a[1] = 2 * u.s
    assert repr(a) == "array([<Quantity 1. m>, <Quantity 2. s>], dtype=object)"
    assert str(a) == "[<Quantity 1. m> <Quantity 2. s>]"


class TestSpecificTypeQuantity:
    def setup_method(self):
        class Length(u.SpecificTypeQuantity):
            _equivalent_unit = u.m

        class Length2(Length):
            _default_unit = u.m

        class Length3(Length):
            _unit = u.m

        self.Length = Length
        self.Length2 = Length2
        self.Length3 = Length3

    def test_creation(self, xp):
        l = self.Length(u.Quantity(xp.arange(10.0), u.km))
        assert type(l) is self.Length
        with pytest.raises(u.UnitTypeError):
            self.Length(u.Quantity(xp.arange(10.0), u.hour))

        with pytest.raises(u.UnitTypeError):
            self.Length(xp.arange(10.0))

        l2 = self.Length2(xp.arange(5.0))
        assert type(l2) is self.Length2
        assert l2._default_unit is self.Length2._default_unit

        with pytest.raises(u.UnitTypeError):
            self.Length3(xp.arange(10.0))

    def test_operation_precedence_and_fallback(self, xp):
        l = self.Length(u.Quantity(xp.arange(5.0), u.cm))
        sum1 = l + 1.0 * u.m
        assert type(sum1) is self.Length
        sum2 = 1.0 * u.km + l
        assert type(sum2) is self.Length
        sum3 = l + l
        assert type(sum3) is self.Length
        res1 = l * (1.0 * u.m)
        assert type(res1) is u.Quantity
        res2 = l * l
        assert type(res2) is u.Quantity


def test_unit_class_override(xp):
    class MyQuantity(u.Quantity):
        pass

    my_unit = u.Unit("my_deg", u.deg)
    my_unit._quantity_class = MyQuantity
    q1 = u.Quantity(xp.asarray(1.0), my_unit)
    assert type(q1) is u.Quantity
    # Results with the unit are instances of its quantity class.
    q2 = u.Quantity(xp.asarray(1.0), u.deg).to(my_unit)
    assert type(q2) is MyQuantity


class QuantityMimic:
    def __init__(self, value, unit):
        self.value = value
        self.unit = unit

    def __array__(self, dtype=None, copy=None):
        return np.array(self.value, dtype=dtype, copy=copy)


class QuantityMimic2(QuantityMimic):
    def to(self, unit):
        return u.Quantity(self.value, self.unit).to(unit)

    def to_value(self, unit):
        return u.Quantity(self.value, self.unit).to_value(unit)


class TestQuantityMimics:
    """Test Quantity Mimics that are not ndarray subclasses."""

    @pytest.mark.parametrize("Mimic", (QuantityMimic, QuantityMimic2))
    def test_mimic_input(self, Mimic):
        value = np.arange(10.0)
        mimic = Mimic(value, u.m)
        q = u.Quantity(mimic)
        assert q.unit == u.m
        assert np.all(q.value == value)
        q2 = u.Quantity(mimic, u.cm)
        assert q2.unit == u.cm
        assert np.all(q2.value == 100 * value)

    @pytest.mark.parametrize("Mimic", (QuantityMimic, QuantityMimic2))
    def test_mimic_setting(self, Mimic):
        mimic = Mimic([1.0, 2.0], u.m)
        q = u.Quantity(np.arange(10.0), u.cm)
        q[8:] = mimic
        assert np.all(q[:8].value == np.arange(8.0))
        assert np.all(q[8:].value == [100.0, 200.0])

    def test_mimic_function_unit(self):
        mimic = QuantityMimic([1.0, 2.0], u.dex(u.cm / u.s**2))
        d = u.Dex(mimic)
        assert isinstance(d, u.Dex)
        assert d.unit == u.dex(u.cm / u.s**2)
        assert np.all(d.value == [1.0, 2.0])
        with pytest.raises(u.UnitTypeError):
            u.Quantity(mimic)


@pytest.mark.numpy_compat
def test_numpy_masked_array_of_quantity():
    """numpy masked arrays hold no units; astropy.utils.masked has masked quantities."""
    with pytest.raises(TypeError, match="would drop the unit"):
        np.ma.array([1, 2, 3, 4] * u.kg, mask=[True, False, True, False])


class TestQuantityConvertIntToFloat:
    """Test the ``quantity_convert_int_to_float`` configuration item."""

    # Integers that are not exactly representable as float64.
    VALS = [2741100559643251862, 2733456478647137226]

    @pytest.mark.parametrize("value", ["default", "always"])
    def test_int_is_converted_to_float(self, value, xp):
        with conf.set_temp("quantity_convert_int_to_float", value):
            q = u.Quantity(xp.asarray(self.VALS), u.ct)
        assert q.dtype == xp.float64

    def test_never_keeps_int(self, xp):
        with conf.set_temp("quantity_convert_int_to_float", "never"):
            q = u.Quantity(xp.asarray(self.VALS), u.ct)
        assert q.dtype == xp.int64
        assert_array_equal(q.value, self.VALS)

    @pytest.mark.numpy_compat
    def test_never_applies_to_multiplication(self):
        """The ``value * unit`` idiom goes through the same code path."""
        with conf.set_temp("quantity_convert_int_to_float", "never"):
            assert (np.array(self.VALS) * u.ct).dtype == np.int64

    def test_never_keeps_int_from_quantity(self, xp):
        """The fast path for Quantity input is also covered."""
        with conf.set_temp("quantity_convert_int_to_float", "never"):
            q = u.Quantity(xp.asarray(self.VALS, dtype=xp.int64), u.ct)
            assert u.Quantity(q).dtype == xp.int64
            assert u.Quantity(q, u.ct).dtype == xp.int64

    @pytest.mark.numpy_compat
    @pytest.mark.parametrize("value", ["default", "always", "never"])
    def test_explicit_dtype_wins(self, value):
        """An explicit ``dtype`` is honored whatever the configuration says."""
        with conf.set_temp("quantity_convert_int_to_float", value):
            assert u.Quantity(self.VALS, u.ct, dtype=float).dtype.kind == "f"
            assert u.Quantity([1.5, 2.5], u.ct, dtype=int).dtype.kind == "i"
            assert u.Quantity(self.VALS, u.ct, dtype=None).dtype == np.int64
            # ``np.inexact`` is an explicit request to upcast, distinct from
            # not giving a dtype at all.
            assert u.Quantity(self.VALS, u.ct, dtype=np.inexact).dtype.kind == "f"

    @pytest.mark.numpy_compat
    @pytest.mark.parametrize("value", ["default", "always", "never"])
    @pytest.mark.parametrize(("cls", "unit"), [(Angle, u.deg), (Distance, u.kpc)])
    def test_inherently_float_subclasses(self, cls, unit, value):
        """Subclasses that declare ``dtype=np.inexact`` stay floating point.

        An angle or a distance is inherently a floating point quantity, so these
        request the conversion explicitly and are unaffected by the setting.
        """
        with conf.set_temp("quantity_convert_int_to_float", value):
            assert cls([1, 2], unit).dtype.kind == "f"

    @pytest.mark.numpy_compat
    @pytest.mark.parametrize("value", ["default", "always", "never"])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, bool])
    def test_non_integer_input_unaffected(self, value, dtype):
        """Only integer input is affected, since the default is ``np.inexact``."""
        arr = np.ones(2, dtype=dtype)
        with conf.set_temp("quantity_convert_int_to_float", value):
            assert u.Quantity(arr, u.ct).dtype == arr.dtype

    def test_invalid_value(self):
        with pytest.raises(TypeError, match="Provided value for configuration item"):
            conf.quantity_convert_int_to_float = "sometimes"

    @pytest.mark.numpy_compat
    @pytest.mark.parametrize(
        ("value", "kind"), [("default", "i"), ("always", "f"), ("never", "i")]
    )
    def test_preserve_dtype_by_default_context(self, value, kind):
        """``always`` overrides a context that would otherwise keep integers."""
        with conf.set_temp("quantity_convert_int_to_float", value):
            with u.preserve_dtype_by_default():
                assert u.Quantity(self.VALS, u.ct).dtype.kind == kind
            # The configuration is restored on exit.
            assert conf.quantity_convert_int_to_float == value
