# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Tests of numpy functions on the Array API quantity with numpy arrays as values."""

import io

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astropy import units as u
from astropy.units import Quantity
from astropy.utils.compat.optional_deps import HAS_ARRAY_API_STRICT

pytestmark = pytest.mark.numpy_compat


class MyQuantity(Quantity):
    pass


class Position(Quantity):
    """A quantity whose arithmetic gives plain quantities."""

    def _arithmetic_result(self, function, result):
        return Quantity._new(result.value, result.unit)


class Length(Quantity):
    """A quantity that only holds lengths."""

    def __quantity_subclass__(self, unit):
        if unit.physical_type == "length":
            return type(self), True

        return Quantity, False


class TestUfuncsWithRules:
    """Ufuncs with a rule give the same results as the namespace functions."""

    def test_same_as_operators(self):
        a = Quantity([1.0, 2.0], u.m)
        b = Quantity([10.0, 20.0], u.cm)

        result = np.add(a, b)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.1, 2.2])
        assert_array_equal((a + b).value, result.value)

        result = np.multiply(a, b)

        assert result.unit == u.m * u.cm
        assert_allclose(result.value, [10.0, 40.0])

    def test_one_argument(self):
        result = np.sin(Quantity([30.0, 90.0], u.deg))

        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, [0.5, 1.0])

        result = np.sqrt(Quantity([4.0, 9.0], u.m**2))

        assert result.unit == u.m
        assert_allclose(result.value, [2.0, 3.0])

    def test_comparison_gives_plain_array(self):
        result = np.less(Quantity([1.0, 2.0], u.m), Quantity([150.0, 150.0], u.cm))

        assert type(result) is np.ndarray
        assert_array_equal(result, [True, False])

    def test_power(self):
        result = np.power(Quantity([1.0, 2.0], u.m), 3)

        assert result.unit == u.m**3
        assert_allclose(result.value, [1.0, 8.0])

        result = np.power(2.0, Quantity([100.0, 200.0], u.cm / u.m))

        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, [2.0, 4.0])

        with pytest.raises(u.UnitTypeError, match="Python number"):
            np.power(Quantity([1.0, 2.0], u.m), np.array([2.0, 3.0]))

        with pytest.raises(u.UnitTypeError, match="raise something to a"):
            np.power(3.0, Quantity(4.0, u.m))

    def test_errors_give_ufunc_name(self):
        with pytest.raises(u.UnitTypeError, match="'arcsin'"):
            np.arcsin(Quantity(1.0, u.m))

        with pytest.raises(u.UnitConversionError, match="'add'"):
            np.add(Quantity(1.0, u.m), Quantity(1.0, u.s))

    def test_units_are_not_arguments(self):
        # Operators multiply by units; ufuncs take arrays.
        with pytest.raises(TypeError, match="returned NotImplemented"):
            np.multiply(Quantity(2.0, u.m), u.s)
        with pytest.raises(TypeError, match="returned NotImplemented"):
            np.multiply(u.s, Quantity(2.0, u.m))
        with pytest.raises(TypeError, match="returned NotImplemented"):
            np.add(Quantity(2.0, u.m), u.m)

    def test_numbers_that_can_have_any_unit(self):
        a = Quantity([-1.0, 2.0], u.m)

        assert_array_equal(np.less(a, 0), [True, False])
        assert_array_equal(np.less(a, np.zeros(2)), [True, False])
        assert_array_equal(np.less(a, np.array([np.inf, np.nan])), [True, False])

        with pytest.raises(u.UnitConversionError):
            np.less(a, np.array([0.0, 1.0]))


class TestUfuncsWithoutRules:
    """Other ufuncs are evaluated as for the numpy Quantity class."""

    def test_one_argument(self):
        result = np.deg2rad(Quantity(180.0, u.deg))

        assert result.unit is u.rad
        assert_allclose(result.value, np.pi)

    def test_two_outputs(self):
        fractional, integral = np.modf(Quantity([1.5, 2.25], u.m / u.cm))

        assert fractional.unit is u.dimensionless_unscaled
        assert integral.unit is u.dimensionless_unscaled
        assert_allclose(fractional.value, [0.0, 0.0])
        assert_allclose(integral.value, [150.0, 225.0])

    def test_reduce_and_accumulate(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        result = np.add.reduce(a)

        assert result.unit is u.m
        assert result.value == 6.0

        result = np.add.reduce(a, initial=Quantity(100.0, u.cm))

        assert result.value == 7.0

        result = np.add.reduce(a, initial=np.float64(0.0))

        assert result.value == 6.0

        result = np.add.accumulate(a)

        assert result.unit is u.m
        assert_array_equal(result.value, [1.0, 3.0, 6.0])

        with pytest.raises(u.UnitsError, match="change the unit"):
            np.multiply.reduce(a)

    def test_at(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        np.add.at(a, [0, 2], Quantity(50.0, u.cm))

        assert a.unit is u.m
        assert_array_equal(a.value, [1.5, 2.0, 3.5])

    def test_at_checks_units(self):
        a = np.ones(2)

        with pytest.raises(u.UnitTypeError, match="non-Quantity"):
            np.multiply.at(a, [0], Quantity(3.0, u.m))

        assert_array_equal(a, [1.0, 1.0])

        b = Quantity([1.0, 2.0], u.m)

        with pytest.raises(u.UnitTypeError, match="indices"):
            np.add.at(b, Quantity([0], u.s, dtype=None), Quantity(1.0, u.m))

        assert_array_equal(b.value, [1.0, 2.0])


class TestOutput:
    def test_quantity_output(self):
        a = Quantity([1.0, 2.0], u.m)
        out = Quantity(np.zeros(2), u.s)

        result = np.multiply(a, a, out=out)

        assert result is out
        assert out.unit == u.m**2
        assert_array_equal(out.value, [1.0, 4.0])

    def test_plain_input(self):
        # Plain inputs are dimensionless.
        out = Quantity(np.zeros(2), u.m)

        result = np.absolute([-1.0, 2.0], out=out)

        assert result is out
        assert out.unit is u.dimensionless_unscaled
        assert_array_equal(out.value, [1.0, 2.0])

        # Also numbers that could have any unit.
        out = Quantity(1.0, u.m)

        np.absolute(0, out=out)

        assert out.unit is u.dimensionless_unscaled
        assert out.value == 0.0

    def test_where(self):
        a = Quantity([1.0, 2.0], u.m)
        out = Quantity([10.0, 20.0], u.m)

        np.add(a, a, out=out, where=[True, False])

        assert_array_equal(out.value, [2.0, 20.0])

        # Elements not written would change unit.
        out = Quantity([10.0, 20.0], u.cm)

        with pytest.raises(u.UnitsError, match="'where' is given"):
            np.add(a, a, out=out, where=[True, False])

        assert out.unit is u.cm
        assert_array_equal(out.value, [10.0, 20.0])

        # For reductions, 'where' selects the inputs; the output is written.
        out = Quantity(0.0, u.s)

        np.add.reduce(a, where=[True, False], out=out)

        assert out.unit is u.m
        assert out.value == 1.0

    def test_two_outputs(self):
        out = (Quantity(np.zeros(2), u.m), Quantity(np.zeros(2), u.m))

        result = np.modf(Quantity([1.5, 2.25], u.one), out=out)

        assert result[0] is out[0]
        assert result[1] is out[1]
        assert_array_equal(out[0].value, [0.5, 0.25])
        assert_array_equal(out[1].value, [1.0, 2.0])

    def test_plain_array_output(self):
        out = np.zeros(2)

        result = np.sin(Quantity([30.0, 90.0], u.deg), out=out)

        assert result is out
        assert_allclose(out, [0.5, 1.0])

        with pytest.raises(u.UnitTypeError):
            np.multiply(Quantity([1.0, 2.0], u.m), 2.0, out=out)

    def test_nothing_written_if_output_is_unsuitable(self):
        a = Quantity([1.0, 2.0], u.m)
        out = Quantity([3.0, 4.0], u.s)

        with pytest.raises(TypeError, match="non-quantity"):
            np.less(a, a, out=out)

        with pytest.raises(TypeError, match="cast"):
            np.add(a, a, out=Quantity(np.zeros(2, int), u.m, dtype=None))

        assert out.unit is u.s
        assert_array_equal(out.value, [3.0, 4.0])

    def test_output_class_can_hold_unit(self):
        a = Length([1.0, 2.0], u.m)
        out = Length([3.0, 4.0], u.m)

        with pytest.raises(u.UnitTypeError, match="Cannot store output"):
            np.multiply(a, a, out=out)

        assert out.unit is u.m
        assert_array_equal(out.value, [3.0, 4.0])

        out = Quantity([3.0, 4.0], u.m)
        result = np.multiply(a, a, out=out)

        assert result is out
        assert type(out) is Quantity
        assert out.unit == u.m**2

    def test_where_cannot_be_quantity(self):
        a = np.ones(2)

        with pytest.raises(TypeError, match="all returned NotImplemented"):
            np.add(a, a, out=a, where=Quantity([True, False], u.m))


class TestFunctions:
    def test_concatenate(self):
        a = Quantity([1.0, 2.0], u.m)
        b = Quantity([3.0], u.km)

        result = np.concatenate([a, b])

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 2.0, 3000.0])

        with pytest.raises(u.UnitConversionError):
            np.concatenate([a, Quantity([1.0], u.s)])

    def test_concatenate_plain_arrays(self):
        a = Quantity([1.0, 2.0], u.m)

        # As for other numpy functions, 0, inf and nan can have any unit.
        result = np.concatenate([[0.0], a])

        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 1.0, 2.0])

        result = np.concatenate([np.zeros(1), a])

        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 1.0, 2.0])

        with pytest.raises(u.UnitConversionError):
            np.concatenate([a, [1.0]])

    def test_concatenate_subclass(self):
        result = np.concatenate([Quantity([1.0], u.m), MyQuantity([2.0], u.m)])

        assert type(result) is MyQuantity

    def test_putmask(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        result = np.putmask(a, [True, False, True], Quantity(10.0, u.cm))

        assert result is None
        assert a.unit is u.m
        assert_allclose(a.value, [0.1, 2.0, 0.1])

        with pytest.raises(u.UnitConversionError):
            np.putmask(a, [True, False, True], Quantity(1.0, u.s))

        assert_allclose(a.value, [0.1, 2.0, 0.1])

    def test_putmask_plain_arrays(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        # As for other numpy functions, 0, inf and nan can have any unit.
        np.putmask(a, [True, False, False], 0.0)

        assert_allclose(a.value, [0.0, 2.0, 3.0])

        with pytest.raises(u.UnitConversionError):
            np.putmask(a, [True, False, False], 1.0)

        # A plain array can be given dimensionless values.
        b = np.zeros(2)

        np.putmask(b, [True, False], Quantity(50.0, u.percent))

        assert_allclose(b, [0.5, 0.0])

        with pytest.raises(u.UnitConversionError):
            np.putmask(b, [True, False], Quantity(1.0, u.m))

    def test_svd(self):
        a = Quantity([[3.0, 0.0], [0.0, 4.0]], u.m)

        result = np.linalg.svd(a)

        # Only the singular values have the unit of the input.
        assert type(result) is type(np.linalg.svd(np.eye(2)))
        assert type(result.S) is Quantity
        assert result.S.unit is u.m
        assert_allclose(result.S.value, [4.0, 3.0])
        assert type(result.U) is np.ndarray
        assert type(result.Vh) is np.ndarray

        result = np.linalg.svd(a, compute_uv=False)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [4.0, 3.0])

    def test_sum(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)

        result = np.sum(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, 10.0)

        result = np.sum(a, axis=0, keepdims=True)

        assert result.unit is u.m
        assert_allclose(result.value, [[4.0, 6.0]])

        assert type(np.sum(MyQuantity([1.0, 2.0], u.m))) is MyQuantity

    def test_sum_numpy_arguments(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        result = np.sum(a, where=[True, False, True])

        assert result.unit is u.m
        assert_allclose(result.value, 4.0)

        result = np.sum(a, initial=Quantity(1.0, u.km))

        assert result.unit is u.m
        assert_allclose(result.value, 1006.0)

        # As for other numpy functions, 0, inf and nan can have any unit.
        assert_allclose(np.sum(a, initial=0.0).value, 6.0)

        with pytest.raises(u.UnitConversionError):
            np.sum(a, initial=1.0)

        with pytest.raises(u.UnitConversionError):
            np.sum(a, initial=Quantity(1.0, u.s))

    def test_reductions(self):
        a = Quantity([[1.0, 2.0], [3.0, 6.0]], u.m)

        assert_allclose(np.max(a).value, 6.0)
        assert_allclose(np.min(a, axis=0).value, [1.0, 2.0])
        assert_allclose(np.mean(a, axis=1).value, [1.5, 4.5])
        assert_allclose(np.ptp(a).value, 5.0)
        assert_allclose(np.std(a[0]).value, 0.5)

        for result in (np.max(a), np.min(a), np.mean(a), np.ptp(a), np.std(a)):
            assert type(result) is Quantity
            assert result.unit is u.m

    def test_amax_amin(self):
        a = Quantity([[1.0, 2.0], [3.0, 6.0]], u.m)

        result = np.amax(a, axis=0)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [3.0, 6.0])

        result = np.amin(a, initial=Quantity(50.0, u.cm))

        assert result.unit is u.m
        assert_allclose(result.value, 0.5)

    def test_argmin_argmax(self):
        a = Quantity([[1.0, 6.0], [3.0, 2.0]], u.m)

        # Indices have no unit.
        assert np.argmax(a) == 1
        assert np.argmin(a) == 0
        assert not isinstance(np.argmax(a), Quantity)
        assert_array_equal(np.argmax(a, axis=0), [1, 0])
        assert_array_equal(np.argmin(a, axis=1, keepdims=True), [[0], [1]])

    def test_reductions_numpy_arguments(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        # Arguments are found by name, wherever they are in the signature.
        result = np.max(a, where=[True, True, False], initial=Quantity(1.5, u.km))

        assert result.unit is u.m
        assert_allclose(result.value, 1500.0)

        result = np.std(a, mean=Quantity(200.0, u.cm))

        assert result.unit is u.m
        assert_allclose(result.value, np.sqrt(2 / 3))

        with pytest.raises(u.UnitConversionError):
            np.min(a, initial=Quantity(1.0, u.s))

        # A plain array given as out by position would lose the unit; for
        # max, out comes before keepdims, for mean after dtype.
        out = np.zeros(())

        with pytest.raises(u.UnitTypeError):
            np.max(a, None, out)

        with pytest.raises(u.UnitTypeError):
            np.mean(a, None, None, out)

        assert out == 0.0

    def test_var(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        result = np.var(a)

        assert type(result) is Quantity
        assert result.unit == u.m**2
        assert_allclose(result.value, 2 / 3)

        # The mean is in the unit of the input, not squared.
        result = np.var(a, mean=Quantity(200.0, u.cm), ddof=1)

        assert result.unit == u.m**2
        assert_allclose(result.value, 1.0)

        with pytest.raises(u.UnitConversionError):
            np.var(a, mean=Quantity(2.0, u.m**2))

    def test_prod(self):
        a = Quantity([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], u.m)

        result = np.prod(a)

        assert type(result) is Quantity
        assert result.unit == u.m**6
        assert_allclose(result.value, 720.0)

        # The power is the number of elements multiplied for each result.
        result = np.prod(a, axis=0)

        assert result.unit == u.m**2
        assert_allclose(result.value, [4.0, 10.0, 18.0])

        assert np.prod(a, axis=np.int64(1)).unit == u.m**3
        assert np.prod(a, axis=(0, 1)).unit == u.m**6

    def test_prod_numpy_arguments(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        # initial is a factor in the product, so it has to be dimensionless.
        result = np.prod(a, initial=Quantity(50.0, u.percent))

        assert result.unit == u.m**3
        assert_allclose(result.value, 3.0)

        with pytest.raises(u.UnitConversionError):
            np.prod(a, initial=Quantity(2.0, u.m))

        # With where, the number of elements multiplied can differ between
        # results, so only dimensionless input is possible.
        with pytest.raises(u.UnitsError):
            np.prod(a, where=[True, False, True])

        result = np.prod(
            Quantity([2.0, 3.0, 4.0], u.percent), where=[True, False, True]
        )

        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, 0.0008)

    def test_cumsum(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)

        result = np.cumsum(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 3.0, 6.0, 10.0])
        assert_allclose(np.cumsum(a, axis=1).value, [[1.0, 3.0], [3.0, 7.0]])

    def test_cumprod(self):
        result = np.cumprod(Quantity([[1.0, 2.0], [3.0, 4.0]], u.one), axis=0)

        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, [[1.0, 2.0], [3.0, 8.0]])

        # Scaled dimensionless quantities are converted.
        result = np.cumprod(Quantity([2.0, 3.0], u.percent))

        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, [0.02, 0.0006])

        # Each element would have a different unit.
        with pytest.raises(u.UnitsError):
            np.cumprod(Quantity([1.0, 2.0], u.m))

    def test_cumulative_sum(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)

        result = np.cumulative_sum(a, axis=1)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [[1.0, 3.0], [3.0, 7.0]])

        # The initial 0 is in the unit of the array.
        result = np.cumulative_sum(Quantity([1.0, 2.0], u.m), include_initial=True)

        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 1.0, 3.0])

    def test_cumulative_prod(self):
        result = np.cumulative_prod(Quantity([[1.0, 2.0], [3.0, 4.0]], u.one), axis=0)

        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, [[1.0, 2.0], [3.0, 8.0]])

        # Scaled dimensionless quantities are converted.
        result = np.cumulative_prod(
            Quantity([2.0, 3.0], u.percent), include_initial=True
        )

        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, [1.0, 0.02, 0.0006])

        with pytest.raises(u.UnitsError):
            np.cumulative_prod(Quantity([1.0, 2.0], u.m))

    def test_cumulative_out(self):
        out = Quantity([0.0, 0.0], u.cm)

        result = np.cumulative_sum(Quantity([1.0, 2.0], u.m), out=out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, [1.0, 3.0])

    def test_median(self):
        a = Quantity([[1.0, 2.0, 9.0], [4.0, 6.0, 3.0]], u.m)

        result = np.median(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, 3.5)
        assert_allclose(np.median(a, axis=1, keepdims=True).value, [[2.0], [4.0]])

        out = Quantity(np.zeros(3), u.s)

        assert np.median(a, axis=0, out=out) is out
        assert out.unit is u.m
        assert_allclose(out.value, [2.5, 4.0, 6.0])

    def test_nanmedian(self):
        a = Quantity([[1.0, np.nan, 9.0], [4.0, 6.0, 3.0]], u.m)

        result = np.nanmedian(a, axis=1)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [5.0, 4.0])

    def test_quantile_percentile(self):
        a = Quantity([1.0, 2.0, 3.0, 4.0, 5.0], u.m)

        result = np.quantile(a, 0.25)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, 2.0)

        # A quantity q is converted to the scale the function expects.
        assert_allclose(np.quantile(a, Quantity(75.0, u.percent)).value, 4.0)
        assert_allclose(np.percentile(a, 75.0).value, 4.0)
        assert_allclose(np.percentile(a, Quantity([0.25, 0.75], u.one)).value, [2, 4])

        with pytest.raises(u.UnitConversionError):
            np.quantile(a, Quantity(0.5, u.m))

        out = Quantity(np.zeros(2), u.s)

        assert np.percentile(a, [0.0, 100.0], out=out) is out
        assert out.unit is u.m
        assert_allclose(out.value, [1.0, 5.0])

    def test_nanquantile_nanpercentile(self):
        a = Quantity([1.0, np.nan, 3.0, 5.0], u.m)

        assert_allclose(np.nanquantile(a, 0.5).value, 3.0)
        assert_allclose(np.nanpercentile(a, Quantity(0.5, u.one)).value, 3.0)
        assert np.nanpercentile(a, 50.0).unit is u.m

    def test_shape_functions(self):
        a = Quantity(np.arange(6.0), u.m)
        a.info.name = "x"

        result = np.reshape(a, (1, 2, 3))

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.shape == (1, 2, 3)
        # As for slices, the result is a view, so info is kept.
        assert result.info.name == "x"

        b = result
        assert np.transpose(b).shape == (3, 2, 1)
        assert np.transpose(b, (0, 2, 1)).shape == (1, 3, 2)
        assert np.squeeze(b).shape == (2, 3)
        assert np.ravel(b).shape == (6,)
        assert np.swapaxes(b, 0, 2).shape == (3, 2, 1)
        assert np.moveaxis(b, 0, -1).shape == (2, 3, 1)
        assert np.expand_dims(a, 0).shape == (1, 6)
        assert_allclose(np.transpose(b)[:, 1, 0].value, [3.0, 4.0, 5.0])

        for result in (np.transpose(b), np.squeeze(b), np.ravel(b)):
            assert result.unit is u.m
            assert result.info.name == "x"

        # Calculations do not keep info.
        assert np.sum(a).info.name is None

    def test_flip_functions(self):
        # These name their array m, not a.
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        a.info.name = "x"

        assert_allclose(np.flip(a).value, [[4.0, 3.0], [2.0, 1.0]])
        assert_allclose(np.flip(a, axis=0).value, [[3.0, 4.0], [1.0, 2.0]])
        assert_allclose(np.fliplr(a).value, [[2.0, 1.0], [4.0, 3.0]])
        assert_allclose(np.flipud(a).value, [[3.0, 4.0], [1.0, 2.0]])
        assert_allclose(np.rot90(a).value, [[2.0, 4.0], [1.0, 3.0]])
        assert_allclose(np.rot90(a, 2).value, [[4.0, 3.0], [2.0, 1.0]])
        assert_allclose(np.rot90(a, axes=(1, 0)).value, [[3.0, 1.0], [4.0, 2.0]])

        for result in (np.flip(a), np.fliplr(a), np.flipud(a), np.rot90(a)):
            assert type(result) is Quantity
            assert result.unit is u.m
            assert result.info.name == "x"

    def test_rearrange_functions(self):
        a = Quantity([[3.0, 1.0, 2.0], [6.0, 5.0, 4.0]], u.m)
        a.info.name = "x"

        assert_allclose(np.diagonal(a).value, [3.0, 5.0])
        assert np.rollaxis(a, 1).shape == (3, 2)
        assert np.matrix_transpose(a).shape == (3, 2)
        assert_allclose(np.repeat(a, 2, axis=0).value[:, 0], [3.0, 3.0, 6.0, 6.0])
        assert np.tile(a, 2).shape == (2, 6)
        assert_allclose(np.roll(a, 1, axis=1).value[0], [2.0, 3.0, 1.0])
        assert_allclose(np.take(a, [0, 2], axis=1).value[0], [3.0, 2.0])
        assert_allclose(np.delete(a, 0, axis=1).value[0], [1.0, 2.0])
        assert_allclose(np.sort(a).value[0], [1.0, 2.0, 3.0])
        assert_allclose(np.partition(a, 0).value[:, 0], [1.0, 4.0])
        assert np.diagflat(a).shape == (6, 6)

        for result in (
            np.diagonal(a),
            np.rollaxis(a, 1),
            np.matrix_transpose(a),
            np.repeat(a, 2),
            np.tile(a, 2),
            np.roll(a, 1),
            np.take(a, [0, 2]),
            np.delete(a, 0),
            np.sort(a),
            np.partition(a, 0),
            np.diagflat(a),
        ):
            assert type(result) is Quantity
            assert result.unit is u.m
            # Results of functions without calculation keep info, also when
            # they are copies.
            assert result.info.name == "x"

    def test_trim_zeros(self):
        # trim_zeros names its array filt.
        a = Quantity([0.0, 1.0, 2.0, 0.0], u.m)

        result = np.trim_zeros(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 2.0])

    def test_take_out(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)
        out = Quantity([0.0, 0.0], u.cm)

        result = np.take(a, [0, 2], out=out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, [1.0, 3.0])

    def test_split_functions(self):
        a = Quantity(np.arange(8.0).reshape(2, 2, 2), u.m)
        a.info.name = "x"

        result = np.split(a, 2)

        assert type(result) is list
        assert len(result) == 2
        assert_allclose(result[1].value, [[[4.0, 5.0], [6.0, 7.0]]])

        assert [r.shape for r in np.array_split(a, 3, axis=1)] == [
            (2, 1, 2),
            (2, 1, 2),
            (2, 0, 2),
        ]
        assert np.hsplit(a, 2)[0].shape == (2, 1, 2)
        assert np.vsplit(a, 2)[0].shape == (1, 2, 2)
        assert np.dsplit(a, 2)[0].shape == (2, 2, 1)

        result = np.unstack(a, axis=2)

        assert type(result) is tuple
        assert len(result) == 2
        assert_allclose(result[1].value, [[1.0, 3.0], [5.0, 7.0]])

        for function in (np.split, np.array_split, np.hsplit, np.vsplit, np.dsplit):
            for r in function(a, 2):
                assert type(r) is Quantity
                assert r.unit is u.m
                assert r.info.name == "x"

        for r in np.unstack(a):
            assert type(r) is Quantity
            assert r.unit is u.m
            assert r.info.name == "x"

    def test_compress_extract(self):
        # The array is the second argument, after the condition.
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        a.info.name = "x"

        result = np.compress([True, False], a, axis=1)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.info.name == "x"
        assert_allclose(result.value, [[1.0], [3.0]])

        result = np.compress(condition=[False, True], a=a, axis=0)

        assert_allclose(result.value, [[3.0, 4.0]])

        result = np.extract([[True, False], [False, True]], a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.info.name == "x"
        assert_allclose(result.value, [1.0, 4.0])

    def test_compress_out(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)
        out = Quantity([0.0, 0.0], u.cm)

        result = np.compress([True, False, True], a, out=out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, [1.0, 3.0])

    def test_clip(self):
        # The bounds are converted to the unit of the array.
        a = Quantity([3.0, 1.0, 2.0], u.m)

        result = np.clip(a, Quantity(150.0, u.cm), Quantity(2500.0, u.mm))

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [2.5, 1.5, 2.0])

        result = np.clip(a, Quantity(150.0, u.cm), None)

        assert_allclose(result.value, [3.0, 1.5, 2.0])

        result = np.clip(a, min=Quantity(150.0, u.cm))

        assert_allclose(result.value, [3.0, 1.5, 2.0])

        # Zero can have any unit.
        result = np.clip(Quantity([-1.0, 1.0], u.m), 0, None)

        assert_allclose(result.value, [0.0, 1.0])

        with pytest.raises(u.UnitsError):
            np.clip(a, 1.5, None)

        with pytest.raises(u.UnitsError):
            np.clip(a, Quantity(1.0, u.s), None)

    def test_clip_integer(self):
        # Bounds are not stored, so the result is promoted as for numpy.
        a = Quantity([3, 1, 2], u.m, dtype=int)

        result = np.clip(a, Quantity(1.5, u.m), None)

        assert result.dtype == np.float64
        assert_allclose(result.value, [3.0, 1.5, 2.0])

    def test_clip_out(self):
        a = Quantity([3.0, 1.0, 2.0], u.m)
        out = Quantity([0.0, 0.0, 0.0], u.s)

        result = np.clip(a, Quantity(1.5, u.m), None, out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, [3.0, 1.5, 2.0])

    def test_insert_list(self):
        a = Quantity([5.0, 6.0], u.m)

        result = np.insert(a, 1, [5.0 * u.cm])

        assert result.unit is u.m
        assert_allclose(result.value, [5.0, 0.05, 6.0])

    def test_astype(self):
        a = Quantity([1.0, 2.0], u.m)
        a.info.name = "x"

        result = np.astype(a, np.float32)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.dtype == np.float32
        assert result.info.name == "x"
        assert_allclose(result.value, [1.0, 2.0])

        # Without a copy, the value is shared if the dtype is unchanged.
        assert np.astype(a, np.float64, copy=False).value is a.value

    def test_plain_result_functions(self):
        a = Quantity([[3.0, -np.inf], [0.0, np.inf]], u.m)

        assert_array_equal(np.argsort(a, axis=1), [[1, 0], [0, 1]])
        assert_array_equal(np.argwhere(a), [[0, 0], [0, 1], [1, 1]])
        assert_array_equal(np.flatnonzero(a), [0, 1, 3])
        assert_array_equal(np.isneginf(a), [[False, True], [False, False]])
        assert_array_equal(np.isposinf(a), [[False, False], [False, True]])
        assert_array_equal(np.isreal(a), [[True, True], [True, True]])
        assert_array_equal(np.iscomplex(a), [[False, False], [False, False]])
        assert np.ndim(a) == 2
        assert np.shape(a) == (2, 2)
        assert np.size(a) == 4
        assert np.size(a, axis=0) == 2
        assert np.isrealobj(a)
        assert not np.iscomplexobj(a)

        for result in (
            np.argsort(a),
            np.argwhere(a),
            np.flatnonzero(a),
            np.isneginf(a),
            np.isposinf(a),
            np.isreal(a),
            np.iscomplex(a),
        ):
            assert type(result) is np.ndarray

    def test_plain_result_index_tuples(self):
        a = Quantity([[3.0, 0.0], [0.0, 4.0]], u.m)

        result = np.nonzero(a)

        assert type(result) is tuple
        assert all(type(r) is np.ndarray for r in result)
        assert_array_equal(result[0], [0, 1])
        assert_array_equal(result[1], [0, 1])

        for result in (
            np.diag_indices_from(a),
            np.tril_indices_from(a),
            np.triu_indices_from(a, k=1),
        ):
            assert type(result) is tuple
            assert all(type(r) is np.ndarray for r in result)

        assert_array_equal(np.triu_indices_from(a, k=1)[1], [1])

    def test_plain_result_out(self):
        a = Quantity([-np.inf, 1.0], u.m)
        out = np.zeros(2, dtype=bool)

        result = np.isneginf(a, out=out)

        assert result is out
        assert_array_equal(out, [True, False])

    def test_real_imag(self):
        a = Quantity([1.0 + 2.0j, 3.0 - 4.0j], u.m)
        a.info.name = "x"

        for function, expected in ((np.real, [1.0, 3.0]), (np.imag, [2.0, -4.0])):
            result = function(a)

            assert type(result) is Quantity
            assert result.unit is u.m
            assert result.info.name == "x"
            assert_allclose(result.value, expected)

    def test_rounding(self):
        a = Quantity([1.26, -2.54], u.m)
        a.info.name = "x"

        assert_allclose(np.around(a, 1).value, [1.3, -2.5])
        assert_allclose(np.round(a, decimals=1).value, [1.3, -2.5])

        for result in (np.around(a), np.round(a)):
            assert type(result) is Quantity
            assert result.unit is u.m
            # Calculations do not keep info.
            assert result.info.name is None

    @pytest.mark.filterwarnings("ignore:numpy.fix is deprecated:DeprecationWarning")
    def test_fix(self):
        a = Quantity([1.26, -2.54], u.m)

        result = np.fix(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, -2.0])

    def test_rounding_out(self):
        a = Quantity([1.26, -2.54], u.m)
        out = Quantity([0.0, 0.0], u.cm)

        result = np.round(a, 1, out=out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, [1.3, -2.5])

    def test_angle(self):
        a = Quantity([1.0 + 1.0j, -2.0 + 0.0j], u.m)

        result = np.angle(a)

        assert type(result) is Quantity
        assert result.unit is u.rad
        assert_allclose(result.value, [np.pi / 4, np.pi])

        # Earlier versions gave rad here.
        result = np.angle(a, deg=True)

        assert result.unit is u.deg
        assert_allclose(result.value, [45.0, 180.0])

    def test_products(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        b = Quantity([[1.0, 0.0], [0.0, 2.0]], u.s)

        assert_allclose(np.dot(a, b).value, [[1.0, 4.0], [3.0, 8.0]])
        assert_allclose(np.tensordot(a, b, axes=1).value, [[1.0, 4.0], [3.0, 8.0]])
        assert_allclose(np.linalg.matmul(a, b).value, [[1.0, 4.0], [3.0, 8.0]])
        assert_allclose(
            np.linalg.tensordot(a, b, axes=1).value, [[1.0, 4.0], [3.0, 8.0]]
        )
        assert_allclose(np.kron(a, b).value[0], [1.0, 0.0, 2.0, 0.0])

        for result in (
            np.dot(a, b),
            np.tensordot(a, b),
            np.linalg.matmul(a, b),
            np.linalg.tensordot(a, b),
            np.kron(a, b),
        ):
            assert type(result) is Quantity
            assert result.unit == u.m * u.s

    def test_vector_products(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)
        b = Quantity([4.0, 5.0, 6.0], u.s)

        assert_allclose(np.outer(a, b).value[0], [4.0, 5.0, 6.0])
        assert_allclose(np.linalg.outer(a, b).value[0], [4.0, 5.0, 6.0])
        assert_allclose(np.inner(a, b).value, 32.0)
        assert_allclose(np.vdot(a, b).value, 32.0)
        assert_allclose(np.linalg.vecdot(a, b).value, 32.0)
        assert_allclose(np.cross(a, b).value, [-3.0, 6.0, -3.0])
        assert_allclose(np.linalg.cross(a, b).value, [-3.0, 6.0, -3.0])
        assert_allclose(np.convolve(a, b).value, [4.0, 13.0, 28.0, 27.0, 18.0])
        assert_allclose(np.correlate(a, b).value, 32.0)
        assert_allclose(np.correlate(a, b, mode="full").value[0], 6.0)

        for result in (
            np.outer(a, b),
            np.linalg.outer(a, b),
            np.inner(a, b),
            np.vdot(a, b),
            np.linalg.vecdot(a, b),
            np.cross(a, b),
            np.linalg.cross(a, b),
            np.convolve(a, b),
            np.correlate(a, b),
        ):
            assert type(result) is Quantity
            assert result.unit == u.m * u.s

    def test_products_plain_input(self):
        # Plain arrays are dimensionless.
        a = Quantity([1.0, 2.0], u.m)

        result = np.dot(a, np.array([3.0, 4.0]))

        assert type(result) is Quantity
        assert result.unit == u.m
        assert_allclose(result.value, 11.0)

        result = np.outer(np.array([3.0, 4.0]), a)

        assert result.unit == u.m
        assert_allclose(result.value, [[3.0, 6.0], [4.0, 8.0]])

    def test_products_out(self):
        a = Quantity([1.0, 2.0], u.m)
        b = Quantity([3.0, 4.0], u.s)
        out = Quantity(np.zeros((2, 2)), u.m)

        result = np.outer(a, b, out=out)

        assert result is out
        assert out.unit == u.m * u.s
        assert_allclose(out.value, [[3.0, 4.0], [6.0, 8.0]])

    def test_linalg_same_unit(self):
        a = Quantity([[3.0, 0.0], [0.0, 4.0]], u.m)
        a.info.name = "x"

        assert_allclose(np.trace(a).value, 7.0)
        assert_allclose(np.linalg.trace(a, offset=1).value, 0.0)
        assert_allclose(np.linalg.svdvals(a).value, [4.0, 3.0])

        for result in (np.trace(a), np.linalg.trace(a), np.linalg.svdvals(a)):
            assert type(result) is Quantity
            assert result.unit is u.m
            assert result.info.name is None

    def test_trace_out(self):
        a = Quantity([[3.0, 0.0], [0.0, 4.0]], u.m)
        out = Quantity(0.0, u.cm)

        result = np.trace(a, out=out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, 7.0)

    def test_linalg_rearrange(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        a.info.name = "x"

        assert_allclose(np.linalg.diagonal(a).value, [1.0, 4.0])
        assert_allclose(np.linalg.matrix_transpose(a).value, [[1.0, 3.0], [2.0, 4.0]])

        for result in (np.linalg.diagonal(a), np.linalg.matrix_transpose(a)):
            assert type(result) is Quantity
            assert result.unit is u.m
            assert result.info.name == "x"

    def test_cond(self):
        result = np.linalg.cond(Quantity([[1.0, 0.0], [0.0, 4.0]], u.m))

        assert not isinstance(result, Quantity)
        assert_allclose(result, 4.0)

    def test_norms(self):
        v = Quantity([3.0, 0.0, 4.0], u.m)
        a = Quantity([[3.0, 0.0], [0.0, 4.0]], u.m)

        assert_allclose(np.linalg.norm(v).value, 5.0)
        assert_allclose(np.linalg.norm(a, "nuc").value, 7.0)
        assert_allclose(np.linalg.vector_norm(v, ord=np.inf).value, 4.0)
        assert_allclose(np.linalg.matrix_norm(a, ord=2).value, 4.0)

        for result in (
            np.linalg.norm(v),
            np.linalg.norm(a, "nuc"),
            np.linalg.vector_norm(v),
            np.linalg.matrix_norm(a),
        ):
            assert type(result) is Quantity
            assert result.unit is u.m

    def test_norms_ord_0(self):
        # For ord=0, the norm is the number of nonzero elements.
        v = Quantity([3.0, 0.0, 4.0], u.m)

        for result in (np.linalg.norm(v, 0), np.linalg.vector_norm(v, ord=0)):
            assert type(result) is Quantity
            assert result.unit is u.dimensionless_unscaled
            assert_allclose(result.value, 2.0)

    def test_linalg_inverse(self):
        a = Quantity([[2.0, 0.0], [0.0, 4.0]], u.m)

        results = (
            np.linalg.inv(a),
            np.linalg.tensorinv(a, ind=1),
            np.linalg.pinv(a),
            np.linalg.pinv(a, rcond=Quantity(10.0, u.cm)),
            np.linalg.matrix_power(a, -1),
        )

        for result in results:
            assert type(result) is Quantity
            assert isinstance(result.unit, u.UnitBase)
            assert result.unit == u.m**-1
            assert_allclose(result.value, [[0.5, 0.0], [0.0, 0.25]])

    def test_linalg_det_matrix_power(self):
        a = Quantity([[2.0, 0.0], [0.0, 4.0]], u.m)

        result = np.linalg.det(a)

        assert type(result) is Quantity
        assert result.unit == u.m**2
        assert_allclose(result.value, 8.0)

        result = np.linalg.matrix_power(a, 2)

        assert type(result) is Quantity
        assert result.unit == u.m**2
        assert_allclose(result.value, [[4.0, 0.0], [0.0, 16.0]])

    def test_linalg_solve(self):
        a = Quantity([[2.0, 0.0], [0.0, 4.0]], u.m)
        b = Quantity([2.0, 8.0], u.s)

        for result in (np.linalg.solve(a, b), np.linalg.tensorsolve(a, b)):
            assert type(result) is Quantity
            assert result.unit == u.s / u.m
            assert_allclose(result.value, [1.0, 2.0])

        # Plain arrays are taken to be dimensionless.
        result = np.linalg.solve(a, np.array([2.0, 8.0]))

        assert result.unit == u.m**-1
        assert_allclose(result.value, [1.0, 2.0])

        result = np.linalg.solve(np.array([[2.0, 0.0], [0.0, 4.0]]), b)

        assert result.unit == u.s
        assert_allclose(result.value, [1.0, 2.0])

    def test_linalg_lstsq(self):
        a = Quantity([[1.0], [1.0]], u.m)
        b = Quantity([1.0, 3.0], u.s)

        x, residuals, rank, s = np.linalg.lstsq(a, b)

        assert type(x) is Quantity
        assert x.unit == u.s / u.m
        assert_allclose(x.value, [2.0])
        assert type(residuals) is Quantity
        assert residuals.unit == u.s**2
        assert_allclose(residuals.value, [2.0])
        assert rank == 1
        assert not isinstance(rank, Quantity)
        assert type(s) is Quantity
        assert s.unit is u.m
        assert_allclose(s.value, [np.sqrt(2.0)])

        # rcond is in the unit of the matrix.
        a = Quantity([[1.0, 0.0], [0.0, 4.0]], u.m)
        rcond = Quantity(50.0, u.cm)

        x, residuals, rank, s = np.linalg.lstsq(a, [1.0, 8.0], rcond=rcond)

        assert rank == 1
        assert_allclose(x.value, [0.0, 2.0])

    def test_linalg_matrix_rank(self):
        a = Quantity([[2.0, 0.0], [0.0, 4.0]], u.m)

        assert np.linalg.matrix_rank(a) == 2
        assert not isinstance(np.linalg.matrix_rank(a), Quantity)

        # Tolerances are in the unit of the matrix, except rtol.
        assert np.linalg.matrix_rank(a, tol=Quantity(300.0, u.cm)) == 1
        assert np.linalg.matrix_rank(a, tol=3.0) == 1
        assert np.linalg.matrix_rank(a, rtol=Quantity(60.0, u.percent)) == 1

        with pytest.raises(u.UnitConversionError):
            np.linalg.matrix_rank(a, tol=Quantity(3.0, u.s))

    def test_linalg_decompositions(self):
        a = Quantity([[4.0, 0.0], [0.0, 9.0]], u.m)

        result = np.linalg.cholesky(a)

        assert type(result) is Quantity
        assert result.unit == u.m**0.5
        assert_allclose(result.value, [[2.0, 0.0], [0.0, 3.0]])

        result = np.linalg.qr(a)

        assert type(result) is type(np.linalg.qr(np.eye(2)))
        assert result.Q.unit is u.dimensionless_unscaled
        assert result.R.unit is u.m
        assert_allclose(result.Q.value @ result.R.value, a.value)

        result = np.linalg.qr(a, mode="r")

        assert type(result) is Quantity
        assert result.unit is u.m

    def test_linalg_eigenvalues(self):
        a = Quantity([[4.0, 0.0], [0.0, 9.0]], u.m)

        for result in (np.linalg.eig(a), np.linalg.eigh(a)):
            assert type(result.eigenvalues) is Quantity
            assert result.eigenvalues.unit is u.m
            assert_allclose(result.eigenvalues.value, [4.0, 9.0])
            assert type(result.eigenvectors) is Quantity
            assert result.eigenvectors.unit is u.dimensionless_unscaled
            assert_allclose(result.eigenvectors.value, np.eye(2))

        for result in (np.linalg.eigvals(a), np.linalg.eigvalsh(a)):
            assert type(result) is Quantity
            assert result.unit is u.m
            assert_allclose(result.value, [4.0, 9.0])

    def test_multi_dot(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        b = Quantity([[1.0, 0.0], [0.0, 2.0]], u.s)

        # Plain arrays are dimensionless.
        result = np.linalg.multi_dot([a, b, np.array([[1.0], [1.0]])])

        assert type(result) is Quantity
        assert result.unit == u.m * u.s
        assert_allclose(result.value, [[5.0], [11.0]])

    def test_multi_dot_out(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        b = Quantity([[1.0, 0.0], [0.0, 2.0]], u.s)
        out = Quantity(np.zeros((2, 2)), u.m)

        result = np.linalg.multi_dot([a, b, b], out=out)

        assert result is out
        assert out.unit == u.m * u.s**2
        assert_allclose(out.value, [[1.0, 8.0], [3.0, 16.0]])

    def test_einsum(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        b = Quantity([[1.0, 0.0], [0.0, 2.0]], u.s)

        result = np.einsum("ij,jk->ik", a, b)

        assert type(result) is Quantity
        assert result.unit == u.m * u.s
        assert_allclose(result.value, [[1.0, 4.0], [3.0, 8.0]])

        result = np.einsum("ii", a)

        assert result.unit is u.m
        assert_allclose(result.value, 5.0)

        result = np.einsum("ij,ij->", a, b, optimize=True)

        assert result.unit == u.m * u.s
        assert_allclose(result.value, 9.0)

    def test_einsum_out(self):
        a = Quantity([1.0, 2.0], u.m)
        out = Quantity(0.0, u.s)

        result = np.einsum("i,i", a, a, out=out)

        assert result is out
        assert out.unit == u.m**2
        assert_allclose(out.value, 5.0)

    def test_einsum_subscripts_string_only(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)

        with pytest.raises(ValueError, match="subscripts"):
            np.einsum(a, [0, 1], a, [1, 2])

    def test_unique_values(self):
        a = Quantity([3.0, 1.0, 3.0, 2.0], u.m)

        result = np.unique_values(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(np.sort(result.value), [1.0, 2.0, 3.0])

    def test_unique_results(self):
        # Only the values have the unit of the array.
        a = Quantity([3.0, 1.0, 3.0, 2.0], u.m)

        result = np.unique_all(a)

        assert type(result).__name__ == "UniqueAllResult"
        assert type(result.values) is Quantity
        assert result.values.unit is u.m
        assert_allclose(result.values.value, [1.0, 2.0, 3.0])
        assert type(result.indices) is np.ndarray
        assert_array_equal(result.indices, [1, 3, 0])
        assert type(result.inverse_indices) is np.ndarray
        assert_array_equal(result.inverse_indices, [2, 0, 2, 1])
        assert type(result.counts) is np.ndarray
        assert_array_equal(result.counts, [1, 1, 2])

        result = np.unique_counts(a)

        assert result.values.unit is u.m
        assert_array_equal(result.counts, [1, 1, 2])

        result = np.unique_inverse(a)

        assert result.values.unit is u.m
        assert_array_equal(result.inverse_indices, [2, 0, 2, 1])

    def test_unique(self):
        a = Quantity([3.0, 1.0, 2.0, 1.0], u.m)

        result = np.unique(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 2.0, 3.0])

        # Indices and counts have no unit.
        values, index, inverse, counts = np.unique(
            a, return_index=True, return_inverse=True, return_counts=True
        )

        assert type(values) is Quantity
        assert values.unit is u.m
        assert_allclose(values.value, [1.0, 2.0, 3.0])
        assert type(index) is np.ndarray
        assert_array_equal(index, [1, 2, 0])
        assert type(inverse) is np.ndarray
        assert_array_equal(inverse, [2, 0, 1, 0])
        assert type(counts) is np.ndarray
        assert_array_equal(counts, [2, 1, 1])

    def test_set_operations(self):
        # The second array is converted to the unit of the first.
        a = Quantity([3.0, 1.0, 2.0], u.m)
        b = Quantity([100.0, 400.0], u.cm)

        results = (
            np.intersect1d(a, b),
            np.union1d(a, b),
            np.setdiff1d(a, b),
            np.setxor1d(a, b),
        )

        for result in results:
            assert type(result) is Quantity
            assert result.unit is u.m

        assert_allclose(np.intersect1d(a, b).value, [1.0])
        assert_allclose(np.union1d(a, b).value, [1.0, 2.0, 3.0, 4.0])
        assert_allclose(np.setdiff1d(a, b).value, [2.0, 3.0])
        assert_allclose(np.setxor1d(a, b).value, [2.0, 3.0, 4.0])

        values, index_a, index_b = np.intersect1d(a, b, return_indices=True)

        assert values.unit is u.m
        assert_allclose(values.value, [1.0])
        assert type(index_a) is np.ndarray
        assert_array_equal(index_a, [1])
        assert type(index_b) is np.ndarray
        assert_array_equal(index_b, [0])

        # As for concatenate, 0, inf and nan can have any unit.
        assert_allclose(np.union1d(a, [0.0]).value, [0.0, 1.0, 2.0, 3.0])

        with pytest.raises(u.UnitConversionError):
            np.union1d(a, Quantity([1.0], u.s))

        with pytest.raises(u.UnitConversionError):
            np.setdiff1d(a, [1.0])

    def test_isin(self):
        a = Quantity([3.0, 1.0, 2.0, 1.0], u.m)
        b = Quantity([100.0, 400.0], u.cm)

        result = np.isin(a, b)

        assert type(result) is np.ndarray
        assert_array_equal(result, [False, True, False, True])
        assert_array_equal(np.isin(a, b, invert=True), [True, False, True, False])

        with pytest.raises(u.UnitConversionError):
            np.isin(a, Quantity([1.0], u.s))

    def test_isclose_allclose(self):
        a = Quantity([1.0, 2.0, 0.0], u.m)
        b = Quantity([100.0, 200.1, 0.0], u.cm)

        result = np.isclose(a, b)

        assert type(result) is np.ndarray
        assert_array_equal(result, [True, False, True])
        assert np.allclose(a, b) is False

        # atol is in the unit of the first array, also if given without one.
        assert_array_equal(np.isclose(a, b, atol=Quantity(2.0, u.mm)), [True] * 3)
        assert_array_equal(np.isclose(a, b, atol=0.002), [True] * 3)
        assert np.allclose(a, b, atol=Quantity(2.0, u.mm)) is True

        with pytest.raises(u.UnitConversionError):
            np.isclose(a, Quantity([1.0, 2.0, 0.0], u.s))

        with pytest.raises(u.UnitConversionError):
            np.isclose(a, b, atol=Quantity(1.0, u.s))

    def test_array_equal_equiv(self):
        a = Quantity([1.0, 2.0], u.m)

        assert np.array_equal(a, Quantity([100.0, 200.0], u.cm)) is True
        assert np.array_equal(a, Quantity([100.0, 300.0], u.cm)) is False
        assert np.array_equiv(Quantity([1.0, 1.0], u.m), Quantity(100.0, u.cm)) is True
        assert np.array_equiv(a, Quantity(100.0, u.cm)) is False

        # Arrays with units that cannot be compared are not equal.
        assert np.array_equal(a, Quantity([1.0, 2.0], u.s)) is False
        assert np.array_equal(a, [1.0, 2.0]) is False
        assert np.array_equiv(a, Quantity(1.0, u.s)) is False

        b = Quantity([np.nan, 1.0], u.m)

        assert np.array_equal(b, b) is False
        assert np.array_equal(b, b, equal_nan=True) is True

    def test_count_nonzero(self):
        a = Quantity([[1.0, 0.0], [2.0, 3.0]], u.m)

        assert np.count_nonzero(a) == 3
        assert not isinstance(np.count_nonzero(a), Quantity)

        result = np.count_nonzero(a, axis=0)

        assert type(result) is np.ndarray
        assert_array_equal(result, [2, 1])

    def test_searchsorted(self):
        # The values to insert are converted to the unit of the array.
        a = Quantity([1.0, 2.0, 3.0], u.m)

        assert np.searchsorted(a, Quantity(150.0, u.cm)) == 1
        assert_array_equal(
            np.searchsorted(a, Quantity([150.0, 200.0], u.cm), side="right"), [1, 2]
        )
        assert type(np.searchsorted(a, Quantity([1.0], u.m))) is np.ndarray

        with pytest.raises(u.UnitConversionError):
            np.searchsorted(a, 1.5)
        with pytest.raises(u.UnitConversionError):
            np.searchsorted(a, Quantity(1.5, u.s))

    def test_ediff1d(self):
        a = Quantity([1.0, 2.0, 4.0], u.m)

        result = np.ediff1d(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 2.0])

        # to_end and to_begin are converted to the unit of the array.
        result = np.ediff1d(
            a, to_end=Quantity(100.0, u.cm), to_begin=Quantity([0.0], u.m)
        )

        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 1.0, 2.0, 1.0])

        with pytest.raises(u.UnitConversionError):
            np.ediff1d(a, to_end=1.0)

    def test_memory_functions(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)
        b = Quantity([1.0, 2.0, 3.0], u.m)

        assert np.shares_memory(a, a[1:])
        assert np.may_share_memory(a, a[1:], max_work=0)
        assert not np.shares_memory(a, b)
        assert not np.may_share_memory(a, b)

    def test_dtype_functions(self):
        a = Quantity([1.0, 2.0], u.m)
        b = Quantity(np.array([1, 2], dtype=np.int32), u.s, dtype=np.int32)

        assert np.result_type(a, b, np.float32) == np.float64
        assert np.result_type(b, np.int64) == np.int64
        assert np.can_cast(b, np.float64)
        assert not np.can_cast(a, np.int32)
        assert np.can_cast(a, np.int32, casting="unsafe")
        assert np.common_type(a, b) is np.float64
        assert np.min_scalar_type(a) == np.float64

    def test_einsum_path(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        b = Quantity([[1.0, 0.0], [0.0, 2.0]], u.s)

        path, description = np.einsum_path("ij,jk->ik", a, b, optimize="optimal")

        assert path == ["einsum_path", (0, 1)]
        assert isinstance(description, str)

    def test_linspace(self):
        # The result is in the unit of stop.
        result = np.linspace(Quantity(1.0, u.m), Quantity(300.0, u.cm), 3)

        assert type(result) is Quantity
        assert result.unit is u.cm
        assert_allclose(result.value, [100.0, 200.0, 300.0])

        result = np.linspace(
            Quantity([0.0, 1.0], u.m), Quantity(2.0, u.m), num=3, axis=1
        )

        assert result.unit is u.m
        assert_allclose(result.value, [[0.0, 1.0, 2.0], [1.0, 1.5, 2.0]])

        # Plain values that are all 0 can have any unit.
        result = np.linspace(0.0, Quantity(2.0, u.m), 3)

        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 1.0, 2.0])

        with pytest.raises(u.UnitsError):
            np.linspace(Quantity(1.0, u.m), Quantity(3.0, u.s), 3)

    def test_linspace_retstep(self):
        result, step = np.linspace(
            Quantity(1.0, u.m), Quantity(3.0, u.m), 3, retstep=True
        )

        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 2.0, 3.0])
        assert type(step) is Quantity
        assert step.unit is u.m
        assert_allclose(step.value, 1.0)

    def test_meshgrid(self):
        # Each array keeps its own unit, and plain arrays stay plain.
        x = Quantity([1.0, 2.0], u.m)
        x.info.name = "x"
        y = Quantity([3.0, 4.0, 5.0], u.s)

        result = np.meshgrid(x, y, [7.0])

        assert type(result) is tuple
        assert len(result) == 3
        assert type(result[0]) is Quantity
        assert result[0].unit is u.m
        assert result[0].info.name == "x"
        assert result[0].shape == (3, 2, 1)
        assert type(result[1]) is Quantity
        assert result[1].unit is u.s
        assert_allclose(result[1].value[:, 0, 0], [3.0, 4.0, 5.0])
        assert type(result[2]) is np.ndarray

        result = np.meshgrid(x, y, indexing="ij", sparse=True)

        assert result[0].shape == (2, 1)
        assert result[1].shape == (1, 3)

    def test_lexsort(self):
        a = Quantity([1.0, 2.0, 1.0], u.m)
        b = Quantity([3.0, 1.0, 2.0], u.s)

        result = np.lexsort((b, a))

        assert type(result) is np.ndarray
        assert_array_equal(result, [2, 0, 1])

        # numpy does not look inside a list of keys, and instead converts the
        # quantities to arrays, which would drop their units.
        with pytest.raises(TypeError, match="drop the unit"):
            np.lexsort([b, a])

        # The rows of a 2-D array are the keys.
        assert_array_equal(
            np.lexsort(Quantity([[3.0, 1.0, 2.0], [1.0, 2.0, 1.0]], u.m)), [2, 0, 1]
        )

    def test_average(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        result = np.average(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, 2.0)

        # The unit of the weights cancels.
        for weights in ([1.0, 1.0, 2.0], Quantity([1.0, 1.0, 2.0], u.s)):
            result = np.average(a, weights=weights)

            assert result.unit is u.m
            assert_allclose(result.value, 2.25)

        result = np.average(Quantity([[1.0, 2.0], [3.0, 4.0]], u.m), axis=0)

        assert_allclose(result.value, [2.0, 3.0])

    def test_average_returned(self):
        # The sum of the weights is in their unit.
        a = Quantity([1.0, 2.0, 3.0], u.m)

        result, weights_sum = np.average(
            a, weights=Quantity([1.0, 1.0, 2.0], u.s), returned=True
        )

        assert result.unit is u.m
        assert_allclose(result.value, 2.25)
        assert type(weights_sum) is Quantity
        assert weights_sum.unit is u.s
        assert_allclose(weights_sum.value, 4.0)

        # Without weights, or with plain ones, the sum is plain.
        result, weights_sum = np.average(a, returned=True)

        assert result.unit is u.m
        assert not isinstance(weights_sum, Quantity)
        assert_allclose(weights_sum, 3.0)

    def test_trapezoid(self):
        y = Quantity([1.0, 2.0, 3.0], u.m)

        result = np.trapezoid(y)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, 4.0)

        result = np.trapezoid(y, dx=Quantity(2.0, u.s))

        assert result.unit == u.m * u.s
        assert_allclose(result.value, 8.0)

        result = np.trapezoid(y, Quantity([0.0, 1.0, 3.0], u.s))

        assert result.unit == u.m * u.s
        assert_allclose(result.value, 6.5)

        # Plain spacings are dimensionless.
        result = np.trapezoid(y, x=[0.0, 1.0, 3.0])

        assert result.unit == u.m
        assert_allclose(result.value, 6.5)

    def test_i0(self):
        result = np.i0(Quantity([0.0, 1.0], u.one))

        assert type(result) is Quantity
        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, [1.0, 1.266065878])

        # Scaled dimensionless quantities are converted.
        assert_allclose(np.i0(Quantity([100.0], u.percent)).value, [1.266065878])

        with pytest.raises(u.UnitsError):
            np.i0(Quantity([1.0], u.m))

    def test_empty_like(self):
        a = Quantity([1.0, 2.0], u.m)
        a.info.name = "x"

        result = np.empty_like(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.info.name == "x"
        assert result.shape == (2,)
        assert result.dtype == np.float64

        assert np.empty_like(a, dtype=int).dtype == int
        assert np.empty_like(a, shape=(3, 2)).shape == (3, 2)

        # As for numpy subclasses, subok=False gives a plain array.
        assert type(np.empty_like(a, subok=False)) is np.ndarray

    def test_zeros_ones_like(self):
        a = Quantity([1.0, 2.0], u.m)

        result = np.zeros_like(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 0.0])

        # The result is 1 in the unit of the array.
        result = np.ones_like(a, dtype=int, shape=(2, 2))

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.dtype == int
        assert_array_equal(result.value, [[1, 1], [1, 1]])

        assert type(np.zeros_like(a, subok=False)) is np.ndarray
        assert type(np.ones_like(a, None, "K", False)) is np.ndarray

    def test_full_like(self):
        a = Quantity([1.0, 2.0], u.m)

        result = np.full_like(a, Quantity(3.0, u.cm))

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [0.03, 0.03])

        # A fill value of 0 can have any unit.
        assert_allclose(np.full_like(a, 0.0).value, [0.0, 0.0])

        with pytest.raises(u.UnitConversionError):
            np.full_like(a, Quantity(3.0, u.s))

        with pytest.raises(u.UnitConversionError):
            np.full_like(a, 5.0)

        # Earlier versions ignored subok given by position.
        result = np.full_like(a, Quantity(3.0, u.cm), None, "K", False)

        assert type(result) is np.ndarray
        assert_allclose(result, [0.03, 0.03])

    def test_apply_along_axis(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)

        result = np.apply_along_axis(np.sum, 0, a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [4.0, 6.0])

        # The unit is that of the results of the function, and extra
        # arguments are passed on to it.
        result = np.apply_along_axis(lambda x, n: x**n, 1, a, 2)

        assert result.unit == u.m**2
        assert_allclose(result.value, [[1.0, 4.0], [9.0, 16.0]])

        result = np.apply_along_axis(lambda x: x.to(u.cm), 0, a)

        assert result.unit is u.cm
        assert_allclose(result.value, [[100.0, 200.0], [300.0, 400.0]])

    def test_apply_along_axis_plain_results(self):
        # Earlier versions gave these the unit of the array.
        a = Quantity([[1.0, 3.0], [2.0, 0.0]], u.m)

        result = np.apply_along_axis(np.argmax, 0, a)

        assert type(result) is np.ndarray
        assert_array_equal(result, [1, 0])

    def test_take_along_axis(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        a.info.name = "x"

        result = np.take_along_axis(a, np.array([[1], [0]]), axis=1)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.info.name == "x"
        assert_allclose(result.value, [[2.0], [3.0]])

    def test_put_functions(self):
        # Values are converted to the unit of the array before writing.
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)

        assert np.put(a, [0], Quantity(1.0, u.km)) is None
        assert_allclose(a.value, [[1000.0, 2.0], [3.0, 4.0]])

        np.put_along_axis(a, np.array([[1], [1]]), Quantity(5.0, u.cm), axis=1)
        assert_allclose(a.value, [[1000.0, 0.05], [3.0, 0.05]])

        np.fill_diagonal(a, Quantity(2.0, u.cm))
        assert_allclose(a.value, [[0.02, 0.05], [3.0, 0.02]])
        assert a.unit is u.m

    def test_put_functions_wrong_unit(self):
        a = Quantity([1.0, 2.0], u.m)

        with pytest.raises(u.UnitConversionError):
            np.put(a, [0], Quantity(1.0, u.s))
        with pytest.raises(u.UnitConversionError):
            np.fill_diagonal(a.reshape(1, 2), 1.0)

        assert_allclose(a.value, [1.0, 2.0])

        # Plain values that are all 0 can have any unit.
        np.put(a, [1], 0.0)
        assert_allclose(a.value, [1.0, 0.0])

    def test_atleast_functions(self):
        a = Quantity(1.0, u.m)
        a.info.name = "x"

        result = np.atleast_1d(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.shape == (1,)
        assert result.info.name == "x"
        assert np.atleast_2d(a).shape == (1, 1)
        assert np.atleast_3d(a).shape == (1, 1, 1)

    def test_atleast_functions_several_arrays(self):
        # Each array keeps its own unit, and plain arrays stay plain.
        a = Quantity([1.0, 2.0], u.m)
        b = Quantity(3.0, u.s)

        result = np.atleast_2d(a, b, [4.0])

        assert type(result) is tuple
        assert len(result) == 3
        assert type(result[0]) is Quantity
        assert result[0].unit is u.m
        assert result[0].shape == (1, 2)
        assert type(result[1]) is Quantity
        assert result[1].unit is u.s
        assert result[1].shape == (1, 1)
        assert type(result[2]) is np.ndarray
        assert_allclose(result[2], [[4.0]])

    def test_broadcast_to(self):
        a = Quantity([1.0, 2.0], u.m)
        a.info.name = "x"

        # As for numpy subclasses, the result is a plain array by default.
        result = np.broadcast_to(a, (2, 2))

        assert type(result) is np.ndarray
        assert_allclose(result, [[1.0, 2.0], [1.0, 2.0]])

        result = np.broadcast_to(a, (2, 2), subok=True)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.info.name == "x"
        assert_allclose(result.value, [[1.0, 2.0], [1.0, 2.0]])

    def test_broadcast_arrays(self):
        a = Quantity([1.0, 2.0], u.m)
        a.info.name = "x"
        b = Quantity([[3.0], [4.0]], u.s)

        # As for numpy subclasses, the results are plain arrays by default.
        result = np.broadcast_arrays(a, b, 5.0)

        assert type(result) is tuple
        assert len(result) == 3
        assert all(type(r) is np.ndarray for r in result)
        assert all(r.shape == (2, 2) for r in result)

        # With subok=True, each array keeps its own unit.
        result = np.broadcast_arrays(a, b, 5.0, subok=True)

        assert type(result[0]) is Quantity
        assert result[0].unit is u.m
        assert result[0].info.name == "x"
        assert_allclose(result[0].value, [[1.0, 2.0], [1.0, 2.0]])
        assert type(result[1]) is Quantity
        assert result[1].unit is u.s
        assert_allclose(result[1].value, [[3.0, 3.0], [4.0, 4.0]])
        assert type(result[2]) is np.ndarray
        assert_allclose(result[2], [[5.0, 5.0], [5.0, 5.0]])

    def test_stack_functions(self):
        a = Quantity([1.0, 2.0], u.m)
        b = Quantity([300.0, 400.0], u.cm)

        result = np.stack([a, b])

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [[1.0, 2.0], [3.0, 4.0]])

        assert_allclose(np.stack([a, b], axis=1).value, [[1.0, 3.0], [2.0, 4.0]])
        assert_allclose(np.hstack([a, b]).value, [1.0, 2.0, 3.0, 4.0])
        assert np.vstack([a, b]).shape == (2, 2)
        assert np.dstack([a, b]).shape == (1, 2, 2)
        assert np.column_stack([a, b]).shape == (2, 2)

        for result in (np.hstack([a, b]), np.vstack([a, b]), np.column_stack([a, b])):
            assert result.unit is u.m

        # As for concatenate, 0, inf and nan can have any unit.
        assert_allclose(np.hstack([np.zeros(1), a]).value, [0.0, 1.0, 2.0])

        with pytest.raises(u.UnitConversionError):
            np.vstack([a, Quantity([1.0, 2.0], u.s)])

        with pytest.raises(u.UnitConversionError):
            np.hstack([a, [1.0]])

        out = Quantity(np.zeros((2, 2)), u.s)

        assert np.stack([a, b], out=out) is out
        assert out.unit is u.m

    def test_nan_reductions(self):
        a = Quantity([[1.0, np.nan], [3.0, 6.0]], u.m)

        assert_allclose(np.nansum(a).value, 10.0)
        assert_allclose(np.nanmax(a, axis=0).value, [3.0, 6.0])
        assert_allclose(np.nanmin(a, initial=Quantity(200.0, u.cm)).value, 1.0)
        assert_allclose(np.nanmean(a, axis=1).value, [1.0, 4.5])
        assert_allclose(np.nanstd(a[1]).value, 1.5)
        assert_allclose(np.nancumsum(a).value, [1.0, 1.0, 4.0, 10.0])

        for result in (np.nansum(a), np.nanmax(a), np.nanmean(a), np.nancumsum(a)):
            assert type(result) is Quantity
            assert result.unit is u.m

        result = np.nanvar(a[1])

        assert result.unit == u.m**2
        assert_allclose(result.value, 2.25)

        # Indices have no unit.
        assert np.nanargmax(a) == 3
        assert np.nanargmin(a) == 0
        assert not isinstance(np.nanargmax(a), Quantity)

    def test_nanprod_nancumprod(self):
        a = Quantity([2.0, np.nan, 3.0], u.percent)

        # Since nan is taken to be 1, the input has to be dimensionless.
        result = np.nanprod(a, initial=Quantity(200.0, u.percent))

        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, 0.0012)

        result = np.nancumprod(a)

        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, [0.02, 0.02, 0.0006])

        with pytest.raises(u.UnitsError):
            np.nanprod(Quantity([2.0, np.nan], u.m))

        with pytest.raises(u.UnitsError):
            np.nancumprod(Quantity([2.0, np.nan], u.m))

    def test_append_insert(self):
        a = Quantity([1.0, 2.0], u.m)

        result = np.append(a, Quantity([300.0], u.cm))

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 2.0, 3.0])

        result = np.insert(a, 1, Quantity(50.0, u.cm))

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 0.5, 2.0])

        # As for concatenate, 0, inf and nan can have any unit.
        assert_allclose(np.append(a, 0.0).value, [1.0, 2.0, 0.0])

        with pytest.raises(u.UnitConversionError):
            np.append(a, Quantity([3.0], u.s))

        with pytest.raises(u.UnitConversionError):
            np.insert(a, 1, 5.0)

    def test_where(self):
        a = Quantity([1.0, 2.0], u.m)

        result = np.where([True, False], a, Quantity([1.0, 1.0], u.km))

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 1000.0])

        with pytest.raises(u.UnitConversionError):
            np.where([True, False], a, Quantity([1.0, 1.0], u.s))

        # With only a condition, the result is a tuple of indices.
        result = np.where(a > Quantity(1.5, u.m))

        assert type(result) is tuple
        assert type(result[0]) is np.ndarray
        assert_array_equal(result[0], [1])

    def test_diff(self):
        a = Quantity([1.0, 3.0, 6.0], u.m)

        result = np.diff(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [2.0, 3.0])

        result = np.diff(a, prepend=Quantity(50.0, u.cm))

        assert result.unit is u.m
        assert_allclose(result.value, [0.5, 2.0, 3.0])

    def test_choose_select(self):
        a = Quantity([1.0, 2.0], u.m)
        b = Quantity([1.0, 1.0], u.km)

        result = np.choose([0, 1], [a, b])

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 1000.0])

        result = np.select([np.array([True, False])], [a], default=b[0])

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 1000.0])

        # The default of 0 can have any unit.
        assert_allclose(np.select([np.array([True, False])], [a]).value, [1.0, 0.0])

        with pytest.raises(u.UnitConversionError):
            np.choose([0, 1], [a, Quantity([1.0, 1.0], u.s)])

    def test_copy(self):
        a = Quantity([1.0, 2.0], u.m)

        result = np.copy(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 2.0])
        assert not np.shares_memory(result.value, a.value)

    def test_complex_functions(self):
        result = np.real_if_close(Quantity([1.0 + 1e-20j, 2.0], u.m))

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.dtype.kind == "f"
        assert_allclose(result.value, [1.0, 2.0])

        result = np.sort_complex(Quantity([2.0, 1.0], u.m))

        assert type(result) is Quantity
        assert result.unit is u.m
        assert result.dtype.kind == "c"
        assert_allclose(result.value, [1.0, 2.0])

    def test_resize(self):
        result = np.resize(Quantity([1.0, 2.0], u.m), 3)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 2.0, 1.0])

    def test_tril_triu(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)

        result = np.tril(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [[1.0, 0.0], [3.0, 4.0]])

        result = np.triu(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [[1.0, 2.0], [0.0, 4.0]])

    def test_fftshift(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        result = np.fft.fftshift(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [3.0, 1.0, 2.0])

        result = np.fft.ifftshift(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [2.0, 3.0, 1.0])

    def test_fft(self):
        a = Quantity([1.0, 2.0, 3.0, 4.0], u.m)

        result = np.fft.fft(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [10.0, -2.0 + 2.0j, -2.0, -2.0 - 2.0j])

        result = np.fft.rfft(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [10.0, -2.0 + 2.0j, -2.0])

        result = np.fft.ihfft(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [2.5, -0.5 - 0.5j, -0.5])

        # The inverse transforms give back the input.
        assert_allclose(np.fft.ifft(np.fft.fft(a)).value, a.value)
        assert_allclose(np.fft.irfft(np.fft.rfft(a)).value, a.value)
        assert_allclose(np.fft.hfft(np.fft.ihfft(a)).value, a.value)

        for result in (np.fft.ifft(a), np.fft.irfft(a), np.fft.hfft(a)):
            assert type(result) is Quantity
            assert result.unit is u.m

        result = np.fft.fft(a, n=2, norm="ortho")

        assert_allclose(result.value, [3.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)])

        out = Quantity(np.zeros(4, dtype=complex), u.s)

        assert np.fft.fft(a, out=out) is out
        assert out.unit is u.m
        assert_allclose(out.value, [10.0, -2.0 + 2.0j, -2.0, -2.0 - 2.0j])

    def test_fft_nd(self):
        a = Quantity([[0.0, 1.0], [2.0, 3.0]], u.m)

        result = np.fft.fft2(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [[6.0, -2.0], [-4.0, 0.0]])

        assert_allclose(np.fft.fftn(a).value, [[6.0, -2.0], [-4.0, 0.0]])
        assert_allclose(np.fft.rfft2(a).value, [[6.0, -2.0], [-4.0, 0.0]])
        assert_allclose(np.fft.rfftn(a).value, [[6.0, -2.0], [-4.0, 0.0]])

        # The inverse transforms give back the input.
        assert_allclose(np.fft.ifft2(np.fft.fft2(a)).value, a.value)
        assert_allclose(np.fft.ifftn(np.fft.fftn(a)).value, a.value)
        assert_allclose(np.fft.irfft2(np.fft.rfft2(a), s=(2, 2)).value, a.value)
        result = np.fft.irfftn(np.fft.rfftn(a), s=(2, 2), axes=(0, 1))

        assert_allclose(result.value, a.value)

        for result in (np.fft.ifft2(a), np.fft.irfft2(a), np.fft.ifftn(a)):
            assert type(result) is Quantity
            assert result.unit is u.m

    def test_fftfreq(self):
        # These are not dispatched, but work through arithmetic.
        d = Quantity(0.5, u.s)

        result = np.fft.fftfreq(4, d=d)

        assert type(result) is Quantity
        assert result.unit == u.s**-1
        assert_allclose(result.value, [0.0, 0.5, -1.0, -0.5])

        result = np.fft.rfftfreq(4, d=d)

        assert type(result) is Quantity
        assert result.unit == u.s**-1
        assert_allclose(result.value, [0.0, 0.5, 1.0])

    def test_interp(self):
        # x is converted to the unit of xp, and the result has the unit of fp.
        x = Quantity([0.5, 1.5], u.m)
        xp = Quantity([0.0, 100.0, 200.0], u.cm)

        result = np.interp(x, xp, Quantity([0.0, 10.0, 20.0], u.s))

        assert type(result) is Quantity
        assert result.unit is u.s
        assert_allclose(result.value, [5.0, 15.0])

        result = np.interp(x, xp, [0.0, 10.0, 20.0])

        assert type(result) is np.ndarray
        assert_allclose(result, [5.0, 15.0])

        result = np.interp([0.5], [0.0, 1.0], Quantity([0.0, 10.0], u.s))

        assert type(result) is Quantity
        assert result.unit is u.s
        assert_allclose(result.value, [5.0])

    def test_interp_left_right(self):
        # left and right are converted to the unit of fp.
        x = Quantity([0.5, 5.0], u.m)
        xp = Quantity([1.0, 2.0], u.m)
        fp = Quantity([10.0, 20.0], u.s)

        result = np.interp(
            x, xp, fp, left=Quantity(1.0, u.min), right=Quantity(2.0, u.min)
        )

        assert result.unit is u.s
        assert_allclose(result.value, [60.0, 120.0])

        # Plain numbers are taken to be in the unit of fp.
        result = np.interp(x, xp, fp, left=3.0, right=np.nan)

        assert_allclose(result.value, [3.0, np.nan])

        with pytest.raises(u.UnitsError):
            np.interp(x, xp, fp, left=Quantity(1.0, u.m))

    def test_interp_period(self):
        # period is converted to the unit of x.
        x = Quantity([370.0], u.deg)
        xp = Quantity([0.0, 90.0], u.deg)

        result = np.interp(x, xp, [0.0, 1.0], period=Quantity(2 * np.pi, u.rad))

        assert_allclose(result, [1 / 9])

        # A plain number is taken to be in the unit of x.
        result = np.interp(x, xp, [0.0, 1.0], period=360.0)

        assert_allclose(result, [1 / 9])

        with pytest.raises(u.UnitsError):
            np.interp(x, xp, [0.0, 1.0], period=Quantity(1.0, u.s))

        with pytest.raises(u.UnitConversionError):
            np.interp(x, Quantity([0.0, 1.0], u.s), [0.0, 1.0])

    def test_gradient(self):
        f = Quantity([1.0, 4.0, 9.0, 16.0], u.m)

        result = np.gradient(f)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [3.0, 4.0, 6.0, 7.0])

        result = np.gradient(f, Quantity(2.0, u.s))

        assert result.unit == u.m / u.s
        assert_allclose(result.value, [1.5, 2.0, 3.0, 3.5])

        result = np.gradient(f, Quantity([0.0, 1.0, 2.0, 3.0], u.s))

        assert result.unit == u.m / u.s
        assert_allclose(result.value, [3.0, 4.0, 6.0, 7.0])

    def test_gradient_several_axes(self):
        f = Quantity([[1.0, 2.0, 4.0], [2.0, 4.0, 8.0]], u.m)

        result = np.gradient(f, Quantity(1.0, u.s), Quantity(2.0, u.kg))

        assert type(result) is tuple
        assert len(result) == 2
        assert result[0].unit == u.m / u.s
        assert_allclose(result[0].value, [[1.0, 2.0, 4.0], [1.0, 2.0, 4.0]])
        assert result[1].unit == u.m / u.kg
        assert_allclose(result[1].value, [[0.5, 0.75, 1.0], [1.0, 1.5, 2.0]])

        result = np.gradient(f, Quantity(1.0, u.s), axis=1)

        assert type(result) is Quantity
        assert result.unit == u.m / u.s
        assert_allclose(result.value, [[1.0, 1.5, 2.0], [2.0, 3.0, 4.0]])

    def test_sinc(self):
        result = np.sinc(Quantity([0.0, 90.0], u.deg))

        assert type(result) is Quantity
        assert result.unit is u.dimensionless_unscaled
        assert_allclose(result.value, np.sinc([0.0, np.pi / 2]))

        with pytest.raises(u.UnitTypeError):
            np.sinc(Quantity([1.0], u.m))

    def test_unwrap(self):
        result = np.unwrap(Quantity([0.0, 350.0, 10.0], u.deg))

        assert type(result) is Quantity
        assert result.unit is u.deg
        assert_allclose(result.value, [0.0, -10.0, 10.0])

        result = np.unwrap(
            Quantity([0.0, 350.0, 10.0], u.deg), discont=Quantity(7.0, u.rad)
        )

        assert_allclose(result.value, [0.0, 350.0, 10.0])

        with pytest.raises(u.UnitsError):
            np.unwrap(Quantity([0.0, 1.0], u.m))

    def test_unwrap_period(self):
        # Without discont, jumps larger than half the period are unwrapped.
        result = np.unwrap(
            Quantity([0.0, 170.0, 10.0], u.deg), period=Quantity(180.0, u.deg)
        )

        assert result.unit is u.deg
        assert_allclose(result.value, [0.0, -10.0, 10.0])

    def test_diag(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)

        result = np.diag(a)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 4.0])

        result = np.diag(Quantity([1.0, 2.0], u.m), k=1)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(
            result.value, [[0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]
        )

    def test_argpartition(self):
        result = np.argpartition(Quantity([3.0, 1.0, 2.0], u.m), 1)

        assert type(result) is np.ndarray
        assert result[1] == 2

    def test_geomspace(self):
        # As for linspace, the result has the unit of stop.
        result = np.geomspace(Quantity(1.0, u.m), Quantity(1000.0, u.cm), 2)

        assert type(result) is Quantity
        assert result.unit is u.cm
        assert_allclose(result.value, [100.0, 1000.0])

        with pytest.raises(u.UnitConversionError):
            np.geomspace(Quantity(1.0, u.m), Quantity(10.0, u.s), 2)

    def test_logspace(self):
        from astropy.units import Dex, Magnitude

        start = Dex(1.0, u.dex(u.m / u.s**2))
        stop = Dex(3.0, u.dex(u.m / u.s**2))

        result = np.logspace(start, stop, 3)

        assert type(result) is Quantity
        assert result.unit == u.m / u.s**2
        assert_allclose(result.value, [10.0, 100.0, 1000.0])

        result = np.logspace(Magnitude(10.0, u.STmag), Magnitude(20.0, u.STmag), 3)

        assert result.unit == u.ST
        assert_allclose(result.value, [1e-4, 1e-6, 1e-8])

        # As for linspace, the result has the physical unit of stop.
        result = np.logspace(Dex(1.0, u.dex(u.m)), Magnitude(-5.0, u.mag(u.cm)), 3)

        assert result.unit == u.cm
        assert_allclose(result.value, [1000.0, 316.227766, 100.0])

    def test_logspace_errors(self):
        from astropy.units import Dex

        start = Dex(1.0, u.dex(u.m))
        stop = Dex(2.0, u.dex(u.m))

        with pytest.raises(TypeError, match="set the base"):
            np.logspace(start, stop, 3, base=2.0)

        with pytest.raises(TypeError, match="set the base"):
            np.logspace(start, stop, 3, True, 2.0)

        with pytest.raises(TypeError):
            np.logspace(start, 2.0, 3)

        with pytest.raises(TypeError):
            np.logspace(Quantity(1.0, u.m), Quantity(2.0, u.m), 3)

    def test_block(self):
        a = Quantity([[1.0, 2.0]], u.m)
        b = Quantity([[300.0, 400.0]], u.cm)

        result = np.block([[a], [b]])

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [[1.0, 2.0], [3.0, 4.0]])

        assert_allclose(np.block([a, b]).value, [[1.0, 2.0, 3.0, 4.0]])
        assert_allclose(np.block(a).value, [[1.0, 2.0]])

        # Scalars and arrays with fewer dimensions get dimensions added.
        result = np.block([Quantity([1.0], u.m), Quantity(200.0, u.cm)])

        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 2.0])

        # As for concatenate, 0, inf and nan can have any unit.
        assert_allclose(np.block([a, np.zeros((1, 1))]).value, [[1.0, 2.0, 0.0]])

        with pytest.raises(u.UnitConversionError):
            np.block([a, Quantity([[1.0]], u.s)])

    def test_piecewise(self):
        x = Quantity([-1.0, 0.5, 2.0], u.m)
        condlist = [x < Quantity(0.0, u.m), x >= Quantity(0.0, u.m)]

        # Results are converted to the unit of the first.
        result = np.piecewise(x, condlist, [lambda v: -v, lambda v: v.to(u.cm)])

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 0.5, 2.0])

        result = np.piecewise(x, condlist[:1], [Quantity(0.0, u.m), lambda v: v])

        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 0.5, 2.0])

        with pytest.raises(u.UnitConversionError):
            np.piecewise(x, condlist, [lambda v: v.to(u.s), lambda v: v])

        # Conditions cannot have a unit.
        with pytest.raises(TypeError, match="no implementation found"):
            np.piecewise(x, [Quantity([1.0, 0.0, 1.0], u.m)], [lambda v: v])

    def test_apply_over_axes(self):
        a = Quantity([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], u.m)

        result = np.apply_over_axes(np.sum, a, [0, 1])

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [[15.0]])

        result = np.apply_over_axes(np.mean, a, 1)

        assert result.unit is u.m
        assert_allclose(result.value, [[1.0], [4.0]])

    def test_creation_like(self):
        # Without a unit from the arguments, the result has the unit of like.
        like = Quantity([], u.m)

        for result in (np.zeros(2, like=like), np.ones(2, like=like)):
            assert type(result) is Quantity
            assert result.unit is u.m

        assert_allclose(np.zeros(2, like=like).value, [0.0, 0.0])
        assert_allclose(np.ones(2, like=like).value, [1.0, 1.0])
        assert np.empty((2, 3), like=like).shape == (2, 3)
        assert np.empty((2, 3), like=like).unit is u.m

        result = np.full(2, 3.0, like=like)

        assert result.unit is u.m
        assert_allclose(result.value, [3.0, 3.0])

        result = np.full(2, Quantity(3.0, u.s), like=like)

        assert type(result) is Quantity
        assert result.unit is u.s
        assert_allclose(result.value, [3.0, 3.0])

        for result in (
            np.identity(2, like=like),
            np.eye(2, like=like),
            np.tri(2, like=like),
        ):
            assert type(result) is Quantity
            assert result.unit is u.m

        assert_allclose(np.tri(2, like=like).value, [[1.0, 0.0], [1.0, 1.0]])

    def test_arange_like(self):
        like = Quantity([], u.s)

        result = np.arange(3, like=like)

        assert type(result) is Quantity
        assert result.unit is u.s
        assert_allclose(result.value, [0.0, 1.0, 2.0])

        # A unit from the arguments takes precedence, with that of stop.
        result = np.arange(
            Quantity(0.0, u.cm),
            Quantity(3.0, u.m),
            Quantity(100.0, u.cm),
            like=like,
        )

        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 1.0, 2.0])

        with pytest.raises(TypeError, match="stop without a unit"):
            np.arange(Quantity(1.0, u.m), 3, like=like)

    def test_array_functions_like(self):
        like = Quantity([], u.m)

        results = (
            np.array([1.0, 2.0], like=like),
            np.asarray([1.0, 2.0], like=like),
            np.asanyarray([1.0, 2.0], like=like),
            np.ascontiguousarray([1.0, 2.0], like=like),
            np.asfortranarray([1.0, 2.0], like=like),
            np.require([1.0, 2.0], like=like),
        )

        for result in results:
            assert type(result) is Quantity
            assert result.unit is u.m
            assert_allclose(result.value, [1.0, 2.0])

        # The unit of the data takes precedence.
        data = Quantity([1.0, 2.0], u.s)

        results = (
            np.array(data, like=like),
            np.asarray(data, like=like),
            np.asfortranarray(data, like=like),
            np.require(data, like=like),
        )

        for result in results:
            assert type(result) is Quantity
            assert result.unit is u.s
            assert_allclose(result.value, [1.0, 2.0])

    def test_reading_functions_like(self, tmp_path):
        like = Quantity([], u.m)
        path = tmp_path / "data.bin"
        np.array([1.0, 2.0]).tofile(path)

        results = (
            np.frombuffer(np.array([1.0, 2.0]).tobytes(), like=like),
            np.fromfile(path, like=like),
            np.fromiter([1.0, 2.0], float, like=like),
            np.fromstring("1 2", sep=" ", like=like),
            np.loadtxt(io.StringIO("1 2"), like=like),
            np.genfromtxt(io.StringIO("1 2"), like=like),
        )

        for result in results:
            assert type(result) is Quantity
            assert result.unit is u.m
            assert_allclose(result.value, [1.0, 2.0])

    def test_fromfunction_like(self):
        like = Quantity([], u.m)

        result = np.fromfunction(lambda i: i * 2, (3,), like=like)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 2.0, 4.0])

        # A unit from the function takes precedence.
        result = np.fromfunction(lambda i: Quantity(i, u.s), (3,), like=like)

        assert type(result) is Quantity
        assert result.unit is u.s
        assert_allclose(result.value, [0.0, 1.0, 2.0])

        result = np.fromfunction(lambda i: i * u.s, (3,), like=like)

        assert type(result) is Quantity
        assert result.unit is u.s
        assert_allclose(result.value, [0.0, 1.0, 2.0])

    def test_array2string(self):
        a = Quantity([0.0, 1.0, 2.0], u.Jy)

        # The default formatters cannot show units, so the values are shown.
        assert np.array2string(a) == "[0. 1. 2.]"
        assert np.array2string(a, separator=", ") == "[0., 1., 2.]"

        # A formatter gets quantities.
        result = np.array2string(a, separator=", ", formatter={"all": str})

        assert result == "[0.0 Jy, 1.0 Jy, 2.0 Jy]"

        # Each type keeps its own formatter, and ones for other types are not used.
        formatter = {"float": str, "int": lambda value: "int"}

        assert np.array2string(a, formatter=formatter) == "[0.0 Jy 1.0 Jy 2.0 Jy]"
        assert np.array2string(a, formatter={"int": str}) == "[0. 1. 2.]"

    def test_array_repr(self):
        a = Quantity([0.0, 1.0, 2.0], u.Jy)

        assert np.array_repr(a) == "Quantity([0., 1., 2.], unit='Jy')"
        assert (
            np.array_repr(Quantity([0.0, 1.0, 2.0], u.Jy, dtype=np.float32))
            == "Quantity([0., 1., 2.], unit='Jy', dtype=float32)"
        )
        assert np.array_repr(a, precision=0) == "Quantity([0., 1., 2.], unit='Jy')"

        # Further lines are lined up with the class name.
        result = np.array_repr(Quantity([[0.0, 1.0], [2.0, 3.0]], u.m))

        assert result == "Quantity([[0., 1.],\n          [2., 3.]], unit='m')"

    def test_array_str(self):
        a = Quantity([0.0, 1.5, 2.0], u.Jy)

        assert np.array_str(a) == str(a)
        assert np.array_str(a) == "[0.  1.5 2. ] Jy"
        assert np.array_str(a, precision=0) == "[0. 2. 2.] Jy"

        # Dimensionless quantities have no unit string.
        assert np.array_str(Quantity([1.0, 2.0], u.one)) == "[1. 2.]"

    def test_histogram(self):
        a = Quantity([1.0, 2.0, 2.5, 4.0], u.m)

        counts, edges = np.histogram(a, bins=3)

        assert type(counts) is np.ndarray
        assert_array_equal(counts, [1, 2, 1])
        assert type(edges) is Quantity
        assert edges.unit is u.m
        assert_allclose(edges.value, [1.0, 2.0, 3.0, 4.0])

        # Bins and range are converted to the unit of the data.
        counts, edges = np.histogram(a, bins=Quantity([0.0, 200.0, 500.0], u.cm))

        assert_array_equal(counts, [1, 3])
        assert edges.unit is u.m
        assert_allclose(edges.value, [0.0, 2.0, 5.0])

        limits = (Quantity(0.0, u.m), Quantity(600.0, u.cm))
        counts, edges = np.histogram(a, bins=3, range=limits)

        assert_array_equal(counts, [1, 2, 1])
        assert_allclose(edges.value, [0.0, 2.0, 4.0, 6.0])

        result = np.histogram_bin_edges(a, bins=3, range=Quantity([0.0, 6.0], u.m))

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 2.0, 4.0, 6.0])

    def test_histogram_weights_density(self):
        a = Quantity([1.0, 2.0, 2.5, 4.0], u.m)

        counts, edges = np.histogram(
            a, bins=3, weights=Quantity([1.0, 1.0, 2.0, 1.0], u.kg)
        )

        assert type(counts) is Quantity
        assert counts.unit is u.kg
        assert_allclose(counts.value, [1.0, 3.0, 1.0])

        counts, edges = np.histogram(a, bins=3, density=True)

        assert type(counts) is Quantity
        assert isinstance(counts.unit, u.UnitBase)
        assert counts.unit == u.m**-1
        assert_allclose(counts.value, [0.25, 0.5, 0.25])

    def test_histogram2d(self):
        x = Quantity([1.0, 2.0, 2.5, 4.0], u.m)
        y = Quantity([10.0, 20.0, 30.0, 40.0], u.cm)

        counts, x_edges, y_edges = np.histogram2d(x, y, bins=2)

        assert type(counts) is np.ndarray
        assert_allclose(counts, [[2.0, 0.0], [0.0, 2.0]])
        assert x_edges.unit is u.m
        assert_allclose(x_edges.value, [1.0, 2.5, 4.0])
        assert y_edges.unit is u.cm
        assert_allclose(y_edges.value, [10.0, 25.0, 40.0])

        bins = [Quantity([0.0, 2.0, 5.0], u.m), Quantity([0.0, 25.0, 50.0], u.cm)]
        counts, x_edges, y_edges = np.histogram2d(x, y, bins=bins)

        assert_allclose(counts, [[1.0, 0.0], [1.0, 2.0]])
        assert_allclose(x_edges.value, [0.0, 2.0, 5.0])
        assert_allclose(y_edges.value, [0.0, 25.0, 50.0])

        weights = Quantity([1.0, 1.0, 2.0, 1.0], u.kg)
        counts, x_edges, y_edges = np.histogram2d(
            x, y, bins=2, density=True, weights=weights
        )

        assert counts.unit == u.kg / (u.m * u.cm)

        counts, x_edges, y_edges = np.histogram2d(x, y, bins=2, density=True)

        assert isinstance(counts.unit, u.UnitBase)
        assert counts.unit == 1 / (u.m * u.cm)

    def test_histogramdd(self):
        x = Quantity([1.0, 2.0, 2.5, 4.0], u.m)
        y = Quantity([10.0, 20.0, 30.0, 40.0], u.cm)

        counts, edges = np.histogramdd((x, y), bins=2)

        assert type(counts) is np.ndarray
        assert_allclose(counts, [[2.0, 0.0], [0.0, 2.0]])
        assert edges[0].unit is u.m
        assert_allclose(edges[0].value, [1.0, 2.5, 4.0])
        assert edges[1].unit is u.cm
        assert_allclose(edges[1].value, [10.0, 25.0, 40.0])

        limits = [
            (Quantity(0.0, u.m), Quantity(5.0, u.m)),
            (Quantity(0.0, u.cm), Quantity(50.0, u.cm)),
        ]
        counts, edges = np.histogramdd((x, y), bins=2, range=limits)

        assert_allclose(counts, [[2.0, 0.0], [0.0, 2.0]])
        assert_allclose(edges[0].value, [0.0, 2.5, 5.0])

        # A single array has one unit for all its columns.
        sample = Quantity([[1.0, 10.0], [2.0, 20.0], [2.5, 30.0], [4.0, 40.0]], u.m)

        counts, edges = np.histogramdd(sample, bins=2)

        assert_allclose(counts, [[2.0, 0.0], [0.0, 2.0]])
        assert edges[0].unit is u.m
        assert edges[1].unit is u.m
        assert_allclose(edges[1].value, [10.0, 25.0, 40.0])

        counts, edges = np.histogramdd(sample, bins=2, density=True)

        assert isinstance(counts.unit, u.UnitBase)
        assert counts.unit == u.m**-2

    def test_histogram_quantity_bin_count(self):
        # The number of bins cannot have a unit.
        x = Quantity([1.0, 2.0], u.m)

        with pytest.raises(TypeError, match="no implementation found"):
            np.histogram(x, bins=Quantity(2, u.m))

        with pytest.raises(TypeError, match="no implementation found"):
            np.histogram2d(x, x, bins=Quantity(2, u.m))

        with pytest.raises(TypeError, match="no implementation found"):
            np.histogramdd((x, x), bins=Quantity(2, u.m))

    def test_bincount(self):
        result = np.bincount(
            np.array([0, 1, 1]), weights=Quantity([1.0, 2.0, 3.0], u.kg)
        )

        assert type(result) is Quantity
        assert result.unit is u.kg
        assert_allclose(result.value, [1.0, 5.0])

        # Indices cannot have a unit.
        with pytest.raises(TypeError, match="no implementation found"):
            np.bincount(Quantity(np.array([0, 1]), u.m, dtype=int))

    def test_digitize(self):
        a = Quantity([1.0, 2.0, 2.5, 4.0], u.m)

        result = np.digitize(a, Quantity([0.0, 200.0, 500.0], u.cm))

        assert type(result) is np.ndarray
        assert_array_equal(result, [1, 2, 2, 2])

        with pytest.raises(u.UnitConversionError):
            np.digitize(a, Quantity([0.0, 2.0], u.s))

    def test_pad(self):
        a = Quantity([1.0, 2.0], u.m)

        result = np.pad(a, 1)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [0.0, 1.0, 2.0, 0.0])

        # Padding values are converted to the unit of the array.
        result = np.pad(a, 1, constant_values=(Quantity(1.0, u.km), Quantity(3.0, u.m)))

        assert result.unit is u.m
        assert_allclose(result.value, [1000.0, 1.0, 2.0, 3.0])

        result = np.pad(a, 1, mode="linear_ramp", end_values=Quantity(1.0, u.km))

        assert result.unit is u.m
        assert_allclose(result.value, [1000.0, 1.0, 2.0, 1000.0])

        assert_allclose(np.pad(a, 1, mode="edge").value, [1.0, 1.0, 2.0, 2.0])

        with pytest.raises(u.UnitConversionError):
            np.pad(a, 1, constant_values=Quantity(1.0, u.s))

        with pytest.raises(u.UnitConversionError):
            np.pad(a, 1, constant_values=1.0)

    def test_nan_to_num(self):
        a = Quantity([np.nan, np.inf, -np.inf, 1.0], u.m)

        result = np.nan_to_num(
            a,
            nan=Quantity(1.0, u.cm),
            posinf=Quantity(1.0, u.km),
            neginf=Quantity(-1.0, u.km),
        )

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [0.01, 1000.0, -1000.0, 1.0])

        with pytest.raises(u.UnitConversionError):
            np.nan_to_num(a, nan=Quantity(1.0, u.s))

        # The input is never changed.
        result = np.nan_to_num(a, copy=False)

        assert result is not a
        assert_allclose(result.value[0], 0.0)
        assert np.isnan(a.value[0])

    def test_place(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)

        result = np.place(a, [True, False, True], Quantity([10.0, 20.0], u.cm))

        assert result is None
        assert a.unit is u.m
        assert_allclose(a.value, [0.1, 2.0, 0.2])

        with pytest.raises(u.UnitConversionError):
            np.place(a, [True, False, True], Quantity(1.0, u.s))

        assert_allclose(a.value, [0.1, 2.0, 0.2])

        # Plain arrays can only take dimensionless values.
        b = np.zeros(2)

        np.place(b, [True, False], Quantity(300.0, u.percent))

        assert_allclose(b, [3.0, 0.0])

        with pytest.raises(u.UnitConversionError):
            np.place(b, [True, False], Quantity(3.0, u.m))

    def test_copyto(self):
        a = Quantity([1.0, 2.0], u.m)

        result = np.copyto(a, Quantity([1.0, 2.0], u.km))

        assert result is None
        assert a.unit is u.m
        assert_allclose(a.value, [1000.0, 2000.0])

        np.copyto(a, Quantity(5.0, u.cm), where=[True, False])

        assert_allclose(a.value, [0.05, 2000.0])

        with pytest.raises(u.UnitConversionError):
            np.copyto(a, Quantity(1.0, u.s))

        assert_allclose(a.value, [0.05, 2000.0])

        # Plain arrays can only take dimensionless values.
        b = np.zeros(2)

        np.copyto(b, Quantity([1.0, 2.0], u.percent))

        assert_allclose(b, [0.01, 0.02])

        with pytest.raises(u.UnitConversionError):
            np.copyto(b, Quantity(1.0, u.m))

    def test_unsupported(self):
        a = Quantity([1.0, 2.0], u.m)

        with pytest.raises(TypeError, match="no implementation found"):
            np.cov(a)

        # The sign and log of the determinant cannot be given a unit.
        with pytest.raises(TypeError, match="no implementation found"):
            np.linalg.slogdet(Quantity([[2.0, 0.0], [0.0, 4.0]], u.m))


class TestFunctionOutput:
    def test_out(self):
        a = Quantity([1.0, 2.0], u.m)
        out = Quantity(0.0, u.s)

        result = np.sum(a, out=out)

        # The result is written to out, which gets the unit of the result.
        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, 3.0)

        # Also when out is given by position.
        np.max(a, None, out)

        assert_allclose(out.value, 2.0)

        out = Quantity(np.zeros(3), u.one)

        result = np.concatenate([a, Quantity([300.0], u.cm)], out=out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, [1.0, 2.0, 3.0])

    def test_positional_out(self):
        a = Quantity([1.0, 2.0], u.m)
        b = Quantity([300.0], u.cm)
        out = Quantity(np.zeros(3), u.s)

        result = np.concatenate([a, b], 0, out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, [1.0, 2.0, 3.0])

        out = Quantity(np.zeros(2), u.s)

        result = np.choose([0, 1], [a, Quantity([0.3, 0.4], u.km)], out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, [1.0, 400.0])

        out = Quantity(np.zeros((2, 2)), u.s)

        result = np.stack([a, a], 0, out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, [[1.0, 2.0], [1.0, 2.0]])

    def test_positional_out_checked_before_writing(self):
        a = Quantity([1.0, 2.0], u.s)

        # A class that cannot hold the unit of the result.
        out = Length(np.zeros(4), u.m)

        with pytest.raises(u.UnitTypeError):
            np.concatenate([a, a], 0, out)

        assert out.unit is u.m
        assert_allclose(out.value, 0.0)

        # Plain arrays cannot hold a result with a unit.
        out = np.zeros(4)

        with pytest.raises(TypeError):
            np.concatenate([a, a], 0, out)

        assert_allclose(out, 0.0)

    def test_out_unit_changes(self):
        out = Quantity(np.zeros(2), u.m)

        np.cumprod(Quantity([2.0, 3.0], u.percent), out=out)

        assert out.unit is u.dimensionless_unscaled
        assert_allclose(out.value, [0.02, 0.0006])

        out = Quantity(0.0, u.m)

        np.var(Quantity([1.0, 2.0, 3.0], u.m), out=out)

        assert out.unit == u.m**2
        assert_allclose(out.value, 2 / 3)

    def test_out_checked_before_writing(self):
        a = Quantity([1.5, 2.0], u.m)

        # A class that cannot hold the unit of the result.
        out = Length(np.zeros(()), u.m)

        with pytest.raises(u.UnitTypeError):
            np.var(a, out=out)

        assert out.unit is u.m
        assert out.value == 0.0

        # A dtype that cannot hold the result.
        out = Quantity(np.zeros((), dtype=int), u.m, dtype=int)

        with pytest.raises(TypeError, match="cast"):
            np.sum(a, out=out)

        assert out.value == 0

        # Plain arrays cannot hold a result with a unit.
        out = np.zeros(())

        with pytest.raises(u.UnitTypeError):
            np.sum(a, out=out)

        assert out == 0.0

    def test_out_with_plain_input(self):
        # Plain input is taken to be dimensionless.
        out = Quantity(0.0, u.m)

        result = np.var(np.array([1.0, 2.0, 3.0]), out=out)

        assert result is out
        assert out.unit == u.dimensionless_unscaled
        assert_allclose(out.value, 2 / 3)

        np.prod(np.array([2.0, 3.0]), out=out)

        assert out.unit == u.dimensionless_unscaled
        assert_allclose(out.value, 6.0)

    def test_out_plain_results(self):
        a = Quantity([1.0, 6.0, 3.0], u.m)
        out = np.zeros((), dtype=int)

        result = np.argmax(a, out=out)

        assert result is out
        assert out == 1

        # Quantities cannot hold a result without a unit.
        with pytest.raises(TypeError, match="non-quantity"):
            np.argmax(a, out=Quantity(np.zeros((), dtype=int), u.m, dtype=int))


class TestMethodArguments:
    """Arguments of methods that only numpy has."""

    def test_sum(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        where = [[True, False], [True, True]]

        result = a.sum(axis=1, initial=Quantity(10.0, u.cm), where=where)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.1, 7.1])

    def test_max_min(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)
        where = [[True, False], [True, True]]

        result = a.max(axis=1, initial=Quantity(0.0, u.m), where=where)

        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 4.0])

        # initial is converted to the unit of the quantity.
        result = a.min(initial=Quantity(50.0, u.cm))

        assert result.unit is u.m
        assert_allclose(result.value, 0.5)

        with pytest.raises(u.UnitsError):
            a.min(initial=Quantity(1.0, u.s))

    def test_mean(self):
        a = Quantity([[1.0, 2.0], [3.0, 4.0]], u.m)

        result = a.mean(axis=1, where=[[True, False], [True, True]])

        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 3.5])

    def test_std_var(self):
        a = Quantity([1.0, 2.0, 3.0, 10.0], u.m)
        where = [True, True, True, False]

        result = a.std(ddof=1, where=where)

        assert result.unit is u.m
        assert_allclose(result.value, 1.0)

        result = a.var(correction=1, where=where)

        assert result.unit == u.m**2
        assert_allclose(result.value, 1.0)

    def test_round(self):
        a = Quantity([1.234, 5.678], u.m)

        result = a.round(1)

        assert type(result) is Quantity
        assert result.unit is u.m
        assert_allclose(result.value, [1.2, 5.7])

        result = a.round(decimals=-1)

        assert_allclose(result.value, [0.0, 10.0])

    def test_out(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)
        out = Quantity(0.0, u.s)

        result = a.sum(out=out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, 6.0)

        a.max(out=out)

        assert_allclose(out.value, 3.0)

        a.var(out=out)

        assert out.unit == u.m**2
        assert_allclose(out.value, 2 / 3)

        out = Quantity(np.zeros(3), u.s)

        result = a.round(out=out)

        assert result is out
        assert out.unit is u.m
        assert_allclose(out.value, [1.0, 2.0, 3.0])

    def test_table_insert_row(self):
        from astropy.table import QTable

        t = QTable({"a": Quantity([1.0, 2.0], u.m), "b": [1, 2]})

        t.insert_row(1, [Quantity(50.0, u.cm), 5])

        assert type(t["a"]) is Quantity
        assert t["a"].unit is u.m
        assert_allclose(t["a"].value, [1.0, 0.5, 2.0])
        assert t["a"].info.name == "a"
        assert list(t["b"]) == [1, 5, 2]

    def test_take_mode(self):
        a = Quantity([1.0, 2.0, 3.0], u.m)
        a.info.name = "x"

        result = a.take([0, 5], mode="clip")

        assert result.unit is u.m
        assert_allclose(result.value, [1.0, 3.0])
        assert result.info.name == "x"
        assert_allclose(a.take([0, 4], mode="wrap").value, [1.0, 2.0])

    def test_argsort(self):
        # Tables sort quantity columns with kind="stable".
        a = Quantity([3.0, 1.0, 3.0, 2.0], u.m)

        assert_array_equal(a.argsort(kind="stable"), [1, 3, 0, 2])

        value = np.array([(1.0, 2.0), (0.0, 3.0)], dtype=[("a", "f8"), ("b", "f8")])
        s = Quantity(value, u.Unit("(m, s)"))

        assert_array_equal(s.argsort(order="a"), [1, 0])
        assert_array_equal(s.argsort(order="b"), [0, 1])

    def test_dtype(self):
        a = Quantity([1, 2, 3, 4], u.m, dtype=int)

        result = a.mean(dtype=np.float32)

        assert result.unit is u.m
        assert result.dtype == np.float32
        assert_allclose(result.value, 2.5)

        assert a.std(dtype=np.float32).dtype == np.float32
        assert a.var(dtype=np.float32).dtype == np.float32

    def test_std_var_mean(self):
        a = Quantity([[1.0, 2.0], [3.0, 6.0]], u.m)

        # A precomputed mean is converted to the unit of the quantity.
        mean = Quantity([[150.0], [450.0]], u.cm)

        result = a.std(axis=1, keepdims=True, mean=mean)

        assert result.unit is u.m
        assert_allclose(result.value, [[0.5], [1.5]])

        result = a.var(axis=1, keepdims=True, mean=mean, ddof=1)

        assert result.unit == u.m**2
        assert_allclose(result.value, [[0.5], [4.5]])

        with pytest.raises(u.UnitsError):
            a.var(axis=1, keepdims=True, mean=Quantity([[1.5], [4.5]], u.s))


class TestCloseFunctions:
    """The tolerance functions of astropy accept the Array API quantity."""

    def test_isclose(self):
        a = Quantity([1.0, 2.0], u.m)
        b = Quantity([100.0, 250.0], u.cm)

        assert_array_equal(u.isclose(a, b), [True, False])
        assert_array_equal(u.isclose(a, b, atol=Quantity(60.0, u.cm)), [True, True])

    def test_allclose(self):
        a = Quantity([1.0, 2.0], u.m)

        assert u.allclose(a, Quantity([100.0, 200.0], u.cm))
        assert not u.allclose(a, Quantity([100.0, 250.0], u.cm))
        assert u.allclose(a, Quantity([100.0, 250.0], u.cm), rtol=0.5)
        assert u.allclose(Quantity([1.0, 2.0], u.one), [1.0, 2.0])

    def test_current_quantity_class(self):
        a = Quantity([1.0, 2.0], u.m)
        b = u.Quantity([100.0, 200.0], u.cm)

        assert u.allclose(a, b)
        assert u.allclose(b, a)
        assert u.allclose(b, b, atol=Quantity(1.0, u.mm))

    def test_assert_quantity_allclose(self):
        from astropy.tests.helper import assert_quantity_allclose

        a = Quantity([1.0, 2.0], u.m)

        assert_quantity_allclose(a, Quantity([100.0, 200.0], u.cm))
        assert_quantity_allclose(a, Quantity([100.0, 210.0], u.cm), atol=0.1 * u.m)

        with pytest.raises(AssertionError):
            assert_quantity_allclose(a, Quantity([100.0, 210.0], u.cm))

    def test_incompatible_units(self):
        a = Quantity([1.0, 2.0], u.m)

        with pytest.raises(u.UnitsError, match="'actual'"):
            u.allclose(a, Quantity([1.0, 2.0], u.s))

        with pytest.raises(u.UnitsError, match="'atol'"):
            u.allclose(a, a, atol=Quantity(1.0, u.s))

        with pytest.raises(u.UnitsError, match="'rtol'"):
            u.allclose(a, a, rtol=Quantity(1.0, u.m))

    def test_function_quantities(self):
        from astropy.tests.helper import assert_quantity_allclose
        from astropy.units import Dex, Magnitude

        m = Magnitude([-2.5, -5.0], u.mag(u.Jy))

        assert u.allclose(m, Dex([1.0, 2.0], u.dex(u.Jy)))
        assert_quantity_allclose(m, Quantity([10.0, 100.0], u.Jy))


class TestNonNumericValues:
    def test_rejected(self):
        with pytest.raises(TypeError, match="numeric type"):
            Quantity(object(), u.m)

        with pytest.raises(TypeError, match="numeric type"):
            Quantity(np.array(["a"]), u.m)

    def test_python_numbers_in_object_arrays(self):
        # These become floats.
        result = Quantity(np.array([1, 2], dtype=object), u.m)

        assert result.dtype == np.float64
        assert_array_equal(result.value, [1.0, 2.0])

        result = Quantity([1.0, None], u.m)

        assert_array_equal(result.value, [1.0, np.nan])

    def test_numeric_values_are_kept(self):
        a = np.array([1.0, 2.0], dtype=np.float32)

        result = Quantity(a, u.m, copy=None)

        assert result.dtype == np.float32
        assert np.shares_memory(result.value, a)


class TestStructuredUnits:
    def test_creation(self):
        pv = np.array([(1.0, 0.25), (2.0, 0.5)], [("p", "f8"), ("v", "f8")])

        result = Quantity(pv, "km, km/s")

        assert isinstance(result.unit, u.StructuredUnit)
        # The field names come from the dtype.
        assert result.unit["p"] == u.km
        assert result.unit["v"] == u.km / u.s
        assert np.all(result.value == pv)

        with pytest.raises(ValueError):
            Quantity(pv, "(km, km/s), s")

    def test_creation_from_tuples(self):
        result = Quantity([(1.0, 0.25), (2.0, 0.5)], u.Unit("km, km/s"))

        assert result.dtype.names == ("f0", "f1")
        assert_array_equal(result.value["f1"], [0.25, 0.5])

    def test_creation_without_unit(self):
        pv = np.array([(1.0, 0.25)], [("p", "f8"), ("v", "f8")])

        result = Quantity(pv)

        assert result.unit == u.StructuredUnit((u.one, u.one))
        # All fields are dimensionless.
        assert np.all(np.asarray(result) == pv)

    def test_fields(self):
        pv_t = np.array(
            [((1.0, 0.25), 3.0), ((2.0, 0.5), 4.0)],
            [("pv", [("p", "f8"), ("v", "f8")]), ("t", "f8")],
        )
        a = Quantity(pv_t, "(km, km/s), s")

        result = a["pv"]["p"]

        assert type(result) is Quantity
        assert result.unit == u.km
        assert_array_equal(result.value, [1.0, 2.0])
        assert np.shares_memory(result.value, a.value)
        assert a["pv"].unit == u.Unit("km, km/s")

    def test_function_unit_fields(self):
        from astropy.units import Magnitude

        mag_t = np.array([(20.0, 10.0)], [("mag", "f8"), ("t", "f8")])
        a = Quantity(mag_t, "mag(ST), s")

        assert type(a["mag"]) is Magnitude
        assert a["mag"].unit == u.STmag

    def test_setitem(self):
        pv = np.array([(1.0, 0.25), (2.0, 0.5)], [("p", "f8"), ("v", "f8")])
        a = Quantity(pv, "km, km/s")

        a[1] = Quantity([(3.0, 2.0)], u.Unit("m, m/s"))

        assert_array_equal(a.value["p"], [1.0, 0.003])
        assert_array_equal(a.value["v"], [0.25, 0.002])

        a["v"] = Quantity(1000.0, u.m / u.s)

        assert_array_equal(a.value["v"], [1.0, 1.0])

        with pytest.raises(u.UnitsError):
            a[0] = Quantity([(1.0, 1.0)], u.Unit("m, m"))

        with pytest.raises(u.UnitsError):
            a["v"] = Quantity(1.0, u.m)

    def test_conversion(self):
        pv = np.array([(1.0, 0.25), (2.0, 0.5)], [("p", "f8"), ("v", "f8")])
        a = Quantity(pv, "km, km/s")

        result = a.to(("m", "m/s"))

        assert result.unit["p"] == u.m
        assert result.unit["v"] == u.m / u.s
        assert_array_equal(result.value["p"], [1000.0, 2000.0])
        assert_array_equal(result.value["v"], [250.0, 500.0])

        value = a.to_value(("m", "m/s"))

        assert_array_equal(value["v"], [250.0, 500.0])

        assert np.shares_memory((a << u.Unit("km, km/s")).value, a.value)
        assert not np.shares_memory(a.to(a.unit).value, a.value)

    def test_conversion_to_plain_unit(self):
        # A plain unit applies to each field.
        pv = np.array([(1.0, 2.0)], [("a", "f8"), ("b", "f8")])
        a = Quantity(pv, "km, m")

        result = a.to_value(u.m)

        assert_array_equal(result["a"], [1000.0])
        assert_array_equal(result["b"], [2.0])

        with pytest.raises(TypeError, match="would drop the unit"):
            np.asarray(a)

    def test_si_cgs(self):
        pv_t = np.array(
            [((1.0, 0.25), 3.0)],
            [("pv", [("p", "f8"), ("v", "f8")]), ("t", "f8")],
        )
        a = Quantity(pv_t, "(km, km/s), min")

        si = a.si

        assert si.unit == u.Unit("(m, m/s), s")
        assert_array_equal(si.value["pv"]["p"], [1000.0])
        assert_array_equal(si.value["t"], [180.0])

        cgs = a.cgs

        assert cgs.unit == u.Unit("(cm, cm/s), s")
        assert_array_equal(cgs.value["pv"]["v"], [25000.0])

    def test_equality(self):
        pv = np.array([(1.0, 0.25), (2.0, 0.5)], [("p", "f8"), ("v", "f8")])
        a = Quantity(pv, "km, km/s")

        assert_array_equal(a == a, [True, True])
        assert_array_equal(a != a, [False, False])
        assert_array_equal(a.to(("m", "m/s")) == a, [True, True])
        assert_array_equal(a == a[1], [False, True])
        assert_array_equal(a != a[1], [True, False])

        # Quantities with other units or another structure are not equal.
        assert (a == Quantity(pv, "km, s")) is False
        assert (a != Quantity(pv, "km, s")) is True

        b = Quantity(np.array([((1.0, 0.25), 3.0)], [("pv", pv.dtype), ("t", "f8")]))

        assert (a == b) is False
        assert (a != b) is True

    def test_equality_with_one_unit(self):
        # Structured values with a unit for all fields also compare as records.
        dtype = [("p", "f8"), ("v", "f8")]
        a = Quantity(np.array([(1.0, 2.0), (3.0, 4.0)], dtype), u.m)
        b = Quantity(np.array([(100.0, 200.0), (3.0, 5.0)], dtype), u.cm)

        assert_array_equal(a == b, [True, False])
        assert_array_equal(a != b, [False, True])

    def test_recfunctions(self):
        from numpy.lib import recfunctions as rfn

        a = Quantity([(0.0, 0.6)], u.Unit("eV, keV"))

        result = rfn.structured_to_unstructured(a)

        assert result.unit == u.eV
        assert_array_equal(result.value, [[0.0, 600.0]])

        dtype = np.dtype([("f1", "f8"), ("f2", "f8")])

        result = rfn.unstructured_to_structured(Quantity([[1.0, 2.0]], u.m), dtype)

        assert result.unit == u.Unit("m, m")
        assert result.unit["f2"] == u.m

        b = Quantity([1.0, 2.0], u.s)

        result = rfn.merge_arrays((Quantity([3.0, 4.0], u.m), b))

        assert result.unit["f0"] == u.m
        assert result.unit["f1"] == u.s
        assert_array_equal(result.value["f1"], [1.0, 2.0])


class TestResultClass:
    def test_subclass(self):
        result = np.add(MyQuantity([1.0, 2.0], u.m), Quantity(1.0, u.m))

        assert type(result) is MyQuantity

    def test_arithmetic_results(self):
        a = Position([1.0, 2.0], u.m)

        assert type(np.add(a, a)) is Quantity
        assert type(np.add.reduce(a)) is Quantity
        assert type(np.add.accumulate(a)) is Quantity
        assert type(np.sum(a)) is Quantity
        assert type(np.cumsum(a)) is Quantity

        # Other results keep the class.
        assert type(np.minimum.reduce(a)) is Position
        assert type(np.min(a)) is Position
        assert type(np.mean(a)) is Position
        assert type(np.concatenate([a, a])) is Position
        assert type(np.add(a, a, out=Position([0.0, 0.0], u.m))) is Position

    def test_results_for_each_array(self):
        # Each result has the class and info of its own array.
        a = Length([1.0, 2.0], u.m)
        a.info.name = "a"
        b = MyQuantity([3.0], u.km)
        b.info.name = "b"

        for result in [
            np.broadcast_arrays(a, b, subok=True),
            np.meshgrid(a, b),
            np.atleast_2d(a, b),
        ]:
            assert [type(r) for r in result] == [Length, MyQuantity]
            assert [r.unit for r in result] == [u.m, u.km]
            assert [r.info.name for r in result] == ["a", "b"]

    def test_numpy_quantity_class(self):
        # Results have the Array API class, whatever the order.
        a = Quantity([1.0, 2.0], u.m)
        b = u.Quantity([1.0, 2.0], u.s)

        assert type(np.multiply(a, b)) is Quantity
        assert type(np.multiply(b, a)) is Quantity
        assert type(b * a) is Quantity
        assert type(u.s * a) is Quantity
        assert type(u.s / a) is Quantity

    def test_numpy_quantity_class_with_other_units(self):
        with pytest.raises(u.UnitConversionError):
            np.add(Quantity(1.0, u.m), u.Quantity(1.0, u.s))

        with pytest.raises(u.UnitConversionError):
            np.add(u.Quantity(1.0, u.s), Quantity(1.0, u.m))


@pytest.mark.skipif(not HAS_ARRAY_API_STRICT, reason="array-api-strict not installed")
def test_other_array_libraries():
    import array_api_strict

    a = Quantity(array_api_strict.asarray([1.0, 2.0]), u.m)

    with pytest.raises(TypeError, match="numpy arrays as values"):
        np.add(a, a)

    with pytest.raises(TypeError, match="numpy arrays as values"):
        np.add(np.ones(2), np.ones(2), out=Quantity(array_api_strict.zeros(2), u.one))

    # Arguments of methods that only numpy has need numpy arrays too.
    with pytest.raises(TypeError, match="numpy arrays as values"):
        a.sum(where=array_api_strict.asarray([True, False]))

    with pytest.raises(TypeError, match="numpy arrays as values"):
        a.round(1)

    with pytest.raises(TypeError, match="numpy arrays as values"):
        a.take([5], mode="clip")
