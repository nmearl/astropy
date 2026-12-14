# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Tests of function quantities of the Array API quantity, for all back-ends."""

import array_api_compat
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astropy import units as u
from astropy.units._quantity_array import Quantity
from astropy.units.function._quantity_array import (
    Decibel,
    Dex,
    LogQuantity,
    Magnitude,
)


def assert_quantity(result, cls, value, unit, xp):
    assert type(result) is cls
    assert result.unit == unit
    assert array_api_compat.array_namespace(result.value) is (
        array_api_compat.array_namespace(xp.asarray(0.0))
    )

    assert_allclose(np.from_dlpack(result.value), value)


class TestCreation:
    def test_from_numbers(self, xp):
        result = Magnitude(xp.asarray([1.0, 2.0]))

        assert_quantity(result, Magnitude, [1.0, 2.0], u.MagUnit(), xp)
        assert result.unit.physical_unit is u.dimensionless_unscaled

    def test_integers_become_floats(self, xp):
        result = Dex(xp.asarray([1, 2]))

        assert xp.isdtype(result.dtype, "real floating")

    def test_from_physical_quantity(self, xp):
        a = Quantity(xp.asarray([10.0, 100.0]), u.ct / u.s)

        assert_quantity(Magnitude(a), Magnitude, [-2.5, -5.0], u.mag(u.ct / u.s), xp)
        assert_quantity(Dex(a), Dex, [1.0, 2.0], u.dex(u.ct / u.s), xp)
        assert_quantity(Decibel(a), Decibel, [10.0, 20.0], u.dB(u.ct / u.s), xp)

    def test_with_unit(self, xp):
        result = Magnitude(xp.asarray([-2.5]), u.mag(u.ct / u.s))

        assert_quantity(result, Magnitude, [-2.5], u.mag(u.ct / u.s), xp)

        # The physical quantity is converted to the physical unit first.
        a = Quantity(xp.asarray([10.0, 100.0]), u.ct / u.s)

        result = Magnitude(a, u.mag(u.ct / u.min))

        assert_quantity(
            result, Magnitude, [-6.945378, -9.445378], u.mag(u.ct / u.min), xp
        )

    def test_from_function_quantity(self, xp):
        m = Magnitude(Quantity(xp.asarray([10.0, 100.0]), u.ct / u.s))

        assert_quantity(Dex(m), Dex, [1.0, 2.0], u.dex(u.ct / u.s), xp)
        # Logarithmic quantities are in dex by default.
        result = LogQuantity(m)

        assert_quantity(result, LogQuantity, [1.0, 2.0], u.LogUnit(u.ct / u.s), xp)

    def test_from_current_class(self):
        result = Magnitude(u.Magnitude([1.0, 2.0], u.mag(u.ct)))

        assert type(result) is Magnitude
        assert result.unit == u.mag(u.ct)
        assert_allclose(result.value, [1.0, 2.0])

    def test_function_unit_of_other_class(self, xp):
        # The physical unit is kept.
        result = Magnitude(xp.asarray([1.0]), u.dex(u.ct))

        assert_quantity(result, Magnitude, [1.0], u.MagUnit(u.ct, u.dex), xp)
        assert_quantity(result.physical, Quantity, [10.0], u.ct, xp)

    def test_physical_unit(self, xp):
        with pytest.raises(u.UnitsError, match="not equivalent to default"):
            Magnitude(xp.asarray([1.0]), u.m)

    def test_function_view(self):
        m = Magnitude(np.asarray([1.0, 2.0]), u.mag(u.Jy))

        result = m._function_view

        assert type(result) is Quantity
        assert result.unit is u.mag
        assert np.shares_memory(result.value, m.value)

    def test_copy_false_and_subok(self):
        value = np.asarray([1.0, 2.0])

        result = Magnitude(value, u.mag(u.Jy), copy=False, subok=True)

        assert type(result) is Magnitude
        assert np.shares_memory(result.value, value)


class TestConversion:
    def test_to_function_unit(self, xp):
        m = Magnitude(Quantity(xp.asarray([10.0, 100.0]), u.ct / u.s))

        result = m.to(u.dex(u.ct / u.s))

        assert_quantity(result, Dex, [1.0, 2.0], u.dex(u.ct / u.s), xp)

        result = m.to(u.mag(u.ct / u.min))

        assert_quantity(
            result, Magnitude, [-6.945378, -9.445378], u.mag(u.ct / u.min), xp
        )

    def test_to_physical_unit(self, xp):
        m = Magnitude(xp.asarray([-2.5, -5.0]), u.mag(u.ct / u.s))

        assert_quantity(m.physical, Quantity, [10.0, 100.0], u.ct / u.s, xp)
        assert_quantity(m.to(u.ct / u.min), Quantity, [600.0, 6000.0], u.ct / u.min, xp)

        value = m.to_value(u.ct / u.s)

        assert array_api_compat.array_namespace(value) is (
            array_api_compat.array_namespace(xp.asarray(0.0))
        )
        assert_allclose(np.from_dlpack(value), [10.0, 100.0])

    def test_physical_quantity_to_function_unit(self, xp):
        a = Quantity(xp.asarray([10.0, 100.0]), u.ct / u.s)

        result = a.to(u.mag(u.ct / u.s))

        assert_quantity(result, Magnitude, [-2.5, -5.0], u.mag(u.ct / u.s), xp)

        result = a << u.dex(u.ct / u.s)

        assert_quantity(result, Dex, [1.0, 2.0], u.dex(u.ct / u.s), xp)

        value = a.to_value(u.mag(u.ct / u.s))

        assert array_api_compat.array_namespace(value) is (
            array_api_compat.array_namespace(xp.asarray(0.0))
        )
        assert_allclose(np.from_dlpack(value), [-2.5, -5.0])

    def test_info_is_kept(self, xp):
        m = Magnitude(xp.asarray([-2.5]), u.mag(u.ct / u.s))
        m.info.name = "flux"

        assert m.to(u.dex(u.ct / u.s)).info.name == "flux"

    def test_si_cgs_decompose(self, xp):
        si = Dex(xp.asarray([1.0]), u.dex(u.cm / u.s**2)).si

        assert_quantity(si, Dex, [-1.0], u.dex(u.m / u.s**2), xp)

        cgs = Dex(xp.asarray([1.0]), u.dex(u.m / u.s**2)).cgs

        assert_quantity(cgs, Dex, [3.0], u.dex(u.cm / u.s**2), xp)

        decomposed = Dex(xp.asarray([1.0]), u.dex(u.km / u.s**2)).decompose()

        assert_quantity(decomposed, Dex, [4.0], u.dex(u.m / u.s**2), xp)


class TestComparison:
    def test_function_quantities(self, xp):
        m = Magnitude(Quantity(xp.asarray([1.0, 2.0, 3.0]), u.Jy))
        d = Dex(Quantity(xp.asarray(2.0), u.Jy))

        assert_array_equal(np.from_dlpack(m == d), [False, True, False])
        assert_array_equal(np.from_dlpack(m > d), [True, False, False])

    def test_same_function_unit(self, xp):
        # 1 and 2 Jy are 0 and -0.75 mag(Jy).
        m1 = Magnitude(Quantity(xp.asarray([1.0, 2.0]), u.Jy))
        m2 = Magnitude(xp.asarray([0.0, 0.0]), m1.unit)

        assert_array_equal(np.from_dlpack(m1 == m2), [True, False])
        assert_array_equal(np.from_dlpack(m1 != m2), [False, True])

    def test_physical_quantities(self, xp):
        # The comparison is in magnitudes, whichever argument comes first.
        m = Magnitude(Quantity(xp.asarray([1.0, 2.0, 3.0]), u.Jy))
        flux = Quantity(xp.asarray(1.5), u.Jy)
        ns = m.__array_namespace__()

        assert_array_equal(np.from_dlpack(m > flux), [True, False, False])
        assert_array_equal(np.from_dlpack(flux < m), [True, False, False])
        assert_array_equal(np.from_dlpack(ns.less(flux, m)), [True, False, False])

    def test_incompatible_units(self, xp):
        m = Magnitude(Quantity(xp.asarray([1.0, 2.0]), u.Jy))

        with pytest.raises(u.UnitsError):
            m < Quantity(xp.asarray(1.0), u.m)  # noqa: B015

        with pytest.raises(u.UnitsError):
            m < Magnitude(Quantity(xp.asarray(1.0), u.m))  # noqa: B015

        with pytest.raises(u.UnitsError):
            m <= Quantity(xp.asarray([1.0, 2.0]), u.mag)  # noqa: B015

    def test_numbers(self, xp):
        m = Magnitude(Quantity(xp.asarray([1.0, 2.0]), u.Jy))

        # Zero, inf and nan can be compared with any unit.
        assert_array_equal(np.from_dlpack(m < 0), [False, True])

        with pytest.raises(u.UnitConversionError, match="dimensionless quantities"):
            m > 1.0  # noqa: B015

    def test_numbers_with_dimensionless_physical_unit(self, xp):
        # The numbers are compared with the physical values, [1.0, 0.1].
        m = Magnitude(xp.asarray([0.0, 2.5]))

        assert_array_equal(np.from_dlpack(m < 0.5), [False, True])

    def test_plain_function_unit(self, xp):
        # With a dimensionless physical unit, mag() and mag are the same.
        m = Magnitude(xp.asarray([1.0, 2.0]))
        q = Quantity(xp.asarray([1.0, 3.0]), u.mag)

        assert_array_equal(np.from_dlpack(m == q), [True, False])
        assert_array_equal(np.from_dlpack(q > m), [False, True])

        # Not otherwise.
        m = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.Jy))

        with pytest.raises(u.UnitsError):
            m < q  # noqa: B015

        m = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.m / u.cm))

        with pytest.raises(u.UnitsError):
            m < q  # noqa: B015


class TestAdditionSubtraction:
    def test_function_quantities(self, xp):
        # The physical units are multiplied or divided.
        m1 = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.Jy))
        m2 = Magnitude(xp.asarray([0.5]), u.mag(u.m**2))

        assert_quantity(m1 + m2, Magnitude, [1.5, 2.5], u.mag(u.Jy * u.m**2), xp)
        assert_quantity(m1 - m2, Magnitude, [0.5, 1.5], u.mag(u.Jy / u.m**2), xp)

    def test_other_function_unit(self, xp):
        # The result is in the function unit of the first argument.
        m = Magnitude(xp.asarray([1.0]), u.mag(u.Jy))
        d = Dex(xp.asarray([1.0]), u.dex(u.m))

        assert_quantity(m + d, Magnitude, [-1.5], u.mag(u.Jy * u.m), xp)
        assert_quantity(d + m, Dex, [0.6], u.dex(u.m * u.Jy), xp)

    def test_plain_function_unit(self, xp):
        m = Magnitude(xp.asarray([1.0]), u.mag(u.Jy))
        q = Quantity(xp.asarray([0.5]), u.mag)

        assert_quantity(m - q, Magnitude, [0.5], u.mag(u.Jy), xp)
        assert_quantity(q - m, Magnitude, [-0.5], u.mag(1 / u.Jy), xp)

    def test_numbers_and_physical_quantities(self, xp):
        m = Magnitude(xp.asarray([1.0]), u.mag(u.Jy))
        flux = Quantity(xp.asarray([1.0]), u.Jy)

        with pytest.raises(u.UnitsError):
            m + 1.0

        with pytest.raises(u.UnitsError):
            m - flux

        with pytest.raises(u.UnitsError):
            flux - m

    def test_current_quantity_class(self):
        m = Magnitude([1.0], u.mag(u.Jy))
        ns = m.__array_namespace__()

        result = ns.subtract(
            u.Magnitude([1.0], u.mag(u.Jy)), u.Magnitude([0.5], u.mag(u.Jy))
        )

        assert type(result) is Magnitude
        assert result.unit == u.mag()
        assert_allclose(result.value, [0.5])


class TestUnaryFunctions:
    def test_function_unit_is_kept(self, xp):
        m = Magnitude(xp.asarray([1.5, -2.5]), u.mag(u.Jy))
        ns = m.__array_namespace__()

        assert_quantity(ns.floor(m), Magnitude, [1.0, -3.0], u.mag(u.Jy), xp)
        assert_quantity(ns.ceil(m), Magnitude, [2.0, -2.0], u.mag(u.Jy), xp)
        assert_quantity(+m, Magnitude, [1.5, -2.5], u.mag(u.Jy), xp)

    def test_plain_results(self, xp):
        m = Magnitude(xp.asarray([-1.0, float("inf")]), u.mag(u.Jy))
        ns = m.__array_namespace__()

        assert_array_equal(np.from_dlpack(ns.isfinite(m)), [True, False])
        assert_array_equal(np.from_dlpack(ns.sign(m)), [-1.0, 1.0])

    def test_unsupported(self, xp):
        m = Magnitude(xp.asarray([1.0]), u.mag(u.Jy))
        ns = m.__array_namespace__()

        with pytest.raises(u.UnitTypeError, match="Cannot use 'negative'"):
            -m

        with pytest.raises(u.UnitTypeError, match="Cannot use 'abs'"):
            abs(m)

        with pytest.raises(u.UnitTypeError, match="Cannot use 'sqrt'"):
            ns.sqrt(m)


class TestMultiplicationDivision:
    def test_numbers(self, xp):
        # The number goes into the exponent of the physical unit.
        m = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.Jy))

        assert_quantity(2 * m, Magnitude, [2.0, 4.0], u.mag(u.Jy**2), xp)
        assert_quantity(m * 2, Magnitude, [2.0, 4.0], u.mag(u.Jy**2), xp)
        assert_quantity(m / 2, Magnitude, [0.5, 1.0], u.mag(u.Jy**0.5), xp)

    def test_physical_unit(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.Jy))
        a = xp.asarray([2.0, 3.0])

        with pytest.raises(u.UnitTypeError, match="dimensionless physical unit"):
            m * a

        if xp.__name__ != "array_api_strict":
            # array-api-strict arrays raise.
            with pytest.raises(u.UnitTypeError, match="dimensionless physical unit"):
                a * m

        with pytest.raises(u.UnitTypeError, match="dimensionless physical unit"):
            Quantity(a, u.m) * m

        with pytest.raises(u.UnitTypeError, match="dimensionless physical unit"):
            m / Quantity(a, u.m)

        with pytest.raises(u.UnitTypeError, match="dimensionless physical unit"):
            2 / m

    def test_dimensionless_physical_unit(self, xp):
        # Results in the function unit are function quantities.
        m = Magnitude(xp.asarray([1.0, 2.0]))
        a = xp.asarray([2.0, 3.0])

        assert_quantity(m * a, Magnitude, [2.0, 6.0], u.mag(), xp)
        assert_quantity(m / a, Magnitude, [0.5, 2.0 / 3.0], u.mag(), xp)
        assert_quantity(m * Quantity(a, u.m), Quantity, [2.0, 6.0], u.mag * u.m, xp)
        assert_quantity(m * m, Quantity, [1.0, 4.0], u.mag**2, xp)

        result = m / Magnitude(xp.asarray(2.0))

        assert_quantity(result, Quantity, [0.5, 1.0], u.one, xp)

        if xp.__name__ != "array_api_strict":
            # array-api-strict arrays raise.
            assert_quantity(a * m, Magnitude, [2.0, 6.0], u.mag(), xp)
            assert_quantity(a / m, Quantity, [2.0, 1.5], 1 / u.mag, xp)

    def test_scaled_dimensionless_physical_unit(self, xp):
        # The values are converted to the function unit first.
        m = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.m / u.cm))

        result = m * xp.asarray([2.0, 3.0])

        assert_quantity(result, Magnitude, [-8.0, -9.0], u.mag(), xp)


class TestPower:
    def test_physical_unit(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.Jy))

        assert_quantity(m**1, Magnitude, [1.0, 2.0], u.mag(u.Jy), xp)
        assert_quantity(m**0, Quantity, [1.0, 1.0], u.one, xp)

        with pytest.raises(u.UnitsError, match="any power but 0 or 1"):
            m**2

    def test_dimensionless_physical_unit(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0]))

        assert_quantity(m**2, Quantity, [1.0, 4.0], u.mag**2, xp)

    def test_array_exponent(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0]))

        with pytest.raises(u.UnitTypeError, match="Cannot use 'pow'"):
            m ** xp.asarray([1.0, 2.0])

        with pytest.raises(u.UnitTypeError, match="Cannot use 'pow'"):
            2.0**m

        if xp.__name__ != "array_api_strict":
            # array-api-strict arrays raise.
            with pytest.raises(u.UnitTypeError, match="Cannot use 'pow'"):
                xp.asarray([2.0, 3.0]) ** m


def test_numpy_ufuncs():
    m = Magnitude(np.asarray([1.0, 2.0]))
    a = np.asarray([0.0, 1.0])

    assert_quantity(np.add(m, m), Magnitude, [2.0, 4.0], u.mag(), np)
    assert_quantity(np.floor(m), Magnitude, [1.0, 2.0], u.mag(), np)
    # numpy arrays defer to the ufunc override of the quantity. The numbers
    # are compared with the physical values, [0.398, 0.158].
    assert_array_equal(a < m, [True, False])

    with pytest.raises(u.UnitsError):
        a + m

    with pytest.raises(u.UnitTypeError, match="Cannot use 'negative'"):
        np.negative(m)


class TestReductions:
    def test_function_unit_is_kept(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0, 6.0]), u.mag(u.Jy))
        ns = m.__array_namespace__()

        assert_quantity(ns.mean(m), Magnitude, 3.0, u.mag(u.Jy), xp)
        assert_quantity(ns.max(m), Magnitude, 6.0, u.mag(u.Jy), xp)
        assert_quantity(ns.min(m), Magnitude, 1.0, u.mag(u.Jy), xp)

    def test_differences(self, xp):
        # Differences of logarithms have a dimensionless physical unit.
        m = Magnitude(xp.asarray([1.0, 2.0, 6.0]), u.mag(u.Jy))
        ns = m.__array_namespace__()

        assert_quantity(ns.std(m), Magnitude, 2.160247, u.mag(), xp)
        assert_quantity(ns.diff(m), Magnitude, [1.0, 4.0], u.mag(), xp)
        assert_quantity(ns.var(m), Quantity, 4.666667, u.mag**2, xp)

    def test_diff_prepend_append(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.Jy))
        ns = m.__array_namespace__()

        result = ns.diff(
            m,
            prepend=Dex(xp.asarray([0.0]), u.dex(u.Jy)),
            append=Quantity(xp.asarray([1.0]), u.Jy),
        )

        assert_quantity(result, Magnitude, [1.0, 1.0, -2.0], u.mag(), xp)

    def test_sums(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0, 6.0]))
        ns = m.__array_namespace__()

        assert_quantity(ns.sum(m), Magnitude, 9.0, u.mag(), xp)
        assert_quantity(ns.cumulative_sum(m), Magnitude, [1.0, 3.0, 9.0], u.mag(), xp)

        # A scaled dimensionless physical unit is converted to the function unit.
        m = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.m / u.cm))

        assert_quantity(ns.sum(m), Magnitude, -7.0, u.mag(), xp)

    def test_sums_require_dimensionless_physical_unit(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.Jy))
        ns = m.__array_namespace__()

        with pytest.raises(u.UnitTypeError, match="dimensionless physical unit"):
            ns.sum(m)

        with pytest.raises(u.UnitTypeError, match="dimensionless physical unit"):
            ns.cumulative_sum(m)

    def test_products(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0]))
        ns = m.__array_namespace__()

        with pytest.raises(u.UnitTypeError, match="Cannot use 'prod'"):
            ns.prod(m)

        with pytest.raises(u.UnitTypeError, match="Cannot use 'cumulative_prod'"):
            ns.cumulative_prod(m)

    def test_shape_functions(self, xp):
        m = Magnitude(xp.asarray([[2.0, 1.0], [3.0, 4.0]]), u.mag(u.Jy))
        ns = m.__array_namespace__()

        assert_quantity(
            ns.reshape(m, (4,)), Magnitude, [2.0, 1.0, 3.0, 4.0], u.mag(u.Jy), xp
        )
        assert_quantity(
            ns.sort(m, axis=1), Magnitude, [[1.0, 2.0], [3.0, 4.0]], u.mag(u.Jy), xp
        )
        assert int(ns.argmax(m)) == 3


class TestCommonUnit:
    def test_clip_and_where(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0, 6.0]), u.mag(u.Jy))
        ns = m.__array_namespace__()
        # 0.2 dex is -0.5 mag.
        low = Dex(xp.asarray(0.2), u.dex(u.Jy))
        high = Magnitude(xp.asarray(3.0), u.mag(u.Jy))

        assert_quantity(
            ns.clip(m, low, high), Magnitude, [1.0, 2.0, 3.0], u.mag(u.Jy), xp
        )

        result = ns.where(m > high, low, m)

        assert_quantity(result, Dex, [-0.4, -0.8, 0.2], u.dex(u.Jy), xp)

    def test_numbers_are_dimensionless(self, xp):
        # A bound of 1 is 0 mag.
        m = Magnitude(xp.asarray([-1.0, 2.0]))
        ns = m.__array_namespace__()

        assert_quantity(ns.clip(m, 1.0), Magnitude, [0.0, 2.0], u.mag(), xp)

        with pytest.raises(u.UnitConversionError, match="dimensionless"):
            ns.clip(Magnitude(xp.asarray([1.0]), u.mag(u.Jy)), 1.0)

    def test_concat_and_stack(self, xp):
        m = Magnitude(xp.asarray([1.0, 2.0]), u.mag(u.Jy))
        d = Dex(xp.asarray([0.4]), u.dex(u.Jy))
        ns = m.__array_namespace__()

        assert_quantity(ns.concat([m, d]), Magnitude, [1.0, 2.0, -1.0], u.mag(u.Jy), xp)

        result = ns.stack([m, Quantity(xp.asarray([1.0, 10.0]), u.Jy)])

        assert_quantity(result, Magnitude, [[1.0, 2.0], [0.0, -2.5]], u.mag(u.Jy), xp)

        with pytest.raises(u.UnitConversionError):
            ns.concat([m, Magnitude(xp.asarray([1.0]), u.mag(u.m))])

    def test_searching(self, xp):
        m = Magnitude(xp.asarray([-1.0, 0.0, 1.0]), u.mag(u.Jy))
        ns = m.__array_namespace__()
        # 0.4 dex is -1 mag.
        d = Dex(xp.asarray([0.4]), u.dex(u.Jy))

        assert_array_equal(np.from_dlpack(ns.searchsorted(m, d)), [0])

        if xp.__name__ != "array_api_strict":
            # array-api-strict only allows integers in isin.
            result = ns.isin(m, d)

            assert_array_equal(np.from_dlpack(result), [True, False, False])

    def test_products(self, xp):
        m = Magnitude(xp.asarray([[1.0, 2.0], [3.0, 4.0]]))

        assert_quantity(m @ m, Quantity, [[7.0, 10.0], [15.0, 22.0]], u.mag**2, xp)

        with pytest.raises(u.UnitTypeError, match="dimensionless physical unit"):
            Magnitude(xp.asarray([1.0]), u.mag(u.Jy)) @ m


class TestNumpyFunctions:
    def test_function_unit_is_kept(self):
        m = Magnitude(np.asarray([1.0, 2.0, 6.0]), u.mag(u.Jy))

        assert_quantity(np.mean(m), Magnitude, 3.0, u.mag(u.Jy), np)
        assert_quantity(np.median(m), Magnitude, 2.0, u.mag(u.Jy), np)
        assert_quantity(np.max(m), Magnitude, 6.0, u.mag(u.Jy), np)

    def test_differences(self):
        m = Magnitude(np.asarray([1.0, 2.0, 6.0]), u.mag(u.Jy))

        assert_quantity(np.std(m), Magnitude, 2.160247, u.mag(), np)
        assert_quantity(np.nanstd(m), Magnitude, 2.160247, u.mag(), np)
        assert_quantity(np.ptp(m), Magnitude, 5.0, u.mag(), np)
        assert_quantity(np.diff(m), Magnitude, [1.0, 4.0], u.mag(), np)
        assert_quantity(np.ediff1d(m), Magnitude, [1.0, 4.0], u.mag(), np)
        assert_quantity(np.var(m), Quantity, 4.666667, u.mag**2, np)
        assert_quantity(np.nanvar(m), Quantity, 4.666667, u.mag**2, np)

    def test_diff_prepend(self):
        m = Magnitude(np.asarray([1.0, 2.0]), u.mag(u.Jy))

        result = np.diff(m, prepend=Dex(np.asarray([0.0]), u.dex(u.Jy)))

        assert_quantity(result, Magnitude, [1.0, 1.0], u.mag(), np)

    def test_sums(self):
        m = Magnitude(np.asarray([1.0, 2.0, 6.0]))

        assert_quantity(np.sum(m), Magnitude, 9.0, u.mag(), np)
        assert_quantity(np.nansum(m), Magnitude, 9.0, u.mag(), np)
        assert_quantity(np.cumsum(m), Magnitude, [1.0, 3.0, 9.0], u.mag(), np)

        # A scaled dimensionless physical unit is converted to the function unit.
        m = Magnitude(np.asarray([1.0, 2.0]), u.mag(u.m / u.cm))

        assert_quantity(np.sum(m), Magnitude, -7.0, u.mag(), np)

    def test_sums_require_dimensionless_physical_unit(self):
        m = Magnitude(np.asarray([1.0, 2.0]), u.mag(u.Jy))

        with pytest.raises(u.UnitTypeError, match="dimensionless physical unit"):
            np.sum(m)

        with pytest.raises(u.UnitTypeError, match="dimensionless physical unit"):
            np.cumsum(m)

    def test_products(self):
        m = Magnitude(np.asarray([1.0, 2.0]))

        with pytest.raises(u.UnitTypeError, match="Cannot use 'prod'"):
            np.prod(m)

        with pytest.raises(u.UnitTypeError, match="Cannot use 'cumprod'"):
            np.cumprod(m)

        with pytest.raises(u.UnitTypeError, match="Cannot use 'nanprod'"):
            np.nanprod(m)

    def test_methods_with_numpy_arguments(self):
        # Methods with arguments such as where and out use numpy functions.
        m = Magnitude(np.asarray([1.0, 2.0, 6.0]))

        result = m.sum(where=np.asarray([True, True, False]))

        assert_quantity(result, Magnitude, 3.0, u.mag(), np)

        out = Magnitude(np.asarray(0.0), u.mag(u.Jy))
        result = Magnitude(np.asarray([1.0, 2.0, 6.0]), u.mag(u.Jy)).std(out=out)

        assert result is out
        assert_quantity(out, Magnitude, 2.160247, u.mag(), np)
