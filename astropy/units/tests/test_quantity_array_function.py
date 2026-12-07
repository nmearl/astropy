# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Tests of function quantities of the Array API quantity, for all back-ends."""

import array_api_compat
import numpy as np
import pytest
from numpy.testing import assert_allclose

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
