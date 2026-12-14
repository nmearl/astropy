# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Function quantities for any array that follows the Array API standard."""

import numbers
from collections.abc import Collection
from typing import Self

import numpy as np

from astropy.units._quantity_array import Quantity
from astropy.units.core import Unit, UnitBase
from astropy.units.errors import UnitTypeError

from .core import FunctionUnitBase
from .logarithmic import DecibelUnit, DexUnit, LogUnit, MagUnit


class FunctionQuantity(Quantity):
    """A representation of a (scaled) function of a number with a unit.

    Function quantities are quantities whose units are functions containing a
    physical unit, such as dB(mW).

    While instantiation is also defined here, this class should not be
    instantiated directly.  Rather, subclasses should be made which have
    ``_unit_class`` pointing back to the corresponding function unit class.

    Parameters
    ----------
    value : number, quantity-like, or sequence thereof
        The numerical value of the function quantity. If a number or
        a `~astropy.units.Quantity` with a function unit, it will be converted
        to ``unit`` and the physical unit will be inferred from ``unit``.
        If a `~astropy.units.Quantity` with just a physical unit, it will be
        converted to the function unit, after, if necessary, converting it to
        the physical unit inferred from ``unit``.
    unit : str, `~astropy.units.UnitBase`, or `~astropy.units.FunctionUnitBase`, optional
        For an `~astropy.units.FunctionUnitBase` instance, the
        physical unit will be taken from it; for other input, it will be
        inferred from ``value``. By default, ``unit`` is set by the subclass.
    dtype : dtype, optional
        The data type. If not given, integer values are converted to the
        default floating point type of the array library, as set by the
        ``quantity_convert_int_to_float`` configuration item. If `None`, the
        data type of the value is kept. If `numpy.inexact`, integer values are
        converted whatever the configuration says.
    copy : bool or None, optional
        Whether to copy ``value``. By default it is copied. With `False` or
        `None`, it is copied only where needed (e.g. to change its data type).
    subok : bool, optional
        Has no effect. The result is an instance of the class called.
    device : device, optional
        The device to place the value on.
    """

    _unit_class = None
    """Default `~astropy.units.FunctionUnitBase` subclass.

    This should be overridden by subclasses.
    """

    def __init__(
        self, value, unit=None, dtype=np.inexact, copy=True, *, subok=False, device=None
    ):
        if unit is not None:
            unit = Unit(unit)

        if not isinstance(unit, FunctionUnitBase):
            # The physical unit of the value, or of the first element of a list.
            value_unit = getattr(value, "unit", None)

            if value_unit is None and isinstance(value, (list, tuple)) and value:
                value_unit = getattr(value[0], "unit", None)

            physical_unit = getattr(value_unit, "physical_unit", value_unit)
            unit = self._unit_class(physical_unit, function_unit=unit)

        super().__init__(
            value, unit, dtype=dtype, copy=copy, subok=subok, device=device
        )

    def __quantity_subclass__(self, unit):
        if isinstance(unit, FunctionUnitBase):
            return self.__class__, True
        else:
            return super().__quantity_subclass__(unit)[0], False

    def _set_unit(self, unit):
        if not isinstance(unit, self._unit_class):
            # Function units of other classes (e.g. dex(ct) for a magnitude)
            # keep their physical unit. Plain function units (e.g. mag) are
            # dimensionless.
            try:
                # "or 'nonsense'" ensures `None` breaks, just in case.
                unit = self._unit_class(
                    getattr(unit, "physical_unit", None),
                    function_unit=unit or "nonsense",
                )
            except Exception:
                raise UnitTypeError(
                    f"{type(self).__name__} instances require {self._unit_class.__name__} "
                    f"function units (got '{unit}')."
                )

        self._unit = unit

    def _to_value(self, unit, equivalencies):
        if unit is self._unit:
            return self._value

        return self._unit._get_converter(unit, equivalencies)(self._value)

    @property
    def physical(self):
        """The physical quantity corresponding to the function one."""
        return self.to(self._unit.physical_unit)

    @property
    def _function_view(self):
        """The quantity as a plain quantity in the function unit (e.g. mag).

        The value is shared.
        """
        return Quantity._new(self._value, self._unit.function_unit)

    @property
    def si(self):
        """Return a copy with the physical unit in SI units."""
        return self.__class__(self.physical.si)

    @property
    def cgs(self):
        """Return a copy with the physical unit in CGS units."""
        return self.__class__(self.physical.cgs)

    def decompose(self, bases: Collection[UnitBase] = ()) -> Self:
        """Generate a new instance with the physical unit decomposed.

        For details, see `~astropy.units.Quantity.decompose`.
        """
        return self.__class__(self.physical.decompose(bases))


class LogQuantity(FunctionQuantity):
    """A representation of a (scaled) logarithm of a number with a unit.

    Parameters
    ----------
    value : number, `~astropy.units.Quantity`, `~astropy.units.LogQuantity`, or sequence of quantity-like.
        The numerical value of the logarithmic quantity. If a number or
        a `~astropy.units.Quantity` with a logarithmic unit, it will be
        converted to ``unit`` and the physical unit will be inferred from
        ``unit``.  If a `~astropy.units.Quantity` with just a physical unit,
        it will converted to the logarithmic unit, after, if necessary,
        converting it to the physical unit inferred from ``unit``.
    unit : str, `~astropy.units.UnitBase`, or `~astropy.units.FunctionUnitBase`, optional
        For an `~astropy.units.FunctionUnitBase` instance, the
        physical unit will be taken from it; for other input, it will be
        inferred from ``value``. By default, ``unit`` is set by the subclass.
    dtype : dtype, optional
        The data type. If not given, integer values are converted to the
        default floating point type of the array library, as set by the
        ``quantity_convert_int_to_float`` configuration item. If `None`, the
        data type of the value is kept. If `numpy.inexact`, integer values are
        converted whatever the configuration says.
    copy : bool, optional
        Whether to copy value; by default it is copied.
    device : device, optional
        The device to place the value on.
    physical : bool, optional
        The physical quantity corresponding to the function one.
    """

    # only override of FunctionQuantity
    _unit_class = LogUnit

    def _scaled(self, factor):
        """The quantity times a number.

        The number goes into the exponent of the physical unit (e.g. two times
        mag(Jy) is mag(Jy2)).
        """
        unit = self._unit._copy(self._unit.physical_unit**factor)

        return self._new_like(self._value * factor, unit)

    def __mul__(self, other):
        if isinstance(other, numbers.Real):
            return self._scaled(other)

        return super().__mul__(other)

    def __rmul__(self, other):
        if isinstance(other, numbers.Real):
            return self._scaled(other)

        return super().__rmul__(other)

    def __truediv__(self, other):
        if isinstance(other, numbers.Real):
            return self._scaled(1 / other)

        return super().__truediv__(other)


class Dex(LogQuantity):
    _unit_class = DexUnit


class Decibel(LogQuantity):
    _unit_class = DecibelUnit


class Magnitude(LogQuantity):
    _unit_class = MagUnit


_QUANTITY_CLASSES = {
    LogUnit: LogQuantity,
    MagUnit: Magnitude,
    DexUnit: Dex,
    DecibelUnit: Decibel,
}


def quantity_class(unit):
    """The function quantity class for ``unit``."""
    return next(
        _QUANTITY_CLASSES[cls] for cls in type(unit).__mro__ if cls in _QUANTITY_CLASSES
    )
