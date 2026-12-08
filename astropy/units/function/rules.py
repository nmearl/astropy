# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Rules for how functions transform function units."""

import operator
from types import MappingProxyType

from astropy.units.core import dimensionless_unscaled
from astropy.units.errors import UnitConversionError, UnitTypeError
from astropy.units.quantity_helper.rules import (
    ARBITRARY,
    _unit_or_dimensionless,
    converter,
    invariant,
    to_plain,
)

from .core import FunctionUnitBase


def _converter(from_unit, to_unit):
    """Return the converter from ``from_unit`` to ``to_unit``, for function units."""
    if from_unit is ARBITRARY:
        return None

    from_unit = _unit_or_dimensionless(from_unit)

    return None if from_unit == to_unit else from_unit._get_converter(to_unit)


def same_function_unit(*units, name=""):
    """Convert all to a common function unit consistent with the result."""
    if None in units:
        target = dimensionless_unscaled
    else:
        target = next(unit for unit in units if isinstance(unit, FunctionUnitBase))

    try:
        return tuple(_converter(unit, target) for unit in units), target
    except UnitConversionError:
        if target is not dimensionless_unscaled or None not in units:
            raise

        res_unit = [
            str(unit) for unit in units if unit is not None and unit is not ARBITRARY
        ]

        raise UnitConversionError(
            f"Can only apply '{name}' to dimensionless quantities when other "
            f"arguments are not quantities (got units {res_unit})."
        ) from None


def same_function_unit_to_plain(*units, name=""):
    """Convert all to a common function unit; the result is plain."""
    converters, _ = same_function_unit(*units, name=name)
    return converters, None


def _log_operation(op, unit1, unit2, name):
    unit1, unit2 = _unit_or_dimensionless(unit1), _unit_or_dimensionless(unit2)
    result = op(unit1, unit2)
    converters = tuple(
        converter(getattr(unit, "function_unit", unit), result.function_unit, name)
        for unit in (unit1, unit2)
    )

    return converters, result


def log_add(unit1, unit2, name=""):
    """Add the function units and multiply the physical units."""
    return _log_operation(operator.add, unit1, unit2, name)


def log_subtract(unit1, unit2, name=""):
    """Subtract the function units and divide the physical units."""
    return _log_operation(operator.sub, unit1, unit2, name)


FUNCTION_RULES = MappingProxyType(
    {
        **dict.fromkeys(["isfinite", "isinf", "isnan", "sign", "signbit"], to_plain),
        **dict.fromkeys(["positive", "floor", "ceil", "trunc", "round"], invariant),
        **dict.fromkeys(
            ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"],
            same_function_unit_to_plain,
        ),
        "add": log_add,
        "subtract": log_subtract,
    }
)


def function_rule(name):
    """The rule for ``name`` with function units."""
    try:
        return FUNCTION_RULES[name]
    except KeyError:
        raise UnitTypeError(f"Cannot use '{name}' with function quantities.") from None
