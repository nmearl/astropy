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
    division,
    invariant,
    multiplication,
    to_plain,
)

from .core import FunctionUnitBase


def same_function_unit(*units, name=""):
    """Convert all to a common function unit consistent with the result."""
    if None in units:
        target = dimensionless_unscaled
    else:
        target = next(unit for unit in units if isinstance(unit, FunctionUnitBase))

    try:
        return tuple(converter(unit, target, name) for unit in units), target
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


def _plain(unit, name):
    """The converter to the plain function unit of ``unit`` (e.g. mag), and that unit.

    Only function units with a dimensionless physical unit have one. Other
    units are already plain.
    """
    if not isinstance(unit, FunctionUnitBase):
        return None, unit

    if not unit.physical_unit.is_equivalent(dimensionless_unscaled):
        raise UnitTypeError(
            f"Can only apply '{name}' to function quantities with a dimensionless "
            f"physical unit (got '{unit}')."
        )

    return converter(unit, unit.function_unit, name), unit.function_unit


def _function_product(rule, unit1, unit2, name):
    (conv1, plain1), (conv2, plain2) = _plain(unit1, name), _plain(unit2, name)
    _, unit = rule(plain1, plain2)

    # A result in the function unit of an argument is a function quantity again
    # (e.g. mag() times a dimensionless array).
    for function_unit in (unit1, unit2):
        if (
            isinstance(function_unit, FunctionUnitBase)
            and unit == function_unit.function_unit
        ):
            return (conv1, conv2), function_unit._copy(dimensionless_unscaled)

    return (conv1, conv2), unit


def function_multiplication(unit1, unit2, name=""):
    """Multiply function units with a dimensionless physical unit as plain units."""
    return _function_product(multiplication, unit1, unit2, name)


def function_division(unit1, unit2, name=""):
    """Divide function units with a dimensionless physical unit as plain units."""
    return _function_product(division, unit1, unit2, name)


def first_function_unit(*units, name=""):
    """Convert all to the first function unit, which is the unit of the result.

    Numbers are taken to be dimensionless (e.g. a bound of 1 for clip is 0 mag).
    """
    target = next(unit for unit in units if isinstance(unit, FunctionUnitBase))

    return tuple(converter(unit, target, name) for unit in units), target


def first_function_unit_to_plain(*units, name=""):
    """Convert all to the first function unit; the result is plain."""
    converters, _ = first_function_unit(*units, name=name)

    return converters, None


def difference(*units, name=""):
    """f(x, ...) is a difference of values of x (e.g. std, diff).

    A difference of logarithms has a dimensionless physical unit (e.g. mag()).
    """
    converters, unit = first_function_unit(*units, name=name)

    return converters, unit._copy(dimensionless_unscaled)


def variance(unit, name=""):
    """f(x) is the variance of x, in the function unit squared (e.g. mag2)."""
    return (None,), unit.function_unit**2


def function_sum(unit, name=""):
    """f(x) is a sum of x, which requires a dimensionless physical unit."""
    conv, _ = _plain(unit, name)

    return (conv,), unit._copy(dimensionless_unscaled)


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
        "multiply": function_multiplication,
        "divide": function_division,
        **dict.fromkeys(["mean", "max", "min"], invariant),
        **dict.fromkeys(["sum", "cumulative_sum"], function_sum),
        **dict.fromkeys(["std", "diff", "ptp"], difference),
        **dict.fromkeys(["clip", "where", "concat", "stack"], first_function_unit),
        **dict.fromkeys(["searchsorted", "isin"], first_function_unit_to_plain),
        **dict.fromkeys(["matmul", "tensordot", "vecdot"], function_multiplication),
        "var": variance,
    }
)


def function_rule(name):
    """The rule for ``name`` with function units."""
    try:
        return FUNCTION_RULES[name]
    except KeyError:
        raise UnitTypeError(f"Cannot use '{name}' with function quantities.") from None
