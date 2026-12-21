# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Rules for specifying how array functions transform units."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from astropy.units.core import (
    NamedUnit,
    UnitBase,
    dimensionless_unscaled,
    get_current_unit_registry,
    unit_scale_converter,
)
from astropy.units.errors import UnitConversionError, UnitsError, UnitTypeError

__all__ = ["ARBITRARY", "Converter", "converter", "plan"]

Converter = None | float | Callable[[Any], Any]


class _Arbitrary:
    """Marker for Python literals that can take any unit."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "ARBITRARY"


ARBITRARY = _Arbitrary()


@functools.lru_cache(maxsize=4096)
def _cached_plan(rule, units, identities, static, equivalencies):
    return rule(*units, **dict(static))


def plan(rule: Callable, units: tuple, static: tuple = ()) -> tuple:
    """Memoized evaluation of ``rule`` for ``units``.

    Parameters
    ----------
    rule : callable
        The rule giving converters and the result unit.
    units : tuple
        The units of the arguments.
    static : tuple of tuple, optional
        Further keyword arguments for the rule, as ``(name, value)`` pairs, so
        that they can be part of the cache key (e.g. ``(("name", "add"),)``).

    Returns
    -------
    converters, unit
        A converter for each argument, and the unit of the result.

    Notes
    -----
    Since enabled equivalencies can give converters that are only valid within
    their context, they are part of the cache key.

    Equal units with equal hashes share cache entries (e.g. two instances of
    ``u.m * u.s``), and results then have the unit objects of the first call.
    The cache key includes the identities of named units and
    ``dimensionless_unscaled``, which code compares by identity (e.g.
    ``unit is u.deg``).
    """
    equivalencies = frozenset(get_current_unit_registry()._equivalencies)

    identities = tuple(
        [
            id(unit)
            if isinstance(unit, NamedUnit) or unit is dimensionless_unscaled
            else None
            for unit in units
        ]
    )

    return _cached_plan(rule, units, identities, static, equivalencies)


def _unit_or_dimensionless(unit):
    """Units of non-quantities and literals are dimensionless."""
    return dimensionless_unscaled if unit is None or unit is ARBITRARY else unit


@functools.lru_cache(maxsize=4096)
def _scale(from_unit, to_unit) -> float:
    """Scale from ``from_unit`` to ``to_unit``, ignoring equivalencies.

    Function units (e.g. mag(Jy)) have no scale; for those, this is None.
    """
    from_unit = _unit_or_dimensionless(from_unit)

    if not (isinstance(from_unit, UnitBase) and isinstance(to_unit, UnitBase)):
        return None

    return from_unit._to(to_unit)


def _get_converter(from_unit, to_unit):
    """The converter of ``from_unit`` to ``to_unit``, including equivalencies.

    A plain function unit (e.g. mag) converts to a function unit with a
    dimensionless physical unit (e.g. mag()) as to its function unit.
    """
    from_unit = _unit_or_dimensionless(from_unit)

    try:
        return from_unit._get_converter(to_unit)
    except UnitsError:
        if getattr(to_unit, "physical_unit", None) != dimensionless_unscaled:
            raise

        return from_unit._get_converter(to_unit.function_unit)


def converter(from_unit, to_unit, name: str = "") -> Converter:
    """Return the converter from ``from_unit`` to ``to_unit``."""
    if from_unit is ARBITRARY or from_unit is to_unit:
        return None

    try:
        scale = _scale(from_unit, to_unit)
    except UnitsError:
        scale = None

    if scale is not None:
        return None if scale == 1.0 else float(scale)

    try:
        # Function units (e.g. mag(Jy)) and enabled equivalencies (e.g.
        # dimensionless_angles, temperature).
        conv = _get_converter(from_unit, to_unit)
    except UnitsError:
        if not name:
            # Without a function name, give error of the units.
            raise

        if from_unit is None:
            raise UnitConversionError(
                f"Can only apply '{name}' to quantities with dimensionless units "
                f"when combined with non-quantity input (got unit '{to_unit}')."
            ) from None

        raise UnitConversionError(
            f"Can only apply '{name}' to quantities with compatible dimensions "
            f"(got '{from_unit}' and '{to_unit}')."
        ) from None

    return None if conv is unit_scale_converter else conv


def _require(unit, target, name, kind):
    """Converter to ``target``. Raises a UnitTypeError if not possible."""
    try:
        return converter(unit, target, name)
    except UnitConversionError:
        raise UnitTypeError(f"Can only apply '{name}' function to {kind}") from None


# ======================================================================================
# Rules for functions with one argument.
# ======================================================================================
def _power(unit, p):
    """``unit`` to the power ``p``; any power of dimensionless_unscaled is itself."""
    unit = _unit_or_dimensionless(unit)

    return unit if unit is dimensionless_unscaled else unit**p


def invariant(unit, name=""):
    """f(x) has the unit of x."""
    return (None,), unit


def to_plain(unit, name=""):
    """f(x) is a plain array."""
    return (None,), None


def dimensionless_to_dimensionless(unit, name=""):
    conv = _require(unit, dimensionless_unscaled, name, "dimensionless quantities")
    return (conv,), dimensionless_unscaled


def radian_to_dimensionless(unit, name=""):
    from astropy.units.si import radian

    conv = _require(unit, radian, name, "quantities with angle units")
    return (conv,), dimensionless_unscaled


def dimensionless_to_radian(unit, name=""):
    from astropy.units.si import radian

    conv = _require(unit, dimensionless_unscaled, name, "dimensionless quantities")
    return (conv,), radian


def power_of(p):
    """f(x) has the unit of x to the power ``p``."""

    def rule(unit, name=""):
        return (None,), _power(unit, p)

    rule.__name__ = f"power_of({p})"

    return rule


def static_power(unit, *, exponent):
    """x ** p for a Python number p, so the result unit is known."""
    return (None,), _power(unit, exponent)


def prod_rule(unit, *, n):
    """Product over ``n`` elements has unit**n (``n`` from the static shape)."""
    if n is None:
        if unit.physical_type == "dimensionless":
            return (converter(unit, dimensionless_unscaled),), dimensionless_unscaled

        raise UnitsError(
            "Cannot compute 'prod' of a quantity with units when the number of "
            "elements reduced over is not known (e.g., lazy arrays with unknown "
            "shape)."
        )
    return (None,), unit**n


# ======================================================================================
# Rules for functions with two or more arguments.
# ======================================================================================
def same_unit(*units, name=""):
    """Convert all to a common unit consistent with the result."""
    if None in units:
        target = dimensionless_unscaled
    else:
        target = next(
            (unit for unit in units if unit is not ARBITRARY), dimensionless_unscaled
        )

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


def same_unit_to_plain(*units, name=""):
    """Convert all to a common unit; the result is plain (e.g. comparisons, ...)."""
    converters, _ = same_unit(*units, name=name)
    return converters, None


def same_unit_to_dimensionless(*units, name=""):
    converters, _ = same_unit(*units, name=name)
    return converters, dimensionless_unscaled


def same_unit_to_radian(*units, name=""):
    from astropy.units.si import radian

    converters, _ = same_unit(*units, name=name)
    return converters, radian


def first_unit(unit1, unit2, name=""):
    """
    The result has the unit of the first argument. If the first argument is not a
    quantity, the result is a plain array.
    """
    return (None, None), None if unit1 is None or unit1 is ARBITRARY else unit1


def both_dimensionless(unit1, unit2, name=""):
    kind = "dimensionless quantities"

    return (
        _require(unit1, dimensionless_unscaled, name, kind),
        _require(unit2, dimensionless_unscaled, name, kind),
    ), dimensionless_unscaled


def multiplication(unit1, unit2, name=""):
    return (None, None), _unit_or_dimensionless(unit1) * _unit_or_dimensionless(unit2)


def division(unit1, unit2, name=""):
    return (None, None), _unit_or_dimensionless(unit1) / _unit_or_dimensionless(unit2)


def array_power(unit1, unit2, name="pow"):
    """Evaluate x ** y for an array y, which is only possible if x is dimensionless."""
    kind = "dimensionless quantities"

    try:
        conv1 = _require(unit1, dimensionless_unscaled, name, kind)
    except UnitTypeError:
        raise UnitTypeError(
            "Raising a quantity with units to an array power requires the "
            "exponent to be a finite Python number (so that the resulting unit is "
            f"known without inspecting values); got base unit '{unit1}'."
        ) from None

    try:
        conv2 = _require(unit2, dimensionless_unscaled, name, kind)
    except UnitTypeError:
        raise UnitTypeError(
            "Can only raise something to a dimensionless quantity (got exponent "
            f"unit '{unit2}')."
        ) from None

    return (conv1, conv2), dimensionless_unscaled


# ======================================================================================
# Rule tables.
# ======================================================================================
UNARY_RULES: Mapping[str, Callable] = MappingProxyType(
    {
        **dict.fromkeys(
            ["abs", "negative", "positive", "conj", "real", "imag"]
            + ["ceil", "floor", "trunc", "round"],
            invariant,
        ),
        **dict.fromkeys(["isfinite", "isinf", "isnan", "sign", "signbit"], to_plain),
        **dict.fromkeys(
            ["exp", "expm1", "log", "log1p", "log2", "log10"],
            dimensionless_to_dimensionless,
        ),
        # Hyperbolic functions taking radians, as for the np.sinh, etc., helpers.
        **dict.fromkeys(
            ["sin", "cos", "tan", "sinh", "cosh", "tanh"], radian_to_dimensionless
        ),
        **dict.fromkeys(
            ["acos", "asin", "atan", "acosh", "asinh", "atanh"], dimensionless_to_radian
        ),
        "sqrt": power_of(0.5),
        "square": power_of(2),
        "reciprocal": power_of(-1),
    }
)

BINARY_RULES: Mapping[str, Callable] = MappingProxyType(
    {
        **dict.fromkeys(
            [
                "add",
                "subtract",
                "maximum",
                "minimum",
                "hypot",
                "nextafter",
                "remainder",
            ],
            same_unit,
        ),
        **dict.fromkeys(
            ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"],
            same_unit_to_plain,
        ),
        "floor_divide": same_unit_to_dimensionless,
        "atan2": same_unit_to_radian,
        "copysign": first_unit,
        "logaddexp": both_dimensionless,
        "multiply": multiplication,
        "divide": division,
        "matmul": multiplication,
    }
)

# Functions for which any quantity input is an error.
REJECT_QUANTITY = frozenset(
    [
        "logical_and", "logical_or", "logical_xor", "logical_not",
        "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_invert",
        "bitwise_left_shift", "bitwise_right_shift",
    ]
)  # fmt: skip

# Reductions and statistics.
REDUCTION_SAME = frozenset(["sum", "mean", "max", "min", "std", "cumulative_sum"])

# The reductions that are arithmetic, like the element-wise functions.
ARITHMETIC_REDUCTIONS = frozenset(["sum", "cumulative_sum"])

REDUCTION_PLAIN = frozenset(["argmax", "argmin", "all", "any", "count_nonzero"])

# Shape manipulation, etc.: f(x, ...) has the unit of x, and other arguments
# are not arrays (or are integer index arrays).
SHAPE_SAME = frozenset(
    [
        "reshape", "permute_dims", "expand_dims", "squeeze", "flip", "roll",
        "broadcast_to", "moveaxis", "repeat", "tile", "matrix_transpose",
        "sort", "unique_values", "astype", "take", "take_along_axis",
        "tril", "triu",
    ]
)  # fmt: skip
SHAPE_PLAIN = frozenset(["argsort", "nonzero"])

# Namespace members that do not act on arrays and pass through unchanged.
PASSTHROUGH = frozenset(
    [
        "e", "inf", "nan", "pi", "newaxis",
        "bool", "int8", "int16", "int32", "int64",
        "uint8", "uint16", "uint32", "uint64",
        "float32", "float64", "complex64", "complex128",
        "isdtype", "broadcast_shapes", "__array_api_version__",
        "__array_namespace_info__",
    ]
)  # fmt: skip


def is_literal_arbitrary(x) -> bool:
    """
    Check whether ``x`` is 0, inf, or nan, which can have any unit. Safe under
    tracing and lazy evaluation.
    """
    if type(x) is int:
        return x == 0

    if type(x) is float:
        return x == 0 or math.isinf(x) or math.isnan(x)

    return False
