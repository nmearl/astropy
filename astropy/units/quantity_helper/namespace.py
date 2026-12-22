# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Array API namespaces for quantities."""

from __future__ import annotations

import functools
import math
import numbers
import operator

import array_api_compat
import numpy as np

from astropy.units import quantity as _quantity
from astropy.units.core import Unit, UnitBase
from astropy.utils.compat.array_api import (
    array_namespace,
    copy_array,
    default_floating_dtype,
)

from .rules import (
    ARBITRARY,
    ARITHMETIC_REDUCTIONS,
    BINARY_RULES,
    PASSTHROUGH,
    REDUCTION_PLAIN,
    REDUCTION_SAME,
    REJECT_QUANTITY,
    SHAPE_PLAIN,
    SHAPE_SAME,
    UNARY_RULES,
    array_power,
    converter,
    dimensionless_to_dimensionless,
    invariant,
    is_literal_arbitrary,
    multiplication,
    plan,
    prod_rule,
    same_unit,
    same_unit_to_plain,
    static_power,
)

__all__ = ["namespace_for", "units_namespace"]


def split(x):
    """The value of ``x`` and its unit, as the rules see it.

    Quantities of subclasses (e.g. constants) are first checked with their
    ``_check_operand`` method.
    """
    if isinstance(x, _quantity.Quantity):
        if type(x) is not _quantity.Quantity:
            x._check_operand()

        return x._value, x._unit

    if is_literal_arbitrary(x):
        return x, ARBITRARY

    if getattr(x, "unit", None) is not None:
        # Objects with a unit attribute (e.g. table columns) have that unit.
        return split(_quantity.Quantity(x, dtype=None, copy=None))

    return x, None


def is_numpy_scalar_quantity(x):
    """Whether ``x`` is a quantity with a numpy array of zero dimensions as value.

    Such quantities (e.g. constants) can be combined with quantities and
    arrays of any namespace.
    """
    if isinstance(x, _quantity.Quantity):
        value = x._value

        return type(value) is np.ndarray and value.ndim == 0

    return False


def _is_numpy_subclass(value):
    """Whether ``value`` is an instance of a numpy array subclass.

    The array-api-compat versions of numpy's ``asarray`` and ``clip`` give
    plain arrays for these (e.g. masked arrays).
    """
    return isinstance(value, np.ndarray) and type(value) is not np.ndarray


def _is_quantity_unit(unit):
    return unit is not None and unit is not ARBITRARY


def _is_function_unit(unit):
    """Whether ``unit`` is a function unit (e.g. mag(Jy))."""
    # Plain units are the common case, and need no import.
    if unit is None or unit is ARBITRARY or isinstance(unit, UnitBase):
        return False

    # Function units need astropy.units to be fully imported.
    from astropy.units.function.core import FunctionUnitBase

    return isinstance(unit, FunctionUnitBase)


def _rule_for(name, units, rule):
    """``rule``, or the rule for function units if any of ``units`` is one."""
    if any(map(_is_function_unit, units)):
        from astropy.units.function.rules import function_rule

        return function_rule(name)

    return rule


def _source(args):
    """The quantity among ``args`` that results are created from.

    As for numpy overrides, this is the first quantity, unless a later one is
    an instance of a subclass of its class.
    """
    source = None

    for arg in args:
        if isinstance(arg, _quantity.Quantity) and (
            source is None
            or (type(arg) is not type(source) and isinstance(arg, type(source)))
        ):
            source = arg

    return source


def _wrap(result, unit, args=(), arithmetic=None):
    """Attach ``unit`` to ``result``, as a result created from ``args``.

    For results of the arithmetic function named ``arithmetic``, the quantity
    the result is created from can change it with ``_arithmetic_result``.
    """
    if not _is_quantity_unit(unit):
        return result

    source = _source(args)

    if source is None:
        return _quantity._quantity_class(unit)._new(result, unit)

    result = source._new_like(result, unit)

    if arithmetic is not None:
        result = source._arithmetic_result(arithmetic, result)

    return result


def apply_converter(value, conv):
    """Apply a converter given by the rules to a plain value.

    Integer and boolean arrays are converted to floating point before they
    are scaled, since the Array API standard does not define mixing them
    with Python floats.
    """
    if conv is None:
        return value

    if type(conv) is not float:
        result = conv(value)

        # Keep python numbers
        return float(result) if type(value) in (int, float) else result

    if isinstance(value, np.ndarray) and value.dtype.names:
        # A scale for a structured array is the scale of every field.
        result = np.empty_like(value)

        for name in value.dtype.names:
            result[name] = apply_converter(value[name], conv)

        return result

    if isinstance(value, np.ndarray):
        if value.dtype.kind in "biu":
            value = value.astype(np.float64)
    elif hasattr(value, "dtype") and not isinstance(value, np.generic):
        xp = array_api_compat.array_namespace(value)

        if xp.isdtype(value.dtype, ("integral", "bool")):
            device = array_api_compat.device(value)
            value = xp.astype(value, default_floating_dtype(xp, device))

    return value * conv


def _check_arguments(name, args, kwargs):
    """Reject arguments other than the arrays acted on that are quantities.

    Also reject ``out``, which some array libraries take (the result would
    be written without any unit in such cases).
    """
    if "out" in kwargs:
        raise TypeError(f"'{name}' does not support 'out' for quantities.")

    for arg in (*args, *kwargs.values()):
        if isinstance(arg, _quantity.Quantity):
            raise TypeError(f"'{name}' does not accept quantities for this argument.")


def _converted(xp, name, args, rule=same_unit):
    """Values of ``args`` for ``xp``, converted following ``rule``, and the result unit.

    For array libraries other than numpy, numpy floating point scalars (e.g.
    physical constants) are Python numbers, which these libraries combine
    with their arrays following the Array API standard.
    """
    values, units = zip(*map(split, args))

    if not any(map(_is_quantity_unit, units)):
        return list(args), None

    rule = _rule_for(name, units, rule)

    converters, unit = plan(rule, units, (("name", name),))

    if any(converters):
        values = list(map(apply_converter, values, converters))

    if not array_api_compat.is_numpy_namespace(xp):
        values = [_numpy_scalar_as_python(value) for value in values]

    return values, unit


def _numpy_scalar_as_python(value):
    """``value``, as a Python number if it is a numpy floating point scalar.

    These are numpy scalars and plain arrays of zero dimensions with a real
    or complex floating point dtype. Integers and booleans are kept. As
    Python numbers, they take the dtype of the other array, and JAX wraps
    integers out of its range. Subclasses of arrays (e.g. masked arrays) are
    kept as well.
    """
    if (
        isinstance(value, np.generic) or (type(value) is np.ndarray and value.ndim == 0)
    ) and value.dtype.kind in "fc":
        return value.item()

    return value


def _elementwise(xp, f, name, rule):
    """f(*arrays) with converters and result unit given by ``rule``."""

    # The standard defines no keyword arguments for element-wise functions.
    def func(*args):
        values, unit = _converted(xp, name, args, rule)
        return _wrap(f(*values), unit, args, name)

    return func


def _reject(f, name):
    """f(*arrays), where no argument can be a quantity (e.g. logical_and)."""

    def func(*args, **kwargs):
        _check_arguments(name, args, kwargs)
        return f(*args, **kwargs)

    return func


def _same(f, name):
    """f(x, ...) on the value of x, with the unit of x (e.g. reshape, sort)."""

    def func(x, /, *args, **kwargs):
        _check_arguments(name, args, kwargs)
        value, unit = split(x)

        return _wrap(f(value, *args, **kwargs), unit, (x,))

    return func


def _reduction(xp, f, name):
    """f(x, ...) on the value of x, with the unit given by the rules (e.g. sum, std)."""

    def func(x, /, *args, **kwargs):
        _check_arguments(name, args, kwargs)
        (value,), unit = _converted(xp, name, (x,), invariant)

        arithmetic = name if name in ARITHMETIC_REDUCTIONS else None

        return _wrap(f(value, *args, **kwargs), unit, (x,), arithmetic)

    return func


def _plain(f, name):
    """f(x, ...) on the value of x, giving a plain array (e.g. argmax, argsort)."""

    def func(x, /, *args, **kwargs):
        _check_arguments(name, args, kwargs)
        return f(split(x)[0], *args, **kwargs)

    return func


def _function(xp, name):
    """The units-aware version of ``xp.<name>``, made from the rule tables."""
    # Only make functions that the wrapped namespace has.
    f = getattr(xp, name)

    if name in PASSTHROUGH:
        return f

    if name in UNARY_RULES:
        function = _elementwise(xp, f, name, UNARY_RULES[name])
    elif name in BINARY_RULES:
        function = _elementwise(xp, f, name, BINARY_RULES[name])
    elif name in REJECT_QUANTITY:
        function = _reject(f, name)
    elif name in REDUCTION_SAME:
        function = _reduction(xp, f, name)
    elif name in SHAPE_SAME:
        function = _same(f, name)
    elif name in REDUCTION_PLAIN or name in SHAPE_PLAIN:
        function = _plain(f, name)
    else:
        raise AttributeError(
            f"'{name}' is not supported for quantities, since how it transforms "
            "units has not been defined."
        )

    function.__name__ = name
    function.__qualname__ = f"QuantityNamespace.{name}"

    return function


def _values(arrays):
    return [split(array)[0] for array in arrays]


def _each_own_unit(results, arrays):
    """Results that each have the unit and class of the corresponding input."""
    return type(results)(
        _wrap(result, split(array)[1], (array,))
        for result, array in zip(results, arrays)
    )


def _with_values_unit(result, x):
    """A named tuple from unique_counts, etc, with ``values`` in the unit of x."""
    values = _wrap(result.values, split(x)[1], (x,))

    return result._replace(values=values)


def _optional_unit(unit):
    """``unit`` as a unit, or `None` if not given."""
    return None if unit is None else Unit(unit)


def _fill(name, fill_value, unit, default_unit=None):
    """The value of fill_value and the unit of the result.

    Values with zero dimensions are given as Python scalars where these are
    exact, as the standard defines fill values, which also lets values of
    any array library (e.g. physical constants) fill arrays of any other.
    """
    value, fill_unit = split(fill_value)

    if unit is not None:
        unit = Unit(unit)

        if _is_quantity_unit(fill_unit):
            value = apply_converter(value, converter(fill_unit, unit, name))
    else:
        candidates = (default_unit, fill_unit)
        unit = next((u for u in candidates if _is_quantity_unit(u)), None)
        value = apply_converter(value, converter(fill_unit, unit, name))

    if getattr(value, "ndim", None) == 0:
        scalar = _python_scalar(value)

        if scalar is not value and scalar == value:
            value = scalar

    return value, unit


def _full(xp, shape, fill_value, *, dtype=None, device=None):
    """Like ``xp.full``, but also for array fill values.

    The standard only defines Python scalars as fill values. Arrays (e.g. the
    value of a quantity) are broadcast instead.
    """
    if isinstance(fill_value, (bool, int, float, complex)):
        return xp.full(shape, fill_value, dtype=dtype, device=device)

    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    fill_value = xp.astype(fill_value, fill_value.dtype if dtype is None else dtype)

    if device is not None:
        fill_value = array_api_compat.to_device(fill_value, device)

    # Copied, since broadcast arrays may not be writeable.
    return xp.asarray(xp.broadcast_to(fill_value, shape), copy=True)


def _python_scalar(value):
    """``value`` as a Python scalar of the same kind, where it converts."""
    if isinstance(value, (bool, int, float, complex)):
        return value

    if hasattr(value, "dtype"):
        xp = array_namespace(value)
        kinds = [
            ("bool", bool),
            ("integral", int),
            ("real floating", float),
            ("complex floating", complex),
        ]
        types = [type_ for kind, type_ in kinds if xp.isdtype(value.dtype, kind)]
    else:
        types = [operator.index, float]

    for type_ in types:
        try:
            return type_(value)
        except Exception:
            # E.g. values traced by JAX.
            pass

    return value


def _range_values(name, args, unit):
    """start, stop, step (any of which can be `None`) in a common unit.

    That unit is ``unit`` if given, else that of the first quantity. If no
    argument is a quantity, the values are taken to be in ``unit``.
    """
    unit = _optional_unit(unit)
    values, units = zip(*(split(x) for x in args))
    quantity_units = [unit for unit in units if _is_quantity_unit(unit)]

    if not quantity_units:
        return list(args), unit

    if unit is None:
        unit = quantity_units[0]

    return [
        (
            None
            if value is None
            else _python_scalar(apply_converter(value, converter(arg_unit, unit, name)))
        )
        for value, arg_unit in zip(values, units)
    ], unit


def _given(**kwargs):
    """The keyword arguments that are not `None`."""
    return {key: value for key, value in kwargs.items() if value is not None}


def _prod_plan(unit, shape, axis):
    """Converter and unit of the product over ``axis`` of values in ``unit``.

    If ``shape`` is None, the number of elements is taken to be unknown.
    """
    n = None

    if shape is not None:
        if axis is None:
            axes = range(len(shape))
        else:
            axes = (axis,) if isinstance(axis, numbers.Integral) else axis

        sizes = [shape[i] for i in axes]

        # Unknown sizes are None, or nan for dask.
        if all(isinstance(size, int) for size in sizes):
            n = math.prod(sizes)

    rule = _rule_for("prod", (unit,), prod_rule)
    (conv,), unit = plan(rule, (unit,), (("n", n),))

    return conv, unit


def _static_power_unit(unit, exponent):
    """The unit of x ** exponent for x in ``unit``, if the exponent gives it.

    That is, for a quantity unit and a finite real number (not a boolean) as
    exponent. The result is None for other exponents (e.g. arrays), whose
    unit depends on their values.
    """
    if (
        _is_quantity_unit(unit)
        and isinstance(exponent, numbers.Real)
        and not isinstance(exponent, bool)
        and math.isfinite(exponent)
    ):
        (_,), result = plan(static_power, (unit,), (("exponent", exponent),))
        return result

    return None


class QuantityNamespace:
    """An Array API namespace for quantities, wrapping that of their values.

    Functions whose unit handling depends on more than the units of their
    arguments are methods. All others are made from the rule tables when
    they are first used, and kept.
    """

    def __init__(self, xp):
        self._xp = xp
        # Used by array_api_compat.
        self.__name__ = f"{type(self).__name__}({xp.__name__})"

    def __getattr__(self, name):
        # Only called for names without a function made earlier.
        if name.startswith("_") and name not in PASSTHROUGH:
            raise AttributeError(name)

        function = _function(self._xp, name)
        setattr(self, name, function)

        return function

    def __repr__(self):
        return f"<{type(self).__name__} for {self._xp.__name__}>"

    def pow(self, x1, x2, /):
        """x1 ** x2; for an array exponent, x1 must be dimensionless."""
        v1, u1 = split(x1)
        unit = _static_power_unit(u1, x2)

        if unit is not None:
            exponent = int(x2) if isinstance(x2, numbers.Integral) else float(x2)

            # The operator, which numpy computes faster for exponents like 2 and 0.5.
            return _wrap(v1**exponent, unit, (x1,))

        values, unit = _converted(self._xp, "pow", (x1, x2), array_power)

        return _wrap(self._xp.pow(*values), unit, (x1, x2))

    def clip(self, x, /, min=None, max=None):
        """x clipped to min and max, which are converted to the unit of x."""
        bounds = _given(min=min, max=max)
        (value, *values), unit = _converted(self._xp, "clip", (x, *bounds.values()))
        bounds = dict(zip(bounds, values))

        if _is_numpy_subclass(value):
            result = np.clip(value, bounds.get("min"), bounds.get("max"))
        else:
            result = self._xp.clip(value, **bounds)

        return _wrap(result, unit, (x,))

    def where(self, condition, x1, x2, /):
        """Elements of x1 or x2, converted to a common unit.

        The condition is a plain boolean array.
        """
        _check_arguments("where", (condition,), {})
        (v1, v2), unit = _converted(self._xp, "where", (x1, x2))

        return _wrap(self._xp.where(condition, v1, v2), unit, (x1, x2))

    def prod(self, x, /, *, axis=None, **kwargs):
        """Product, with unit to the power of the number of elements reduced over.

        If that number is not known (e.g. for lazy arrays), x has to be
        dimensionless.
        """
        _check_arguments("prod", (), kwargs)
        value, unit = split(x)

        if not _is_quantity_unit(unit):
            return self._xp.prod(x, axis=axis, **kwargs)

        conv, unit = _prod_plan(unit, value.shape, axis)

        result = self._xp.prod(apply_converter(value, conv), axis=axis, **kwargs)

        return _wrap(result, unit, (x,))

    def cumulative_prod(self, x, /, **kwargs):
        """Cumulative product, which is only possible for dimensionless x."""
        _check_arguments("cumulative_prod", (), kwargs)
        (value,), unit = _converted(
            self._xp, "cumulative_prod", (x,), dimensionless_to_dimensionless
        )

        return _wrap(self._xp.cumulative_prod(value, **kwargs), unit, (x,))

    def var(self, x, /, **kwargs):
        """Variance, with the unit of x squared."""
        _check_arguments("var", (), kwargs)

        (value,), unit = _converted(self._xp, "var", (x,), UNARY_RULES["square"])

        return _wrap(self._xp.var(value, **kwargs), unit, (x,))

    def diff(self, x, /, *, axis=-1, n=1, prepend=None, append=None):
        """Differences, with prepend and append converted to the unit of x."""
        extra = _given(prepend=prepend, append=append)
        (value, *values), unit = _converted(self._xp, "diff", (x, *extra.values()))
        result = self._xp.diff(value, axis=axis, n=n, **dict(zip(extra, values)))

        return _wrap(result, unit, (x,))

    def tensordot(self, x1, x2, /, *, axes=2):
        """Tensor contraction, with the product of the units of x1 and x2."""
        _check_arguments("tensordot", (axes,), {})
        (v1, v2), unit = _converted(self._xp, "tensordot", (x1, x2), multiplication)

        return _wrap(self._xp.tensordot(v1, v2, axes=axes), unit, (x1, x2))

    def vecdot(self, x1, x2, /, *, axis=-1):
        """Vector dot product, with the product of the units of x1 and x2."""
        (v1, v2), unit = _converted(self._xp, "vecdot", (x1, x2), multiplication)

        return _wrap(self._xp.vecdot(v1, v2, axis=axis), unit, (x1, x2))

    def concat(self, arrays, /, *, axis=0):
        """Arrays joined along an existing axis, converted to a common unit."""
        arrays = tuple(arrays)
        values, unit = _converted(self._xp, "concat", arrays)

        return _wrap(self._xp.concat(values, axis=axis), unit, arrays)

    def stack(self, arrays, /, *, axis=0):
        """Arrays joined along a new axis, converted to a common unit."""
        arrays = tuple(arrays)
        values, unit = _converted(self._xp, "stack", arrays)

        return _wrap(self._xp.stack(values, axis=axis), unit, arrays)

    def unstack(self, x, /, *, axis=0):
        """Arrays split along an axis, each with the unit of x."""
        value, unit = split(x)
        results = self._xp.unstack(value, axis=axis)

        return tuple(_wrap(result, unit, (x,)) for result in results)

    def broadcast_arrays(self, *arrays):
        """Arrays broadcast against each other, each keeping its unit."""
        results = self._xp.broadcast_arrays(*_values(arrays))

        return _each_own_unit(results, arrays)

    def meshgrid(self, *arrays, indexing="xy"):
        """Coordinate grids, each with the unit of its input."""
        results = self._xp.meshgrid(*_values(arrays), indexing=indexing)

        return _each_own_unit(results, arrays)

    def searchsorted(self, x1, x2, /, *, side="left", sorter=None):
        """Indices to insert x2 into x1, after conversion to a common unit."""
        _check_arguments("searchsorted", (sorter,), {})
        (v1, v2), _ = _converted(self._xp, "searchsorted", (x1, x2), same_unit_to_plain)

        return self._xp.searchsorted(v1, v2, side=side, sorter=sorter)

    def isin(self, x1, x2, /, *, invert=False):
        """Whether elements of x1 are in x2, after conversion to a common unit."""
        (v1, v2), _ = _converted(self._xp, "isin", (x1, x2), same_unit_to_plain)

        return self._xp.isin(v1, v2, invert=invert)

    def unique_all(self, x, /):
        """Unique elements, etc; the unique values have the unit of x."""
        return _with_values_unit(self._xp.unique_all(split(x)[0]), x)

    def unique_counts(self, x, /):
        """Unique elements and counts; the unique values have the unit of x."""
        return _with_values_unit(self._xp.unique_counts(split(x)[0]), x)

    def unique_inverse(self, x, /):
        """Unique elements and inverse indices; the values have the unit of x."""
        return _with_values_unit(self._xp.unique_inverse(split(x)[0]), x)

    def result_type(self, *arrays_and_dtypes):
        """The result data type, from the values of any quantities."""
        return self._xp.result_type(*_values(arrays_and_dtypes))

    def can_cast(self, from_, to, /):
        """Whether a cast is possible, from the value of any quantity."""
        return self._xp.can_cast(split(from_)[0], to)

    def finfo(self, type, /):
        """Floating point limits, from the value of any quantity."""
        return self._xp.finfo(split(type)[0])

    def iinfo(self, type, /):
        """Integer limits, from the value of any quantity."""
        return self._xp.iinfo(split(type)[0])

    def asarray(self, obj, /, *, unit=None, dtype=None, device=None, copy=None):
        """An array, which is a quantity if ``obj`` is one or ``unit`` is given.

        Unlike for `~astropy.units.Quantity`, the data type is that of
        ``obj``, as in the standard. Without ``unit``, plain values give a
        plain array (e.g. a boolean mask).
        """
        unit = _optional_unit(unit)

        if isinstance(obj, _quantity.Quantity):
            unit = obj.unit if unit is None else unit
            obj = obj.to_value(unit)

        if _is_numpy_subclass(obj):
            value = copy_array(obj) if copy else obj
            value = value if dtype is None else value.astype(dtype, copy=False)
        else:
            value = self._xp.asarray(obj, dtype=dtype, device=device, copy=copy)

        return _wrap(value, unit)

    def arange(self, start, /, stop=None, step=None, *, unit=None, **kwargs):
        """Evenly spaced values; quantities are converted to a common unit.

        If not given, ``step`` is 1 in the unit of the result.
        """
        (start, stop, step), unit = _range_values("arange", (start, stop, step), unit)
        step = 1 if step is None else step

        return _wrap(self._xp.arange(start, stop, step, **kwargs), unit)

    def linspace(self, start, stop, /, num, *, unit=None, **kwargs):
        """Evenly spaced values; quantities are converted to a common unit."""
        (start, stop), unit = _range_values("linspace", (start, stop), unit)

        return _wrap(self._xp.linspace(start, stop, num, **kwargs), unit)

    def empty(self, shape, *, unit=None, dtype=None, device=None):
        """An uninitialized array, which is a quantity if ``unit`` is given."""
        value = self._xp.empty(shape, dtype=dtype, device=device)

        return _wrap(value, _optional_unit(unit))

    def zeros(self, shape, *, unit=None, dtype=None, device=None):
        """An array of zeros, which is a quantity if ``unit`` is given."""
        value = self._xp.zeros(shape, dtype=dtype, device=device)

        return _wrap(value, _optional_unit(unit))

    def ones(self, shape, *, unit=None, dtype=None, device=None):
        """An array of ones, which is a quantity if ``unit`` is given."""
        value = self._xp.ones(shape, dtype=dtype, device=device)

        return _wrap(value, _optional_unit(unit))

    def eye(self, n_rows, n_cols=None, /, *, k=0, unit=None, dtype=None, device=None):
        """Ones on a diagonal; a quantity if ``unit`` is given."""
        value = self._xp.eye(n_rows, n_cols, k=k, dtype=dtype, device=device)

        return _wrap(value, _optional_unit(unit))

    def full(self, shape, fill_value, *, unit=None, dtype=None, device=None):
        """An array filled with fill_value, in ``unit`` or that of fill_value.

        A plain fill_value is taken to be in ``unit``.
        """
        value, unit = _fill("full", fill_value, unit)
        result = _full(self._xp, shape, value, dtype=dtype, device=device)

        return _wrap(result, unit)

    def empty_like(self, x, /, *, unit=None, dtype=None, device=None):
        """An uninitialized array like x, in ``unit`` or that of x."""
        value, x_unit = split(x)
        result = self._xp.empty_like(value, dtype=dtype, device=device)

        unit = x_unit if unit is None else Unit(unit)

        return _wrap(result, unit, (x,))

    def zeros_like(self, x, /, *, unit=None, dtype=None, device=None):
        """An array of zeros like x, in ``unit`` or that of x."""
        value, x_unit = split(x)
        result = self._xp.zeros_like(value, dtype=dtype, device=device)

        unit = x_unit if unit is None else Unit(unit)

        return _wrap(result, unit, (x,))

    def ones_like(self, x, /, *, unit=None, dtype=None, device=None):
        """An array of ones like x, in ``unit`` or that of x."""
        value, x_unit = split(x)
        result = self._xp.ones_like(value, dtype=dtype, device=device)

        unit = x_unit if unit is None else Unit(unit)

        return _wrap(result, unit, (x,))

    def full_like(self, x, /, fill_value, *, unit=None, dtype=None, device=None):
        """An array like x filled with fill_value.

        The unit is ``unit`` if given, else that of x, else that of fill_value.
        A plain fill_value is taken to be in ``unit``.
        """
        value, x_unit = split(x)
        fill_value, unit = _fill("full_like", fill_value, unit, x_unit)

        if isinstance(fill_value, (bool, int, float, complex)):
            # The library's function keeps the array class of x (e.g. masked).
            result = self._xp.full_like(value, fill_value, dtype=dtype, device=device)
        else:
            result = _full(
                self._xp,
                value.shape,
                fill_value,
                dtype=value.dtype if dtype is None else dtype,
                device=array_api_compat.device(value) if device is None else device,
            )

        return _wrap(result, unit, (x,))


@functools.cache
def units_namespace(xp):
    """The Array API namespace for quantities with values in namespace ``xp``.

    Its functions accept quantities as well as plain arrays, and return
    quantities when the result has a unit. Functions for which it has not been
    defined how they transform units raise `AttributeError`.
    """
    return QuantityNamespace(xp)


def namespace_for(value, api_version=None):
    """The namespace for quantities with ``value``.

    It is looked up for each value, since the namespace of an array can
    depend on more than its type.
    """
    if api_version is None:
        xp = array_namespace(value)
    else:
        xp = array_api_compat.array_namespace(value, api_version=api_version)

    return units_namespace(xp)
