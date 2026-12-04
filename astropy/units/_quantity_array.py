# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""A quantity class for any array that follows the Array API standard."""

from __future__ import annotations

import numbers

import array_api_compat
import numpy as np

from astropy.units.core import (
    CompositeUnit,
    Unit,
    UnitBase,
    dimensionless_unscaled,
)
from astropy.units.errors import UnitConversionError, UnitsError
from astropy.units.quantity import Quantity as _LegacyQuantity
from astropy.units.quantity import QuantityInfo, _upcast_int_to_float
from astropy.units.quantity_helper import namespace as _namespace
from astropy.units.quantity_helper import numpy_compat as _numpy_compat
from astropy.units.quantity_helper.converters import can_have_arbitrary_unit
from astropy.units.quantity_helper.rules import converter
from astropy.utils.compat.array_api import array_namespace, default_floating_dtype

__all__ = ["Quantity"]


def _as_unit(unit):
    """Convert ``unit`` to a unit.

    Function units and structured units are not yet supported.
    """
    unit = Unit(unit)

    # TODO: this is only here because the unit refactor does not yet support function
    #  or structured units.
    if not isinstance(unit, UnitBase):
        raise NotImplementedError(
            f"quantities with {type(unit).__name__} units are not yet supported."
        )

    return unit


def _given(**kwargs):
    """The keyword arguments that are not None."""
    return {name: value for name, value in kwargs.items() if value is not None}


def _to_unit(value, unit):
    """The value of ``value`` in ``unit``, for storing in a quantity with that unit."""
    value, value_unit = _namespace.split(value)

    try:
        conv = converter(value_unit, unit, "setitem")
    except UnitConversionError:
        if value_unit is not None or (
            array_api_compat.is_array_api_obj(value)
            and not array_api_compat.is_numpy_array(value)
        ):
            raise

        try:
            arbitrary = can_have_arbitrary_unit(value)
        except TypeError:
            arbitrary = False

        if not arbitrary:
            raise

        conv = None

    return _namespace.apply_converter(value, conv)


def _is_operand(x):
    """Whether ``x`` can be combined with a quantity in arithmetic."""
    return isinstance(
        x, (Quantity, _LegacyQuantity, numbers.Number)
    ) or array_api_compat.is_array_api_obj(x)


def _binary_op(op_name, name, reflected=False):
    """The operator ``op_name``, calling the binary namespace function ``name``."""

    def op(self, other):
        if not _is_operand(other):
            return NotImplemented

        func = getattr(self.__array_namespace__(), name)

        return func(other, self) if reflected else func(self, other)

    op.__name__ = op_name
    op.__qualname__ = f"Quantity.{op_name}"

    return op


class Quantity:
    """An array with a unit, for any array that follows the Array API standard.

    Parameters
    ----------
    value : array-like or quantity
        The numerical value. Arrays are used with their own array library; Python
        numbers and sequences become numpy arrays. If ``value`` is a quantity, it
        is converted to ``unit`` if given.
    unit : unit-like, optional
        The unit; dimensionless if not given (and ``value`` is not a quantity).
    dtype : dtype, optional
        The data type. If not given, integer values are converted to the
        default floating point type of the array library, as set by the
        ``quantity_convert_int_to_float`` configuration item. If `None`, the
        data type of the value is kept. If `numpy.inexact`, integer values are
        converted whatever the configuration says.
    copy : bool, optional
        Whether to copy ``value``; by default it is copied.
    device : device, optional
        The device to place the value on.

    Notes
    -----
    Whether the value can be changed in place (e.g. ``q[0] = 1 * u.m``)
    depends on the array library. Augmented assignments like ``q *= u.s`` give
    a new quantity.

    Numpy functions work on quantities only when numpy finds them among the
    arguments. For `numpy.lexsort`, numpy looks inside a tuple of keys but
    not a list, so the keys should be given as a tuple.
    """

    # A __dict__ for info and attributes of subclasses, and __weakref__ for info.
    __slots__ = ("__dict__", "__weakref__", "_unit", "_value")

    info = QuantityInfo()

    # Quantities are mutable, and == gives an array.
    __hash__ = None

    def __init__(self, value, unit=None, dtype=np._NoValue, copy=True, *, device=None):
        if isinstance(value, Quantity):
            if unit is not None:
                value = value.to(unit, copy=False)

            value, unit = value._value, value._unit
        elif isinstance(value, _LegacyQuantity):
            unit = _as_unit(value.unit if unit is None else unit)
            value = value.to_value(unit)
        else:
            unit = dimensionless_unscaled if unit is None else _as_unit(unit)

        upcast = dtype is np._NoValue or dtype is np.inexact
        xp = array_namespace(value)
        value = xp.asarray(
            value, dtype=None if upcast else dtype, device=device, copy=copy
        )

        if (
            upcast
            and xp.isdtype(value.dtype, "integral")
            and _upcast_int_to_float(dtype)
        ):
            device = array_api_compat.device(value)
            value = xp.astype(value, default_floating_dtype(xp, device))

        self._value = value
        self._set_unit(unit)

    @classmethod
    def _new(cls, value, unit):
        """Create a quantity from an array and a unit, without any checks.

        Results of operations should be created with ``_new_like``.
        """
        if isinstance(value, np.generic):
            # Scalars are 0-d arrays.
            value = np.asarray(value)

        self = object.__new__(cls)
        self._value = value
        self._unit = unit

        return self

    def __quantity_subclass__(self, unit):
        """The class of results with ``unit`` of operations on this quantity.

        Overridden by subclasses that only hold some units (e.g. angles).

        Parameters
        ----------
        unit : UnitBase
            The unit of the result.

        Returns
        -------
        tuple :
            - `~astropy.units.Quantity` subclass
            - bool: True if subclasses of the given class are ok
        """
        return Quantity, True

    def _set_unit(self, unit):
        """Set the unit.

        Used when a quantity is created and when the unit of an output is set.
        Subclasses can override it to check the unit (e.g. that it is an angle).
        """
        self._unit = unit

    def _copy_metadata(self, source):
        """Copy attributes other than the unit and info from ``source``.

        Called on every result created from ``source``, after the unit is set.
        Overridden by subclasses with such attributes (e.g. the wrap angle of
        a longitude).
        """

    def _new_like(self, value, unit=None, *, propagate_info=False):
        """A result with ``value`` and ``unit``, created from this quantity.

        The class is that of this quantity if it can hold ``unit``, as given by
        ``__quantity_subclass__``, and attributes are copied with
        ``_copy_metadata``.

        Parameters
        ----------
        value : array
            The value of the result.
        unit : unit, optional
            The unit of the result. By default, the unit of this quantity, in
            which case the class is also that of this quantity.
        propagate_info : bool, optional
            Whether to copy ``info``, as appropriate for, e.g., slices and
            unit conversions, but not for results of calculations.
        """
        if unit is None:
            unit = self._unit
            cls = type(self)
        elif unit is self._unit and type(self) is Quantity:
            cls = Quantity
        else:
            cls, subok = self.__quantity_subclass__(unit)

            if subok:
                cls = type(self)

        result = cls._new(value, unit)
        result._copy_metadata(self)

        if propagate_info and "info" in self.__dict__:
            result.info = self.info

        return result

    @property
    def value(self):
        """The numerical value, as an array of the underlying array library."""
        return self._value

    @property
    def unit(self):
        """The unit."""
        return self._unit

    def __array_namespace__(self, *, api_version=None):
        return _namespace.namespace_for(self._value, api_version)

    def __array_ufunc__(self, function, method, *inputs, **kwargs):
        return _numpy_compat.array_ufunc(function, method, *inputs, **kwargs)

    def __array_function__(self, function, types, args, kwargs):
        return _numpy_compat.array_function(self, function, types, args, kwargs)

    def __jax_array__(self):
        # Quantities cannot be converted to JAX arrays, see open issue.
        # Returns the quantity itself to make JAX operators defer to it;
        # leaves conversion to __array__, which raises unless dimensionless.
        return self

    @property
    def dtype(self):
        return self._value.dtype

    @property
    def shape(self):
        return self._value.shape

    @property
    def ndim(self):
        return self._value.ndim

    @property
    def size(self):
        return array_api_compat.size(self._value)

    @property
    def device(self):
        return array_api_compat.device(self._value)

    def to_device(self, device, /, *, stream=None):
        """Return a copy of the quantity on ``device``.

        Parameters
        ----------
        device : device
            The device to move the value to; see the Array API standard.
        stream : int or object, optional
            A stream for the transfer, for array libraries that support it.
        """
        value = array_api_compat.to_device(self._value, device, stream=stream)
        return self._new_like(value, propagate_info=True)

    @property
    def T(self):
        return self._new_like(self._value.T, propagate_info=True)

    @property
    def mT(self):
        return self.__array_namespace__().matrix_transpose(self)

    @property
    def real(self):
        """The real part, with the same unit."""
        value = array_namespace(self._value).real(self._value)

        return self._new_like(value, propagate_info=True)

    @property
    def imag(self):
        """The imaginary part, with the same unit; zero for real values."""
        xp = array_namespace(self._value)

        if xp.isdtype(self.dtype, "complex floating"):
            value = xp.imag(self._value)
        else:
            value = xp.zeros_like(self._value)

        return self._new_like(value, propagate_info=True)

    def __getitem__(self, key):
        return self._new_like(self._value[key], propagate_info=True)

    def item(self, *args):
        """One element of the quantity, as a scalar quantity.

        The element can be given as a flat index, as one index per axis, or as
        a tuple of indices. Without arguments, the quantity must have exactly
        one element.
        """
        if len(args) == 1 and isinstance(args[0], tuple):
            (args,) = args

        xp = array_namespace(self._value)

        if len(args) == 0:
            value = xp.reshape(self._value, ())
        elif len(args) == 1:
            value = xp.reshape(self._value, (-1,))[args[0]]
        else:
            value = self._value[args]

        return self._new_like(value)

    def __setitem__(self, key, value):
        self._value[key] = self._to_own_unit(value)

    def sort(self, axis=-1, *, descending=False, stable=True):
        """Sort the quantity along ``axis``, in place.

        Like item assignment, this needs an array library whose arrays can be
        changed.
        """
        self[...] = self.__array_namespace__().sort(
            self, axis=axis, descending=descending, stable=stable
        )

    def fill(self, value):
        """Set every element to ``value``, in place.

        ``value`` is converted to the unit of the quantity. Like item assignment,
        this needs an array library whose arrays can be changed.
        """
        self[...] = value

    def _to_own_unit(self, value, check_precision=True, *, unit=None):
        """Convert ``value`` to the unit of the quantity (or ``unit``), for storing.

        Parameters
        ----------
        value : quantity-like
            The value to convert. Non-quantities are dimensionless, except that
            numpy arrays and Python numbers that are all 0, inf or nan can have
            any unit.
        check_precision : bool, optional
            Whether to raise if the value cannot be stored in an integer
            quantity without changing it. Default: `True`.
        unit : unit, optional
            The unit to convert to. By default, the unit of the quantity.
        """
        value = _to_unit(value, self._unit if unit is None else unit)
        xp = array_namespace(self._value)

        if check_precision and xp.isdtype(self.dtype, "integral"):
            value = xp.asarray(value)

            if not xp.can_cast(value.dtype, self.dtype) and not bool(
                xp.all(xp.astype(value, self.dtype) == value)
            ):
                raise TypeError(
                    "cannot convert value type to array type without precision loss"
                )

        return value

    def __len__(self):
        if self.ndim == 0:
            raise TypeError(
                f"'{type(self).__name__}' object with a scalar value has no len()"
            )
        return self.shape[0]

    def __iter__(self):
        if self.ndim == 0:
            raise TypeError(
                f"'{type(self).__name__}' object with a scalar value is not iterable"
            )
        return (self[i] for i in range(self.shape[0]))

    __add__ = _binary_op("__add__", "add")
    __radd__ = _binary_op("__radd__", "add", reflected=True)
    __sub__ = _binary_op("__sub__", "subtract")
    __rsub__ = _binary_op("__rsub__", "subtract", reflected=True)
    __floordiv__ = _binary_op("__floordiv__", "floor_divide")
    __rfloordiv__ = _binary_op("__rfloordiv__", "floor_divide", reflected=True)
    __mod__ = _binary_op("__mod__", "remainder")
    __rmod__ = _binary_op("__rmod__", "remainder", reflected=True)
    __matmul__ = _binary_op("__matmul__", "matmul")
    __rmatmul__ = _binary_op("__rmatmul__", "matmul", reflected=True)
    __pow__ = _binary_op("__pow__", "pow")
    __rpow__ = _binary_op("__rpow__", "pow", reflected=True)
    __lt__ = _binary_op("__lt__", "less")
    __le__ = _binary_op("__le__", "less_equal")
    __gt__ = _binary_op("__gt__", "greater")
    __ge__ = _binary_op("__ge__", "greater_equal")

    def __neg__(self):
        return self.__array_namespace__().negative(self)

    def __pos__(self):
        return self.__array_namespace__().positive(self)

    def __abs__(self):
        return self.__array_namespace__().abs(self)

    def __mul__(self, other):
        if isinstance(other, UnitBase):
            return self._new_like(self._value, self._unit * other)

        if not _is_operand(other):
            return NotImplemented

        return self.__array_namespace__().multiply(self, other)

    def __rmul__(self, other):
        if isinstance(other, UnitBase):
            return self._new_like(self._value, other * self._unit)

        if not _is_operand(other):
            return NotImplemented

        return self.__array_namespace__().multiply(other, self)

    def __truediv__(self, other):
        if isinstance(other, UnitBase):
            return self._new_like(self._value, self._unit / other)

        if not _is_operand(other):
            return NotImplemented

        return self.__array_namespace__().divide(self, other)

    def __rtruediv__(self, other):
        if isinstance(other, UnitBase):
            result = self.__array_namespace__().divide(1.0, self)

            return result._new_like(result._value, other * result._unit)

        if not _is_operand(other):
            return NotImplemented

        return self.__array_namespace__().divide(other, self)

    def __eq__(self, other):
        # As for numpy arrays, incomparable quantities are simply not equal.
        if not _is_operand(other):
            return NotImplemented

        try:
            return self.__array_namespace__().equal(self, other)
        except UnitsError:
            return False

    def __ne__(self, other):
        if not _is_operand(other):
            return NotImplemented

        try:
            return self.__array_namespace__().not_equal(self, other)
        except UnitsError:
            return True

    def __bool__(self):
        raise ValueError(
            f"{type(self).__name__} truthiness is ambiguous, especially for "
            "logarithmic units and temperatures. Use explicit comparisons."
        )

    def _python_scalar(self, kind):
        try:
            return self.to_value(dimensionless_unscaled)
        except UnitsError:
            raise TypeError(
                "only dimensionless scalar quantities can be converted to "
                f"Python {kind}s"
            ) from None

    def __float__(self):
        return float(self._python_scalar("float"))

    def __int__(self):
        return int(self._python_scalar("int"))

    def __complex__(self):
        return complex(self._python_scalar("complex"))

    def __index__(self):
        # No scaling for indices.
        if self._unit.is_unity():
            return self._value.__index__()

        raise TypeError(
            "only integer dimensionless scalar quantities can be converted to an index"
        )

    def __array__(self, dtype=None, copy=None):
        # Only for units that are dimensionless without any equivalencies.
        try:
            value = self._to_value(dimensionless_unscaled, None)
        except UnitsError:
            raise TypeError(
                f"a quantity with unit '{self._unit}' cannot be converted to a "
                "numpy array, since that would drop the unit; use "
                "q.to_value(unit) to get the value in a given unit."
            ) from None

        return np.asarray(value, dtype=dtype, copy=copy)

    def copy(self):
        """A copy of the quantity."""
        value = array_namespace(self._value).asarray(self._value, copy=True)

        return self._new_like(value, propagate_info=True)

    def astype(self, dtype, *, copy=True):
        """A copy of the quantity with values of type ``dtype``, with the same unit."""
        value = array_namespace(self._value).astype(self._value, dtype, copy=copy)

        return self._new_like(value, propagate_info=True)

    def to(self, unit, equivalencies=[], copy=True):
        """Return a new quantity converted to ``unit``.

        Parameters
        ----------
        unit : unit-like
            The unit to convert to.
        equivalencies : list of tuple, optional
            Equivalencies to use if a direct conversion is not possible. If
            `None`, no equivalencies are used, not even enabled ones.
        copy : bool, optional
            If `True` (default), the value is copied. Otherwise, a copy is
            only made if necessary.
        """
        unit = _as_unit(unit)
        value = self._to_value(unit, equivalencies)

        if copy and value is self._value:
            value = array_namespace(value).asarray(value, copy=True)

        return self._new_like(value, unit, propagate_info=True)

    def to_value(self, unit=None, equivalencies=[]):
        """The numerical value, possibly in a different unit.

        Parameters
        ----------
        unit : unit-like, optional
            The unit in which the value should be given. If not given or `None`,
            use the current unit.
        equivalencies : list of tuple, optional
            A list of equivalence pairs to try if the units are not directly
            convertible (see :ref:`astropy:unit_equivalencies`). If `None`, no
            equivalencies are used, not even any enabled globally or within a
            context.

        Returns
        -------
        value : array
            The value in the unit given, as an array of the underlying array
            library. It is the array of the quantity itself if no conversion
            was necessary.

        See Also
        --------
        to : Get a new quantity in a different unit.
        """
        if unit is None:
            return self._value

        return self._to_value(_as_unit(unit), equivalencies)

    def _to_value(self, unit, equivalencies):
        if unit is self._unit:
            return self._value

        try:
            scale = self._unit._to(unit)
        except UnitsError:
            conv = self._unit._get_converter(unit, equivalencies=equivalencies)
            return conv(self._value)

        if scale == 1.0:
            return self._value

        return _namespace.apply_converter(self._value, float(scale))

    def __lshift__(self, other):
        try:
            unit = _as_unit(other)
        except (TypeError, ValueError):
            return NotImplemented

        return self.to(unit, copy=False)

    def decompose(self, bases=()):
        """Return a quantity in terms of irreducible units.

        Parameters
        ----------
        bases : sequence of `~astropy.units.UnitBase`, optional
            The bases to decompose into; by default, the irreducible units.
        """
        unit = self._unit.decompose(bases=bases)
        value = self._value

        if unit.scale != 1.0:
            value = _namespace.apply_converter(value, float(unit.scale))

        unit = CompositeUnit(1, unit.bases, unit.powers, _error_check=False)

        return self._new_like(value, unit, propagate_info=True)

    def reshape(self, *shape, **kwargs):
        """A quantity with the same data in a new shape.

        The shape can be given as a tuple or as separate integers. Other arguments
        (e.g. ``copy``, or ``order`` for array libraries that support it) are passed
        on to the ``reshape`` function of the array library.
        """
        if len(shape) == 1 and not isinstance(shape[0], numbers.Integral):
            (shape,) = shape

        value = array_namespace(self._value).reshape(self._value, shape, **kwargs)

        return self._new_like(value, propagate_info=True)

    def ravel(self):
        """A one-dimensional quantity with the same data.

        This uses ``reshape``, since ``ravel`` is not part of the Array API standard.
        """
        value = array_namespace(self._value).reshape(self._value, (-1,))

        return self._new_like(value, propagate_info=True)

    def flatten(self):
        """A one-dimensional copy of the quantity."""
        value = array_namespace(self._value).reshape(self._value, (-1,), copy=True)

        return self._new_like(value, propagate_info=True)

    def transpose(self, *axes):
        """Reverse or permute the axes of the quantity.

        The axes can be given as a tuple or as separate integers.
        """
        if len(axes) == 1 and not isinstance(axes[0], numbers.Integral):
            (axes,) = axes

        if not axes:
            axes = tuple(reversed(range(self.ndim)))

        value = array_namespace(self._value).permute_dims(self._value, axes)

        return self._new_like(value, propagate_info=True)

    def swapaxes(self, axis1, axis2):
        """A quantity with two axes interchanged."""
        axes = list(range(self.ndim))
        axes[axis1], axes[axis2] = axes[axis2], axes[axis1]

        value = array_namespace(self._value).permute_dims(self._value, tuple(axes))

        return self._new_like(value, propagate_info=True)

    def diagonal(self, offset=0, axis1=0, axis2=1):
        """The diagonal over ``axis1`` and ``axis2``, with the same unit."""
        xp = array_namespace(self._value)
        value = xp.moveaxis(self._value, (axis1, axis2), (-2, -1))
        value = xp.linalg.diagonal(value, offset=offset)

        return self._new_like(value, propagate_info=True)

    def trace(self, offset=0, axis1=0, axis2=1, dtype=None, out=None):
        """The sum along the diagonal over ``axis1`` and ``axis2``, with the same unit.

        ``out`` is passed on to `numpy.trace`, so it needs a numpy array.
        """
        if numpy_only := _given(out=out):
            return np.trace(self, offset, axis1, axis2, dtype=dtype, **numpy_only)

        xp = array_namespace(self._value)
        value = xp.moveaxis(self._value, (axis1, axis2), (-2, -1))
        value = xp.linalg.trace(value, offset=offset, dtype=dtype)

        return self._new_like(value)

    def squeeze(self, axis=None):
        """A quantity with axes of length one removed.

        If ``axis`` is not given, all such axes are removed.
        """
        if axis is None:
            axis = tuple(i for i, n in enumerate(self.shape) if n == 1)

        value = array_namespace(self._value).squeeze(self._value, axis=axis)

        return self._new_like(value, propagate_info=True)

    def sum(
        self,
        axis=None,
        *,
        dtype=None,
        keepdims=False,
        out=None,
        initial=None,
        where=None,
    ):
        """The sum of the elements, with the same unit.

        Arguments are those of `sum` in the Array API standard. ``out``,
        ``initial`` and ``where`` are as for `numpy.sum`, and need a quantity
        with a numpy array as value.
        """
        if numpy_only := _given(out=out, initial=initial, where=where):
            return np.sum(self, axis=axis, dtype=dtype, keepdims=keepdims, **numpy_only)

        return self.__array_namespace__().sum(
            self, axis=axis, dtype=dtype, keepdims=keepdims
        )

    def std(
        self,
        axis=None,
        *,
        correction=0,
        dtype=None,
        keepdims=False,
        ddof=None,
        out=None,
        where=None,
        mean=None,
    ):
        """The standard deviation of the elements, with the same unit.

        ``ddof`` is numpy's name for ``correction``, and works for any array
        library. ``dtype``, ``out``, ``where`` and ``mean`` are as for
        `numpy.std`, and need a quantity with a numpy array as value.
        """
        if ddof is not None:
            if correction:
                raise ValueError("ddof and correction cannot both be given")

            correction = ddof

        if numpy_only := _given(dtype=dtype, out=out, where=where, mean=mean):
            return np.std(
                self, axis=axis, correction=correction, keepdims=keepdims, **numpy_only
            )

        return self.__array_namespace__().std(
            self, axis=axis, correction=correction, keepdims=keepdims
        )

    def var(
        self,
        axis=None,
        *,
        correction=0,
        dtype=None,
        keepdims=False,
        ddof=None,
        out=None,
        where=None,
        mean=None,
    ):
        """The variance of the elements, with the unit squared.

        ``ddof`` is numpy's name for ``correction``, and works for any array
        library. ``dtype``, ``out``, ``where`` and ``mean`` are as for
        `numpy.var`, and need a quantity with a numpy array as value.
        """
        if ddof is not None:
            if correction:
                raise ValueError("ddof and correction cannot both be given")

            correction = ddof

        if numpy_only := _given(dtype=dtype, out=out, where=where, mean=mean):
            return np.var(
                self, axis=axis, correction=correction, keepdims=keepdims, **numpy_only
            )

        return self.__array_namespace__().var(
            self, axis=axis, correction=correction, keepdims=keepdims
        )

    def prod(
        self,
        axis=None,
        *,
        dtype=None,
        keepdims=False,
        out=None,
        initial=None,
        where=None,
    ):
        """The product of the elements, with the unit to the power of their number.

        ``out``, ``initial``, and ``where`` are as for `numpy.prod`, and need a quantity with a
        numpy array as value.
        """
        if numpy_only := _given(out=out, initial=initial, where=where):
            return np.prod(
                self, axis=axis, dtype=dtype, keepdims=keepdims, **numpy_only
            )

        return self.__array_namespace__().prod(
            self, axis=axis, dtype=dtype, keepdims=keepdims
        )

    def max(self, axis=None, *, keepdims=False, out=None, initial=None, where=None):
        """The maximum of the elements, with the same unit.

        ``out``, ``initial``, and ``where`` are as for `numpy.max`, and need a quantity with a
        numpy array as value.
        """
        if numpy_only := _given(out=out, initial=initial, where=where):
            return np.max(self, axis=axis, keepdims=keepdims, **numpy_only)

        return self.__array_namespace__().max(self, axis=axis, keepdims=keepdims)

    def min(self, axis=None, *, keepdims=False, out=None, initial=None, where=None):
        """The minimum of the elements, with the same unit.

        ``out``, ``initial``, and ``where`` are as for `numpy.min`, and need a quantity with a
        numpy array as value.
        """
        if numpy_only := _given(out=out, initial=initial, where=where):
            return np.min(self, axis=axis, keepdims=keepdims, **numpy_only)

        return self.__array_namespace__().min(self, axis=axis, keepdims=keepdims)

    def argmax(self, axis=None, *, keepdims=False, out=None):
        """The index of the largest element, as a plain array.

        ``out`` is as for `numpy.argmax`, and needs a quantity with a numpy
        array as value.
        """
        if numpy_only := _given(out=out):
            return np.argmax(self, axis=axis, keepdims=keepdims, **numpy_only)

        return self.__array_namespace__().argmax(self, axis=axis, keepdims=keepdims)

    def argmin(self, axis=None, *, keepdims=False, out=None):
        """The index of the smallest element, as a plain array.

        ``out`` is as for `numpy.argmin`, and needs a quantity with a numpy
        array as value.
        """
        if numpy_only := _given(out=out):
            return np.argmin(self, axis=axis, keepdims=keepdims, **numpy_only)

        return self.__array_namespace__().argmin(self, axis=axis, keepdims=keepdims)

    def argsort(self, axis=-1, *, descending=False, stable=True):
        """The indices that would sort the quantity along ``axis``, as a plain array."""
        return self.__array_namespace__().argsort(
            self, axis=axis, descending=descending, stable=stable
        )

    def nonzero(self):
        """The indices of the elements that are not zero, as a tuple of plain arrays."""
        return self.__array_namespace__().nonzero(self)

    def searchsorted(self, v, side="left", sorter=None):
        """The indices where ``v`` would be inserted to keep the order.

        ``v`` is converted to the unit of the quantity. The indices are a
        plain array.
        """
        return self.__array_namespace__().searchsorted(
            self, v, side=side, sorter=sorter
        )

    def mean(self, axis=None, *, keepdims=False, dtype=None, out=None, where=None):
        """The mean of the elements, with the same unit.

        ``dtype``, ``out`` and ``where`` are as for `numpy.mean`, and need a
        quantity with a numpy array as value.
        """
        if numpy_only := _given(dtype=dtype, out=out, where=where):
            return np.mean(self, axis=axis, keepdims=keepdims, **numpy_only)

        return self.__array_namespace__().mean(self, axis=axis, keepdims=keepdims)

    def clip(self, min=None, max=None, *, out=None):
        """The quantity with values clipped to ``min`` and ``max``.

        The bounds are converted to the unit of the quantity. ``out`` is as for
        `numpy.clip`, and needs a quantity with a numpy array as value.
        """
        if numpy_only := _given(out=out):
            return np.clip(self, min, max, **numpy_only)

        return self.__array_namespace__().clip(self, min, max)

    def round(self, decimals=0, *, out=None):
        """The quantity rounded to ``decimals`` decimals, with the same unit.

        ``decimals`` other than 0 and ``out`` are as for `numpy.round`, and need
        a quantity with a numpy array as value.
        """
        if decimals != 0 or out is not None:
            return np.round(self, decimals, out=out)

        return self.__array_namespace__().round(self)

    def diff(self, n=1, axis=-1):
        """The ``n``-th differences along ``axis``, with the same unit."""
        return self.__array_namespace__().diff(self, n=n, axis=axis)

    def cumsum(self, axis=None, *, dtype=None, out=None):
        """The cumulative sum of the elements, with the same unit.

        The sum is over the flattened quantity if ``axis`` is not given.

        ``out`` is as for `numpy.cumsum`, and needs a quantity with a numpy
        array as value.
        """
        if numpy_only := _given(out=out):
            return np.cumsum(self, axis=axis, dtype=dtype, **numpy_only)

        x = self.ravel() if axis is None else self
        axis = 0 if axis is None else axis

        return self.__array_namespace__().cumulative_sum(x, axis=axis, dtype=dtype)

    def cumprod(self, axis=None, *, dtype=None, out=None):
        """The cumulative product of the elements, which have to be dimensionless.

        The product is over the flattened quantity if ``axis`` is not given.

        ``out`` is as for `numpy.cumprod`, and needs a quantity with a numpy
        array as value.
        """
        if numpy_only := _given(out=out):
            return np.cumprod(self, axis=axis, dtype=dtype, **numpy_only)

        x = self.ravel() if axis is None else self
        axis = 0 if axis is None else axis

        return self.__array_namespace__().cumulative_prod(x, axis=axis, dtype=dtype)

    def take(self, indices, axis=None):
        """The elements at ``indices`` along ``axis``, with the same unit.

        If ``axis`` is not given, the elements are taken from the flattened
        quantity.
        """
        xp = array_namespace(self._value)
        value = self._value

        if axis is None:
            value = xp.reshape(value, (-1,))
            axis = 0

        value = xp.take(value, xp.asarray(indices), axis=axis)

        return self._new_like(value, propagate_info=True)

    def repeat(self, repeats, axis=None):
        """The quantity with each element repeated ``repeats`` times.

        If ``axis`` is not given, the result is flattened.
        """
        value = array_namespace(self._value).repeat(self._value, repeats, axis=axis)

        return self._new_like(value, propagate_info=True)

    def conj(self):
        """The complex conjugate, with the same unit."""
        value = array_namespace(self._value).conj(self._value)

        return self._new_like(value, propagate_info=True)

    conjugate = conj

    @property
    def _unitstr(self):
        unit = self._unit.to_string()

        return " " + unit if unit else ""

    def __str__(self):
        return f"{self._value}{self._unitstr}"

    def __repr__(self):
        return f"<{type(self).__name__} {self}>"
