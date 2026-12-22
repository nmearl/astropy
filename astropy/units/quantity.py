# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
This module defines the `Quantity` object, which represents a number with some
associated units. `Quantity` objects support operations like ordinary numbers,
but will deal with unit conversions internally.
"""

from __future__ import annotations

import builtins
import contextlib
import numbers
import operator
import re
from typing import Annotated, ClassVar, Final

import array_api_compat
import numpy as np

from astropy import config as _config
from astropy.utils.compat.array_api import (
    array_namespace,
    copy_array,
    default_floating_dtype,
)
from astropy.utils.data_info import ParentDtypeInfo

from .core import (
    CompositeUnit,
    Unit,
    UnitBase,
    dimensionless_unscaled,
    get_current_unit_registry,
)
from .errors import UnitConversionError, UnitsError, UnitTypeError
from .format import Base, Latex
from .quantity_helper import array_methods as _array_methods
from .quantity_helper import namespace as _namespace
from .quantity_helper import numpy_compat as _numpy_compat
from .quantity_helper.converters import can_have_arbitrary_unit
from .quantity_helper.rules import converter
from .structured import StructuredUnit, _structured_unit_like_dtype

__all__ = [
    "Quantity",
    "QuantityInfo",
    "QuantityInfoBase",
    "SpecificTypeQuantity",
    "allclose",
    "isclose",
    "preserve_dtype_by_default",
]


class Conf(_config.ConfigNamespace):
    """
    Configuration parameters for Quantity.
    """

    latex_array_threshold = _config.ConfigItem(
        100,
        "The maximum size an array Quantity can be before its LaTeX "
        'representation for IPython gets "summarized" (meaning only the first '
        'and last few elements are shown with "..." between). Setting this to a '
        "negative number means that the value will instead be whatever numpy "
        "gets from get_printoptions.",
    )
    quantity_convert_int_to_float = _config.ConfigItem(
        ["default", "always", "never"],
        "Whether integer values are converted to float when a Quantity is "
        "created without an explicit ``dtype``. With ``default`` the conversion "
        "is done, but a particular context may override it, as when a column is "
        "added to a QTable. With ``always`` the conversion is done and such "
        "overrides are ignored. With ``never`` integer values keep their dtype.",
    )


conf = Conf()


@contextlib.contextmanager
def preserve_dtype_by_default():
    """Context in which integer input keeps its dtype when creating a Quantity.

    Use this for an operation that should not change the dtype of what it is
    given.  Inside astropy, adding a column to a `~astropy.table.QTable` and
    reconstructing a serialized column both do so, which is why an integer
    column with a unit keeps its dtype.

    An explicit ``dtype`` argument is still honored inside the context, and
    setting the ``quantity_convert_int_to_float`` configuration item to
    ``always`` overrides the context, giving the conversion to float of astropy
    7.x and earlier.

    Examples
    --------
    >>> import numpy as np
    >>> import astropy.units as u
    >>> data = np.array([1, 2], dtype="int64")
    >>> with u.preserve_dtype_by_default():
    ...     q = u.Quantity(data, u.ct)
    >>> q.dtype
    dtype('int64')
    """
    convert = conf.quantity_convert_int_to_float
    with conf.set_temp(
        "quantity_convert_int_to_float", "never" if convert == "default" else convert
    ):
        yield


def _upcast_int_to_float(dtype_arg):
    """Whether integer or object input should be upcast to float.

    Parameters
    ----------
    dtype_arg : object
        The ``dtype`` argument as passed to `Quantity`.  `numpy.inexact` is an
        explicit request to upcast; ``np._NoValue`` means no dtype was given
        and it is up to the ``quantity_convert_int_to_float`` configuration
        item; anything else is a real dtype and settles the question itself.

    Notes
    -----
    Call this only for input that is actually integer or object and might thus
    be upcast, since reading a ``ConfigItem`` is far from free (~1 us).
    """
    return dtype_arg is np.inexact or (
        dtype_arg is np._NoValue and conf.quantity_convert_int_to_float != "never"
    )


class QuantityInfoBase(ParentDtypeInfo):
    # This is on a base class rather than QuantityInfo directly, so that
    # it can be used for EarthLocationInfo yet make clear that that class
    # should not be considered a typical Quantity subclass by Table.
    attrs_from_parent = {"dtype", "unit"}  # dtype and unit taken from parent
    _supports_indexing = True

    @staticmethod
    def default_format(val):
        return f"{val.value}"

    @staticmethod
    def possible_string_format_functions(format_):
        """Iterate through possible string-derived format functions.

        A string can either be a format specifier for the format built-in,
        a new-style format string, or an old-style format string.

        This method is overridden in order to suppress printing the unit
        in each row since it is already at the top in the column header.
        """
        yield lambda format_, val: format(val.value, format_)
        yield lambda format_, val: format_.format(val.value)
        yield lambda format_, val: format_ % val.value


class QuantityInfo(QuantityInfoBase):
    """
    Container for meta information like name, description, format.  This is
    required when the object is used as a mixin column within a table, but can
    be used as a general way to store meta information.
    """

    _represent_as_dict_attrs: tuple[str, ...] = ("value", "unit")
    _construct_from_dict_args = ["value"]
    _represent_as_dict_primary_data = "value"

    def new_like(self, cols, length, metadata_conflicts="warn", name=None):
        """
        Return a new Quantity instance which is consistent with the
        input ``cols`` and has ``length`` rows.

        This is intended for creating an empty column object whose elements can
        be set in-place for table operations like join or vstack.

        Parameters
        ----------
        cols : list
            List of input columns
        length : int
            Length of the output column object
        metadata_conflicts : str ('warn'|'error'|'silent')
            How to handle metadata conflicts
        name : str or None
            Output column name

        Returns
        -------
        col : `~astropy.units.Quantity` (or subclass)
            Empty instance of this class consistent with ``cols``

        """
        # Get merged info attributes like shape, dtype, format, description, etc.
        attrs = self.merge_cols_attributes(
            cols, metadata_conflicts, name, ("meta", "format", "description")
        )

        # Make an empty quantity using the unit of the last one.
        shape = (length,) + attrs.pop("shape")
        dtype = attrs.pop("dtype")
        # Use zeros so we do not get problems for Quantity subclasses such
        # as Longitude and Latitude, which cannot take arbitrary values.
        data = np.zeros(shape=shape, dtype=dtype)
        # Get arguments needed to reconstruct class
        map = {
            key: (data if key == "value" else getattr(cols[-1], key))
            for key in self._represent_as_dict_attrs
        }
        map["copy"] = None
        out = self._construct_from_dict(map)

        # Set remaining info attributes
        for attr, value in attrs.items():
            setattr(out.info, attr, value)

        return out

    def get_sortable_arrays(self):
        """
        Return a list of arrays which can be lexically sorted to represent
        the order of the parent column.

        For Quantity this is its value, which sorts in the same order.

        Returns
        -------
        arrays : list of ndarray
        """
        return [self._parent.value]


# For parsing a string with a number or list of numbers and a unit.  The first
# part of the regex string matches any integer/float; the second parts adds
# possible trailing .+-, which will break the float function in
# _parse_quantity_string and ensure things like 1.2.3deg won't work.
NUM: Final = r"""
    [+-]?
    ((\d+\.?\d*)|(\.\d+)|([nN][aA][nN])|
    ([iI][nN][fF]([iI][nN][iI][tT][yY]){0,1}))
    ([eE][+-]?\d+)?
    [.+-]?
"""
# List of numbers separated by "," or whitespace.
VECTOR_COMMA: Final = rf"""
    \[\s*
    {NUM}
    (?: (\s*,\s*){NUM})*
    (\s*,\s*)?
    \s*\]
"""
VECTOR_WSPACE: Final = rf"""
    \[\s*
    {NUM}
    (?: (\s+){NUM})*
    \s*\]
"""
VECTOR_1D: Final = rf"{VECTOR_COMMA} | {VECTOR_WSPACE}"
NUMBER_PATTERN: Final = re.compile(rf"\s*(?:{NUM}|{VECTOR_1D})\s*", re.VERBOSE)


def _parse_quantity_string(string: str) -> tuple[float | list[float], Unit]:
    """Parse a string as a number or list of numbers.

    Returns a tuple of value (float or array) and unit.
    Raises if not possible.
    """
    v = re.match(NUMBER_PATTERN, string)
    items = v.group().replace(",", " ").strip().strip("[]").split()
    value = [float(a) for a in items] if "[" in string else float(items[0])
    unit = Unit(unit_str) if (unit_str := v.string[v.end() :].strip()) else None
    return value, unit


def _to_unit(value, unit):
    """The value of ``value`` in ``unit``, for storing in a quantity with that unit."""
    if _is_quantity_list(value):
        value = Quantity(value)
    elif not isinstance(value, Quantity) and _unit_attribute(value) is not None:
        # Objects with a unit attribute (e.g. table columns).
        value = Quantity(value, dtype=None, copy=None)

    value, value_unit = _namespace.split(value)

    try:
        conv = converter(value_unit, unit)
    except UnitConversionError:
        if value_unit is not None or (
            array_api_compat.is_array_api_obj(value)
            and not array_api_compat.is_numpy_array(value)
        ):
            raise

        try:
            arbitrary = can_have_arbitrary_unit(value)
        except TypeError:
            # Values that cannot be compared with 0 (i.e. object that are not
            # numbers or arrays) are not supported.
            raise TypeError(
                f"Unsupported type for a quantity with unit '{unit}': "
                f"'{type(value).__name__}'"
            ) from None

        if not arbitrary:
            raise

        conv = None

    return _namespace.apply_converter(value, conv)


def _is_quantity_list(value):
    """Whether ``value`` is a non-empty list or tuple of quantities."""
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(v, Quantity) for v in value)
    )


def _stack_quantities(quantities):
    """The quantities in a list or tuple, stacked into one quantity."""
    return quantities[0].__array_namespace__().stack(quantities)


_CLASS_VERSIONS = {}
"""Versions of quantity classes for values of other array classes.

Each array class maps to a function that gives the version of a quantity
class for values of that array class, such as `~astropy.utils.masked.Masked`
for masked arrays. A version gives its quantity class as ``_data_cls``.
"""

_VERSIONED_ARRAY_CLASSES = ()
"""The array classes of ``_CLASS_VERSIONS``, for quick checks."""


def _register_class_version(array_cls, version):
    """Register ``version`` for quantities with values of ``array_cls``."""
    global _VERSIONED_ARRAY_CLASSES

    _CLASS_VERSIONS[array_cls] = version
    _VERSIONED_ARRAY_CLASSES = tuple(_CLASS_VERSIONS)


def _contains_instance(value, array_cls):
    """Whether ``value``, or a quantity in a list or tuple, is an ``array_cls``."""
    return isinstance(value, array_cls) or (
        _is_quantity_list(value) and any(isinstance(v, array_cls) for v in value)
    )


def _parse_string(string, cls):
    """The value and unit (or `None`) of a quantity given as a string."""
    try:
        return _parse_quantity_string(string)
    except Exception as exc:
        # Errors in the unit are passed on.
        if "unit" in str(exc).lower():
            raise

        message = f'Cannot parse "{string}" as a {cls.__name__}.'

        if "[" not in string:
            message += " It does not start with a number."

        raise TypeError(message) from None


def _unit_attribute(value):
    """The unit of an object with a ``unit`` attribute (e.g. a column), or `None`."""
    unit = getattr(value, "unit", None)

    if unit is None:
        return None

    try:
        return Unit(unit)
    except Exception as exc:
        raise TypeError(
            f"The unit attribute {unit!r} of the input could not be parsed as an "
            f"astropy Unit."
        ) from exc


def _is_operand(x):
    """Whether ``x`` can be combined with a quantity in arithmetic."""
    # Lists and tuples go to the array library, which may take them (as numpy
    # does) or raise.
    return isinstance(
        x, (Quantity, numbers.Number, list, tuple)
    ) or array_api_compat.is_array_api_obj(x)


def _operator_namespace(quantity, other):
    """The namespace for an operator acting on ``quantity`` and ``other``.

    It is the namespace of the value of ``quantity``, or the namespace of the
    value of ``other`` when the value of ``quantity`` is a numpy array of zero
    dimensions and that of ``other`` is an array of another library.
    """
    value = quantity._value

    if type(value) is np.ndarray and value.ndim == 0:
        other_value = _namespace.split(other)[0]

        if array_api_compat.is_array_api_obj(
            other_value
        ) and not array_api_compat.is_numpy_array(other_value):
            return _namespace.namespace_for(other_value)

    return quantity.__array_namespace__()


def _directly_comparable(quantity, other):
    """Whether ``other`` compares with ``quantity`` through their values alone.

    That is, ``other`` is a quantity with the same unit (not a structured
    one) and a value of the same array type.
    """
    return (
        isinstance(other, Quantity)
        and other._unit is quantity._unit
        and type(other._value) is type(quantity._value)
        and not isinstance(quantity._unit, StructuredUnit)
    )


def _is_structured(quantity):
    """Whether ``quantity`` has a structured unit or a structured numpy array."""
    return isinstance(quantity._unit, StructuredUnit) or (
        isinstance(quantity._value, np.ndarray) and quantity._value.dtype.names
    )


def _is_integral(value):
    """Whether ``value`` has an integer data type."""
    # Faster than isdtype for numpy arrays.
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "iu"

    return array_namespace(value).isdtype(value.dtype, "integral")


def _quantity_class(unit):
    """The class of quantities that can hold ``unit``."""
    return getattr(unit, "_quantity_class", Quantity)


def _binary_op(op_name, name, reflected=False):
    """The operator ``op_name``, calling the binary namespace function ``name``."""

    def op(self, other):
        if not _is_operand(other):
            return NotImplemented

        func = getattr(_operator_namespace(self, other), name)

        return func(other, self) if reflected else func(self, other)

    op.__name__ = op_name
    op.__qualname__ = f"Quantity.{op_name}"

    return op


def _augmented_op(op_name, binary_op_name):
    """The augmented operator ``op_name``, for the operator ``binary_op_name``.

    Results with the class and unit of the quantity are written into it, for
    array libraries whose arrays can be changed. Other results (e.g. of
    ``q *= u.s``) replace the quantity.
    """

    def op(self, other):
        result = getattr(self, binary_op_name)(other)

        if (
            result is NotImplemented
            or type(result) is not type(self)
            or result._unit != self._unit
            or not array_api_compat.is_writeable_array(self._value)
        ):
            return result

        self[...] = result

        return self

    op.__name__ = op_name
    op.__qualname__ = f"Quantity.{op_name}"

    return op


class Quantity(_numpy_compat.NumpyCompatMixin, _array_methods.ArrayMethodsMixin):
    """An array with a unit, for any array that follows the Array API standard.

    Parameters
    ----------
    value : array-like, quantity, or str
        The numerical value. Arrays are used with their own array library; Python
        numbers and sequences become numpy arrays. A string holds a number or a
        list of numbers in brackets, with an optional unit (e.g. ``"[1, 2] m"``).
        If ``value`` is a quantity, or has a ``unit`` attribute (e.g. a column of
        a table), it is converted to ``unit`` if given.
    unit : unit-like, optional
        The unit; dimensionless if not given (and ``value`` is not a quantity).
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

    Notes
    -----
    Whether the value can be changed in place (e.g. ``q[0] = 1 * u.m``)
    depends on the array library. Augmented assignments like ``q *= u.s`` give
    a new quantity.
    """

    _default_unit = dimensionless_unscaled

    # Whether the values in other units are attributes (e.g. angle.degree).
    _include_easy_conversion_members = False

    # Equivalencies for conversions without given equivalencies. Subclasses
    # can set these.
    _equivalencies = []

    # A __dict__ for info and attributes of subclasses, and __weakref__ for info.
    __slots__ = ("__dict__", "__weakref__", "_unit", "_value")

    info = QuantityInfo()

    # Quantities are mutable, and == gives an array.
    __hash__ = None

    def __getstate__(self):
        # Pickle protocols 0 and 1 need a __getstate__ of the class itself
        # for classes with __slots__.
        return super().__getstate__()

    def __new__(cls, *args, **kwargs):
        # Inputs of other array classes give the version of the class for them.
        for value in (*args, *kwargs.values()):
            if isinstance(value, _VERSIONED_ARRAY_CLASSES) or _is_quantity_list(value):
                for array_cls, version in _CLASS_VERSIONS.items():
                    if not issubclass(cls, array_cls) and _contains_instance(
                        value, array_cls
                    ):
                        return version(cls)(*args, **kwargs)

        return super().__new__(cls)

    def __init__(
        self,
        value,
        unit=None,
        dtype=np._NoValue,
        copy=True,
        *,
        subok=False,
        device=None,
    ):
        if copy is False:
            # Copies only where needed.
            copy = None

        if _is_quantity_list(value):
            value = _stack_quantities(value)
            copy = None

        value_unit = None

        if isinstance(value, str):
            value, value_unit = _parse_string(value, type(self))
        elif not isinstance(value, Quantity):
            value_unit = _unit_attribute(value)

        default_unit = False
        info = None

        if isinstance(value, Quantity):
            if unit is not None:
                value = value.to(unit, copy=False)

            if "info" in value.__dict__:
                info = value.info

            value, unit = value._value, value._unit
        elif value_unit is not None:
            unit = value_unit if unit is None else Unit(unit)
        else:
            default_unit = unit is None
            unit = type(self)._default_unit if default_unit else Unit(unit)

        upcast = dtype is np._NoValue or dtype is np.inexact

        if isinstance(unit, StructuredUnit) and upcast and not hasattr(value, "dtype"):
            # numpy treats tuples as lower levels of the array; the structure of
            # the unit gives the structured dtype.
            dtype = unit._recursively_get_dtype(value)
            upcast = False

        xp = array_namespace(value)
        value = xp.asarray(
            value, dtype=None if upcast else dtype, device=device, copy=copy
        )

        if default_unit and isinstance(value, np.ndarray) and value.dtype.names:
            # The unit has the structure of the dtype.
            unit = _structured_unit_like_dtype(unit, value.dtype)

        if isinstance(value, np.ndarray) and value.dtype.kind in "OSU":
            # numpy also makes arrays of strings and of Python objects.
            if value.dtype.kind != "O" or not (
                value.size and isinstance(value.item(0), numbers.Number)
            ):
                raise TypeError(
                    "The value must be a valid Python or numpy numeric type."
                )

            value = value.astype(np.float64)

        if upcast and _is_integral(value) and _upcast_int_to_float(dtype):
            device = array_api_compat.device(value)
            value = xp.astype(value, default_floating_dtype(xp, device))

        if value_unit is not None and value_unit is not unit:
            value = xp.asarray(value_unit.to(unit, value))

        self._value = value
        self._set_unit(unit)

        if info is not None:
            # As for copies, quantities created from quantities describe the
            # same data (for instance, table columns).
            self.info = info

    @classmethod
    def _new(cls, value, unit):
        """Create a quantity from an array and a unit, without any checks.

        Values of other array classes, such as masked arrays, give an
        instance of the version of the class for them.

        Results of operations should be created with ``_new_like``.
        """
        if isinstance(value, np.generic):
            # Scalars are 0-d arrays. Indexing keeps the class of structured
            # scalars (e.g. of scalar distributions).
            value = value[...] if isinstance(value, np.void) else np.asarray(value)

        # Values of other array classes go with the version of the class.
        if isinstance(value, _VERSIONED_ARRAY_CLASSES) or issubclass(
            cls, _VERSIONED_ARRAY_CLASSES
        ):
            for array_cls, version in _CLASS_VERSIONS.items():
                if isinstance(value, array_cls) != issubclass(cls, array_cls):
                    cls = (
                        version(cls) if isinstance(value, array_cls) else cls._data_cls
                    )

        self = object.__new__(cls)
        self._value = value
        self._unit = unit

        return self

    def __class_getitem__(cls, unit_shape_dtype):
        """Type hints with a unit or physical type, as ``Annotated`` objects.

        Parameters
        ----------
        unit_shape_dtype : unit-like, `~astropy.units.PhysicalType`, or tuple
            The unit or physical type. For a tuple, the first element
            is the unit or physical type, and the others are not used.

        Returns
        -------
        `typing.Annotated`
            The class, annotated with the unit or physical type.

        Raises
        ------
        TypeError
            If the annotation is neither a unit nor a physical type.

        See Also
        --------
        astropy.units.quantity_input
            Unit checks of function arguments and results from annotations.
        """
        if isinstance(unit_shape_dtype, tuple):
            unit_shape_dtype = unit_shape_dtype[0]

        try:
            unit = Unit(unit_shape_dtype)
        except (TypeError, ValueError):
            from astropy.units.physical import get_physical_type

            try:
                unit = get_physical_type(unit_shape_dtype)
            except (TypeError, ValueError, KeyError):  # KeyError for Enum
                raise TypeError(
                    "unit annotation is not a Unit or PhysicalType"
                ) from None

        return Annotated[cls, unit]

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

    def _check_operand(self):
        """Check that the quantity can be combined with other values.

        Called for instances of subclasses passed to the functions of the
        namespace. Subclasses override it to raise for instances that cannot
        be combined (e.g. constants that need a system of units).
        """

    def _set_unit(self, unit):
        """Set the unit.

        Used when a quantity is created and when the unit of an output is set.
        Subclasses can override it to check the unit. Function units with a
        dimensionless physical unit become their function unit; other function units
        raise `UnitTypeError`.
        """
        if isinstance(unit, StructuredUnit):
            # The structure of the unit has to match that of the dtype, whose
            # field names it takes.
            self._unit = StructuredUnit(unit, self._value.dtype)
            return

        if not isinstance(unit, UnitBase):
            # Function units with a dimensionless physical unit become the
            # function unit itself.
            unit = Unit(str(unit), parse_strict="silent")

            if not isinstance(unit, UnitBase):
                raise UnitTypeError(
                    f"{type(self).__name__} instances require normal units, "
                    f"not {type(unit)} instances."
                )

        self._unit = unit

    def _copy_metadata(self, source):
        """Copy attributes other than the unit and info from ``source``.

        Called on every result created from ``source``, after the unit is set.
        Overridden by subclasses with such attributes (e.g. the wrap angle of
        a longitude).
        """

    def _arithmetic_result(self, function, result):
        """The result of the arithmetic function named ``function``.

        Arithmetic functions are the element-wise functions (e.g. ``add``),
        and sums. ``result`` is created from this quantity with ``_new_like``.
        Overridden by subclasses whose class depends on the function (e.g.
        sums of latitudes are angles).
        """
        return result

    def _unit_operation_result(self, function, other, unit):
        """The result of multiplying or dividing by the unit ``other``.

        ``unit`` is the unit of the result. Units equal to
        ``dimensionless_unscaled`` leave the unit unchanged, and keep the class.
        Other units make it a calculation, whose class is given by
        ``_arithmetic_result`` (e.g. a spectral quantity divided by a time is a
        velocity, not a spectral quantity).
        """
        result = self._new_like(self._value, unit)

        # Comparing units of different physical types is slow.
        if (
            other._physical_type_id == dimensionless_unscaled._physical_type_id
            and other == dimensionless_unscaled
        ):
            return result

        return self._arithmetic_result(function, result)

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
        if isinstance(unit, StructuredUnit):
            # The field names come from the dtype.
            unit = StructuredUnit(unit, value.dtype)

        if unit is None:
            unit = self._unit
            cls = type(self)
        elif unit is self._unit and type(self) is Quantity:
            cls = Quantity
        else:
            cls = _quantity_class(unit)

            if isinstance(self, cls):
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
    def isscalar(self):
        """Whether the value is a 0-d array.

        Unlike `numpy.isscalar`, this is `True` for quantities with 0-d arrays
        as values, which is how quantities hold scalars.
        """
        return not self.shape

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

    def __getitem__(self, key):
        if isinstance(key, str) and isinstance(self._unit, StructuredUnit):
            # A field, with its own unit (and class, e.g. Magnitude).
            return self._new_like(self._value[key], self._unit[key])

        return self._new_like(self._value[key], propagate_info=True)

    def __setitem__(self, key, value):
        if isinstance(key, str) and isinstance(self._unit, StructuredUnit):
            # The field shares the value, and converts to its own unit.
            self[key][...] = value
            return

        # Indices of the tables on this quantity follow its values. Tables access
        # the info, so other quantities skip this.
        if "info" in self.__dict__ and self.ndim:
            self.info.adjust_indices(key, value, len(self))

        self._value[key] = self._to_own_unit(value)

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

        if check_precision and _is_integral(self._value):
            value = xp.asarray(value)

            if not xp.can_cast(value.dtype, self.dtype) and not bool(
                xp.all(xp.astype(value, self.dtype) == value)
            ):
                raise TypeError(
                    "cannot convert value type to array type without precision loss"
                )

        return value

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
            return self._unit_operation_result("multiply", other, self._unit * other)

        if not _is_operand(other):
            return NotImplemented

        return _operator_namespace(self, other).multiply(self, other)

    def __rmul__(self, other):
        if isinstance(other, UnitBase):
            return self._unit_operation_result("multiply", other, other * self._unit)

        if not _is_operand(other):
            return NotImplemented

        return _operator_namespace(self, other).multiply(other, self)

    def __truediv__(self, other):
        if isinstance(other, UnitBase):
            return self._unit_operation_result("divide", other, self._unit / other)

        if not _is_operand(other):
            return NotImplemented

        return _operator_namespace(self, other).divide(self, other)

    def __rtruediv__(self, other):
        if isinstance(other, UnitBase):
            result = self.__array_namespace__().divide(1.0, self)

            return result._new_like(result._value, other * result._unit)

        if not _is_operand(other):
            return NotImplemented

        return _operator_namespace(self, other).divide(other, self)

    __iadd__ = _augmented_op("__iadd__", "__add__")
    __isub__ = _augmented_op("__isub__", "__sub__")
    __imul__ = _augmented_op("__imul__", "__mul__")
    __itruediv__ = _augmented_op("__itruediv__", "__truediv__")
    __ifloordiv__ = _augmented_op("__ifloordiv__", "__floordiv__")
    __imod__ = _augmented_op("__imod__", "__mod__")
    __ipow__ = _augmented_op("__ipow__", "__pow__")

    def __eq__(self, other):
        if _directly_comparable(self, other):
            return self._value == other._value

        # As for numpy arrays, incomparable quantities are simply not equal.
        if not _is_operand(other):
            return NotImplemented

        if _is_structured(self):
            return self._structured_comparison(other, operator.eq)

        try:
            return _operator_namespace(self, other).equal(self, other)
        except UnitsError:
            return False

    def __ne__(self, other):
        if _directly_comparable(self, other):
            return self._value != other._value

        if not _is_operand(other):
            return NotImplemented

        if _is_structured(self):
            return self._structured_comparison(other, operator.ne)

        try:
            return _operator_namespace(self, other).not_equal(self, other)
        except UnitsError:
            return True

    def _structured_comparison(self, other, op):
        """``op(self, other)`` for a structured quantity, compared as numpy records.

        Quantities that cannot be converted, also ones with a different
        structure, are not equal.
        """
        try:
            other = self._to_own_unit(other)
        except (UnitsError, ValueError):
            return op is operator.ne

        # numpy compares records only if their field names agree. Masked
        # arrays are kept, to compare their masks as well.
        return op(self._value, np.asanyarray(other).astype(self.dtype, copy=False))

    def __bool__(self):
        raise ValueError(
            f"{type(self).__name__} truthiness is ambiguous, especially for "
            "logarithmic units and temperatures. Use explicit comparisons."
        )

    def _python_scalar(self):
        try:
            return self.to_value(dimensionless_unscaled)
        except UnitsError:
            raise TypeError(
                "only dimensionless scalar quantities can be converted to "
                "Python scalars"
            ) from None

    def __float__(self):
        return float(self._python_scalar())

    def __int__(self):
        return int(self._python_scalar())

    def __complex__(self):
        return complex(self._python_scalar())

    def __index__(self):
        # No scaling for indices.
        if self._unit.is_unity() and _is_integral(self._value):
            return self._value.__index__()

        raise TypeError(
            "only integer dimensionless scalar quantities can be converted to "
            "a Python index"
        )

    def __dir__(self):
        if not self._include_easy_conversion_members:
            return super().__dir__()

        # The names of units of the same physical type, for completion.
        names = set(super().__dir__())

        for unit in self._unit._get_units_with_same_physical_type():
            names.update(unit.names)

        return sorted(names)

    def __getattr__(self, attr):
        """The value in the unit named ``attr``, for subclasses that enable it.

        For instance, ``angle.degree`` is the value of an angle in degrees.
        """
        if self._include_easy_conversion_members:
            unit = get_current_unit_registry().registry.get(attr)

            if unit is not None:
                with contextlib.suppress(UnitsError):
                    return self._unit.to(unit, self._value)

        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{attr}'"
        )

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
        unit = Unit(unit)
        value = self._to_value(unit, equivalencies)

        if copy and value is self._value:
            value = copy_array(value)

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

        value = self._to_value(Unit(unit), equivalencies)

        # Scalars are 0-d arrays; numpy gives scalars for arithmetic on them.
        return np.asarray(value) if isinstance(value, np.generic) else value

    def _to_value(self, unit, equivalencies):
        if unit is self._unit:
            return self._value

        if equivalencies == []:
            equivalencies = self._equivalencies

        if isinstance(self._unit, StructuredUnit):
            # Conversion is field by field. A plain unit applies to each field.
            if not isinstance(unit, StructuredUnit):
                unit = _structured_unit_like_dtype(unit, self.dtype)

            if unit == self._unit:
                return self._value

            return self._unit.to(unit, self._value, equivalencies=equivalencies)

        try:
            scale = self._unit._to(unit)
        except UnitsError:
            conv = self._unit._get_converter(unit, equivalencies=equivalencies)
            value = conv(self._value)

            # Functions of equivalencies can give quantities (e.g. those of
            # cosmology), whose values are in the unit converted to.
            return value.value if isinstance(value, Quantity) else value

        if scale == 1.0:
            return self._value

        return _namespace.apply_converter(self._value, float(scale))

    def __lshift__(self, other):
        try:
            unit = Unit(other)
        except (TypeError, ValueError):
            return NotImplemented

        return self.to(unit, copy=False)

    def _scale_to_value(self, unit):
        """This quantity in ``unit``, with the scale of ``unit`` moved into the value."""
        # The result is a copy, also for a scale of 1.
        value = _namespace.apply_converter(self._value, float(unit.scale))

        unit = CompositeUnit(1, unit.bases, unit.powers, _error_check=False)

        return self._new_like(value, unit, propagate_info=True)

    def _recursively_apply(self, func):
        """A copy with ``func`` applied to each field (e.g. to get SI units)."""
        value = np.empty_like(self._value)
        units = []

        for name in self.dtype.names:
            part = func(self[name])
            value[name] = part.value
            units.append(part.unit)

        return self._new_like(value, StructuredUnit(tuple(units)), propagate_info=True)

    def decompose(self, bases=()):
        """Return a quantity in terms of irreducible units.

        Parameters
        ----------
        bases : sequence of `~astropy.units.UnitBase`, optional
            The bases to decompose into; by default, the irreducible units.
        """
        return self._scale_to_value(self._unit.decompose(bases=bases))

    @property
    def si(self):
        """The quantity in SI units, with the scale of the unit in the value."""
        if isinstance(self._unit, StructuredUnit):
            return self._recursively_apply(operator.attrgetter("si"))

        return self._scale_to_value(self._unit.si)

    @property
    def cgs(self):
        """The quantity in CGS units, with the scale of the unit in the value."""
        if isinstance(self._unit, StructuredUnit):
            return self._recursively_apply(operator.attrgetter("cgs"))

        return self._scale_to_value(self._unit.cgs)

    @property
    def _unitstr(self):
        unit = self._unit.to_string()

        return " " + unit if unit else ""

    def to_string(
        self, unit=None, precision=None, format=None, subfmt=None, *, formatter=None
    ):
        """A string with the value and the unit of the quantity.

        Without ``precision``, ``format``, and ``formatter``, the value is
        written as its array library writes it. Otherwise, it is formatted with
        `numpy.array2string`, with the settings of `numpy.set_printoptions`. In
        LaTeX, the ``latex_array_threshold`` configuration item of
        ``[units.quanity]`` sets the threshold for summarizing arrays.

        Parameters
        ----------
        unit : unit-like, optional
            The unit to write the quantity in; by default its own unit.
        precision : int, optional
            The number of decimals; by default from the numpy print options.
        format : str, optional
            The format of the result: by default plain text, ``"latex"`` for
            LaTeX, or ``"latex_inline"`` for LaTeX with negative exponents
            instead of fractions.
        subfmt : str, optional
            For LaTeX: ``"inline"`` for ``$ ... $`` delimiters (the default),
            or ``"display"`` for ``$\\displaystyle ... $``.
        formatter : str, callable, or dict, optional
            A format specification of Python's mini-language for each element,
            a callable for each element, or a dict mapping types to callables
            as for `numpy.array2string`.

        Returns
        -------
        str
        """
        if unit is not None and unit != self._unit:
            return self.to(unit).to_string(
                precision=precision, format=format, subfmt=subfmt, formatter=formatter
            )

        if format is None and formatter is None and precision is None:
            return f"{self._value}{self._unitstr}"

        delimiters = {
            None: ("$", "$"),
            "inline": ("$", "$"),
            "display": (r"$\displaystyle ", r"$"),
        }

        if format not in (None, "latex", "latex_inline"):
            raise ValueError(f"Unknown format: '{format}'")

        array = np.asarray(self._value)
        format_spec = formatter if isinstance(formatter, str) else None

        if format is None:
            if format_spec is not None:

                def formatter(value):
                    return builtins.format(value, format_spec)

            if callable(formatter):
                formatter = {"all": formatter}

            text = np.array2string(
                array, precision=precision, floatmode="fixed", formatter=formatter
            )

            return text + self._unitstr

        print_options = np.get_printoptions()

        if format_spec is None:
            if precision is None:
                precision = print_options["precision"]

            format_spec = f".{precision}g"

        if formatter is None or isinstance(formatter, str):
            # Fill, alignment, width, and grouping do not apply to LaTeX.
            format_spec = re.sub(
                r"(.*?)([+\- ]?)(\d+)?(,)?(\.\d+)?([a-zA-Z%]+)?$",
                r"\2\5\6",
                format_spec,
            )

            if array.dtype.kind == "c":
                # The imaginary part has its own sign.
                imag_format_spec = "+" + re.sub(r"[+\- ]", "", format_spec)

                def formatter(value):
                    real = Latex.format_exponential_notation(
                        value.real, format_spec=format_spec
                    )
                    imag = Latex.format_exponential_notation(
                        value.imag, format_spec=imag_format_spec
                    )
                    return f"({real}{imag}i)"

            else:

                def formatter(value):
                    return Latex.format_exponential_notation(
                        value, format_spec=format_spec
                    )

        if callable(formatter):
            formatter = {"all": formatter}

        threshold = conf.latex_array_threshold
        latex_value = np.array2string(
            array,
            threshold=threshold if threshold > -1 else print_options["threshold"],
            formatter=formatter,
            max_line_width=np.inf,
            separator=",~",
        ).replace("...", r"\dots")

        # [1:-1] strips the $ delimiters of the unit.
        if format == "latex":
            latex_unit = self._unit._repr_latex_()[1:-1]
        else:
            latex_unit = self._unit.to_string(format="latex_inline")[1:-1]

        # A space in front, except for superscript units like degrees.
        if not latex_unit.removeprefix("\\mathrm{").startswith("{}^"):
            latex_unit = rf" \; {latex_unit}"

        left, right = delimiters[subfmt]

        return rf"{left}{latex_value}{latex_unit}{right}"

    def __str__(self):
        return self.to_string()

    def __repr__(self):
        prefix = f"<{type(self).__name__} "

        if not isinstance(self._value, np.ndarray):
            # Other array libraries write their own values.
            return f"{prefix}{self}>"

        value = np.array2string(self._value, separator=", ", prefix=prefix)

        return f"{prefix}{value}{self._unitstr}>"

    def _repr_latex_(self):
        """A LaTeX representation of the quantity, e.g. for notebooks."""
        return self.to_string(format="latex", subfmt="inline")

    def __format__(self, format_spec):
        try:
            return self.to_string(format=format_spec)
        except ValueError:
            pass

        # Formats of units (e.g. "cds").
        if format_spec in Base.registry:
            if self._unit is dimensionless_unscaled:
                return f"{self._value}"

            return f"{self._value} {builtins.format(self._unit, format_spec)}"

        # Formats of the value (e.g. ".2f").
        try:
            return f"{builtins.format(self._value, format_spec)}{self._unitstr}"
        except (TypeError, ValueError):
            return builtins.format(f"{self._value}{self._unitstr}", format_spec)


class SpecificTypeQuantity(Quantity):
    """Superclass for Quantities of specific physical type.

    Subclasses of these work just like :class:`~astropy.units.Quantity`, except
    that they are for specific physical types (and may have methods that are
    only appropriate for that type).  Astropy examples are
    :class:`~astropy.coordinates.Angle` and
    :class:`~astropy.coordinates.Distance`

    At a minimum, subclasses should set ``_equivalent_unit`` to the unit
    associated with the physical type.
    """

    # The unit for the specific physical type.  Instances can only be created
    # with units that are equivalent to this.
    _equivalent_unit: ClassVar[UnitBase | tuple[UnitBase, ...] | None] = None

    # Default unit for initialization through the constructor.
    _default_unit = None

    def __quantity_subclass__(self, unit):
        if unit.is_equivalent(self._equivalent_unit):
            return type(self), True
        else:
            return super().__quantity_subclass__(unit)[0], False

    def _set_unit(self, unit):
        if unit is None or not unit.is_equivalent(self._equivalent_unit):
            raise UnitTypeError(
                (
                    f"{type(self).__name__} instances require units equivalent to "
                    f"'{self._equivalent_unit}'"
                )
                + (
                    ", but no unit was given."
                    if unit is None
                    else f", so cannot set it to '{unit}'."
                )
            )

        super()._set_unit(unit)


def isclose(a, b, rtol=1.0e-5, atol=None, equal_nan=False):
    """
    Return a boolean array where two arrays are element-wise equal
    within a tolerance.

    Parameters
    ----------
    a, b : array-like or `~astropy.units.Quantity`
        Input values or arrays to compare
    rtol : array-like or `~astropy.units.Quantity`
        The relative tolerance for the comparison, which defaults to
        ``1e-5``.  If ``rtol`` is a :class:`~astropy.units.Quantity`,
        then it must be dimensionless.
    atol : number or `~astropy.units.Quantity`
        The absolute tolerance for the comparison.  The units (or lack
        thereof) of ``a``, ``b``, and ``atol`` must be consistent with
        each other.  If `None`, ``atol`` defaults to zero in the
        appropriate units.
    equal_nan : `bool`
        Whether to compare NaN’s as equal. If `True`, NaNs in ``a`` will
        be considered equal to NaN’s in ``b``.

    Notes
    -----
    This is a :class:`~astropy.units.Quantity`-aware version of
    :func:`numpy.isclose`. However, this differs from the `numpy` function in
    that the default for the absolute tolerance here is zero instead of
    ``atol=1e-8`` in `numpy`, as there is no natural way to set a default
    *absolute* tolerance given two inputs that may have differently scaled
    units.

    Raises
    ------
    `~astropy.units.UnitsError`
        If the dimensions of ``a``, ``b``, or ``atol`` are incompatible,
        or if ``rtol`` is not dimensionless.

    See Also
    --------
    allclose
    """
    return np.isclose(*_unquantify_allclose_arguments(a, b, rtol, atol), equal_nan)


def allclose(a, b, rtol=1.0e-5, atol=None, equal_nan=False) -> bool:
    """
    Whether two arrays are element-wise equal within a tolerance.

    Parameters
    ----------
    a, b : array-like or `~astropy.units.Quantity`
        Input values or arrays to compare
    rtol : array-like or `~astropy.units.Quantity`
        The relative tolerance for the comparison, which defaults to
        ``1e-5``.  If ``rtol`` is a :class:`~astropy.units.Quantity`,
        then it must be dimensionless.
    atol : number or `~astropy.units.Quantity`
        The absolute tolerance for the comparison.  The units (or lack
        thereof) of ``a``, ``b``, and ``atol`` must be consistent with
        each other.  If `None`, ``atol`` defaults to zero in the
        appropriate units.
    equal_nan : `bool`
        Whether to compare NaN’s as equal. If `True`, NaNs in ``a`` will
        be considered equal to NaN’s in ``b``.

    Notes
    -----
    This is a :class:`~astropy.units.Quantity`-aware version of
    :func:`numpy.allclose`. However, this differs from the `numpy` function in
    that the default for the absolute tolerance here is zero instead of
    ``atol=1e-8`` in `numpy`, as there is no natural way to set a default
    *absolute* tolerance given two inputs that may have differently scaled
    units.

    Raises
    ------
    `~astropy.units.UnitsError`
        If the dimensions of ``a``, ``b``, or ``atol`` are incompatible,
        or if ``rtol`` is not dimensionless.

    See Also
    --------
    isclose
    """
    return np.allclose(*_unquantify_allclose_arguments(a, b, rtol, atol), equal_nan)


def _unquantify_allclose_arguments(actual, desired, rtol, atol):
    def make(x):
        # Subclasses (like Magnitude) are kept.
        if isinstance(x, Quantity):
            return x

        return Quantity(x, copy=None)

    actual = make(actual)

    desired = make(desired)
    try:
        desired = desired.to(actual.unit)
    except UnitsError:
        raise UnitsError(
            f"Units for 'desired' ({desired.unit}) and 'actual' "
            f"({actual.unit}) are not convertible"
        )

    if atol is None:
        # By default, we assume an absolute tolerance of zero in the
        # appropriate units.  The default value of None for atol is
        # needed because the units of atol must be consistent with the
        # units for a and b.
        atol = make(0)
    else:
        atol = make(atol)
        try:
            atol = atol.to(actual.unit)
        except UnitsError:
            raise UnitsError(
                f"Units for 'atol' ({atol.unit}) and 'actual' "
                f"({actual.unit}) are not convertible"
            )

    rtol = make(rtol)
    try:
        rtol = rtol.to(dimensionless_unscaled)
    except Exception:
        raise UnitsError("'rtol' should be dimensionless")

    return actual.value, desired.value, rtol.value, atol.value
