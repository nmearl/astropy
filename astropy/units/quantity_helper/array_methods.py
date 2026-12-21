# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Methods of numpy arrays for quantities with any array library as values."""

from __future__ import annotations

import numbers
import operator

from astropy.utils.compat.array_api import array_namespace, copy_array

__all__ = ["ArrayMethodsMixin"]


class ArrayMethodsMixin:
    """Methods of numpy arrays for quantities with any array library as values.

    The Array API standard defines these operations as functions. Each method
    calls the function of the array library of the value, or of the namespace
    of the quantity where the unit is involved, with the arguments that the
    standard defines. The mixin also gives ``len()``, iteration, ``divmod()``,
    and ``copy.copy()``.
    """

    __slots__ = ()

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

    def __contains__(self, value):
        xp = array_namespace(self._value)

        return bool(xp.any(xp.asarray(self == value)))

    def __divmod__(self, other):
        return self // other, self % other

    def __rdivmod__(self, other):
        return other // self, other % self

    @property
    def real(self):
        """The real part, with the same unit."""
        value = array_namespace(self._value).real(self._value)

        return self._new_like(value, propagate_info=True)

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

    def copy(self):
        """A copy of the quantity."""
        value = copy_array(self._value)

        return self._new_like(value, propagate_info=True)

    def __copy__(self):
        # As for numpy arrays, copy.copy copies the values.
        return self.copy()

    def __deepcopy__(self, memo):
        # The values hold no objects, so a copy is deep. Copies set up their
        # info as for other new quantities (pickling would skip that).
        return self.copy()

    def astype(self, dtype, *, copy=True):
        """A copy of the quantity with values of type ``dtype``, with the same unit."""
        value = array_namespace(self._value).astype(self._value, dtype, copy=copy)

        return self._new_like(value, propagate_info=True)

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
        """A one-dimensional quantity with the same data."""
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

        if axes is None or len(axes) == 0:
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

    def squeeze(self, axis=None):
        """A quantity with axes of length one removed.

        If ``axis`` is not given, all such axes are removed.
        """
        if axis is None:
            axis = tuple(i for i, n in enumerate(self.shape) if n == 1)

        value = array_namespace(self._value).squeeze(self._value, axis=axis)

        return self._new_like(value, propagate_info=True)

    def argsort(self, axis=-1, *, descending=False, stable=True):
        """The indices that would sort the quantity along ``axis``, as a plain array."""
        return self.__array_namespace__().argsort(
            self, axis=axis, descending=descending, stable=stable
        )

    def searchsorted(self, v, *, side="left", sorter=None):
        """The indices where ``v`` would be inserted to keep the order.

        ``v`` is converted to the unit of the quantity. The indices are a
        plain array.
        """
        return self.__array_namespace__().searchsorted(
            self, v, side=side, sorter=sorter
        )

    def sum(self, axis=None, *, dtype=None, keepdims=False):
        """The sum of the elements, with the same unit."""
        return self.__array_namespace__().sum(
            self, axis=axis, dtype=dtype, keepdims=keepdims
        )

    def mean(self, axis=None, *, keepdims=False):
        """The mean of the elements, with the same unit."""
        return self.__array_namespace__().mean(self, axis=axis, keepdims=keepdims)

    def std(self, axis=None, *, correction=0, keepdims=False):
        """The standard deviation of the elements, with the same unit."""
        return self.__array_namespace__().std(
            self, axis=axis, correction=correction, keepdims=keepdims
        )

    def var(self, axis=None, *, correction=0, keepdims=False):
        """The variance of the elements, with the unit squared."""
        return self.__array_namespace__().var(
            self, axis=axis, correction=correction, keepdims=keepdims
        )

    def max(self, axis=None, *, keepdims=False):
        """The maximum of the elements, with the same unit."""
        return self.__array_namespace__().max(self, axis=axis, keepdims=keepdims)

    def min(self, axis=None, *, keepdims=False):
        """The minimum of the elements, with the same unit."""
        return self.__array_namespace__().min(self, axis=axis, keepdims=keepdims)

    def prod(self, axis=None, *, dtype=None, keepdims=False):
        """The product of the elements, with the unit to the power of their number."""
        return self.__array_namespace__().prod(
            self, axis=axis, dtype=dtype, keepdims=keepdims
        )

    def cumsum(self, axis=None, dtype=None):
        """The cumulative sum along ``axis``, with the same unit.

        If ``axis`` is not given, the sum is over the flattened quantity, as for
        numpy arrays.
        """
        x = self.ravel() if axis is None else self

        return self.__array_namespace__().cumulative_sum(
            x, axis=0 if axis is None else axis, dtype=dtype
        )

    def cumprod(self, axis=None, dtype=None):
        """The cumulative product along ``axis``, for dimensionless quantities.

        If ``axis`` is not given, the product is over the flattened quantity, as
        for numpy arrays.
        """
        x = self.ravel() if axis is None else self

        return self.__array_namespace__().cumulative_prod(
            x, axis=0 if axis is None else axis, dtype=dtype
        )

    def argmax(self, axis=None, *, keepdims=False):
        """The indices of the maximum along ``axis``, as a plain array."""
        return self.__array_namespace__().argmax(self, axis=axis, keepdims=keepdims)

    def argmin(self, axis=None, *, keepdims=False):
        """The indices of the minimum along ``axis``, as a plain array."""
        return self.__array_namespace__().argmin(self, axis=axis, keepdims=keepdims)

    def clip(self, min=None, max=None):
        """The quantity clipped to ``min`` and ``max``.

        ``min`` and ``max`` are converted to the unit of the quantity.
        """
        return self.__array_namespace__().clip(self, min, max)

    def conj(self):
        """The complex conjugate, with the same unit."""
        return self.__array_namespace__().conj(self)

    def diff(self, n=1, axis=-1):
        """The ``n``-th differences along ``axis``, with the same unit."""
        return self.__array_namespace__().diff(self, axis=axis, n=n)

    def ediff1d(self):
        """The differences between consecutive elements of the flattened quantity."""
        return self.ravel().diff()

    def trace(self, offset=0, axis1=0, axis2=1, dtype=None):
        """The sum along the diagonal over ``axis1`` and ``axis2``, with the same unit."""
        return self.diagonal(offset, axis1, axis2).sum(axis=-1, dtype=dtype)

    def dot(self, b):
        """The dot product with ``b``, as for numpy arrays.

        The product is over the last axis of the quantity, and the second to
        last axis of ``b`` (or its only axis).
        """
        xp = self.__array_namespace__()
        b = xp.asarray(b)

        if self.ndim == 0 or b.ndim == 0:
            return self * b

        return xp.tensordot(self, b, axes=([self.ndim - 1], [max(b.ndim - 2, 0)]))

    def repeat(self, repeats, axis=None):
        """The quantity with each element repeated ``repeats`` times along ``axis``.

        If ``axis`` is not given, the quantity is flattened first.
        """
        return self.__array_namespace__().repeat(self, repeats, axis=axis)

    def round(self):
        """The quantity rounded to the nearest integer, with the same unit."""
        return self.__array_namespace__().round(self)

    def take(self, indices, axis=None):
        """The elements at ``indices`` along ``axis``, with the same unit.

        If ``axis`` is not given, the elements are taken from the flattened
        quantity, as for numpy arrays.
        """
        xp = array_namespace(self._value)
        value = self._value

        if axis is None:
            value = xp.reshape(value, (-1,))
            axis = 0

        value = xp.take(value, xp.asarray(indices), axis=axis)

        return self._new_like(value, propagate_info=True)

    def compress(self, condition, axis=None):
        """The elements where ``condition`` is true along ``axis``, with the same unit.

        If ``axis`` is not given, the elements are taken from the flattened
        quantity, as for numpy arrays.
        """
        xp = array_namespace(self._value)
        indices = xp.nonzero(xp.asarray(condition))[0]

        return self.take(indices, axis=axis)

    def insert(self, obj, values, axis=None):
        """A copy of the quantity with ``values`` inserted before index ``obj`` along ``axis``.

        ``values`` is converted to the unit of the quantity. If ``axis`` is not given,
        the quantity is flattened first, as for numpy arrays. ``obj`` is a single index.
        """
        xp = array_namespace(self._value)
        value = self._value

        if axis is None:
            value = xp.reshape(value, (-1,))
            axis = 0
        elif axis < 0:
            axis += value.ndim

        index = operator.index(obj)
        size = value.shape[axis]

        if index < 0:
            index += size

        if not 0 <= index <= size:
            raise IndexError(
                f"index {obj} is out of bounds for axis {axis} with size {size}"
            )

        new = xp.asarray(
            self._to_own_unit(values), dtype=value.dtype, device=self.device
        )
        new = xp.reshape(new, (1,) * (value.ndim - new.ndim) + new.shape)
        new = xp.moveaxis(new, 0, axis)

        shape = value.shape[:axis] + (new.shape[axis],) + value.shape[axis + 1 :]

        new = xp.broadcast_to(new, shape)

        before = (slice(None),) * axis + (slice(None, index), ...)
        after = (slice(None),) * axis + (slice(index, None), ...)
        value = xp.concat([value[before], new, value[after]], axis=axis)

        return self._new_like(value, propagate_info=True)
