# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Masked quantities, as quantities whose values are masked arrays.

Importing this module registers `MaskedQuantity` with the
`~astropy.utils.masked.Masked` factory, which then builds the masked versions
of all quantity classes on it (e.g. ``Masked(Angle)``). It also registers
`~astropy.utils.masked.Masked` as the function that gives the versions of
quantity classes for masked values.
"""

import numpy as np

from astropy.units.quantity import (
    Quantity,
    QuantityInfo,
    _is_quantity_list,
    _register_class_version,
    _stack_quantities,
)
from astropy.utils.masked import Masked, get_data_and_mask
from astropy.utils.masked.core import MaskedArraySubclassInfo

__all__ = ["MaskedQuantity"]


def _data_and_mask(value):
    """The data and mask of ``value``, also for a list or tuple of quantities."""
    if _is_quantity_list(value):
        # Stacked first, keeping the masks of the elements.
        value = _stack_quantities(value)

    return get_data_and_mask(value)


class MaskedQuantityInfo(MaskedArraySubclassInfo, QuantityInfo):
    """Information about a masked quantity, as for a column of a table."""

    attr_names = QuantityInfo.attr_names | {"serialize_method"}

    def _represent_as_dict(self):
        out = super()._represent_as_dict()
        # The value is a masked array, which has the info of the quantity (e.g.
        # the unit and the serialize_method), as a column representing it.
        value = out["value"].view()
        value.info = self
        out["value"] = value

        return out


class MaskedQuantity(Quantity, Masked, base_cls=Quantity, data_cls=Quantity):
    """A quantity whose value is a masked array.

    Operations go to the namespace of the value, and the masked array carries
    the mask through them. Masked values are numpy arrays.
    """

    info = MaskedQuantityInfo()

    def __new__(cls, *args, mask=None, copy=None, **kwargs):
        if not args and not kwargs and mask is None:
            # Unpickling creates an empty instance and then sets its state.
            return object.__new__(cls)

        # The data class gets the unmasked inputs, and the result
        # gets the masks of all inputs.
        args = [_data_and_mask(arg) for arg in args]
        kwargs = {key: _data_and_mask(value) for key, value in kwargs.items()}

        for _, input_mask in (*args, *kwargs.values()):
            if input_mask is not None:
                mask = input_mask if mask is None else mask | input_mask

        data = cls._data_cls(
            *[data for data, _ in args],
            copy=copy,
            **{key: data for key, (data, _) in kwargs.items()},
        )

        return cls.from_unmasked(data, mask, copy=False)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # The masked versions of quantity classes are set up in __new__, also
        # where their data class has its own __init__.
        cls.__init__ = MaskedQuantity.__init__

        if "info" not in cls.__dict__:
            # The info of the data class, with the attributes of masked arrays.
            data_info = type(cls._data_cls.info)
            cls.info = type(
                cls.__name__ + "Info",
                (MaskedQuantityInfo, data_info),
                {
                    "attr_names": data_info.attr_names | {"serialize_method"},
                    "__module__": cls.__module__,
                },
            )()

    def __init__(self, *args, **kwargs):
        pass

    @classmethod
    def from_unmasked(cls, data, mask=None, copy=None):
        if not isinstance(data, Quantity):
            data = Quantity(data, copy=copy)

        if not isinstance(data.value, np.ndarray):
            raise TypeError("masked quantities need numpy arrays as values.")

        value = Masked(data.value, mask=False if mask is None else mask, copy=copy)
        result = cls._new(value, data.unit)
        result._copy_metadata(data)

        return result

    def _get_mask(self):
        return self._value.mask

    def _set_mask(self, mask, copy=False):
        self._value._set_mask(mask, copy=copy)

    mask = property(_get_mask, _set_mask)

    @property
    def _mask(self):
        # The functions of numpy.ma find masks as _mask.
        return self._value._mask

    @property
    def unmasked(self):
        result = self._data_cls._new(self._value.unmasked, self._unit)
        result._copy_metadata(self)

        return result

    def __setitem__(self, item, value):
        if value is np.ma.masked or value is np.ma.nomask:
            self._value[item] = value
        else:
            super().__setitem__(item, value)


_register_class_version(Masked, Masked)
