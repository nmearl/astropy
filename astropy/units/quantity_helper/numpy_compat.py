# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Support for numpy functions on quantities with numpy arrays as values."""

from __future__ import annotations

import inspect
import math
import numbers

import numpy as np
from numpy.lib import recfunctions as rfn

from astropy.units import quantity as _quantity
from astropy.units.core import dimensionless_unscaled
from astropy.units.errors import UnitConversionError, UnitsError

from .converters import (
    can_have_arbitrary_unit,
    check_output,
    check_partial_output,
    check_quantity_output,
    converters_and_unit,
    writes_partially,
)
from .function_helpers import (
    DISPATCHED_FUNCTIONS,
    FUNCTION_HELPERS,
    UNIT_FROM_LIKE_ARG,
    _as_quantity,
    _data_array,
    _is_quantity,
    _quantities2arrays,
)
from .namespace import (
    _given,
    _is_function_unit,
    _is_quantity_unit,
    _prod_plan,
    _rule_for,
    _static_power_unit,
    _wrap,
    apply_converter,
    split,
)
from .rules import (
    ARBITRARY,
    ARITHMETIC_REDUCTIONS,
    BINARY_RULES,
    UNARY_RULES,
    array_power,
    dimensionless_to_dimensionless,
    plan,
)

__all__ = ["array_ufunc"]

# The ufuncs that have a rule, with the name of the rule. Others use the
# ufunc helpers of the old Quantity class.
UFUNC_RULES = {
    getattr(np, name): name
    for name in (*UNARY_RULES, *BINARY_RULES)
    if isinstance(getattr(np, name, None), np.ufunc)
}
UFUNC_RULES[np.power] = UFUNC_RULES[np.float_power] = "pow"


def _single_array(
    function,
    result_unit=lambda a: a.unit,
    *,
    array_name=None,
    to_own_unit=("initial", "mean"),
    check_precision=True,
    rule_name=None,
):
    """Helper for a numpy function of a single array.

    The array is the argument ``array_name``, by default the first. The result
    unit is given by ``result_unit(a)``. If that unit is None, the result is a
    plain array. The arguments named in to_own_unit are converted to the unit
    of the array. If not check_precision, they may lose precision when
    converted, as for bounds that are not stored in the array. For function units,
    the rule ``rule_name`` gives the result unit and the conversion of the array,
    as in the namespace.
    """
    signature = inspect.signature(function)
    arr_name = array_name or next(iter(signature.parameters))

    def helper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        arguments = bound.arguments
        a = _as_quantity(arguments[arr_name])

        if rule_name is not None and _is_function_unit(a.unit):
            rule = _rule_for(rule_name, (a.unit,), None)
            (conv,), unit = plan(rule, (a.unit,), (("name", rule_name),))
        else:
            conv, unit = None, result_unit(a)

        out = arguments.pop("out", None)

        for name in to_own_unit:
            if (value := arguments.get(name)) is not None:
                arguments[name] = a._to_own_unit(value, check_precision=check_precision)

        arguments[arr_name] = apply_converter(_data_array(a), conv)

        return bound.args, bound.kwargs, unit, out

    return helper


def _sequence(function):
    """Helper for a numpy function of a sequence of arrays, in a common unit."""
    signature = inspect.signature(function)
    # The sequence is the first argument ("arrays" or "tup").
    name = next(iter(signature.parameters))

    def helper(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs).arguments
        arrays, unit = _quantities2arrays(*arguments.pop(name))
        out = arguments.pop("out", None)

        return (arrays,), arguments, unit, out

    return helper


def _product(function):
    """Helper for a numpy function of two arrays, with the product of their units."""
    signature = inspect.signature(function)
    first, second = list(signature.parameters)[:2]

    def helper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        arguments = bound.arguments
        out = arguments.pop("out", None)
        a = _as_quantity(arguments[first])
        b = _as_quantity(arguments[second])

        arguments[first] = _data_array(a)
        arguments[second] = _data_array(b)

        return bound.args, bound.kwargs, a.unit * b.unit, out

    return helper


def _norm(function):
    """Helper for a numpy norm, dimensionless for ``ord=0``.

    For ``ord=0``, the norm is the number of nonzero elements.
    """
    signature = inspect.signature(function)

    def helper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        arguments = bound.arguments

        x = _as_quantity(arguments["x"])
        arguments["x"] = _data_array(x)
        unit = dimensionless_unscaled if arguments.get("ord") == 0 else x.unit

        return bound.args, bound.kwargs, unit, None

    return helper


def _multiplied(arrays):
    """The values of ``arrays``, and the product of their units."""
    quantities = [_as_quantity(arr) for arr in arrays]
    unit = math.prod((q.unit for q in quantities), start=dimensionless_unscaled)

    return [_data_array(q) for q in quantities], unit


def _each_array(arrays):
    """The values of ``arrays`` and their units, None for plain arrays."""
    units = tuple(
        arr.unit if isinstance(arr, _quantity.Quantity) else None for arr in arrays
    )

    values = tuple(
        _data_array(arr) if unit is not None else arr
        for arr, unit in zip(arrays, units)
    )

    return values, units


def _atleast(*arrs):
    """Helper for the numpy atleast functions, with each array keeping its unit."""
    values, units = _each_array(arrs)
    unit = units[0] if len(arrs) == 1 else units

    return values, {}, unit, None


def _plain_result(*args, **kwargs):
    """Helper for a numpy function with a plain result, of any number of arrays."""
    values, _ = _each_array(args)

    return values, kwargs, None, None


def _dimensionless(function):
    """Helper for a numpy function that requires dimensionless input."""
    signature = inspect.signature(function)
    arr_name = next(iter(signature.parameters))

    def helper(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs).arguments
        a = _as_quantity(arguments.pop(arr_name))
        out = arguments.pop("out", None)

        rule = _rule_for(function.__name__, (a.unit,), dimensionless_to_dimensionless)
        (conv,), unit = plan(rule, (a.unit,), (("name", function.__name__),))

        if "initial" in arguments:
            arguments["initial"] = a._to_own_unit(
                arguments["initial"], unit=dimensionless_unscaled
            )

        return (apply_converter(_data_array(a), conv),), arguments, unit, out

    return helper


def _quantile(function, q_unit):
    """Helper for a numpy quantile function, with ``q`` converted to ``q_unit``.

    ``q_unit`` is a unit or its name.
    """
    signature = inspect.signature(function)

    def helper(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs).arguments
        a = _as_quantity(arguments.pop("a"))
        q = arguments.pop("q")
        out = arguments.pop("out", None)

        if isinstance(q, _quantity.Quantity):
            q = q.to_value(q_unit)

        return (_data_array(a), q), arguments, a.unit, out

    return helper


_PROD_SIGNATURE = inspect.signature(np.prod)


def _prod(*args, **kwargs):
    """Helper for `numpy.prod`, with unit to the power of the number of elements."""
    arguments = _PROD_SIGNATURE.bind(*args, **kwargs).arguments
    a = _as_quantity(arguments.pop("a"))
    out = arguments.pop("out", None)

    shape = None if "where" in arguments else a.shape
    conv, unit = _prod_plan(a.unit, shape, arguments.get("axis"))

    if "initial" in arguments:
        arguments["initial"] = a._to_own_unit(
            arguments["initial"], unit=dimensionless_unscaled
        )

    return (apply_converter(_data_array(a), conv),), arguments, unit, out


def _subok(function, *, to_own_unit=()):
    """Helper for a numpy function of a single array, a quantity only for ``subok=True``.

    The arguments named in to_own_unit are converted to the unit of the array.
    """
    signature = inspect.signature(function)
    arr_name = next(iter(signature.parameters))
    subok_default = signature.parameters["subok"].default

    def helper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        arguments = bound.arguments
        array = _as_quantity(arguments[arr_name])

        for name in to_own_unit:
            if name in arguments:
                arguments[name] = array._to_own_unit(arguments[name])

        arguments[arr_name] = _data_array(array)
        unit = array.unit if arguments.get("subok", subok_default) else None

        return bound.args, bound.kwargs, unit, None

    return helper


def _broadcast_arrays(*args, subok=False):
    """Helper for `numpy.broadcast_arrays`, with quantity results only for ``subok=True``."""
    values, units = _each_array(args)

    return values, {}, units if subok else None, None


def _angle(z, deg=False):
    """Helper for `numpy.angle`, with the result in degrees for ``deg=True``."""
    from astropy.units.si import degree, radian

    z = _as_quantity(z)

    return (_data_array(z),), {"deg": deg}, degree if deg else radian, None


_LINSPACE_SIGNATURE = inspect.signature(np.linspace)


def _linspace(*args, **kwargs):
    """Helper for `numpy.linspace`, in the unit of ``stop``."""
    bound = _LINSPACE_SIGNATURE.bind(*args, **kwargs)
    arguments = bound.arguments

    (arguments["stop"], arguments["start"]), unit = _quantities2arrays(
        arguments["stop"], arguments["start"]
    )

    if arguments.get("retstep", False):
        unit = (unit, unit)

    return bound.args, bound.kwargs, unit, None


_AVERAGE_SIGNATURE = inspect.signature(np.average)


def _average(*args, **kwargs):
    """Helper for `numpy.average`, with the sum of the weights in their unit."""
    bound = _AVERAGE_SIGNATURE.bind(*args, **kwargs)
    arguments = bound.arguments

    a = _as_quantity(arguments.pop("a"))
    arguments["a"] = _data_array(a)

    (arguments["weights"],), (weights_unit,) = _each_array((arguments.get("weights"),))

    if arguments.get("returned", False):
        unit = (a.unit, weights_unit)
    else:
        unit = a.unit

    return bound.args, bound.kwargs, unit, None


_TRAPEZOID_SIGNATURE = inspect.signature(np.trapezoid)


def _trapezoid(*args, **kwargs):
    """Helper for `numpy.trapezoid`, with the unit of ``y`` times that of the spacing."""
    bound = _TRAPEZOID_SIGNATURE.bind(*args, **kwargs)
    arguments = bound.arguments

    name = "dx" if arguments.get("x") is None else "x"
    spacing = _as_quantity(arguments.pop(name, 1.0))
    y = _as_quantity(arguments.pop("y"))

    arguments["y"] = _data_array(y)
    arguments[name] = _data_array(spacing)

    unit = y.unit * spacing.unit

    return bound.args, bound.kwargs, unit, None


def _apply_along_axis(func1d, axis, arr, *args, **kwargs):
    """Helper for `numpy.apply_along_axis`, with the unit of the results of ``func1d``."""
    unit = None

    def func(value, *args, **kwargs):
        nonlocal unit

        result = func1d(arr._new_like(value), *args, **kwargs)

        if not isinstance(result, _quantity.Quantity):
            return result

        if unit is None:
            unit = result.unit

        return result.to_value(unit)

    return np.apply_along_axis(func, axis, arr._value, *args, **kwargs), unit, None


def _meshgrid(*xi, **kwargs):
    """Helper for `numpy.meshgrid`, with each array keeping its unit."""
    values, units = _each_array(xi)

    return values, kwargs, units, None


def _lexsort(keys, axis=-1):
    """Helper for `numpy.lexsort`, with a plain result."""
    values, _ = _each_array(keys)

    return (values,), {"axis": axis}, None, None


def _multi_dot(arrays, *, out=None):
    """Helper for `numpy.linalg.multi_dot`, with the product of the units."""
    values, unit = _multiplied(arrays)

    return (values,), {}, unit, out


def _einsum(subscripts, *operands, out=None, **kwargs):
    """Helper for `numpy.einsum`, with the product of the units of the operands."""
    if not isinstance(subscripts, str):
        raise ValueError('only "subscripts" string mode supported for einsum.')

    values, unit = _multiplied(operands)

    return (subscripts, *values), kwargs, unit, out


def _fromfunction(function, shape, **kwargs):
    """Helper for numpy.fromfunction.

    The result has the unit of the result of the function, or else that of like.
    """
    result = np.fromfunction(function, shape, **kwargs)

    if _is_quantity(result):
        return _data_array(result), result.unit, None

    return result, UNIT_FROM_LIKE_ARG, None


_ARRAY2STRING_SIGNATURE = inspect.signature(np.array2string)


def _array2string(*args, **kwargs):
    """Helper for numpy.array2string, with formatters that get quantities."""
    bound = _ARRAY2STRING_SIGNATURE.bind(*args, **kwargs)
    arguments = bound.arguments

    a = arguments["a"]

    if (formatter := arguments.get("formatter")) is not None:
        arguments["formatter"] = {
            key: lambda value, function=function: function(a._new_like(value))
            for key, function in formatter.items()
        }

    arguments["a"] = a._value

    return np.array2string(*bound.args, **bound.kwargs), None, None


ATLEAST = frozenset([np.atleast_1d, np.atleast_2d, np.atleast_3d])

# Functions of a single array with results without a unit.
PLAIN_RESULTS = frozenset(
    [
        np.argmin,
        np.argmax,
        np.nanargmax,
        np.nanargmin,
        np.argsort,
        np.argwhere,
        np.nonzero,
        np.flatnonzero,
        np.diag_indices_from,
        np.tril_indices_from,
        np.triu_indices_from,
        np.ndim,
        np.shape,
        np.size,
        np.iscomplex,
        np.isreal,
        np.isneginf,
        np.isposinf,
        np.iscomplexobj,
        np.isrealobj,
        np.linalg.cond,
    ]
)

# Functions that only move or select the elements of a single array.
REARRANGE = frozenset(
    [
        np.reshape,
        np.transpose,
        np.squeeze,
        np.ravel,
        np.swapaxes,
        np.moveaxis,
        np.expand_dims,
        np.flip,
        np.fliplr,
        np.flipud,
        np.rot90,
        np.diagonal,
        np.rollaxis,
        np.matrix_transpose,
        np.trim_zeros,
        np.repeat,
        np.tile,
        np.roll,
        np.take,
        np.delete,
        np.sort,
        np.partition,
        np.diagflat,
        np.split,
        np.array_split,
        np.hsplit,
        np.vsplit,
        np.dsplit,
        np.unstack,
        np.take_along_axis,
        np.real,
        np.imag,
        np.linalg.diagonal,
        np.linalg.matrix_transpose,
    ]
)

# Results of functions without calculation keep info.
KEEP_INFO = (
    REARRANGE
    | ATLEAST
    | {
        np.broadcast_to,
        np.broadcast_arrays,
        np.compress,
        np.extract,
        np.meshgrid,
        np.empty_like,
        np.astype,
    }
)


# The rules for function units (e.g. mag(Jy)) of numpy functions of a single
# array that change the unit or need a conversion.
FUNCTION_UNIT_RULES = {
    np.sum: "sum",
    np.nansum: "sum",
    np.cumsum: "cumulative_sum",
    np.cumulative_sum: "cumulative_sum",
    np.nancumsum: "cumulative_sum",
    np.std: "std",
    np.nanstd: "std",
    np.ptp: "ptp",
    np.var: "var",
    np.nanvar: "var",
    np.diff: "diff",
    np.ediff1d: "diff",
    np.trace: "sum",
    np.linalg.trace: "sum",
}


FUNCTIONS = {
    **{
        function: _single_array(function, rule_name=FUNCTION_UNIT_RULES.get(function))
        for function in (
            np.sum,
            np.max,
            np.amax,
            np.min,
            np.amin,
            np.mean,
            np.ptp,
            np.std,
            np.cumsum,
            np.cumulative_sum,
            np.nansum,
            np.nanmax,
            np.nanmin,
            np.nanmean,
            np.nanstd,
            np.nancumsum,
            np.median,
            np.nanmedian,
            np.around,
            np.round,
            np.fix,
            np.trace,
            np.linalg.trace,
            np.linalg.svdvals,
            np.unique_values,
            np.astype,
        )
    },
    **{function: _single_array(function, lambda a: None) for function in PLAIN_RESULTS},
    np.var: _single_array(np.var, lambda a: a.unit**2, rule_name="var"),
    np.prod: _prod,
    **{
        function: _dimensionless(function)
        for function in (
            np.cumprod,
            np.cumulative_prod,
            np.nancumprod,
            np.nanprod,
            np.i0,
        )
    },
    np.nanvar: _single_array(np.nanvar, lambda a: a.unit**2, rule_name="var"),
    **{
        function: _quantile(function, dimensionless_unscaled)
        for function in (np.quantile, np.nanquantile)
    },
    **{
        function: _quantile(function, "percent")
        for function in (np.percentile, np.nanpercentile)
    },
    **{function: _single_array(function) for function in REARRANGE},
    **dict.fromkeys(ATLEAST, _atleast),
    np.broadcast_to: _subok(np.broadcast_to),
    np.empty_like: _subok(np.empty_like),
    np.zeros_like: _subok(np.zeros_like),
    np.ones_like: _subok(np.ones_like),
    np.full_like: _subok(np.full_like, to_own_unit=("fill_value",)),
    np.broadcast_arrays: _broadcast_arrays,
    **{
        function: _sequence(function)
        for function in (np.stack, np.hstack, np.vstack, np.dstack, np.column_stack)
    },
    np.compress: _single_array(np.compress, array_name="a"),
    np.extract: _single_array(np.extract, array_name="arr"),
    np.clip: _single_array(
        np.clip, to_own_unit=("a_min", "a_max", "min", "max"), check_precision=False
    ),
    np.put: _single_array(np.put, to_own_unit=("v",)),
    np.put_along_axis: _single_array(np.put_along_axis, to_own_unit=("values",)),
    np.fill_diagonal: _single_array(np.fill_diagonal, to_own_unit=("val",)),
    np.angle: _angle,
    **{
        function: _product(function)
        for function in (
            np.dot,
            np.outer,
            np.inner,
            np.vdot,
            np.cross,
            np.tensordot,
            np.kron,
            np.correlate,
            np.convolve,
            np.linalg.outer,
            np.linalg.cross,
            np.linalg.matmul,
            np.linalg.vecdot,
            np.linalg.tensordot,
        )
    },
    **{
        function: _norm(function)
        for function in (np.linalg.norm, np.linalg.vector_norm, np.linalg.matrix_norm)
    },
    np.linalg.multi_dot: _multi_dot,
    np.einsum: _einsum,
    **{
        function: _single_array(function, lambda a: (a.unit, None))
        for function in (np.unique_counts, np.unique_inverse)
    },
    np.unique_all: _single_array(np.unique_all, lambda a: (a.unit, None, None, None)),
    np.searchsorted: _single_array(np.searchsorted, lambda a: None, to_own_unit=("v",)),
    np.diff: _single_array(
        np.diff, to_own_unit=("prepend", "append"), rule_name="diff"
    ),
    np.ediff1d: _single_array(
        np.ediff1d, to_own_unit=("to_end", "to_begin"), rule_name="diff"
    ),
    **dict.fromkeys(
        (
            np.shares_memory,
            np.may_share_memory,
            np.result_type,
            np.can_cast,
            np.common_type,
            np.min_scalar_type,
            np.einsum_path,
        ),
        _plain_result,
    ),
    np.linspace: _linspace,
    np.meshgrid: _meshgrid,
    np.lexsort: _lexsort,
    np.average: _average,
    np.trapezoid: _trapezoid,
    **{
        function: FUNCTION_HELPERS[function]
        for function in (
            np.concatenate,
            np.putmask,
            np.linalg.svd,
            np.append,
            np.insert,
            np.where,
            np.choose,
            np.select,
            np.copy,
            np.real_if_close,
            np.sort_complex,
            np.resize,
            np.tril,
            np.triu,
            np.fft.fftshift,
            np.fft.ifftshift,
            np.pad,
            np.nan_to_num,
            np.place,
            np.copyto,
            np.linalg.inv,
            np.linalg.tensorinv,
            np.linalg.pinv,
            np.linalg.det,
            np.linalg.solve,
            np.linalg.tensorsolve,
            np.linalg.lstsq,
            np.linalg.matrix_rank,
            np.linalg.matrix_power,
            np.linalg.cholesky,
            np.linalg.qr,
            np.linalg.eig,
            np.linalg.eigh,
            np.linalg.eigvals,
            np.linalg.eigvalsh,
            np.fft.fft,
            np.fft.ifft,
            np.fft.rfft,
            np.fft.irfft,
            np.fft.fft2,
            np.fft.ifft2,
            np.fft.rfft2,
            np.fft.irfft2,
            np.fft.fftn,
            np.fft.ifftn,
            np.fft.rfftn,
            np.fft.irfftn,
            np.fft.hfft,
            np.fft.ihfft,
            np.histogram,
            np.histogram2d,
            np.histogramdd,
            np.histogram_bin_edges,
            np.bincount,
            np.digitize,
            np.unique,
            np.intersect1d,
            np.union1d,
            np.setdiff1d,
            np.setxor1d,
            np.isin,
            np.isclose,
            np.allclose,
            np.count_nonzero,
            np.interp,
            np.gradient,
            np.sinc,
            np.diag,
            np.argpartition,
            np.geomspace,
            np.logspace,
            np.arange,
            np.empty,
            np.ones,
            np.zeros,
            np.full,
            np.array,
            np.asarray,
            np.asanyarray,
            np.ascontiguousarray,
            np.asfortranarray,
            np.require,
            np.frombuffer,
            np.fromfile,
            np.fromiter,
            np.fromstring,
            np.identity,
            np.eye,
            np.tri,
            np.genfromtxt,
            np.loadtxt,
            rfn.structured_to_unstructured,
            rfn.unstructured_to_structured,
            rfn.merge_arrays,
        )
    },
}

# Functions with a helper that computes the result, giving the result, its unit,
# and an output.
DISPATCHED = {
    np.apply_along_axis: _apply_along_axis,
    **{
        function: DISPATCHED_FUNCTIONS[function]
        for function in (
            np.array_equal,
            np.array_equiv,
            np.unwrap,
            np.block,
            np.piecewise,
            np.apply_over_axes,
            np.array_repr,
            np.array_str,
        )
    },
    np.fromfunction: _fromfunction,
    np.array2string: _array2string,
}


def _arbitrary(x, unit):
    """ARBITRARY for plain inputs that are all 0, inf or nan, else ``unit``."""
    if unit is not None:
        return unit

    return ARBITRARY if can_have_arbitrary_unit(x) else None


def _converters_and_unit(function, method, inputs):
    """Converters for the inputs and the unit of the result.

    For calls of ufuncs with a rule, these are given by the rule, so that the
    result is the same as for the namespace function.
    """
    name = UFUNC_RULES.get(function)

    if method != "__call__" or name is None:
        return converters_and_unit(function, method, *inputs)

    units = tuple(split(x)[1] for x in inputs)

    if not any(_is_quantity_unit(unit) for unit in units):
        # Only an output is a quantity; inputs are taken to be dimensionless.
        units = (dimensionless_unscaled,) * len(units)

    if name == "pow":
        unit = _static_power_unit(units[0], inputs[1])

        if unit is not None:
            return (None, None), unit

        rule = array_power
    else:
        rule = UNARY_RULES[name] if function.nin == 1 else BINARY_RULES[name]

    rule = _rule_for(name, units, rule)

    # Messages should give the name of the ufunc.
    static = (("name", function.__name__),)

    try:
        return plan(rule, units, static)
    except UnitConversionError:
        # As for any number, plain arrays of 0, inf or nan can have any unit,
        # e.g. for comparisons like np.less(q, np.zeros(3)).
        try:
            arbitrary = tuple(_arbitrary(x, unit) for x, unit in zip(inputs, units))
        except TypeError:
            # Inputs that cannot be compared with 0 (e.g. objects that are not
            # numbers or arrays) are not supported.
            raise TypeError(
                f"Unsupported operand type(s) for ufunc {function.__name__}: "
                f"'{','.join(type(x).__name__ for x in inputs)}'"
            ) from None

        if arbitrary == units:
            raise

        return plan(rule, arbitrary, static)


def _output_value(output, unit, inputs, function):
    """The array to store a result with ``unit`` in.

    Raises if the result cannot be stored in ``output``, before anything is
    written.
    """
    if not isinstance(output, _quantity.Quantity):
        return check_output(output, unit, inputs, function)

    check_quantity_output(output, unit, function)

    if not isinstance(output._value, np.ndarray):
        raise TypeError(
            "Can only store output in quantities with numpy arrays as values."
        )

    if inputs:
        # Python numbers are kept, since they do not set the type of the result.
        values = [split(x)[0] for x in inputs]
        result_type = np.result_type(
            *[
                v if isinstance(v, (numbers.Number, np.ndarray)) else np.asarray(v)
                for v in values
            ]
        )

        if not (
            result_type.names
            or output.dtype.names
            or np.can_cast(result_type, output.dtype, casting="same_kind")
        ):
            raise TypeError(
                "Arguments cannot be cast safely to inplace output with "
                f"dtype={output.dtype}"
            )

    return output._value


def _result(result, unit, output, inputs, arithmetic=None):
    """The result with ``unit``, in ``output`` if given."""
    if output is None:
        return _wrap(result, unit, inputs, arithmetic)

    if isinstance(output, _quantity.Quantity):
        output._set_unit(unit)

    return output


def _defers(x):
    """Whether ``x`` has an override that numpy should try instead.

    Quantities, including those of subclasses that override
    ``__array_ufunc__``, do not.
    """
    return not isinstance(x, _quantity.Quantity) and getattr(
        type(x), "__array_ufunc__", None
    ) not in (None, np.ndarray.__array_ufunc__)


def array_ufunc(function, method, *inputs, **kwargs):
    """Evaluate a numpy ufunc for quantities.

    The ufuncs that correspond to functions of the namespace use the same
    rules, so that, e.g., ``np.add(q1, q2)`` and ``q1 + q2`` are the same.
    """
    outputs = kwargs.get("out")

    for x in (*inputs, *(outputs or ())):
        if isinstance(x, _quantity.Quantity) and not isinstance(x._value, np.ndarray):
            raise TypeError(
                "numpy functions are only supported for quantities with numpy "
                "arrays as values; use the namespace of the quantity instead."
            )

    if isinstance(kwargs.get("where"), _quantity.Quantity) or any(
        _defers(x) for x in (*inputs, *(outputs or ()))
    ):
        # Let other overrides handle their own types; the mask should be a
        # plain boolean array.
        return NotImplemented

    try:
        converters, unit = _converters_and_unit(function, method, inputs)
    except UnitsError:
        if (
            function not in (np.equal, np.not_equal)
            or outputs is not None
            or isinstance(inputs[0], _quantity.Quantity)
        ):
            raise

        # numpy evaluates, e.g., np.int64(10) == 10 * u.m with these ufuncs.
        # Quantities that cannot be compared are not equal, as for the
        # operators of quantities.
        return function is np.not_equal

    units = unit if function.nout > 1 else (unit,)

    if outputs is not None:
        if writes_partially(method, kwargs):
            for output, unit_ in zip(outputs, units):
                check_partial_output(output, unit_, function)

        kwargs["out"] = tuple(
            _output_value(output, unit_, inputs, function)
            for output, unit_ in zip(outputs, units)
        )

    if method == "reduce" and "initial" in kwargs and unit is not None:
        kwargs["initial"] = _quantity._to_unit(kwargs["initial"], unit)

    values = [
        apply_converter(split(x)[0], conv)
        for x, conv in zip(inputs, converters, strict=False)
    ]
    values += [split(x)[0] for x in inputs[len(values) :]]
    result = getattr(function, method)(*values, **kwargs)

    if result is None or result is NotImplemented:
        # Method 'at', or another override could not handle the inputs.
        return result

    outputs = outputs or (None,) * function.nout

    # Element-wise calls and sums are arithmetic.
    arithmetic = (
        function.__name__ if method == "__call__" or function is np.add else None
    )

    if function.nout == 1:
        return _result(result, unit, outputs[0], inputs, arithmetic)

    return tuple(
        _result(r, u, out, inputs, arithmetic)
        for r, u, out in zip(result, units, outputs)
    )


def array_function(source, function, types, args, kwargs):
    """Evaluate a numpy function for quantities.

    Only functions in ``FUNCTIONS`` are supported.
    """
    if not all(issubclass(t, (np.ndarray, _quantity.Quantity)) for t in types):
        return NotImplemented

    if not isinstance(source._value, np.ndarray):
        raise TypeError(
            "numpy functions are only supported for quantities with numpy "
            "arrays as values; use the namespace of the quantity instead."
        )

    if function in DISPATCHED:
        try:
            # Currently, no dispatched functions take `out`.
            result, unit, _ = DISPATCHED[function](*args, **kwargs)
        except NotImplementedError:
            return NotImplemented

        return _function_result(source, result, unit)

    helper = FUNCTIONS.get(function)

    if helper is None:
        return NotImplemented

    out = kwargs.pop("out", None)

    try:
        args, kwargs, unit, helper_out = helper(*args, **kwargs)
        out = helper_out if out is None else out
    except NotImplementedError:
        return NotImplemented

    if out is not None:
        inputs = [arg for arg in args if isinstance(arg, np.ndarray)]
        kwargs["out"] = _output_value(out, unit, inputs, function)

    result = function(*args, **kwargs)

    if out is not None:
        return _result(result, unit, out, ())

    rule_name = FUNCTION_UNIT_RULES.get(function)

    return _function_result(
        source,
        result,
        unit,
        propagate_info=function in KEEP_INFO,
        arithmetic=rule_name if rule_name in ARITHMETIC_REDUCTIONS else None,
    )


def _function_result(source, result, unit, propagate_info=False, arithmetic=None):
    """The result of a numpy function, with ``unit`` if it is not None.

    For a tuple or list of results, ``unit`` is a unit for all of them, or a tuple with
    a unit for each. For arithmetic functions, ``arithmetic`` is the name of the
    function of the namespace.
    """
    if unit is None or result is None:
        return result

    if unit is UNIT_FROM_LIKE_ARG:
        unit = source.unit

    if isinstance(result, (tuple, list)):
        make = getattr(result, "_make", type(result))

        units = unit if isinstance(unit, (tuple, list)) else [unit] * len(result)

        return make(
            _function_result(source, r, u, propagate_info, arithmetic)
            for r, u in zip(result, units)
        )

    result = source._new_like(result, unit, propagate_info=propagate_info)

    if arithmetic is not None:
        result = source._arithmetic_result(arithmetic, result)

    return result


def _ddof_as_correction(ddof, correction):
    """``correction`` for ``std`` and ``var``, given numpy's name ``ddof`` for it."""
    if ddof is None:
        return correction

    if correction:
        raise ValueError("ddof and correction cannot both be given")

    return ddof


class NumpyCompatMixin:
    """Behavior of numpy arrays that the Array API standard does not define.

    This gives quantities the numpy protocols (``__array__``, ``__array_ufunc__``
    and ``__array_function__``), and the arguments that only numpy has for
    the methods of `~astropy.units.quantity_helper.array_methods.ArrayMethodsMixin`.
    These arguments go to the numpy function and need a quantity with a numpy
    array as value. Other arguments go to the method of ``ArrayMethodsMixin``,
    which follows this mixin among the bases of the class.

    Numpy functions work on quantities only when numpy finds them among the
    arguments. For `numpy.lexsort`, numpy looks for quantities only inside a
    tuple of keys. Keys given as a list raise `TypeError`.
    """

    __slots__ = ()

    def __array__(self, dtype=None, copy=None):
        # Only for units that are dimensionless without any equivalencies.
        try:
            value = self._to_value(dimensionless_unscaled, None)
        except UnitsError:
            raise TypeError(
                f"converting a quantity with unit '{self._unit}' to a numpy "
                "array would drop the unit; use q.to_value(unit) to get the "
                "value in a given unit."
            ) from None

        return np.asarray(value, dtype=dtype, copy=copy)

    def __array_ufunc__(self, function, method, *inputs, **kwargs):
        return array_ufunc(function, method, *inputs, **kwargs)

    def __array_function__(self, function, types, args, kwargs):
        return array_function(self, function, types, args, kwargs)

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

        ``out``, ``initial`` and ``where`` are as for `numpy.sum`, and need a
        quantity with a numpy array as value.
        """
        if numpy_only := _given(out=out, initial=initial, where=where):
            return np.sum(self, axis=axis, dtype=dtype, keepdims=keepdims, **numpy_only)

        return super().sum(axis=axis, dtype=dtype, keepdims=keepdims)

    def mean(self, axis=None, *, keepdims=False, dtype=None, out=None, where=None):
        """The mean of the elements, with the same unit.

        ``dtype``, ``out`` and ``where`` are as for `numpy.mean`, and need a
        quantity with a numpy array as value.
        """
        if numpy_only := _given(dtype=dtype, out=out, where=where):
            return np.mean(self, axis=axis, keepdims=keepdims, **numpy_only)

        return super().mean(axis=axis, keepdims=keepdims)

    def std(
        self,
        axis=None,
        *,
        correction=0,
        keepdims=False,
        ddof=None,
        dtype=None,
        out=None,
        where=None,
        mean=None,
    ):
        """The standard deviation of the elements, with the same unit.

        ``ddof`` is numpy's name for ``correction``, and works for any array
        library. ``dtype``, ``out``, ``where`` and ``mean`` are as for
        `numpy.std`, and need a quantity with a numpy array as value.
        """
        correction = _ddof_as_correction(ddof, correction)

        if numpy_only := _given(dtype=dtype, out=out, where=where, mean=mean):
            return np.std(
                self, axis=axis, correction=correction, keepdims=keepdims, **numpy_only
            )

        return super().std(axis=axis, correction=correction, keepdims=keepdims)

    def var(
        self,
        axis=None,
        *,
        correction=0,
        keepdims=False,
        ddof=None,
        dtype=None,
        out=None,
        where=None,
        mean=None,
    ):
        """The variance of the elements, with the unit squared.

        ``ddof`` is numpy's name for ``correction``, and works for any array
        library. ``dtype``, ``out``, ``where`` and ``mean`` are as for
        `numpy.var`, and need a quantity with a numpy array as value.
        """
        correction = _ddof_as_correction(ddof, correction)

        if numpy_only := _given(dtype=dtype, out=out, where=where, mean=mean):
            return np.var(
                self, axis=axis, correction=correction, keepdims=keepdims, **numpy_only
            )

        return super().var(axis=axis, correction=correction, keepdims=keepdims)

    def max(self, axis=None, *, keepdims=False, out=None, initial=None, where=None):
        """The maximum of the elements, with the same unit.

        ``out``, ``initial`` and ``where`` are as for `numpy.max`, and need a
        quantity with a numpy array as value.
        """
        if numpy_only := _given(out=out, initial=initial, where=where):
            return np.max(self, axis=axis, keepdims=keepdims, **numpy_only)

        return super().max(axis=axis, keepdims=keepdims)

    def min(self, axis=None, *, keepdims=False, out=None, initial=None, where=None):
        """The minimum of the elements, with the same unit.

        ``out``, ``initial`` and ``where`` are as for `numpy.min`, and need a
        quantity with a numpy array as value.
        """
        if numpy_only := _given(out=out, initial=initial, where=where):
            return np.min(self, axis=axis, keepdims=keepdims, **numpy_only)

        return super().min(axis=axis, keepdims=keepdims)

    def round(self, decimals=0, *, out=None):
        """The quantity rounded to ``decimals`` decimals, with the same unit.

        ``decimals`` and ``out`` are as for `numpy.round`. A ``decimals`` other
        than 0 and ``out`` need a quantity with a numpy array as value.
        """
        if decimals != 0 or out is not None:
            return np.round(self, decimals, out=out)

        return super().round()

    def __round__(self, ndigits=0):
        return self.round(decimals=ndigits)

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

        ``out``, ``initial`` and ``where`` are as for `numpy.prod`, and need a
        quantity with a numpy array as value.
        """
        if numpy_only := _given(out=out, initial=initial, where=where):
            return np.prod(
                self, axis=axis, dtype=dtype, keepdims=keepdims, **numpy_only
            )

        return super().prod(axis=axis, dtype=dtype, keepdims=keepdims)

    def cumsum(self, axis=None, dtype=None, out=None):
        """The cumulative sum along ``axis``, with the same unit.

        ``out`` is as for `numpy.cumsum`, and needs a quantity with a numpy array
        as value.
        """
        if out is not None:
            return np.cumsum(self, axis=axis, dtype=dtype, out=out)

        return super().cumsum(axis=axis, dtype=dtype)

    def cumprod(self, axis=None, dtype=None, out=None):
        """The cumulative product along ``axis``, for dimensionless quantities.

        ``out`` is as for `numpy.cumprod`, and needs a quantity with a numpy array
        as value.
        """
        if out is not None:
            return np.cumprod(self, axis=axis, dtype=dtype, out=out)

        return super().cumprod(axis=axis, dtype=dtype)

    def argmax(self, axis=None, out=None, *, keepdims=False):
        """The indices of the maximum along ``axis``, as a plain array.

        ``out`` is as for `numpy.argmax`, and needs a quantity with a numpy array
        as value.
        """
        if out is not None:
            return np.argmax(self, axis=axis, out=out, keepdims=keepdims)

        return super().argmax(axis=axis, keepdims=keepdims)

    def argmin(self, axis=None, out=None, *, keepdims=False):
        """The indices of the minimum along ``axis``, as a plain array.

        ``out`` is as for `numpy.argmin`, and needs a quantity with a numpy array
        as value.
        """
        if out is not None:
            return np.argmin(self, axis=axis, out=out, keepdims=keepdims)

        return super().argmin(axis=axis, keepdims=keepdims)

    def clip(self, min=None, max=None, out=None):
        """The quantity clipped to ``min`` and ``max``.

        ``out`` is as for `numpy.clip`, and needs a quantity with a numpy array
        as value.
        """
        if out is not None:
            return np.clip(self, min, max, out=out)

        return super().clip(min, max)

    def ediff1d(self, to_end=None, to_begin=None):
        """The differences between consecutive elements of the flattened quantity.

        ``to_end`` and ``to_begin`` are as for `numpy.ediff1d`, and need a
        quantity with a numpy array as value.
        """
        if numpy_only := _given(to_end=to_end, to_begin=to_begin):
            return np.ediff1d(self, **numpy_only)

        return super().ediff1d()

    def trace(self, offset=0, axis1=0, axis2=1, dtype=None, out=None):
        """The sum along the diagonal over ``axis1`` and ``axis2``, with the same unit.

        ``out`` is as for `numpy.trace`, and needs a quantity with a numpy array
        as value.
        """
        if out is not None:
            return np.trace(self, offset, axis1, axis2, dtype=dtype, out=out)

        return super().trace(offset, axis1, axis2, dtype=dtype)

    def dot(self, b, out=None):
        """The dot product with ``b``, as for numpy arrays.

        ``out`` is as for `numpy.dot`, and needs a quantity with a numpy array as
        value.
        """
        if out is not None:
            return np.dot(self, b, out=out)

        return super().dot(b)

    def take(self, indices, axis=None, *, mode="raise"):
        """The elements at ``indices`` along ``axis``, with the same unit.

        ``mode`` is as for `numpy.take`. Modes other than ``"raise"`` need a
        quantity with a numpy array as value.
        """
        if mode != "raise":
            return np.take(self, indices, axis=axis, mode=mode)

        return super().take(indices, axis=axis)

    def compress(self, condition, axis=None, out=None):
        """The elements where ``condition`` is true along ``axis``, with the same unit.

        ``out`` is as for `numpy.compress`, and needs a quantity with a numpy array
        as value.
        """
        if out is not None:
            return np.compress(condition, self, axis=axis, out=out)

        return super().compress(condition, axis=axis)
