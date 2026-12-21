# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Test the propagation of info on Quantity during operations."""

import copy

import numpy as np
import pytest

from astropy import units as u


def assert_info_equal(a, b, ignore=set()):
    a_info = a.info
    b_info = b.info
    for attr in (a_info.attr_names | b_info.attr_names) - ignore:
        if attr == "unit":
            assert a_info.unit.is_equivalent(b_info.unit)
        else:
            assert getattr(a_info, attr, None) == getattr(b_info, attr, None)


def assert_no_info(a):
    __tracebackhide__ = True
    assert "info" not in a.__dict__


class TestQuantityInfo:
    @pytest.fixture
    def q(self, xp):
        q = u.Quantity(xp.arange(1.0, 5.0), "m/s")
        q.info.name = "v"
        q.info.description = "air speed of a african swallow"
        return q

    def test_copy(self, q):
        q_copy1 = q.copy()
        assert_info_equal(q_copy1, q)
        q_copy2 = copy.copy(q)
        assert_info_equal(q_copy2, q)
        q_copy3 = copy.deepcopy(q)
        assert_info_equal(q_copy3, q)

    def test_slice(self, q, xp):
        q_slice = q[1:3]
        assert_info_equal(q_slice, q)
        q_take = q.take(xp.asarray([0, 1]))
        assert_info_equal(q_take, q)

    def test_item(self, q):
        # Scalars do not get info set (like for Column); TODO: is this OK?
        q1 = q[1]
        assert_no_info(q1)
        q_item = q.item(1)
        assert_no_info(q_item)

    def test_iter(self, q):
        # Scalars do not get info set.
        for element in q:
            assert_no_info(element)
        for element in iter(q):
            assert_no_info(element)

    def test_change_to_equivalent_unit(self, q):
        q1 = q.to(u.km / u.hr)
        assert_info_equal(q1, q)
        q2 = q.si
        assert_info_equal(q2, q)
        q3 = q.cgs
        assert_info_equal(q3, q)
        q4 = q.decompose()
        assert_info_equal(q4, q)

    def test_reshape(self, q):
        q1 = q.reshape(-1, 1, 2)
        assert_info_equal(q1, q)
        q2 = q1.squeeze()
        assert_info_equal(q2, q)

    def test_insert(self, q):
        q1 = q.copy()
        q1.insert(1, 1 * u.cm / u.hr)
        assert_info_equal(q1, q)

    def test_unary_op(self, q):
        assert_no_info(-q)

    def test_binary_op(self, q):
        assert_no_info(q + q)

    def test_unit_change(self, q):
        assert_no_info(q * u.s)
        assert_no_info(u.s / q)

    def test_augmented_unit_change(self, q):
        # A new unit gives a new quantity, as for other computations.
        q *= u.s
        assert_no_info(q)

    def test_inplace_info_name_change(self, q):
        # see https://github.com/astropy/astropy/issues/17449

        q.info.name = "test"
        assert q.info.name == "test"

        q.info.name = None
        assert q.info.name is None

        with pytest.raises(
            TypeError, match="Expected a str value, got 2.3 with type float"
        ):
            q.info.name = 2.3


@pytest.mark.numpy_compat
class TestStructuredQuantity:
    @classmethod
    def setup_class(cls):
        value = np.array([(1.0, 2.0), (3.0, 4.0)], dtype=[("p", "f8"), ("v", "f8")])
        cls.q = u.Quantity(value, "m, m/s")
        cls.q.info.name = "pv"
        cls.q.info.description = "Location and speed"

    def test_keying(self):
        q_p = self.q["p"]
        assert_no_info(q_p)

    def test_slicing(self):
        q = self.q[:1]
        assert_info_equal(q, self.q)

    def test_item(self):
        # Scalars do not get info set.
        q = self.q[1]
        assert_no_info(q)


class TestQuantitySubclass:
    """Regression test for gh-14514: results should copy subclass attributes.

    But info should be propagated only for slicing, etc.
    """

    @classmethod
    def setup_class(cls):
        class MyQuantity(u.Quantity):
            def _copy_metadata(self, source):
                super()._copy_metadata(source)
                if hasattr(source, "swallow"):
                    self.swallow = source.swallow

        cls.my_q = MyQuantity([10.0, 20.0], u.m / u.s)
        cls.my_q.swallow = "African"
        cls.my_q_w_info = cls.my_q.copy()
        cls.my_q_w_info.info.name = "swallow"

    def test_setup(self):
        assert_no_info(self.my_q)
        assert self.my_q_w_info.swallow == self.my_q.swallow
        assert self.my_q_w_info.info.name == "swallow"

    def test_slice(self):
        slc1 = self.my_q[:1]
        assert slc1.swallow == self.my_q.swallow
        assert_no_info(slc1)
        slc2 = self.my_q_w_info[1:]
        assert slc2.swallow == self.my_q.swallow
        assert_info_equal(slc2, self.my_q_w_info)

    def test_op(self):
        square1 = self.my_q**2
        assert square1.swallow == self.my_q.swallow
        assert_no_info(square1)
        square2 = self.my_q_w_info**2
        assert square2.swallow == self.my_q.swallow
        assert_no_info(square2)
