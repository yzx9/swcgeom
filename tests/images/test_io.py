# SPDX-FileCopyrightText: 2022 - 2025 Zexin Yuan <pypi@yzx9.xyz>
#
# SPDX-License-Identifier: Apache-2.0

"""Test image stack io."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from swcgeom.images.io import ImageStack, NDArrayImageStack, TeraflyImageStack


class TestImageStackABC:
    def test_abstract_methods(self):
        assert ImageStack.__abstractmethods__ == frozenset({"getitem"})
        assert "__getitem__" not in ImageStack.__abstractmethods__

    def test_cannot_instantiate_abstract_base(self):
        with pytest.raises(TypeError):
            ImageStack()  # type: ignore[abstract]

    def test_cannot_instantiate_incomplete_subclass(self):
        class IncompleteImageStack(ImageStack[np.float32]):
            pass

        with pytest.raises(TypeError):
            IncompleteImageStack()  # type: ignore[abstract]

    def test_custom_subclass_delegates_getitem_and_get_full(self):
        data = np.arange(2 * 3 * 4 * 1, dtype=np.float32).reshape(2, 3, 4, 1)
        recorded_keys: list[object] = []

        class CustomImageStack(ImageStack[np.float32]):
            def getitem(self, key):
                recorded_keys.append(key)
                return data[key]

        stack = CustomImageStack()

        assert stack[1, 2, 3, 0] == data[1, 2, 3, 0]
        assert recorded_keys[-1] == (1, 2, 3, 0)

        full = stack.get_full()
        assert recorded_keys[-1] == (
            slice(None),
            slice(None),
            slice(None),
            slice(None),
        )
        np.testing.assert_array_equal(full, data)


class TestNDArrayImageStack:
    def test_3d_auto_expand_and_indexing(self):
        raw = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
        expected = np.expand_dims(raw, -1)
        stack = NDArrayImageStack(raw)

        assert stack.shape == (3, 4, 5, 1)
        assert stack[1, 2, 3, 0] == expected[1, 2, 3, 0]
        np.testing.assert_array_equal(
            stack[0:2, 0:2, 0:2, :], expected[0:2, 0:2, 0:2, :]
        )
        np.testing.assert_array_equal(stack[0], expected[0])
        np.testing.assert_array_equal(
            stack[np.array([0, 1])], expected[np.array([0, 1])]
        )
        np.testing.assert_array_equal(
            stack.getitem((slice(0, 2), slice(0, 2), slice(0, 2), slice(None))),
            expected[0:2, 0:2, 0:2, :],
        )
        np.testing.assert_array_equal(stack.get_full(), expected)

    def test_4d_indexing(self):
        data = np.arange(3 * 4 * 5 * 2, dtype=np.float32).reshape(3, 4, 5, 2)
        stack = NDArrayImageStack(data)

        assert stack.shape == (3, 4, 5, 2)
        assert stack[2, 1, 4, 1] == data[2, 1, 4, 1]
        np.testing.assert_array_equal(stack[0:2, 0:2, 0:2, :], data[0:2, 0:2, 0:2, :])
        np.testing.assert_array_equal(stack[0], data[0])
        np.testing.assert_array_equal(stack[np.array([0, 1])], data[np.array([0, 1])])
        assert stack.getitem((2, 1, 4, 1)) == data[2, 1, 4, 1]
        np.testing.assert_array_equal(stack.get_full(), data)


class TestTeraflyImageStackDelegation:
    def _make_terafly(self) -> TeraflyImageStack[np.float32]:
        t = TeraflyImageStack.__new__(TeraflyImageStack)
        t.res = [(64, 64, 64)]
        t.dtype = np.float32
        return t

    def test_scalar_delegation(self):
        t = self._make_terafly()
        t.get_patch = MagicMock(return_value=np.array(7.0))

        assert t[0, 0, 0, 0] == 7.0
        t.get_patch.assert_called_once()

    def test_slice_delegation(self):
        t = self._make_terafly()
        t.get_patch = MagicMock(return_value=np.zeros((2, 2, 2, 1), dtype=np.float32))

        patch = t[0:2, 0:2, 0:2, :]
        assert patch.shape == (2, 2, 2, 1)
        t.get_patch.assert_called_once()

    def test_non_tuple_key_raises_index_error(self):
        t = self._make_terafly()

        with pytest.raises(IndexError):
            _ = t[0]

    def test_invalid_channel_raises_value_error(self):
        t = self._make_terafly()

        with pytest.raises(ValueError):
            _ = t[0:2, 0:2, 0:2, 1]
