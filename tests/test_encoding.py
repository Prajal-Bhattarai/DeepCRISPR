import numpy as np
import pytest

from src.data.encoding import decode, encode_batch, one_hot_encode


def test_one_hot_shape_and_values():
    x = one_hot_encode("ACGT")
    assert x.shape == (4, 4)
    assert np.array_equal(x, np.eye(4, dtype=np.float32))


def test_roundtrip_and_rows_sum_to_one():
    s = "GATTACAGATTACAGATTACAGG"
    x = one_hot_encode(s)
    assert decode(x) == s and np.all(x.sum(axis=1) == 1)


def test_invalid_base_raises():
    with pytest.raises(ValueError):
        one_hot_encode("ACGN")


def test_batch_requires_equal_length():
    assert encode_batch(["ACG", "TTT"]).shape == (2, 3, 4)
    with pytest.raises(ValueError):
        encode_batch(["ACG", "TT"])
