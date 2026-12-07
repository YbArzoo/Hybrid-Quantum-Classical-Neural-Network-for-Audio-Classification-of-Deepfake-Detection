import numpy as np
import pytest

from hqcnn.data import SPLITS, load

# dev is added once Phase 2 has extracted it
AVAILABLE = [k for k in SPLITS if k != "dev"]


@pytest.mark.parametrize("name", AVAILABLE)
def test_split_loads_with_expected_counts(name):
    X, y, _ = load(name)  # load() asserts shape, label counts and eval alignment itself
    assert X.dtype == np.float32 and len(X) == len(y) == SPLITS[name][1]


def test_ids_are_from_the_right_partition():
    _, _, tr = load("train")
    _, _, ev = load("eval")
    assert all(i.startswith("LA_T_") for i in tr)
    assert all(i.startswith("LA_E_") for i in ev)


def test_unknown_split_raises():
    with pytest.raises(KeyError):
        load("nope")
