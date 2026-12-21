import numpy as np
import pytest
from numba import cuda

from gpu.hello_kernel import gpu_add

pytestmark = pytest.mark.skipif(not cuda.is_available(), reason="No CUDA GPU available")


def test_gpu_add_matches_numpy():
    a = np.arange(1000, dtype=np.int32)
    b = np.full(1000, 5, dtype=np.int32)
    assert np.array_equal(gpu_add(a, b), a + b)


def test_gpu_add_shape_mismatch():
    with pytest.raises(ValueError):
        gpu_add(np.zeros(3, dtype=np.int32), np.zeros(4, dtype=np.int32))
