"""First Numba CUDA kernel: add two arrays on the GPU.

Purpose: prove that the GPU toolchain works before writing the real
Smith-Waterman kernel. Requires an NVIDIA GPU and CUDA drivers, or run it on
Google Colab / Kaggle (free GPU).
"""
import numpy as np
from numba import cuda


@cuda.jit
def add_kernel(a, b, out):
    i = cuda.grid(1)              # global thread index
    if i < out.size:              # guard: more threads than elements
        out[i] = a[i] + b[i]


def gpu_add(a: np.ndarray, b: np.ndarray, threads_per_block: int = 128) -> np.ndarray:
    """Add two equal-length arrays on the GPU and return the result."""
    if a.shape != b.shape:
        raise ValueError("arrays must have the same shape")
    out = np.zeros_like(a)
    blocks = (a.size + threads_per_block - 1) // threads_per_block
    add_kernel[blocks, threads_per_block](a, b, out)   # Numba copies to and from the GPU
    return out


if __name__ == "__main__":
    if not cuda.is_available():
        raise SystemExit("No CUDA GPU found. Use Google Colab or Kaggle with a GPU runtime.")
    a = np.arange(1_000_000, dtype=np.int32)
    b = np.ones_like(a)
    result = gpu_add(a, b)
    print("GPU add correct:", bool(np.array_equal(result, a + b)))
