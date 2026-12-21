# Smith-Waterman GPU Design Note

## 1. Reference Baseline and Goal

The ground-truth implementation in `python/baseline/smith_waterman.py` computes local alignment scores with a linear gap penalty:

- `MATCH = +2`
- `MISMATCH = -1`
- `GAP = -2`

For every cell $(i, j)$ in the scoring matrix $H$ (`int32`), the recurrence is:

$$H[i, j] = \max\bigl(0,\; H[i - 1, j - 1] + s(a_i, b_j),\; H[i - 1, j] + \text{GAP},\; H[i, j - 1] + \text{GAP}\bigr)$$

For Week 2, the GPU kernel only needs to match `smith_waterman_score(a, b)`—returning the maximum score in $H$ (and optionally its $(i, j)$ end coordinates). Full CIGAR/string traceback (`smith_waterman`) can stay on the CPU and run only on top-scoring candidate hits.

---

## 2. The Dependency Challenge

Unlike `add_kernel` in `python/gpu/hello_kernel.py`, where every element `out[i] = a[i] + b[i]` is independent, Smith-Waterman has strict data dependencies:

```
H[i-1, j-1]  -->  H[i-1, j]
     |                 |
     v                 v
H[i,   j-1]  -->  H[i,   j]
```

Each cell `H[i, j]` depends on its **top-left**, **top**, and **left** neighbors, so we cannot compute all $(m \times n)$ cells simultaneously without synchronization.

---

## 3. Parallelism Strategy on CUDA

There are two complementary ways to parallelize Smith-Waterman on a GPU:

### A. Inter-Sequence Parallelism (Primary Approach for Short Reads)
In our pipeline we align thousands of short reads (e.g., 5,000 reads of length 100 bp) against candidate reference windows:
- **1 GPU thread = 1 `(read, candidate_window)` alignment.**
- Each thread loops over its own $m \times n$ DP table independently with **zero cross-thread synchronization**.
- Because we run thousands of alignments per batch, thousands of CUDA threads stay busy simultaneously.

### B. Intra-Sequence / Wavefront Parallelism (For Long Sequences)
Cells along the same anti-diagonal ($i + j = k$) have no dependencies on one another:
- A thread block can compute an entire anti-diagonal in parallel using **shared memory** and `cuda.syncthreads()` between diagonals.
- Useful if we later align much longer reads or full genomes where batch size alone does not saturate the GPU.

---

## 4. Memory Layout & Optimization Plan

1. **Integer encoding on host (no strings on GPU):**
   Numba `@cuda.jit` kernels cannot operate on Python `str`. Before transfer, encode bases on CPU as `uint8` (`A=0, C=1, G=2, T=3, N=4`) into contiguous NumPy arrays:
   - `reads`: shape `(N, read_len)`, dtype `uint8`
   - `refs`: shape `(N, window_len)` (or a single shared reference array + `(N,)` start offsets), dtype `uint8`

2. **Rolling 1D row instead of full 2D matrix:**
   Since the kernel only needs $\max(H)$, we do not need to store the entire $(m + 1) \times (n + 1)$ matrix. Keeping just a **1D row of length `read_len + 1`** (plus one scalar `prev_diag`) reduces memory per alignment from $O(m \cdot n)$ to $O(\min(m, n))$—small enough to live in thread-local registers or shared memory (`cuda.local.array` / `cuda.shared.array`).

3. **Explicit GPU transfers and batching:**
   `hello_kernel.py` passes host NumPy arrays directly, which makes Numba allocate and copy on every call. For Smith-Waterman, we will batch reads and use `cuda.to_device` / `cuda.device_array` (and pinned host memory / CUDA streams later) to overlap I/O and GPU compute.

---

## 5. Correctness & Testing Plan

- Every GPU batch kernel must produce `int32` scores that match `python/baseline/smith_waterman.py` (`smith_waterman_score`) **bit-for-bit**:
  - Test edge cases: empty/short matches, all mismatches (score `0`), gaps, `'N'` bases, and case-normalized sequences.
  - Test against simulated reads from `data/raw/phix.fasta` (`data/raw/reads.fastq`) using the shared `+2 / -1 / -2` scoring scheme.
