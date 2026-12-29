"""GPU Smith-Waterman (Numba CUDA) with reusable memory buffers.

One thread aligns one (a, b) pair and computes the best local alignment score
with two rolling rows, so memory per thread is small. Results must be
IDENTICAL to ``baseline.smith_waterman_score``; the tests check this.

Memory handling (Week 2 requirement):
  * Device and pinned host buffers are allocated ONCE in ``GpuAligner`` and
    reused for every batch (a simple memory pool), so there is no repeated
    allocation cost.
  * Pinned (page-locked) host memory plus asynchronous copies on a CUDA stream
    speed up CPU <-> GPU transfers and reduce the PCIe bottleneck.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
from numba import cuda, int32

from baseline import GAP, MATCH, MISMATCH

MAX_LEN = 256            # maximum sequence length handled per pair
ROW_SIZE = MAX_LEN + 1   # module-level literal required by cuda.local.array


@cuda.jit
def sw_kernel(A, alen, B, blen, out, count, match, mismatch, gap):
    k = cuda.grid(1)
    if k >= count:
        return
    prev = cuda.local.array(ROW_SIZE, int32)
    cur = cuda.local.array(ROW_SIZE, int32)
    m = alen[k]
    n = blen[k]
    for j in range(n + 1):
        prev[j] = 0
    best = 0
    for i in range(1, m + 1):
        cur[0] = 0
        ai = A[k, i - 1]
        for j in range(1, n + 1):
            s = match if ai == B[k, j - 1] else mismatch
            v = prev[j - 1] + s
            up = prev[j] + gap
            left = cur[j - 1] + gap
            if up > v:
                v = up
            if left > v:
                v = left
            if v < 0:
                v = 0
            cur[j] = v
            if v > best:
                best = v
        for j in range(n + 1):
            prev[j] = cur[j]
    out[k] = best


def _encode(seqs: Sequence[str], rows: np.ndarray, lens: np.ndarray) -> None:
    """Write sequences into a preallocated 2-D byte array (exact character equality)."""
    rows[: len(seqs)] = 0
    for k, s in enumerate(seqs):
        if len(s) > MAX_LEN:
            raise ValueError(f"sequence longer than MAX_LEN={MAX_LEN}")
        data = np.frombuffer(s.upper().encode("ascii"), dtype=np.uint8)
        rows[k, : len(data)] = data
        lens[k] = len(data)


class GpuAligner:
    """Batch aligner that owns a reusable pool of pinned and device buffers."""

    def __init__(self, batch_size: int = 1024, threads_per_block: int = 128,
                 match: int = MATCH, mismatch: int = MISMATCH, gap: int = GAP):
        self.batch_size = batch_size
        self.tpb = threads_per_block
        self.scoring = (match, mismatch, gap)
        self.stream = cuda.stream()
        shape = (batch_size, MAX_LEN)
        # pinned host buffers (zero-copy friendly, allocated once)
        self.h_A = cuda.pinned_array(shape, dtype=np.uint8)
        self.h_B = cuda.pinned_array(shape, dtype=np.uint8)
        self.h_alen = cuda.pinned_array(batch_size, dtype=np.int32)
        self.h_blen = cuda.pinned_array(batch_size, dtype=np.int32)
        self.h_out = cuda.pinned_array(batch_size, dtype=np.int32)
        # device buffers (allocated once, reused for every batch)
        self.d_A = cuda.device_array(shape, dtype=np.uint8)
        self.d_B = cuda.device_array(shape, dtype=np.uint8)
        self.d_alen = cuda.device_array(batch_size, dtype=np.int32)
        self.d_blen = cuda.device_array(batch_size, dtype=np.int32)
        self.d_out = cuda.device_array(batch_size, dtype=np.int32)

    def _run_batch(self, a_seqs: Sequence[str], b_seqs: Sequence[str]) -> List[int]:
        n = len(a_seqs)
        if n == 0:
            return []
        _encode(a_seqs, self.h_A, self.h_alen)
        _encode(b_seqs, self.h_B, self.h_blen)
        st = self.stream
        self.d_A.copy_to_device(self.h_A, stream=st)
        self.d_B.copy_to_device(self.h_B, stream=st)
        self.d_alen.copy_to_device(self.h_alen, stream=st)
        self.d_blen.copy_to_device(self.h_blen, stream=st)
        blocks = (n + self.tpb - 1) // self.tpb
        match, mismatch, gap = self.scoring
        sw_kernel[blocks, self.tpb, st](self.d_A, self.d_alen, self.d_B, self.d_blen,
                                        self.d_out, n, match, mismatch, gap)
        self.d_out.copy_to_host(self.h_out, stream=st)
        st.synchronize()
        return [int(x) for x in self.h_out[:n]]

    def score_pairs(self, a_seqs: Sequence[str], b_seqs: Sequence[str]) -> List[int]:
        """Best local alignment score for each pair (a_seqs[i], b_seqs[i])."""
        if len(a_seqs) != len(b_seqs):
            raise ValueError("a_seqs and b_seqs must have the same length")
        scores: List[int] = []
        for s in range(0, len(a_seqs), self.batch_size):
            scores.extend(self._run_batch(a_seqs[s:s + self.batch_size],
                                          b_seqs[s:s + self.batch_size]))
        return scores
