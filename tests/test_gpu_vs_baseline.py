"""GPU scores must equal the pure-Python baseline exactly (Week 2 accuracy check)."""
import random

import pytest
from numba import cuda

from baseline import smith_waterman_score

pytestmark = pytest.mark.skipif(not cuda.is_available(), reason="No CUDA GPU available")


def _random_seq(n):
    return "".join(random.choice("ACGT") for _ in range(n))


def _pairs(count, seed=11, max_len=60):
    random.seed(seed)
    a = [_random_seq(random.randint(1, max_len)) for _ in range(count)]
    b = [_random_seq(random.randint(1, max_len)) for _ in range(count)]
    return a, b


def test_gpu_matches_baseline_on_random_pairs():
    from gpu.sw_gpu import GpuAligner
    a, b = _pairs(40)
    gpu_scores = GpuAligner(batch_size=16, threads_per_block=8).score_pairs(a, b)
    assert gpu_scores == [smith_waterman_score(x, y) for x, y in zip(a, b)]


def test_gpu_matches_baseline_on_mutated_reads():
    from gpu.sw_gpu import GpuAligner
    random.seed(5)
    genome = _random_seq(400)
    reads, windows = [], []
    for _ in range(20):
        start = random.randint(0, 300)
        read = list(genome[start:start + 50])
        read[random.randrange(50)] = random.choice("ACGT")
        reads.append("".join(read))
        windows.append(genome[max(0, start - 10):start + 60])
    gpu_scores = GpuAligner(batch_size=8, threads_per_block=8).score_pairs(reads, windows)
    assert gpu_scores == [smith_waterman_score(r, w) for r, w in zip(reads, windows)]


def test_edge_cases():
    from gpu.sw_gpu import GpuAligner
    g = GpuAligner(batch_size=4, threads_per_block=4)
    assert g.score_pairs(["ACGT", "AAAA", "acgt"], ["ACGT", "TTTT", "ACGT"]) == [8, 0, 8]


def test_buffers_are_reused_across_batches():
    from gpu.sw_gpu import GpuAligner
    g = GpuAligner(batch_size=4, threads_per_block=4)
    before = (id(g.d_A), id(g.h_A))
    g.score_pairs(["ACGT"] * 10, ["ACGT"] * 10)          # 3 batches
    assert (id(g.d_A), id(g.h_A)) == before


def test_length_and_input_validation():
    from gpu.sw_gpu import GpuAligner
    g = GpuAligner(batch_size=2, threads_per_block=2)
    with pytest.raises(ValueError):
        g.score_pairs(["A" * 300], ["A"])
    with pytest.raises(ValueError):
        g.score_pairs(["A"], [])
