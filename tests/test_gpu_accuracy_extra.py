"""GPU accuracy extra tests for Week 2 - Revati"""
import pytest

try:
    from numba import cuda
    HAS_CUDA = cuda.is_available()
    from gpu.sw_gpu import GpuAligner
except Exception:
    HAS_CUDA = False
    GpuAligner = None

from baseline import smith_waterman_score

pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="No CUDA GPU available")
def test_lowercase_sequences():
    """GPU score must equal baseline for lowercase letters"""
    a = ["acgt", "ttaa"]
    b = ["acgt", "aatt"]
    g = GpuAligner(batch_size=4, threads_per_block=4)
    gpu_scores = g.score_pairs(a, b)
    baseline_scores = [smith_waterman_score(x, y) for x, y in zip(a, b)]
    assert gpu_scores == baseline_scores

def test_N_characters():
    """GPU score must equal baseline for N characters"""
    a = ["NNNN", "ACGTNNNN"]
    b = ["NNNN", "NNNNACGT"]
    g = GpuAligner(batch_size=4, threads_per_block=4)
    gpu_scores = g.score_pairs(a, b)
    baseline_scores = [smith_waterman_score(x, y) for x, y in zip(a, b)]
    assert gpu_scores == baseline_scores

def test_empty_sequence():
    """GPU score must equal baseline for empty sequence"""
    a = ["", "ACGT"]
    b = ["ACGT", ""]
    g = GpuAligner(batch_size=4, threads_per_block=4)
    gpu_scores = g.score_pairs(a, b)
    baseline_scores = [smith_waterman_score(x, y) for x, y in zip(a, b)]
    assert gpu_scores == baseline_scores

def test_max_length_256():
    """GPU score must equal baseline for max length 256"""
    a = ["A" * 256]
    b = ["A" * 256]
    g = GpuAligner(batch_size=4, threads_per_block=4)
    gpu_scores = g.score_pairs(a, b)
    baseline_scores = [smith_waterman_score(x, y) for x, y in zip(a, b)]
    assert gpu_scores == baseline_scores

def test_simulated_phix_reads():
    """GPU score must equal baseline for simulated phiX reads"""
    a = ["ATGCGATCGATCGATCGATC", "GCTAGCTAGCTAGCTAGCTA"]
    b = ["ATGCGATCGATCGATCGATC", "TAGCTAGCTAGCTAGCTAGC"]
    g = GpuAligner(batch_size=4, threads_per_block=4)
    gpu_scores = g.score_pairs(a, b)
    baseline_scores = [smith_waterman_score(x, y) for x, y in zip(a, b)]
    assert gpu_scores == baseline_scores