# GPU Run Evidence & `batch_size` Benchmark

> **Environment note:** Executed on a real local CUDA GPU (**NVIDIA GeForce RTX 5060 Laptop GPU**, 8,151 MiB VRAM, Driver `621.47`, CUDA UMD `13.5`, Python `3.12.10`, `numba-cuda 0.30.4`, `cuda-toolkit 12.9.2.0`, `numpy 2.3.5`) on branch `feature/gpu-run-evidence` (branched from `origin/feature/week2-gpu-kernel`).

---

## 1. Test Suite Output (`pytest -v`)

All 32 tests—including `tests/test_gpu_vs_baseline.py`, `tests/test_gpu_hello.py`, `tests/test_smith_waterman.py`, `tests/test_fasta_reader.py`, and `tests/test_bwt_prototype.py`—passed on the GPU:

```text
> venv\Scripts\pytest.exe -v
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0 -- E:\genomic-aligner\venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: E:\genomic-aligner
configfile: pytest.ini
testpaths: tests
plugins: platformdirs-4.14.10
collecting ... collected 32 items

tests/test_bwt_prototype.py::test_suffix_array_banana PASSED             [  3%]
tests/test_bwt_prototype.py::test_bwt_banana PASSED                      [  6%]
tests/test_bwt_prototype.py::test_inverse_bwt_roundtrip PASSED           [  9%]
tests/test_bwt_prototype.py::test_sentinel_not_allowed_in_text PASSED    [ 12%]
tests/test_bwt_prototype.py::test_fm_index_matches_naive_search PASSED   [ 15%]
tests/test_bwt_prototype.py::test_missing_pattern_and_unknown_character PASSED [ 18%]
tests/test_bwt_prototype.py::test_candidates_contain_true_position_despite_errors PASSED [ 21%]
tests/test_fasta_reader.py::test_iter_fasta_records PASSED               [ 25%]
tests/test_fasta_reader.py::test_chunks_reconstruct_file_and_keep_records_whole PASSED [ 28%]
tests/test_fasta_reader.py::test_empty_file PASSED                       [ 31%]
tests/test_fasta_reader.py::test_invalid_chunk_size PASSED               [ 34%]
tests/test_fasta_reader.py::test_iter_fastq PASSED                       [ 37%]
tests/test_fasta_reader.py::test_fastq_length_mismatch PASSED            [ 40%]
tests/test_gpu_hello.py::test_gpu_add_matches_numpy PASSED               [ 43%]
tests/test_gpu_hello.py::test_gpu_add_shape_mismatch PASSED              [ 46%]
tests/test_gpu_vs_baseline.py::test_gpu_matches_baseline_on_random_pairs PASSED [ 50%]
tests/test_gpu_vs_baseline.py::test_gpu_matches_baseline_on_mutated_reads PASSED [ 53%]
tests/test_gpu_vs_baseline.py::test_edge_cases PASSED                    [ 56%]
tests/test_gpu_vs_baseline.py::test_buffers_are_reused_across_batches PASSED [ 59%]
tests/test_gpu_vs_baseline.py::test_length_and_input_validation PASSED   [ 62%]
tests/test_smith_waterman.py::test_identical_sequences PASSED            [ 65%]
tests/test_smith_waterman.py::test_no_similarity_gives_zero PASSED       [ 68%]
tests/test_smith_waterman.py::test_local_alignment_finds_embedded_match PASSED [ 71%]
tests/test_smith_waterman.py::test_mismatch_is_penalised PASSED          [ 75%]
tests/test_smith_waterman.py::test_gap_in_alignment PASSED               [ 78%]
tests/test_smith_waterman.py::test_case_insensitive PASSED               [ 81%]
tests/test_smith_waterman.py::test_empty_input PASSED                    [ 84%]
tests/test_smith_waterman.py::test_symmetry_of_score PASSED              [ 87%]
tests/test_smith_waterman.py::test_hand_checked_example PASSED           [ 90%]
tests/test_smith_waterman.py::test_simulated_read_back_to_phix PASSED    [ 93%]
tests/test_smith_waterman.py::test_read_with_one_mutation_still_finds_position PASSED [ 96%]
tests/test_smith_waterman.py::test_long_read_with_gap PASSED             [100%]

======================= 32 passed, 7 warnings in 2.59s ========================
```

---

## 2. Default Benchmark Output (`benchmarks/bench_gpu_vs_cpu.py`)

```text
> venv\Scripts\python.exe benchmarks\bench_gpu_vs_cpu.py --pairs 20000 --length 100
GPU : 20000 pairs in 0.110s  (181,821 pairs/s)
CPU : 200 pairs in 0.869s  (230.3 pairs/s)
Speed-up: 790x
Accuracy: GPU == CPU on checked pairs: True
```

---

## 3. `batch_size` Sweep (20,000 pairs, sequence length 100)

Measured after JIT warm-up using the 3-run median wall time of `GpuAligner(batch_size=...).score_pairs(A, B)` (including host encoding, H2D/D2H async copies, kernel execution, and synchronization):

| `batch_size` | Batches for 20,000 pairs | Median Time (s) | Throughput (pairs/s) | Speed-up vs `1024` | Accuracy (`GPU == CPU`) |
|---:|---:|---:|---:|---:|:---:|
| 128 | 157 | 0.4867 | 41,090 | 0.21x | True |
| 256 | 79 | 0.2711 | 73,782 | 0.38x | True |
| 512 | 40 | 0.1586 | 126,076 | 0.65x | True |
| 1024 (default) | 20 | 0.1028 | 194,585 | 1.00x | True |
| 2048 | 10 | 0.0740 | 270,353 | 1.39x | True |
| 4096 | 5 | 0.0631 | 316,762 | 1.63x | True |
| 8192 | 3 | 0.0569 | 351,193 | 1.80x | True |
| 16384 | 2 | 0.0536 | 373,416 | 1.92x | True |
| **20000** | **1** | **0.0485** | **412,230** | **2.12x** | **True** |

### Which `batch_size` is fastest and why?
- **`batch_size=20000` is fastest overall** on this 20,000-pair benchmark (**0.0485 s**, **412,230 pairs/s**—over **2.1x faster** than the default `1024`), because all pairs execute in a single CUDA launch with full SM occupancy and minimal Python/stream-sync overhead.
- For general streaming workloads where the total pair count is unknown or much larger than 20,000, **`4096`–`8192`** is a strong practical sweet spot: `8192` reaches **351,193 pairs/s** (1.80x faster than `1024`) while keeping pinned + device buffers compact (~4 MB for `A` and `B` combined).
- Smaller batches (`128`–`512`) under-utilize the GPU (`Grid size 1..4` low-occupancy warnings) and pay repeated `stream.synchronize()` and kernel-launch overhead per batch.

---

## 4. Real-GPU Fixes Applied During Testing (`python/gpu/sw_gpu.py`)

Running `origin/feature/week2-gpu-kernel` on real CUDA hardware uncovered two bugs that were fixed on this branch:
1. **Compile-time `cuda.local.array` shape:** `cuda.local.array(MAX_LEN + 1, int32)` raised `numba.core.errors.TypingError` (`array(int64, class(int32))`) because `MAX_LEN + 1` inside `@cuda.jit` was typed as runtime `int64` rather than a constant literal. Fixed by defining `ROW_SIZE = MAX_LEN + 1` at module scope.
2. **Partial-batch out-of-bounds read/write (`CUDA_ERROR_ILLEGAL_ADDRESS`):** `sw_kernel` checked `k >= out.size` (buffer capacity `batch_size`) instead of the active pair count `n`. Because `h_alen` / `h_blen` are uninitialized `cuda.pinned_array` buffers, inactive threads `k >= n` read garbage lengths and wrote past `ROW_SIZE` in `prev`/`cur`. Fixed by passing `count = n` into `sw_kernel` (`if k >= count: return`) and guarding `n == 0`.
