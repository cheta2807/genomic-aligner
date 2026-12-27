# CUDA Hello Kernel Run Log

Executed locally on branch `feature/cuda-hello-kernel` with an NVIDIA GeForce RTX 5060 Laptop GPU (Compute Capability 12.0), Python 3.12.10, `numba-cuda` 0.30.4, `cuda-toolkit` 12.9.2.0, and `numpy` 2.3.5.

## 1. GPU Check (`nvidia-smi`)

```text
Mon Dec 14 19:11:26 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                  Driver-Model | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 5060 ...  WDDM  |   00000000:02:00.0 Off |                  N/A |
| N/A   49C    P0             13W /   95W |       0MiB /   8151MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

## 2. Run `python/gpu/hello_kernel.py`

```text
> venv\Scripts\python.exe python\gpu\hello_kernel.py
E:\genomic-aligner\venv\Lib\site-packages\numba_cuda\numba\cuda\cudadrv\devicearray.py:1097: NumbaPerformanceWarning: Host array used in CUDA kernel will incur copy overhead to/from device.
  warn(NumbaPerformanceWarning(msg))
GPU add correct: True
```

## 3. Run `pytest -v`

```text
> venv\Scripts\pytest.exe -v
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0 -- E:\genomic-aligner\venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: E:\genomic-aligner
configfile: pytest.ini
testpaths: tests
plugins: platformdirs-4.14.10
collecting ... collected 17 items

tests/test_fasta_reader.py::test_iter_fasta_records PASSED               [  5%]
tests/test_fasta_reader.py::test_chunks_reconstruct_file_and_keep_records_whole PASSED [ 11%]
tests/test_fasta_reader.py::test_empty_file PASSED                       [ 17%]
tests/test_fasta_reader.py::test_invalid_chunk_size PASSED               [ 23%]
tests/test_fasta_reader.py::test_iter_fastq PASSED                       [ 29%]
tests/test_fasta_reader.py::test_fastq_length_mismatch PASSED            [ 35%]
tests/test_gpu_hello.py::test_gpu_add_matches_numpy PASSED               [ 41%]
tests/test_gpu_hello.py::test_gpu_add_shape_mismatch PASSED              [ 47%]
tests/test_smith_waterman.py::test_identical_sequences PASSED            [ 52%]
tests/test_smith_waterman.py::test_no_similarity_gives_zero PASSED       [ 58%]
tests/test_smith_waterman.py::test_local_alignment_finds_embedded_match PASSED [ 64%]
tests/test_smith_waterman.py::test_mismatch_is_penalised PASSED          [ 70%]
tests/test_smith_waterman.py::test_gap_in_alignment PASSED               [ 76%]
tests/test_smith_waterman.py::test_case_insensitive PASSED               [ 82%]
tests/test_smith_waterman.py::test_empty_input PASSED                    [ 88%]
tests/test_smith_waterman.py::test_symmetry_of_score PASSED              [ 94%]
tests/test_smith_waterman.py::test_hand_checked_example PASSED           [100%]

============================== warnings summary ===============================
tests/test_gpu_hello.py::test_gpu_add_matches_numpy
  E:\genomic-aligner\venv\Lib\site-packages\numba_cuda\numba\cuda\dispatcher.py:748: NumbaPerformanceWarning: Grid size 8 will likely result in GPU under-utilization due to low occupancy.
    warn(errors.NumbaPerformanceWarning(msg))

tests/test_gpu_hello.py::test_gpu_add_matches_numpy
  E:\genomic-aligner\venv\Lib\site-packages\numba_cuda\numba\cuda\cudadrv\devicearray.py:1097: NumbaPerformanceWarning: Host array used in CUDA kernel will incur copy overhead to/from device.
    warn(NumbaPerformanceWarning(msg))

======================= 17 passed, 2 warnings in 2.22s ========================
```
