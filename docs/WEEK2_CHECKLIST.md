# Week 2 Mid-Project Review: Evidence Checklist

| Review item | Evidence in this repo | How to show it |
|---|---|---|
| Terabyte-scale ingestion without memory overflow | `python/ingest/fasta_reader.py`, `scripts/memory_check.py` | `python scripts/memory_check.py --size-mb 600` (peak Python memory stays about 57 MB for a 100 MB and a 600 MB file) |
| GPU kernels compiled and executing | `python/gpu/sw_gpu.py` | Run on a GPU (see Colab steps below) and show `pytest` output and the benchmark |
| GPU output matches baseline exactly | `tests/test_gpu_vs_baseline.py` | `pytest tests/test_gpu_vs_baseline.py -v` (needs a GPU, otherwise tests skip) |
| Memory pooling and zero-copy transfers | `GpuAligner` buffers (pinned host memory, device buffers allocated once, async copies on a stream) | Point to `__init__` in `GpuAligner` and the `test_buffers_are_reused_across_batches` test |
| Branch rules and review cycles | README team rules, pull requests #2 and #3 and the review comments | Show the closed pull requests with approvals |

## Setup for the new files
```
pip install psutil
```
Also add `psutil>=5.9` as a new line in `requirements.txt`.

## Run the GPU part on Google Colab (free GPU)
1. Open colab.research.google.com, choose **Runtime > Change runtime type > T4 GPU**.
2. Run each of these in its own cell:
```
!git clone https://github.com/cheta2807/genomic-aligner.git
%cd genomic-aligner
!git checkout develop
!pip install -q numba numpy pytest psutil
!python -m pytest -q
!python benchmarks/bench_gpu_vs_cpu.py --pairs 20000 --length 100
```
3. Screenshot the output (tests passing, speed-up, "Accuracy: GPU == CPU ... True") and save it in `docs/` as evidence.

## Honest notes (say these in the review)
- Each GPU thread aligns one read against one window and returns the best **score**. Alignment traceback (the aligned strings) still comes from the CPU baseline. Moving traceback to the GPU is a possible Week 3 improvement.
- `MAX_LEN` is 256 bases per sequence, which covers short reads and reference windows.
- Speed-up numbers must come from a real GPU run. The CUDA simulator is for testing correctness only and is slower than the CPU.
