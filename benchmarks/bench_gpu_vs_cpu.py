"""Compare CPU baseline and GPU speed and accuracy.

Run on a machine with an NVIDIA GPU (or Google Colab / Kaggle GPU runtime):
    python benchmarks/bench_gpu_vs_cpu.py --pairs 2000 --length 100
"""
import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from baseline import smith_waterman_score  # noqa: E402
from gpu.sw_gpu import GpuAligner  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", type=int, default=2000)
    p.add_argument("--length", type=int, default=100)
    p.add_argument("--cpu-pairs", type=int, default=200, help="pairs scored on CPU (slow)")
    a = p.parse_args()

    random.seed(1)
    rnd = lambda n: "".join(random.choice("ACGT") for _ in range(n))
    A = [rnd(a.length) for _ in range(a.pairs)]
    B = [rnd(a.length) for _ in range(a.pairs)]

    aligner = GpuAligner(batch_size=1024)
    aligner.score_pairs(A[:8], B[:8])                     # warm-up (JIT compile)
    t = time.perf_counter()
    gpu = aligner.score_pairs(A, B)
    gpu_t = time.perf_counter() - t

    n = min(a.cpu_pairs, a.pairs)
    t = time.perf_counter()
    cpu = [smith_waterman_score(x, y) for x, y in zip(A[:n], B[:n])]
    cpu_t = time.perf_counter() - t

    print(f"GPU : {a.pairs} pairs in {gpu_t:.3f}s  ({a.pairs / gpu_t:,.0f} pairs/s)")
    print(f"CPU : {n} pairs in {cpu_t:.3f}s  ({n / cpu_t:,.1f} pairs/s)")
    print(f"Speed-up: {(a.pairs / gpu_t) / (n / cpu_t):,.0f}x")
    print("Accuracy: GPU == CPU on checked pairs:", gpu[:n] == cpu)


if __name__ == "__main__":
    main()
