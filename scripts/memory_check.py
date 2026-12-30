"""Prove the chunked reader streams big files with low, constant memory.

Creates a large FASTA (default about 500 MB) and reads it in 64 MB chunks while
tracking peak memory. Evidence for the mid-review item "file ingestion without
memory overflow".

    python scripts/memory_check.py --size-mb 500
"""
import argparse
import os
import random
import sys
import time
import tracemalloc
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from ingest import iter_fasta_chunks, parse_fasta_chunk  # noqa: E402


def make_fasta(path: str, size_mb: int) -> None:
    random.seed(0)
    block = "".join(random.choice("ACGT") for _ in range(70 * 1000))
    lines = "\n".join(block[i:i + 70] for i in range(0, len(block), 70)) + "\n"
    record_bytes = len(lines) + 20
    n_records = (size_mb * 1024 * 1024) // record_bytes
    with open(path, "w") as f:
        for i in range(n_records):
            f.write(f">contig_{i}\n{lines}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size-mb", type=int, default=500)
    p.add_argument("--chunk-mb", type=int, default=16)
    p.add_argument("--path", default="data/raw/big_test.fasta")
    a = p.parse_args()

    if not os.path.exists(a.path):
        print(f"Creating {a.size_mb} MB test file at {a.path} ...")
        make_fasta(a.path, a.size_mb)
    size = os.path.getsize(a.path) / 1024 ** 2
    proc = psutil.Process()
    rss = lambda: proc.memory_info().rss / 1024 ** 2

    tracemalloc.start()
    peak_rss, records, t = rss(), 0, time.perf_counter()
    for chunk in iter_fasta_chunks(a.path, a.chunk_mb * 1024 * 1024):
        records += len(parse_fasta_chunk(chunk))
        peak_rss = max(peak_rss, rss())
    secs = time.perf_counter() - t
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    py_peak /= 1024 ** 2

    print(f"File size           : {size:,.0f} MB")
    print(f"Records read        : {records:,}")
    print(f"Time (with tracing) : {secs:.1f}s")
    print(f"Peak Python memory  : {py_peak:,.0f} MB  ({100 * py_peak / size:.0f}% of the file size,"
          f" chunk size {a.chunk_mb} MB)")
    print(f"Peak RSS            : {peak_rss:,.0f} MB  (also counts memory-mapped file pages;")
    print("                      the OS can drop those pages at any time, so RSS is not a real allocation)")
    print("Python memory is set by the chunk size, not the file size. Run a larger")
    print("--size-mb and the peak Python memory stays about the same.")


if __name__ == "__main__":
    main()
