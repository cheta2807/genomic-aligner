"""Memory-mapped FASTA / FASTQ readers.

The files are never loaded into RAM as a whole. The operating system pages
the data in on demand through ``mmap``, so very large genomes can be read
with a small, constant memory footprint.

Note: this package is called ``ingest`` (not ``io``) on purpose, because a
package named ``io`` would shadow Python's built-in ``io`` module.
"""
from __future__ import annotations

import mmap
import os
from typing import Iterator, List, Tuple

DEFAULT_CHUNK_SIZE = 64 * 1024 * 1024  # 64 MB


def _is_empty(path: str) -> bool:
    return os.path.getsize(path) == 0


# --------------------------------------------------------------------------
# FASTA
# --------------------------------------------------------------------------
def iter_fasta(path: str) -> Iterator[Tuple[str, str]]:
    """Stream (header, sequence) records from a FASTA file, one at a time.

    The header is returned without the leading '>'. Sequence lines are
    joined and upper-cased.
    """
    if _is_empty(path):
        return
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        header = None
        parts: List[bytes] = []
        for raw in iter(mm.readline, b""):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(b">"):
                if header is not None:
                    yield header, b"".join(parts).decode("ascii").upper()
                header = line[1:].decode("ascii", errors="replace")
                parts = []
            else:
                parts.append(line)
        if header is not None:
            yield header, b"".join(parts).decode("ascii").upper()


def iter_fasta_chunks(path: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> Iterator[bytes]:
    """Yield raw byte chunks of about ``chunk_size`` that end on a record boundary.

    Every chunk (except possibly the first) starts with '>' and contains only
    whole records, so chunks can be parsed independently, for example by
    different worker threads. A single record larger than ``chunk_size``
    is returned whole in one oversized chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if _is_empty(path):
        return
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        size = len(mm)
        pos = 0
        while pos < size:
            end = min(pos + chunk_size, size)
            if end < size:
                boundary = mm.find(b"\n>", end - 1)
                end = boundary + 1 if boundary != -1 else size
            yield mm[pos:end]
            pos = end


def parse_fasta_chunk(chunk: bytes) -> List[Tuple[str, str]]:
    """Parse a chunk produced by ``iter_fasta_chunks`` into (header, sequence) records."""
    records: List[Tuple[str, str]] = []
    header = None
    parts: List[str] = []
    for line in chunk.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(b">"):
            if header is not None:
                records.append((header, "".join(parts).upper()))
            header = line[1:].decode("ascii", errors="replace")
            parts = []
        else:
            parts.append(line.decode("ascii"))
    if header is not None:
        records.append((header, "".join(parts).upper()))
    return records


# --------------------------------------------------------------------------
# FASTQ
# --------------------------------------------------------------------------
def iter_fastq(path: str) -> Iterator[Tuple[str, str, str]]:
    """Stream (name, sequence, quality) records from a FASTQ file.

    Assumes the standard 4-line layout (@name, sequence, +, quality).
    Raises ValueError on a malformed record.
    """
    if _is_empty(path):
        return
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        while True:
            name = mm.readline()
            if not name:
                return
            name = name.strip()
            if not name:
                continue
            seq = mm.readline().strip()
            plus = mm.readline().strip()
            qual = mm.readline().strip()
            if not name.startswith(b"@") or not plus.startswith(b"+"):
                raise ValueError(f"Malformed FASTQ record near: {name[:40]!r}")
            if len(seq) != len(qual):
                raise ValueError(f"Sequence/quality length mismatch in record {name[:40]!r}")
            yield name[1:].decode("ascii", errors="replace"), seq.decode("ascii").upper(), qual.decode("ascii")
