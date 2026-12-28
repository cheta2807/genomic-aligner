"""Burrows-Wheeler Transform and a small FM-index (plain Python prototype).

Why it matters for the aligner: instead of scanning the whole genome for every
read, an FM-index finds where a short "seed" from the read occurs in the genome
in time proportional to the seed length. Only those candidate positions are then
sent to the GPU for full Smith-Waterman alignment.

This version builds the suffix array by simple sorting, which is fine for
genomes up to a few hundred kb (phiX is about 5 kb). Week 3 replaces it with a
faster Cython implementation for larger genomes.
"""
from __future__ import annotations

from typing import Dict, List

SENTINEL = "$"


def suffix_array(text: str) -> List[int]:
    """Starting positions of all suffixes of ``text`` in sorted order."""
    return sorted(range(len(text)), key=lambda i: text[i:])


def bwt(text: str) -> str:
    """Burrows-Wheeler Transform of ``text`` (a '$' sentinel is appended)."""
    if SENTINEL in text:
        raise ValueError("text must not contain the '$' sentinel")
    text += SENTINEL
    sa = suffix_array(text)
    return "".join(text[i - 1] for i in sa)      # i == 0 wraps to the sentinel


def inverse_bwt(last_col: str) -> str:
    """Rebuild the original text from its BWT (returned without the sentinel)."""
    n = len(last_col)
    first_col = sorted(last_col)
    # rank of each character occurrence within its column
    seen: Dict[str, int] = {}
    rank = []
    for ch in last_col:
        rank.append(seen.get(ch, 0))
        seen[ch] = seen.get(ch, 0) + 1
    first_start: Dict[str, int] = {}
    for idx, ch in enumerate(first_col):
        first_start.setdefault(ch, idx)

    row = 0                                      # row 0 is the rotation "$text"
    out = []
    for _ in range(n - 1):
        ch = last_col[row]
        out.append(ch)
        row = first_start[ch] + rank[row]        # LF mapping
    return "".join(reversed(out))


class FMIndex:
    """Count and locate exact occurrences of a pattern using backward search."""

    def __init__(self, text: str):
        self.text = text
        t = text + SENTINEL
        self.sa = suffix_array(t)
        self.bwt = "".join(t[i - 1] for i in self.sa)
        alphabet = sorted(set(t))
        # C[c] = number of characters in the text smaller than c
        self.C: Dict[str, int] = {}
        total = 0
        for c in alphabet:
            self.C[c] = total
            total += t.count(c)
        # occ[c][i] = occurrences of c in bwt[:i]
        self.occ: Dict[str, List[int]] = {c: [0] * (len(t) + 1) for c in alphabet}
        for i, ch in enumerate(self.bwt):
            for c in alphabet:
                self.occ[c][i + 1] = self.occ[c][i] + (1 if ch == c else 0)

    def _range(self, pattern: str):
        lo, hi = 0, len(self.bwt)                # half-open interval of matching rows
        for ch in reversed(pattern):
            if ch not in self.C:
                return 0, 0
            lo = self.C[ch] + self.occ[ch][lo]
            hi = self.C[ch] + self.occ[ch][hi]
            if lo >= hi:
                return 0, 0
        return lo, hi

    def count(self, pattern: str) -> int:
        lo, hi = self._range(pattern)
        return hi - lo

    def locate(self, pattern: str) -> List[int]:
        """Sorted start positions of every exact occurrence of ``pattern``."""
        lo, hi = self._range(pattern)
        return sorted(self.sa[i] for i in range(lo, hi))


def candidate_positions(index: FMIndex, read: str, seed_len: int = 12) -> List[int]:
    """Candidate genome start positions for ``read`` using non-overlapping seeds.

    Each seed that matches exactly votes for ``seed_position - offset_in_read``.
    A read with a few sequencing errors still has some clean seeds, so the true
    position is found even when the full read does not match exactly.
    """
    candidates = set()
    for offset in range(0, len(read) - seed_len + 1, seed_len):
        seed = read[offset:offset + seed_len]
        for pos in index.locate(seed):
            start = pos - offset
            if start >= 0:
                candidates.add(start)
    return sorted(candidates)
