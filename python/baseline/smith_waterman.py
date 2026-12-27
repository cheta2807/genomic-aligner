"""Pure-Python Smith-Waterman local alignment (the accuracy reference).

This is the ground truth for the project. The GPU kernel must produce
exactly the same scores as this implementation. Keep it simple and correct,
not fast.

Scoring scheme (shared by the whole team, change it only by agreement):
    match = +2, mismatch = -1, gap = -2 (linear gap penalty)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

MATCH = 2
MISMATCH = -1
GAP = -2


@dataclass
class Alignment:
    score: int
    end_a: int            # end position in sequence a (exclusive, 0-based)
    end_b: int            # end position in sequence b (exclusive, 0-based)
    aligned_a: str
    aligned_b: str


def score_matrix(a: str, b: str, match: int = MATCH, mismatch: int = MISMATCH,
                 gap: int = GAP) -> np.ndarray:
    """Fill and return the full Smith-Waterman scoring matrix H."""
    a, b = a.upper(), b.upper()
    H = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            diag = H[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch)
            H[i, j] = max(0, diag, H[i - 1, j] + gap, H[i, j - 1] + gap)
    return H


def smith_waterman_score(a: str, b: str, match: int = MATCH, mismatch: int = MISMATCH,
                         gap: int = GAP) -> int:
    """Return only the best local alignment score (what the GPU kernel will compute)."""
    H = score_matrix(a, b, match, mismatch, gap)
    return int(H.max())


def smith_waterman(a: str, b: str, match: int = MATCH, mismatch: int = MISMATCH,
                   gap: int = GAP) -> Alignment:
    """Return the best local alignment, including the aligned strings."""
    a, b = a.upper(), b.upper()
    H = score_matrix(a, b, match, mismatch, gap)
    best = int(H.max())
    if best == 0:
        return Alignment(0, 0, 0, "", "")

    # first cell that holds the maximum score
    i, j = (int(x) for x in np.unravel_index(np.argmax(H), H.shape))
    end_a, end_b = i, j

    out_a, out_b = [], []
    while H[i, j] > 0:
        s = match if a[i - 1] == b[j - 1] else mismatch
        if H[i, j] == H[i - 1, j - 1] + s:
            out_a.append(a[i - 1]); out_b.append(b[j - 1]); i -= 1; j -= 1
        elif H[i, j] == H[i - 1, j] + gap:
            out_a.append(a[i - 1]); out_b.append("-"); i -= 1
        else:
            out_a.append("-"); out_b.append(b[j - 1]); j -= 1

    return Alignment(best, end_a, end_b, "".join(reversed(out_a)), "".join(reversed(out_b)))
