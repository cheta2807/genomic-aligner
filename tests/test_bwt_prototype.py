import random

import pytest
from pipeline.bwt_prototype import (
    FMIndex, bwt, candidate_positions, inverse_bwt, suffix_array,
)


def test_suffix_array_banana():
    assert suffix_array("banana$") == [6, 5, 3, 1, 0, 4, 2]


def test_bwt_banana():
    assert bwt("banana") == "annb$aa"


def test_inverse_bwt_roundtrip():
    for text in ["banana", "ACGTACGT", "A", "GATTACA", "AAAA"]:
        assert inverse_bwt(bwt(text)) == text


def test_sentinel_not_allowed_in_text():
    with pytest.raises(ValueError):
        bwt("AC$GT")


def _naive_positions(text, pat):
    return [i for i in range(len(text) - len(pat) + 1) if text.startswith(pat, i)]


def test_fm_index_matches_naive_search():
    random.seed(7)
    text = "".join(random.choice("ACGT") for _ in range(500))
    fm = FMIndex(text)
    for _ in range(50):
        pat = "".join(random.choice("ACGT") for _ in range(random.randint(1, 6)))
        assert fm.locate(pat) == _naive_positions(text, pat)
        assert fm.count(pat) == len(_naive_positions(text, pat))


def test_missing_pattern_and_unknown_character():
    fm = FMIndex("ACGTACGT")
    assert fm.count("TTTT") == 0 and fm.locate("TTTT") == []
    assert fm.count("N") == 0


def test_candidates_contain_true_position_despite_errors():
    random.seed(3)
    genome = "".join(random.choice("ACGT") for _ in range(2000))
    fm = FMIndex(genome)
    start = 700
    read = list(genome[start:start + 60])
    read[20] = "A" if read[20] != "A" else "C"       # one sequencing error
    read[41] = "G" if read[41] != "G" else "T"       # and another
    assert start in candidate_positions(fm, "".join(read), seed_len=12)
