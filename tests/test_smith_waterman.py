import pytest
from baseline import smith_waterman, smith_waterman_score


def test_identical_sequences():
    assert smith_waterman_score("ACGT", "ACGT") == 8          # 4 matches x 2


def test_no_similarity_gives_zero():
    aln = smith_waterman("AAAA", "TTTT")
    assert aln.score == 0
    assert aln.aligned_a == "" and aln.aligned_b == ""


def test_local_alignment_finds_embedded_match():
    aln = smith_waterman("TTTTACGTTTTT", "ACGT")
    assert aln.score == 8
    assert aln.aligned_a == "ACGT" and aln.aligned_b == "ACGT"


def test_mismatch_is_penalised():
    # ACGT vs ACCT: 3 matches (+6) and 1 mismatch (-1) = 5
    assert smith_waterman_score("ACGT", "ACCT") == 5


def test_gap_in_alignment():
    # a has an extra "AA" that b lacks: 14 matches (+28) and 2 gaps (-4) = 24,
    # which beats any alignment without gaps (16)
    aln = smith_waterman("ACGTACGTAAGGCCTT", "ACGTACGTGGCCTT")
    assert aln.score == 24
    assert aln.aligned_b.count("-") == 2
    assert len(aln.aligned_a) == len(aln.aligned_b)


def test_case_insensitive():
    assert smith_waterman_score("acgt", "ACGT") == 8


def test_empty_input():
    assert smith_waterman_score("", "ACGT") == 0
    assert smith_waterman_score("ACGT", "") == 0


def test_symmetry_of_score():
    a, b = "GATTACA", "GCATGCU"
    assert smith_waterman_score(a, b) == smith_waterman_score(b, a)


def test_hand_checked_example():
    # best alignment GTT-AC vs GTTGAC: 5 matches (+10) and 1 gap (-2) = 8
    aln = smith_waterman("TGTTACGG", "GGTTGACTA")
    assert aln.score == 8
    assert aln.aligned_a == "GTT-AC" and aln.aligned_b == "GTTGAC"

def test_simulated_read_back_to_phix():
    # A big genome like phiX, we hide a read inside it
    # Now that read should be found back at the same place
    phix_like = "A" * 100 + "GATTACAGATTACA" + "C" * 100
    read = "GATTACAGATTACA"
    aln = smith_waterman(read, phix_like)
    assert aln.score == 28
    assert aln.aligned_a == read

def test_read_with_one_mutation_still_finds_position():
    # Even if 1 letter in the read is wrong, it should still find its place
    phix_like = "A" * 50 + "GATTACA" + "C" * 50
    read_with_error = "GATTACT"
    aln = smith_waterman(read_with_error, phix_like)
    assert aln.score == 12
    assert aln.aligned_a == "GATTAC"

def test_long_read_with_gap():
    aln = smith_waterman("ACGTACGTACGT", "ACGTACGTACGT")
    assert aln.score == 24
    assert aln.aligned_a == "ACGTACGTACGT"