import unittest
from pipeline.bwt_plain import bwt_encode, bwt_decode, count_occurrences


class TestBWTRecall(unittest.TestCase):
    def test_roundtrip_sequences(self):
        sequences = [
            "ACGT",
            "ACGTACGT",
            "AAAA",
            "ATATATAT",
            "GATTACA",
        ]
        for seq in sequences:
            with self.subTest(seq=seq):
                encoded = bwt_encode(seq)
                self.assertEqual(bwt_decode(encoded), seq)

    def test_pattern_recall_counts(self):
        seq = "ACGTACGTACGT"
        encoded = bwt_encode(seq)
        self.assertGreaterEqual(count_occurrences(encoded, "ACG"), 3)
        self.assertGreaterEqual(count_occurrences(encoded, "CGT"), 2)
        self.assertEqual(count_occurrences(encoded, "TTTT"), 0)

    def test_sentinel_inside_text_raises(self):
        with self.assertRaises(ValueError):
            bwt_encode("ACG$T")


if __name__ == "__main__":
    unittest.main()