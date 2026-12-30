import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.bwt_plain import bwt_encode, bwt_decode, count_occurrences


class TestBWTExtra(unittest.TestCase):
    def test_roundtrip_short_dna(self):
        seq = "ACGTACGT"
        encoded = bwt_encode(seq)
        self.assertEqual(bwt_decode(encoded), seq)

    def test_sentinel_in_text_raises(self):
        with self.assertRaises(ValueError):
            bwt_encode("ACG$T")

    def test_missing_pattern_count_is_zero(self):
        encoded = bwt_encode("ACGTACGT")
        self.assertEqual(count_occurrences(encoded, "TTTT"), 0)


if __name__ == "__main__":
    unittest.main()