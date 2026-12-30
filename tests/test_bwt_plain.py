import unittest
from pipeline.bwt_plain import bwt_encode, bwt_decode


class TestBWTPlain(unittest.TestCase):
    def test_roundtrip_dna_sequence(self):
        seq = "ACGTACGT"
        encoded = bwt_encode(seq)
        self.assertEqual(bwt_decode(encoded), seq)