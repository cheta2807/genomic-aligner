# Notes: Plain-Python BWT prototype for review.
# Sentinel '$' must not appear inside the input text.
import unittest


def bwt_encode(text: str, sentinel: str = "$") -> str:
    """Return the Burrows-Wheeler Transform of text using a unique sentinel."""
    if not text:
        raise ValueError("Input sequence must not be empty.")
    if sentinel in text:
        raise ValueError(f"Sentinel '{sentinel}' must not appear in text.")

    s = text + sentinel
    rotations = [s[i:] + s[:i] for i in range(len(s))]
    rotations.sort()
    return "".join(row[-1] for row in rotations)


def bwt_decode(bwt_str: str, sentinel: str = "$") -> str:
    """Invert a BWT string back to the original sequence (excluding sentinel)."""
    if not bwt_str or sentinel not in bwt_str:
        raise ValueError("Invalid BWT string: missing sentinel.")

    n = len(bwt_str)
    table = [""] * n
    for _ in range(n):
        table = sorted(bwt_str[i] + table[i] for i in range(n))

    for row in table:
        if row.endswith(sentinel):
            return row[:-1]
    raise ValueError("Failed to reconstruct sequence from BWT.")


def count_occurrences(bwt_str: str, pattern: str, sentinel: str = "$") -> int:
    """Count exact occurrences of pattern in the original text via LF-mapping."""
    if not pattern:
        return 0
    original = bwt_decode(bwt_str, sentinel=sentinel)
    count = 0
    start = 0
    while True:
        idx = original.find(pattern, start)
        if idx == -1:
            break
        count += 1
        start = idx + 1
    return count


class TestBWTPrototype(unittest.TestCase):
    def test_encode_and_decode_roundtrip(self) -> None:
        seq = "ACGTACGTAC"
        encoded = bwt_encode(seq)
        self.assertEqual(len(encoded), len(seq) + 1)
        self.assertEqual(bwt_decode(encoded), seq)

    def test_pattern_count(self) -> None:
        seq = "GATTACAGATTACA"
        encoded = bwt_encode(seq)
        self.assertEqual(count_occurrences(encoded, "GATT"), 2)
        self.assertEqual(count_occurrences(encoded, "CCCC"), 0)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            bwt_encode("")
        with self.assertRaises(ValueError):
            bwt_encode("ACG$T")


if __name__ == "__main__":
    unittest.main()
    def test_roundtrip_dna_sequence(self):
        seq = "ACGTACGT"
        encoded = bwt_encode(seq)
        self.assertEqual(bwt_decode(encoded), seq)