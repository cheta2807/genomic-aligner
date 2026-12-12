import pytest
from ingest import iter_fasta, iter_fasta_chunks, parse_fasta_chunk, iter_fastq

FASTA = ">seq1 first\nACGT\nacgt\n>seq2\nTTTT\n\n>seq3\nGGCC\n"


@pytest.fixture
def fasta_file(tmp_path):
    p = tmp_path / "test.fa"
    p.write_bytes(FASTA.encode())
    return str(p)


def test_iter_fasta_records(fasta_file):
    recs = list(iter_fasta(fasta_file))
    assert recs == [("seq1 first", "ACGTACGT"), ("seq2", "TTTT"), ("seq3", "GGCC")]


def test_chunks_reconstruct_file_and_keep_records_whole(fasta_file):
    chunks = list(iter_fasta_chunks(fasta_file, chunk_size=10))
    assert b"".join(chunks) == FASTA.encode()
    parsed = [r for c in chunks for r in parse_fasta_chunk(c)]
    assert parsed == list(iter_fasta(fasta_file))
    for c in chunks:
        assert c.startswith(b">")


def test_empty_file(tmp_path):
    p = tmp_path / "empty.fa"
    p.write_bytes(b"")
    assert list(iter_fasta(str(p))) == []
    assert list(iter_fasta_chunks(str(p))) == []


def test_invalid_chunk_size(fasta_file):
    with pytest.raises(ValueError):
        list(iter_fasta_chunks(fasta_file, chunk_size=0))


def test_iter_fastq(tmp_path):
    p = tmp_path / "r.fq"
    p.write_text("@r1\nACGT\n+\nIIII\n@r2\nTTGA\n+\nIIII\n")
    assert list(iter_fastq(str(p))) == [("r1", "ACGT", "IIII"), ("r2", "TTGA", "IIII")]


def test_fastq_length_mismatch(tmp_path):
    p = tmp_path / "bad.fq"
    p.write_text("@r1\nACGT\n+\nIII\n")
    with pytest.raises(ValueError):
        list(iter_fastq(str(p)))
